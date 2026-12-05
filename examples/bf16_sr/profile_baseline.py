"""Collect A-group metrics through slime's custom Megatron initialization hook."""

import functools
import json
import logging
import time
from unittest.mock import patch

import torch

LOGGER = logging.getLogger(__name__)


def _static_bytes(model, optimizer, rounding):
    chunks = getattr(optimizer, "chained_optimizers", (optimizer,))
    model_parameters = [parameter for chunk in model for parameter in chunk.parameters()]
    optimizer_parameters = []
    moments = []
    for chunk in chunks:
        inner = chunk.optimizer
        for group in inner.param_groups:
            for parameter in group["params"]:
                optimizer_parameters.append(parameter)
                state = inner.state[parameter]
                if rounding:
                    assert set(state) == {"exp_avg", "exp_avg_sq"}
                moments.extend((state["exp_avg"], state["exp_avg_sq"]))

    assert model_parameters and all(p.is_cuda and p.dtype == torch.bfloat16 for p in model_parameters)
    expected_dtype = torch.bfloat16 if rounding else torch.float32
    assert optimizer_parameters and all(p.is_cuda and p.dtype == expected_dtype for p in optimizer_parameters)
    assert moments and all(m.is_cuda and m.dtype == torch.float32 for m in moments)
    return {
        "model_bf16_bytes": sum(p.nbytes for p in model_parameters),
        "master_fp32_bytes": 0 if rounding else sum(p.nbytes for p in optimizer_parameters),
        "adam_moments_fp32_bytes": sum(m.nbytes for m in moments),
        "optimizer_cpu_offload": False,
        "bf16_adam_rounding": rounding,
    }


def install(args):
    from slime.backends.megatron_utils import model

    if getattr(model.train_one_step, "_bf16_sr_profile", False):
        return
    rounding = getattr(args, "bf16_adam_rounding", None)
    assert not args.optimizer_cpu_offload
    assert rounding or not args.use_precision_aware_optimizer

    original_step = model.train_one_step

    @functools.wraps(original_step)
    def train_one_step(args, rollout_id, step_id, data_iterator, model_chunks, optimizer, *rest, **kwargs):
        torch.cuda.reset_peak_memory_stats()
        original_optimizer_step = optimizer.step

        def measured_step(*step_args, **step_kwargs):
            torch.cuda.synchronize()
            before = time.perf_counter()
            result = original_optimizer_step(*step_args, **step_kwargs)
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - before) * 1000
            if rollout_id == 0 and step_id == 0:
                LOGGER.info("baseline_static %s", json.dumps(_static_bytes(model_chunks, optimizer, rounding)))
            LOGGER.info(
                "baseline_optimizer %s",
                json.dumps({"rollout_id": rollout_id, "step_id": step_id, "optimizer_step_ms": elapsed_ms}),
            )
            return result

        with patch.object(optimizer, "step", measured_step):
            result = original_step(args, rollout_id, step_id, data_iterator, model_chunks, optimizer, *rest, **kwargs)
        LOGGER.info(
            "baseline_memory %s",
            json.dumps(
                {
                    "rollout_id": rollout_id,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                }
            ),
        )
        return result

    train_one_step._bf16_sr_profile = True
    model.train_one_step = train_one_step
