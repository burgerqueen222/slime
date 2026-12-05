"""BF16 AdamW without a master-parameter allocation."""

import hashlib
import math

import torch

_MOMENTS = ("exp_avg", "exp_avg_sq")
_UINT32_LIMIT = 1 << 32


def _round_bf16_cpu(updated, key):
    generator = torch.Generator(device="cpu").manual_seed(key)
    draw = torch.randint(0, 65536, updated.shape, generator=generator, dtype=torch.int64)
    bits = updated.view(torch.int32).to(torch.int64)
    rounded_bits = ((bits + draw) >> 16).to(torch.int16)
    in_range = torch.isfinite(updated) & (updated.abs() <= torch.finfo(torch.bfloat16).max)
    nearest = updated.to(torch.bfloat16).view(torch.int16)
    return torch.where(in_range, rounded_bits, nearest).view(torch.bfloat16)


class BF16AdamW(torch.optim.Optimizer):
    """Update the parameter in place, keeping only the two FP32 moments.

    Megatron passes an FP32 gradient via `decoupled_grad` and binds the
    optimizer parameter to a slice of the live BF16 model buffer.
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        *,
        adam_w_mode=True,
        capturable=False,
        use_decoupled_grad=False,
        master_weights=False,
        master_weight_dtype=torch.bfloat16,
        exp_avg_dtype=torch.float32,
        exp_avg_sq_dtype=torch.float32,
        store_param_remainders=False,
        rounding="stochastic",
        seed=0,
    ):
        if capturable:
            raise ValueError("BF16AdamW does not support optimizer CUDA graph capture")
        if not adam_w_mode or store_param_remainders or (master_weights and master_weight_dtype != torch.bfloat16):
            raise ValueError("BF16AdamW requires decoupled weight decay and BF16 model shards without remainders")
        if exp_avg_dtype != torch.float32 or exp_avg_sq_dtype != torch.float32:
            raise ValueError("BF16AdamW requires FP32 first and second moments")
        if not all(0 <= beta < 1 for beta in betas) or min(lr, eps, weight_decay) < 0:
            raise ValueError("Invalid AdamW hyperparameters")
        super().__init__(
            params,
            dict(
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                use_decoupled_grad=use_decoupled_grad,
                step=0,
            ),
        )
        self.configure_rounding(rounding, seed, rank=0)

    def configure_rounding(self, rounding, seed, rank, partition=0):
        if rounding not in {"nearest", "stochastic"}:
            raise ValueError(f"Unknown BF16 rounding mode: {rounding}")
        self.rounding = rounding
        self.seed = seed
        # Different workers draw independent streams. Same-topology resumes
        # recover the key from the seed, rank, group step and shard ordinal.
        digest = hashlib.blake2b(f"{seed}:{rank}:{partition}".encode(), digest_size=8).digest()
        self._rank_key = int.from_bytes(digest, "little")
        self.defaults.update(bf16_rounding=rounding, bf16_seed=seed)
        for group in self.param_groups:
            group.update(bf16_rounding=rounding, bf16_seed=seed)

    def initialize_state(self, parameter, store_param_remainders=False):
        if store_param_remainders:
            raise ValueError("BF16AdamW does not store parameter remainders")
        if parameter.dtype != torch.bfloat16 or not parameter.is_contiguous():
            raise ValueError("BF16AdamW requires contiguous BF16 parameter shards")
        state = self.state[parameter]
        if not state:
            for name in _MOMENTS:
                state[name] = torch.zeros_like(parameter, dtype=torch.float32)
        return state

    def load_state_dict(self, state_dict):
        # PyTorch's default loader would cast floating moments to param.dtype.
        # Megatron can also supply a temporary master_param placeholder; the
        # live model buffer already owns the BF16 weight storage.
        saved_states = state_dict["state"]
        for group in state_dict["param_groups"]:
            if saved_states and "bf16_rounding" not in group:
                raise ValueError("Load only model weights when switching to BF16AdamW from another optimizer")
            if group.get("bf16_rounding", self.rounding) != self.rounding:
                raise ValueError("Optimizer checkpoint rounding mode differs from this run")
            if group.get("bf16_seed", self.seed) != self.seed:
                raise ValueError("Optimizer checkpoint rounding seed differs from this run")
            if group.get("use_decoupled_grad") != self.defaults["use_decoupled_grad"]:
                raise ValueError("Optimizer checkpoint gradient layout differs from this run")
        super().load_state_dict({**state_dict, "state": {}})
        for saved, restored in zip(state_dict["param_groups"], self.param_groups, strict=True):
            restored.update(bf16_rounding=self.rounding, bf16_seed=self.seed)
            for index, parameter in zip(saved["params"], restored["params"], strict=True):
                if index in saved_states:
                    self.state[parameter] = {
                        name: saved_states[index][name].to(device=parameter.device, dtype=torch.float32)
                        for name in _MOMENTS
                    }

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        shard_id = 0
        for group in self.param_groups:
            group["step"] += 1
            step = group["step"]
            lr, beta1, beta2 = group["lr"], *group["betas"]
            inv_bias1 = 1.0 / (1.0 - beta1**step)
            inv_sqrt_bias2 = 1.0 / math.sqrt(1.0 - beta2**step)
            grad_name = "decoupled_grad" if group["use_decoupled_grad"] else "grad"
            for parameter in group["params"]:
                if step >= _UINT32_LIMIT or shard_id >= _UINT32_LIMIT:
                    raise OverflowError("BF16AdamW exceeded the 32-bit Philox step or shard range")
                key = self._rank_key ^ ((step << 32) | shard_id)
                shard_id += 1
                gradient = getattr(parameter, grad_name, None)
                if gradient is None or parameter.numel() == 0:
                    continue
                if not gradient.is_contiguous() or gradient.is_sparse:
                    raise ValueError("BF16AdamW requires contiguous dense gradients")
                if parameter.numel() > _UINT32_LIMIT:
                    raise OverflowError("BF16AdamW exceeded the 32-bit Philox element range")
                state = self.initialize_state(parameter)
                first, second = state["exp_avg"], state["exp_avg_sq"]
                if parameter.is_cuda:
                    from .bf16_adam_kernel import adamw_bf16_step

                    size = parameter.numel()
                    block = 256
                    adamw_bf16_step[((size + block - 1) // block,)](
                        parameter,
                        gradient,
                        first,
                        second,
                        size,
                        key,
                        lr,
                        beta1,
                        beta2,
                        inv_bias1,
                        inv_sqrt_bias2,
                        group["weight_decay"],
                        group["eps"],
                        STOCHASTIC=self.rounding == "stochastic",
                        BLOCK=block,
                        enable_fp_fusion=False,
                    )
                else:
                    grad = gradient.float()
                    first.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    second.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    denom = second.sqrt().mul_(inv_sqrt_bias2).add_(group["eps"])
                    updated = parameter.float().mul_(1.0 - lr * group["weight_decay"])
                    updated.addcdiv_(first, denom, value=-lr * inv_bias1)
                    rounded = _round_bf16_cpu(updated, key) if self.rounding == "stochastic" else updated.bfloat16()
                    parameter.copy_(rounded)
        return loss


def configure_megatron_bf16_adam(optimizer, rounding, seed, rank):
    """Bind rounding and checkpoint state to Megatron's existing shard layout."""
    for partition, shard_optimizer in enumerate(getattr(optimizer, "chained_optimizers", (optimizer,))):
        inner = shard_optimizer.optimizer
        if inner is None:
            continue
        if (
            not isinstance(inner, BF16AdamW)
            or not shard_optimizer.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
        ):
            raise RuntimeError("BF16AdamW requires Megatron's direct model-shard optimizer path")
        if any(shard is not None for group in shard_optimizer.shard_fp32_from_float16_groups for shard in group):
            raise RuntimeError("Megatron unexpectedly allocated master weights for BF16AdamW")
        for model_parameter, (group, index) in shard_optimizer.model_param_group_index_map.items():
            parameter = inner.param_groups[group]["params"][index]
            shard = shard_optimizer._get_model_param_range_map(model_parameter)["param"]
            model_address = model_parameter.data_ptr() + shard.start * model_parameter.element_size()
            if parameter.dtype != torch.bfloat16 or parameter.data_ptr() != model_address:
                raise ValueError("BF16AdamW requires optimizer shards that alias the BF16 model buffer")
        inner.configure_rounding(rounding, seed, rank, partition)
        _bind_sharded_checkpoint_state(shard_optimizer, inner)


def _bind_sharded_checkpoint_state(shard_optimizer, inner):
    def local_parameter(model_parameter):
        group, index = shard_optimizer.model_param_group_index_map[model_parameter]
        return inner.param_groups[group]["params"][index]

    def get_state(model_parameter):
        parameter = local_parameter(model_parameter)
        return {"param": parameter, **inner.initialize_state(parameter)}

    @torch.no_grad()
    def set_state(model_parameter, tensors):
        parameter = local_parameter(model_parameter)
        state = inner.initialize_state(parameter)
        parameter.copy_(tensors["param"])
        for name in _MOMENTS:
            state[name].copy_(tensors[name])

    shard_optimizer._get_main_param_and_optimizer_states = get_state
    shard_optimizer._set_main_param_and_optimizer_states = set_state
