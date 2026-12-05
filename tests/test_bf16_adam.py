from types import SimpleNamespace

import pytest
import torch

from slime.backends.megatron_utils.bf16_adam import BF16AdamW, configure_megatron_bf16_adam

NUM_GPUS = 0


def _devices():
    return [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required"),
        ),
    ]


@pytest.mark.unit
@pytest.mark.parametrize("device", _devices())
def test_sub_ulp_updates_accumulate_with_stochastic_rounding(device):
    nearest = torch.ones(4099, device=device, dtype=torch.bfloat16)
    stochastic = nearest.clone()
    gradient = torch.full_like(nearest, -1, dtype=torch.float32)
    optimizers = [
        BF16AdamW([nearest], lr=5e-4, betas=(0, 0), use_decoupled_grad=True, rounding="nearest"),
        BF16AdamW([stochastic], lr=5e-4, betas=(0, 0), use_decoupled_grad=True, seed=2026),
    ]
    for parameter, optimizer in zip((nearest, stochastic), optimizers, strict=True):
        parameter.decoupled_grad = gradient
        data_address = parameter.data_ptr()
        for _ in range(100):
            optimizer.step()
        assert parameter.data_ptr() == data_address
        assert set(optimizer.state[parameter]) == {"exp_avg", "exp_avg_sq"}
        assert all(moment.dtype == torch.float32 for moment in optimizer.state[parameter].values())

    assert nearest.float().mean().item() == 1.0
    assert stochastic.float().mean().item() == pytest.approx(1.05, abs=0.003)


@pytest.mark.unit
@pytest.mark.parametrize("device", _devices())
def test_optimizer_checkpoint_restores_moments_and_rounding_stream(device):
    parameter = torch.ones(769, device=device, dtype=torch.bfloat16)
    optimizer = BF16AdamW([parameter], lr=5e-4, use_decoupled_grad=True, seed=42)
    parameter.decoupled_grad = torch.full_like(parameter, 0.12345, dtype=torch.float32)
    optimizer.step()

    restored = parameter.clone()
    resumed = BF16AdamW([restored], lr=5e-4, use_decoupled_grad=True, seed=42)
    # Megatron sometimes allocates this placeholder while preparing a load.
    state = optimizer.state_dict()
    state["state"][0] = {name: moment.clone() for name, moment in state["state"][0].items()} | {
        "master_param": torch.empty_like(parameter)
    }
    resumed.load_state_dict(state)
    assert "master_param" not in resumed.state[restored]
    assert resumed.state[restored]["exp_avg"].dtype == torch.float32

    for _ in range(6):
        gradient = torch.full_like(parameter, -0.125, dtype=torch.float32)
        parameter.decoupled_grad = restored.decoupled_grad = gradient
        optimizer.step()
        resumed.step()
        torch.testing.assert_close(parameter, restored, rtol=0, atol=0)
        torch.testing.assert_close(
            optimizer.state[parameter]["exp_avg"], resumed.state[restored]["exp_avg"], rtol=0, atol=0
        )


@pytest.mark.unit
def test_megatron_checkpoint_uses_existing_model_shard_storage():
    model = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    shard = model.detach()[2:6]
    inner = BF16AdamW(
        [shard],
        master_weights=True,
        master_weight_dtype=torch.bfloat16,
        use_decoupled_grad=True,
        capturable=False,
    )
    optimizer = SimpleNamespace(
        optimizer=inner,
        config=SimpleNamespace(use_precision_aware_optimizer_no_fp8_or_ds_fp8=True),
        shard_fp32_from_float16_groups=[[None]],
        model_param_group_index_map={model: (0, 0)},
        _get_model_param_range_map=lambda parameter: {"param": SimpleNamespace(start=2)},
    )
    configure_megatron_bf16_adam(optimizer, "stochastic", seed=42, rank=0)
    state = optimizer._get_main_param_and_optimizer_states(model)
    assert state["param"].data_ptr() == model[2:].data_ptr()
    optimizer._set_main_param_and_optimizer_states(
        model,
        {
            "param": torch.full_like(shard, 2.0),
            "exp_avg": torch.ones(4),
            "exp_avg_sq": torch.ones(4),
        },
    )
    torch.testing.assert_close(model.detach().float(), torch.tensor([1, 1, 2, 2, 2, 2, 1, 1], dtype=torch.float32))
    assert set(inner.state[shard]) == {"exp_avg", "exp_avg_sq"}
    assert torch.count_nonzero(inner.state[shard]["exp_avg"]) == 4

    inner.param_groups[0]["params"] = [shard.clone()]
    with pytest.raises(ValueError, match="alias"):
        configure_megatron_bf16_adam(optimizer, "stochastic", seed=42, rank=0)


@pytest.mark.unit
def test_switching_optimizer_requires_model_only_resume():
    parameter = torch.nn.Parameter(torch.ones(4))
    previous = torch.optim.AdamW([parameter])
    parameter.grad = torch.ones_like(parameter)
    previous.step()
    new = BF16AdamW([parameter.detach().bfloat16()], use_decoupled_grad=True)

    with pytest.raises(ValueError, match="only model weights"):
        new.load_state_dict(previous.state_dict())
