import torch

from verify_sr import bf16_sr_bits


def verify_interpreter():
    x = torch.full((16_397,), 1.001, dtype=torch.float32)
    out = torch.empty_like(x, dtype=torch.uint16)
    repeated = torch.empty_like(out)
    next_step = torch.empty_like(out)
    next_param = torch.empty_like(out)
    for destination, step, param_id in ((out, 7, 3), (repeated, 7, 3), (next_step, 8, 3), (next_param, 7, 4)):
        bf16_sr_bits[((x.numel() + 255) // 256,)](x, destination, x.numel(), 2026, step, param_id, BLOCK=256)
    assert torch.equal(out, repeated)
    assert not torch.equal(out, next_step)
    assert not torch.equal(out, next_param)
    values = out.view(torch.bfloat16).float()
    assert set(values.unique().tolist()) == {1.0, 1.0078125}
    assert abs(values.mean().item() - 1.001) < 1e-4
    print(f"Triton CPU interpreter PASS: tail mask, Philox replay and new step/parameter, mean={values.mean().item():.9f}")


if __name__ == "__main__":
    verify_interpreter()
