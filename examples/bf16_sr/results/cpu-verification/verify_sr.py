from pathlib import Path

import numpy as np
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

MAX_BF16_FP32_MAGNITUDE = 0x7F7F0000
FP32_INFINITY_MAGNITUDE = 0x7F800000
LOW_MASK = 0xFFFF


@triton.jit
def bf16_sr_bits(X, Y, N, RUN_SEED, STEP, PARAM_ID, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.uint64) * BLOCK + tl.arange(0, BLOCK).to(tl.uint64)
    x = tl.load(X + offsets, offsets < N, other=0.0)
    bits = x.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    key = RUN_SEED.to(tl.uint64) ^ ((STEP.to(tl.uint64) << 32) | PARAM_ID.to(tl.uint64))
    uniform = tl.randint(key, offsets.to(tl.uint32)) & 0xFFFF
    rounded = (bits + uniform.to(tl.uint32)) >> 16
    # Saturate finite inputs beyond the BF16 range. Retain infinities and quiet NaNs.
    overflow = ((bits >> 16) & 0x8000) | 0x7F7F
    special = (bits >> 16) | tl.where(magnitude > 0x7F800000, 0x40, 0)
    rounded = tl.where(magnitude > 0x7F7F0000, overflow, rounded)
    rounded = tl.where(magnitude >= 0x7F800000, special, rounded)
    tl.store(Y + offsets, rounded.to(tl.uint16), offsets < N)


def round_reference(x, uniform):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    magnitude = bits & np.uint32(0x7FFFFFFF)
    rounded = (bits + np.asarray(uniform, dtype=np.uint32)) >> np.uint32(16)
    overflow = ((bits >> 16) & 0x8000) | 0x7F7F
    special = (bits >> 16) | np.where(magnitude > FP32_INFINITY_MAGNITUDE, 0x40, 0)
    rounded = np.where(magnitude > MAX_BF16_FP32_MAGNITUDE, overflow, rounded)
    return np.where(magnitude >= FP32_INFINITY_MAGNITUDE, special, rounded).astype(np.uint16)


def decode_bf16(bits):
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)


def verify_reference():
    all_draws = np.arange(LOW_MASK + 1, dtype=np.uint32)
    for sign in (1, -1):
        for value in (np.float32(1.001 * sign), np.float32(1.0 * sign), np.float32(1e-40 * sign)):
            bits = np.asarray(value).view(np.uint32).item()
            rounded = round_reference(value, all_draws)
            assert np.count_nonzero(rounded == (bits >> 16) + 1) == (bits & LOW_MASK)
            assert decode_bf16(rounded).mean(dtype=np.float64) == np.float64(value)
    specials = np.array(
        [0, 0x80000000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7F800001],
        dtype=np.uint32,
    ).view(np.float32)
    assert round_reference(specials, LOW_MASK).tolist() == [0, 0x8000, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0]
    print("exhaustive rounding counts: PASS (6 inputs x 65536 draws); special cases: PASS")

    rng = np.random.Generator(np.random.Philox(2026))
    value = np.float32(1.001)
    rounded = round_reference(value, rng.integers(0, LOW_MASK + 1, 1_000_000, dtype=np.uint32))
    mean = decode_bf16(rounded).mean(dtype=np.float64)
    assert abs(mean - value) < 1e-4
    print(f"1M stochastic casts: mean={mean:.9f}, error={abs(mean-value):.3g}")

    trajectory_count = 16_384
    stochastic = np.ones(trajectory_count, dtype=np.float32)
    nearest = np.ones(1, dtype=np.float32)
    for _ in range(1_000):
        draws = rng.integers(0, LOW_MASK + 1, trajectory_count, dtype=np.uint32)
        stochastic = decode_bf16(round_reference(stochastic + np.float32(0.0005), draws))
        bits = (nearest + np.float32(0.0005)).view(np.uint32)
        nearest = decode_bf16(((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16))
    mean = stochastic.mean(dtype=np.float64)
    assert abs(mean - 1.5) < 0.005 and nearest.item() == 1.0
    print(f"1000 tiny updates across {trajectory_count} trajectories: SR mean={mean:.6f}, RTNE={nearest.item():.6f}")


def compile_sm80():
    source = ASTSource(
        fn=bf16_sr_bits,
        signature={"X": "*fp32", "Y": "*u16", "N": "u64", "RUN_SEED": "u64", "STEP": "u32",
                   "PARAM_ID": "u32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 256},
    )
    compiled = triton.compile(source, target=GPUTarget("cuda", 80, 32))
    ptx = compiled.asm["ptx"]
    cubin = compiled.asm["cubin"]
    assert ".target sm_80" in ptx and cubin.startswith(b"\x7fELF")
    directory = Path(__file__).resolve().parent
    (directory / "bf16_sr_sm80.ptx").write_text(ptx)
    (directory / "bf16_sr_sm80.cubin").write_bytes(cubin)
    print(f"Triton offline compilation: SM80 PTX and ELF CUBIN ({len(cubin)} bytes)")


if __name__ == "__main__":
    verify_reference()
    compile_sm80()
