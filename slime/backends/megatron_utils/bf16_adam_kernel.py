"""In-place AdamW for BF16 parameter shards and FP32 optimizer moments."""

import triton
import triton.language as tl


@triton.jit
def adamw_bf16_step(
    PARAM,
    GRAD,
    FIRST_MOMENT,
    SECOND_MOMENT,
    size,
    key,
    lr,
    beta1,
    beta2,
    inv_bias1,
    inv_sqrt_bias2,
    weight_decay,
    eps,
    STOCHASTIC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < size
    weight = tl.load(PARAM + offsets, mask, other=0).to(tl.float32)
    grad = tl.load(GRAD + offsets, mask, other=0).to(tl.float32)
    first = tl.load(FIRST_MOMENT + offsets, mask, other=0)
    second = tl.load(SECOND_MOMENT + offsets, mask, other=0)

    first = beta1 * first + (1.0 - beta1) * grad
    second = beta2 * second + (1.0 - beta2) * grad * grad
    update = (first * inv_bias1) / (tl.sqrt(second) * inv_sqrt_bias2 + eps)
    updated = weight * (1.0 - lr * weight_decay) - lr * update

    bits = updated.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    if STOCHASTIC:
        draw = tl.randint(key.to(tl.uint64), offsets.to(tl.uint32)).to(tl.uint32) & 0xFFFF
        # In the interior, the low bits set the exact probability of taking the
        # other BF16 neighbor. At overflow use the same conversion as the control.
        rounded = tl.where(magnitude <= 0x7F7F0000, (bits + draw) >> 16, rounded)
    # Keep infinities and quiet NaNs, including NaNs with a payload only in low bits.
    special = (bits >> 16) | tl.where(magnitude > 0x7F800000, 0x40, 0)
    rounded = tl.where(magnitude >= 0x7F800000, special, rounded)

    tl.store(FIRST_MOMENT + offsets, first, mask)
    tl.store(SECOND_MOMENT + offsets, second, mask)
    tl.store(PARAM + offsets, rounded.to(tl.uint16).to(tl.bfloat16, bitcast=True), mask)
