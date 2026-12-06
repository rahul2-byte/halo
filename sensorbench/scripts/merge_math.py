"""bf16 LoRA merge arithmetic for the Modal merge scripts (numpy only, no torch).

Merge rule: W' = W + scale * B @ A, with scale = alpha / r. The sum is accumulated in float32 and the result is
stored as bf16 (round-to-nearest-even), so the stored tensor is rounded once. Storage is the lossy step: a bf16
element moves only when its delta exceeds half a unit in the last place, so a delta of relative norm 4e-4
(RL cycle 1) keeps about half of its norm in the checkpoint. See runs/rl_c2_pool.md (merge precision).
"""
import numpy as np

_ROUND_BIAS = np.uint32(0x7FFF)


def bf16_bits(x):
    """float32 array -> uint32 bf16 bit patterns (upper 16 bits), round-to-nearest-even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + ((u >> 16) & 1) + _ROUND_BIAS) >> 16).astype(np.uint32)


def bf16_round(x):
    """float32 array rounded to the nearest bf16 value, returned as float32."""
    return (bf16_bits(x) << 16).astype(np.uint32).view(np.float32)


def bf16_bytes(x):
    """float32 array -> little-endian bf16 bytes, as written into a safetensors payload."""
    return bf16_bits(x).astype("<u2").tobytes()


def merge_delta(A, B, scale):
    """scale * B @ A in float32. A is (r, in), B is (out, r), both already decoded to float32."""
    return (np.float32(scale) * (B.astype(np.float32) @ A.astype(np.float32))).astype(np.float32)


def retained_fraction(W, D, stored):
    """||stored - W|| / ||D||: how much of the intended delta the stored tensor keeps (1.0 = all of it)."""
    return float(np.linalg.norm(stored.astype(np.float64) - W.astype(np.float64)) / np.linalg.norm(D.astype(np.float64)))


def relative_change(W, stored):
    """||stored - W|| / ||W||, the per-run size check the merge prints."""
    return float(np.linalg.norm(stored.astype(np.float64) - W.astype(np.float64)) / np.linalg.norm(W.astype(np.float64)))
