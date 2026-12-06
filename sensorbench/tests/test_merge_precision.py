"""Precision of the LoRA merge (sensorbench/scripts/merge_math.py). CPU, numpy only.

Rule under test: W' = W + (alpha/r) * B @ A, float32 accumulation, bf16 storage.
Three facts are checked: the float32 accumulation keeps the delta to float32 precision; a bf16-only accumulation
(delta rounded to bf16 before the sum) adds only a small error; bf16 storage is the step that loses a small delta.
"""
import numpy as np

from sensorbench.scripts.merge_math import (
    bf16_bytes,
    bf16_round,
    merge_delta,
    relative_change,
    retained_fraction,
)

RNG = np.random.default_rng(0)
DIM, RANK, SCALE = 512, 64, 2.0  # alpha 128 / r 64


def _lora_delta(rel_norm):
    """W (bf16 grid) and a LoRA delta D = scale * B @ A scaled to the given relative norm of W."""
    W = bf16_round(RNG.normal(0.0, 0.02, (DIM, DIM)).astype(np.float32))
    A = bf16_round(RNG.normal(0.0, 1.0, (RANK, DIM)).astype(np.float32))
    B = RNG.normal(0.0, 1.0, (DIM, RANK)).astype(np.float32)
    D = merge_delta(A, B, SCALE)
    D *= np.float32(rel_norm * np.linalg.norm(W) / np.linalg.norm(D))
    return W, D


def test_float32_accumulation_keeps_delta_before_storage():
    W, D = _lora_delta(4e-4)
    merged_f32 = W + D  # the float32 sum the merge rounds once
    ref = (W.astype(np.float64) + D.astype(np.float64)).astype(np.float32)
    assert np.max(np.abs(merged_f32 - ref)) <= np.finfo(np.float32).eps * np.max(np.abs(ref)) * 2
    assert abs(relative_change(W, merged_f32) - np.linalg.norm(D) / np.linalg.norm(W)) < 0.05 * (
        np.linalg.norm(D) / np.linalg.norm(W))


def test_bf16_only_accumulation_error_is_small_relative_to_delta():
    W, D = _lora_delta(4e-4)
    merged_f32 = W + D  # unrounded float32 sum, no storage step on either side
    merged_bf16_delta = W + bf16_round(D)  # delta rounded to bf16 before the sum
    err = np.linalg.norm(merged_bf16_delta.astype(np.float64) - merged_f32.astype(np.float64)) / np.linalg.norm(D)
    # the bf16 delta rounding is ~2^-9 of the delta; it is not what loses the merge
    assert err < 0.05


def test_storage_passes_five_percent_only_for_large_deltas():
    W, D = _lora_delta(4e-3)
    stored = bf16_round(W + D)
    assert abs(retained_fraction(W, D, stored) - 1.0) <= 0.05


def test_storage_loses_most_of_a_4e4_delta():
    # Measured: ~0.55 of the delta norm survives bf16 storage at relative norm 4e-4 (RL cycle 1 size).
    # This pins the loss so a silent change of the storage path shows up.
    W, D = _lora_delta(4e-4)
    stored = bf16_round(W + D)
    kept = retained_fraction(W, D, stored)
    assert 0.4 < kept < 0.7, kept


def test_bf16_bytes_match_rounded_values():
    x = bf16_round(RNG.normal(0.0, 1.0, (64,)).astype(np.float32))
    raw = np.frombuffer(bf16_bytes(x), dtype="<u2").astype(np.uint32) << 16
    assert np.array_equal(raw.view(np.float32), x)
