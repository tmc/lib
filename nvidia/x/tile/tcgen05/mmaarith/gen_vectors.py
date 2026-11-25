#!/usr/bin/env python3
"""Generate separated B200 frozen hardware and sf-tensor model test vectors.

Outputs (written relative to this script's directory):
  - testdata/b200_hardware_vectors.json
      Frozen NVIDIA B200 (sm_100a) hardware result words extracted from
      github.com/sf-tensor/tcgen05 (commit d96b821) tcgen05_model/validation.py.
      Every entry carries "provenance": "b200_hardware_frozen".
  - testdata/sftensor_model_vectors.json
      Deterministic boundary and randomized stress vectors produced by
      sf-tensor/tcgen05's Python models for BF16, F16, and MXF8 (E4M3/UE8M0).
      Every entry carries "provenance": "sftensor_model_prediction".
  - testdata/mxf4_model_vectors.json
      Directed and seeded MXF4 E2M1/UE8M0 predictions from the same model.

Usage:
  SF_TENSOR_TCGEN05_DIR=/path/to/tcgen05 go generate ./x/tile/tcgen05/mmaarith
  # or
  python3 gen_vectors.py
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

UPSTREAM_REPO = "https://github.com/sf-tensor/tcgen05"
UPSTREAM_COMMIT = "d96b82180ac9041c09295f3a6a3c2c4e592ddce6"
UPSTREAM_COMMIT_SHORT = "d96b821"

def _import_tcgen05():
    env_dir = os.environ.get("SF_TENSOR_TCGEN05_DIR")
    if env_dir:
        path = Path(env_dir).resolve()
        if not (path / "tcgen05_model").is_dir():
            raise SystemExit("SF_TENSOR_TCGEN05_DIR must contain tcgen05_model")
        sys.path.insert(0, str(path))
    from tcgen05_model import validation
    from tcgen05_model.model import DotProduct, make_model

    return DotProduct, make_model, validation


def _hex8(v: int) -> str:
    return f"0x{v & 0xFF:02x}"


def _hex16(v: int) -> str:
    return f"0x{v & 0xFFFF:04x}"


def _hex32(v: int) -> str:
    return f"0x{v & 0xFFFF_FFFF:08x}"


def _build_b200_hardware_vectors(DotProduct, make_model, validation) -> dict:
    bf16_names = {
        "bf16-0",
        "bf16-1",
        "bf16-negative-zero",
        "bf16-minimum-subnormal",
        "bf16-nan",
        "bf16-infinity",
        "bf16-infinity-times-zero",
        "bf16-low-payload-pretruncate",
    }
    f16_names = {
        "f16-0",
        "f16-1",
        "f16-negative-zero",
        "f16-minimum-subnormal",
        "f16-nan",
        "f16-infinity",
        "f16-infinity-times-zero",
    }
    e4m3_names = {
        "e4m3-0",
        "e4m3-1",
        "e4m3-negative-zero",
        "e4m3-minimum-subnormal",
        "e4m3-nan",
    }

    bf16_vectors = []
    f16_vectors = []
    mxf8_vectors = []

    mx_model = make_model("e4m3", scaling="ue8m0", kind="mxf8f6f4", scale_vec=1)

    for name, model, case, expected in (
        *validation._unscaled_vectors(),
        *validation._edge_vectors(),
    ):
        actual = model.eval(case)
        assert actual == expected, f"upstream validation mismatch for {name}: {actual:#x} != {expected:#x}"

        if name in bf16_names:
            note = "F32 container words pre-truncated to uint16 BF16 via (word >> 16)"
            if name == "bf16-low-payload-pretruncate":
                note = (
                    "F32 container 0x7f800001 has payload only in low 16 bits; "
                    "pre-truncation (word >> 16) yields BF16 0x7f80 (+Inf)"
                )
            bf16_vectors.append(
                {
                    "name": name,
                    "provenance": "b200_hardware_frozen",
                    "source": "tcgen05_model/validation.py",
                    "a": [_hex16(w >> 16) for w in case.a],
                    "b": [_hex16(w >> 16) for w in case.b],
                    "c": _hex32(case.c),
                    "expected": _hex32(expected),
                    "note": note,
                }
            )
        elif name in f16_names:
            f16_vectors.append(
                {
                    "name": name,
                    "provenance": "b200_hardware_frozen",
                    "source": "tcgen05_model/validation.py",
                    "a": [_hex16(w) for w in case.a],
                    "b": [_hex16(w) for w in case.b],
                    "c": _hex32(case.c),
                    "expected": _hex32(expected),
                }
            )
        elif name in e4m3_names:
            mx_case = DotProduct(case.a, case.b, case.c, (0x7F,), (0x7F,))
            assert mx_model.eval(mx_case) == expected, f"mxf8 mismatch for {name}"
            mxf8_vectors.append(
                {
                    "name": name,
                    "provenance": "b200_hardware_frozen",
                    "source": "tcgen05_model/validation.py",
                    "a": [_hex8(w) for w in case.a],
                    "b": [_hex8(w) for w in case.b],
                    "scale_a": _hex8(0x7F),
                    "scale_b": _hex8(0x7F),
                    "c": _hex32(case.c),
                    "expected": _hex32(expected),
                    "note": "Unscaled E4M3 frozen B200 word checked with unit UE8M0 scales (0x7f/0x7f)",
                }
            )

    # Frozen B200 case from validation.py:validate() for mxf8f6f4-e4m3-1x-negative-zero.
    neg_zero_case = DotProduct((0,) * 32, (0,) * 32, 0x8000_0000, (0x7F,), (0x7F,))
    assert mx_model.eval(neg_zero_case) == 0
    mxf8_vectors.append(
        {
            "name": "mxf8f6f4-e4m3-1x-negative-zero",
            "provenance": "b200_hardware_frozen",
            "source": "tcgen05_model/validation.py",
            "a": [_hex8(0)] * 32,
            "b": [_hex8(0)] * 32,
            "scale_a": _hex8(0x7F),
            "scale_b": _hex8(0x7F),
            "c": _hex32(0x8000_0000),
            "expected": _hex32(0),
            "note": "B200 canonicalizes all-zero block-scaled result with C=-0 to +0",
        }
    )

    # Adapted from validation.py:_edge_vectors() mxf8f6f4-scale-nan (E2M1 -> E4M3).
    scale_nan_case = DotProduct((0x01,) * 32, (0x01,) * 32, 0, (0xFF,), (0x7F,))
    assert mx_model.eval(scale_nan_case) == 0x7FFF_FFFF
    mxf8_vectors.append(
        {
            "name": "mxf8f6f4-scale-nan",
            "provenance": "b200_hardware_frozen",
            "source": "tcgen05_model/validation.py",
            "a": [_hex8(0x01)] * 32,
            "b": [_hex8(0x01)] * 32,
            "scale_a": _hex8(0xFF),
            "scale_b": _hex8(0x7F),
            "c": _hex32(0),
            "expected": _hex32(0x7FFF_FFFF),
            "note": (
                "Adapted from validation.py mxf8f6f4-scale-nan (UE8M0 0xff scale NaN "
                "rule verified across E4M3 elements)"
            ),
        }
    )

    assert len(bf16_vectors) == len(bf16_names)
    assert len(f16_vectors) == len(f16_names)
    assert len(mxf8_vectors) == len(e4m3_names) + 2

    return {
        "schema_version": 1,
        "provenance": "b200_hardware_frozen",
        "upstream_repo": UPSTREAM_REPO,
        "upstream_commit": UPSTREAM_COMMIT,
        "hardware": "NVIDIA B200 (sm_100a)",
        "bf16": bf16_vectors,
        "f16": f16_vectors,
        "mxf8": mxf8_vectors,
    }


def _finite_f32(rng: random.Random) -> int:
    bits = rng.getrandbits(32)
    if (bits & 0x7F80_0000) == 0x7F80_0000:
        bits &= 0x807F_FFFF
    return bits


def _f32_with_exp(rng: random.Random, exp_unbiased: int) -> int:
    sign = rng.getrandbits(1) << 31
    if exp_unbiased < -126:
        # Subnormal
        frac = rng.randrange(1, 1 << 23)
        return sign | frac
    exp_biased = max(1, min(254, exp_unbiased + 127))
    frac = rng.getrandbits(23)
    return sign | (exp_biased << 23) | frac


def _bf16_with_exp(rng: random.Random, exp_unbiased: int) -> int:
    sign = rng.getrandbits(1) << 15
    if exp_unbiased < -126:
        frac = rng.randrange(0, 1 << 7)
        return sign | frac
    exp_biased = max(1, min(254, exp_unbiased + 127))
    frac = rng.getrandbits(7)
    return sign | (exp_biased << 7) | frac


def _f16_with_exp(rng: random.Random, exp_unbiased: int) -> int:
    sign = rng.getrandbits(1) << 15
    if exp_unbiased < -14:
        frac = rng.randrange(0, 1 << 10)
        return sign | frac
    exp_biased = max(1, min(30, exp_unbiased + 15))
    frac = rng.getrandbits(10)
    return sign | (exp_biased << 10) | frac


def _finite_e4m3(rng: random.Random) -> int:
    while True:
        v = rng.randrange(256)
        if (v & 0x7F) != 0x7F:
            return v


def _build_bf16_model_vectors(DotProduct, make_model) -> list[dict]:
    model = make_model("bf16")
    out = []

    def add(name: str, a16: list[int], b16: list[int], c: int, note: str = "") -> None:
        assert len(a16) == 16 and len(b16) == 16
        case = DotProduct(tuple(w << 16 for w in a16), tuple(w << 16 for w in b16), c)
        expected = model.eval(case)
        entry = {
            "name": name,
            "provenance": "sftensor_model_prediction",
            "a": [_hex16(w) for w in a16],
            "b": [_hex16(w) for w in b16],
            "c": _hex32(c),
            "expected": _hex32(expected),
        }
        if note:
            entry["note"] = note
        out.append(entry)

    # 1. Subnormal -133 window floor cases from sf-tensor tests/test_model.py.
    add(
        "bf16-window-floor-zero",
        [0x1842, 0x9884, 0x988B, 0x99ED, 0x18B8, 0x98FA, 0x993A, 0x99A5,
         0x1995, 0x186D, 0x9833, 0x988F, 0x976D, 0x9827, 0x1977, 0x9987],
        [0x1922, 0x99AB, 0x996C, 0x99DF, 0x1969, 0x991C, 0x98DF, 0x99AB,
         0x1874, 0x998C, 0x98AC, 0x9808, 0x9829, 0x994C, 0x193C, 0x98F3],
        0,
        "BF16 -133 window raw-exponent floor case (from sf-tensor test_model.py)",
    )
    add(
        "bf16-window-floor-subnormal",
        [0x9B94, 0x19F3, 0x9A2E, 0x1A67, 0x9A25, 0x9B4E, 0x9B29, 0x9A33,
         0x99E0, 0x1A14, 0x9914, 0x99D1, 0x9AE9, 0x1B1A, 0x9A9C, 0x1B3A],
        [0x9AAF, 0x99F3, 0x9ACC, 0x1B7C, 0x19ED, 0x1B25, 0x9A1B, 0x9A20,
         0x9AF7, 0x9A48, 0x1AE1, 0x1B32, 0x1B12, 0x1B0E, 0x9A68, 0x1735],
        0,
        "BF16 -133 window raw-exponent floor producing subnormal 0x0000000b",
    )

    # 2. Direct -133 clamp boundary: raw_exp = -134 vs -133 vs -132.
    # BF16 0x1d00 => exp=0x3a=58 => raw_exp=-69; (-69)+(-65)=-134.
    # 0x1f00 => exp=0x3e=62 => raw_exp=-65.
    add(
        "bf16-clamp-below-minus133",
        [0x1D00] + [0x1C80] * 15,
        [0x1F00] + [0x1E80] * 15,
        0,
        "Products with raw_exp -134 clamped at window_exp=-133",
    )
    add(
        "bf16-clamp-at-minus133",
        [0x1D80] + [0x1C80] * 15,
        [0x1F00] + [0x1E80] * 15,
        0,
        "Leading product at raw_exp=-133",
    )
    add(
        "bf16-clamp-negative-underflow-to-pos-zero",
        [0x8001] + [0] * 15,
        [0x8001] + [0] * 15,
        0,
        "Tiny negative*negative underflow to +0",
    )
    add(
        "bf16-negative-subnormal-underflow-to-pos-zero",
        [0x8001] + [0] * 15,
        [0x0001] + [0] * 15,
        0,
        "Negative product underflowing F32 subnormal range canonicalizes to +0",
    )

    # 3. 25-bit window truncation & cancellation boundaries.
    # Leading term 1.0 (0x3f80 * 0x3f80, raw_exp=0 => quantum_exp=-25).
    # 2^-25 is 0x3300 * 0x3f80 (exp = 127-25 = 102 = 0x66 => 0x3300).
    # 2^-26 is 0x3280 * 0x3f80 (exp = 127-26 = 101 = 0x65 => 0x3280) -> truncated to 0!
    add(
        "bf16-window-25bit-kept-on-cancellation",
        [0x3F80, 0xBF80, 0x3300] + [0] * 13,
        [0x3F80, 0x3F80, 0x3F80] + [0] * 13,
        0,
        "1.0 - 1.0 + 2^-25 survives 25-bit window",
    )
    add(
        "bf16-window-26bit-truncated-before-cancellation",
        [0x3F80, 0xBF80, 0x3280, 0x3280] + [0] * 12,
        [0x3F80, 0x3F80, 0x3F80, 0x3F80] + [0] * 12,
        0,
        "Each 2^-26 term truncates to 0 before sum even though two would sum to 2^-25",
    )
    add(
        "bf16-window-26bit-neg-trunc-toward-zero",
        [0x3F80, 0xBF80, 0xB280] + [0] * 13,
        [0x3F80, 0x3F80, 0x3F80] + [0] * 13,
        0,
        "Negative 2^-26 truncates toward zero (not -inf)",
    )
    add(
        "bf16-rz-final-truncation-pos",
        [0x3F80, 0x3300, 0x3300, 0x3300] + [0] * 12,
        [0x3F80, 0x3F80, 0x3F80, 0x3F80] + [0] * 12,
        0,
        "1.0 + 3*2^-25 rounds toward zero to 1.0 (not RNE to 1+2^-23)",
    )
    add(
        "bf16-rz-final-truncation-neg",
        [0xBF80, 0xB300, 0xB300, 0xB300] + [0] * 12,
        [0x3F80, 0x3F80, 0x3F80, 0x3F80] + [0] * 12,
        0,
        "-1.0 - 3*2^-25 rounds toward zero to -1.0",
    )

    # 4. Overflow, subnormal C, extreme C, and special values.
    add("bf16-overflow-pos-inf", [0x7F7F] * 16, [0x7F7F] * 16, 0, "Overflow to +Inf")
    add("bf16-overflow-neg-inf", [0xFF7F] * 16, [0x7F7F] * 16, 0, "Overflow to -Inf")
    add("bf16-inf-plus-neg-inf-nan", [0x7F80, 0xFF80] + [0] * 14, [0x3F80, 0x3F80] + [0] * 14, 0, "+Inf + -Inf -> CanonicalNaN")
    add("bf16-neg-inf-times-neg-one", [0xFF80] + [0] * 15, [0xBF80] + [0] * 15, 0, "-Inf * -1 -> +Inf")
    add("bf16-inf-plus-c-neg-inf", [0x7F80] + [0] * 15, [0x3F80] + [0] * 15, 0xFF80_0000, "+Inf + C(-Inf) -> CanonicalNaN")
    add("bf16-c-nan", [0x3F80] * 16, [0x3F80] * 16, 0x7FC0_0001, "C NaN -> CanonicalNaN")
    add("bf16-c-max-f32-tiny-prods", [0x0001] * 16, [0x0001] * 16, 0x7F7F_FFFF, "Extreme C=max_f32 with min subnormal products")
    add("bf16-c-min-subnormal-exact", [0] * 16, [0] * 16, 0x0000_0001, "All-zero products with C=min_subnormal")
    add("bf16-exact-cancellation-pos-zero", [0x3F80, 0xBF80] + [0] * 14, [0x4000, 0x4000] + [0] * 14, 0x8000_0000, "Exact cancellation with C=-0 yields +0")

    # 5. 250 deterministic randomized stress vectors across diverse regimes.
    rng = random.Random(2026112501)
    for i in range(250):
        mode = i % 5
        if mode == 0:
            # Full random finite BF16 + finite F32 C.
            a = [rng.randrange(0x10000) for _ in range(16)]
            a = [w & 0x807F if (w & 0x7F80) == 0x7F80 else w for w in a]
            b = [rng.randrange(0x10000) for _ in range(16)]
            b = [w & 0x807F if (w & 0x7F80) == 0x7F80 else w for w in b]
            c = _finite_f32(rng)
        elif mode == 1:
            # Tightly clustered exponents around a random anchor to trigger cancellation & 25-bit window truncation.
            base_a = rng.randint(-50, 50)
            base_b = rng.randint(-50, 50)
            a = [_bf16_with_exp(rng, base_a + rng.randint(-14, 2)) for _ in range(16)]
            b = [_bf16_with_exp(rng, base_b + rng.randint(-14, 2)) for _ in range(16)]
            c = _f32_with_exp(rng, base_a + base_b + rng.randint(-4, 4))
        elif mode == 2:
            # Near the -133 subnormal window floor.
            a = [_bf16_with_exp(rng, rng.randint(-75, -60)) for _ in range(16)]
            b = [_bf16_with_exp(rng, rng.randint(-75, -60)) for _ in range(16)]
            c = 0 if rng.getrandbits(1) else _f32_with_exp(rng, rng.randint(-130, -120))
        elif mode == 3:
            # Near overflow (product exp around 120..128).
            a = [_bf16_with_exp(rng, rng.randint(56, 65)) for _ in range(16)]
            b = [_bf16_with_exp(rng, rng.randint(56, 65)) for _ in range(16)]
            c = _f32_with_exp(rng, rng.randint(120, 127))
        else:
            # Subnormals and zeros mixed with wide-exponent terms.
            a = [0 if rng.randrange(4) == 0 else _bf16_with_exp(rng, rng.randint(-127, 40)) for _ in range(16)]
            b = [0 if rng.randrange(4) == 0 else _bf16_with_exp(rng, rng.randint(-127, 40)) for _ in range(16)]
            c = _finite_f32(rng) if rng.getrandbits(1) else 0x8000_0000
        add(f"bf16-rand-{i:03d}", a, b, c)

    return out


def _build_f16_model_vectors(DotProduct, make_model) -> list[dict]:
    model = make_model("f16")
    out = []

    def add(name: str, a16: list[int], b16: list[int], c: int, note: str = "") -> None:
        assert len(a16) == 16 and len(b16) == 16
        case = DotProduct(tuple(a16), tuple(b16), c)
        expected = model.eval(case)
        entry = {
            "name": name,
            "provenance": "sftensor_model_prediction",
            "a": [_hex16(w) for w in a16],
            "b": [_hex16(w) for w in b16],
            "c": _hex32(c),
            "expected": _hex32(expected),
        }
        if note:
            entry["note"] = note
        out.append(entry)

    # 1. 25-bit window truncation & cancellation boundaries.
    # F16 1.0 = 0x3c00 (raw_exp=0).
    # 2^-25 = (2^-13) * (2^-12): exp=2 -> 0x0800 (2^-13), exp=3 -> 0x0c00 (2^-12).
    # 2^-26 = (2^-13) * (2^-13): 0x0800 * 0x0800 -> raw_exp=-26, truncated to 0 in window_exp=0.
    add(
        "f16-window-25bit-kept-on-cancellation",
        [0x3C00, 0xBC00, 0x0800] + [0] * 13,
        [0x3C00, 0x3C00, 0x0C00] + [0] * 13,
        0,
        "1.0 - 1.0 + 2^-25 survives 25-bit window",
    )
    add(
        "f16-window-26bit-truncated-before-cancellation",
        [0x3C00, 0xBC00, 0x0800, 0x0800] + [0] * 12,
        [0x3C00, 0x3C00, 0x0800, 0x0800] + [0] * 12,
        0,
        "Each 2^-26 product truncates to 0 before sum",
    )
    add(
        "f16-window-26bit-neg-trunc-toward-zero",
        [0x3C00, 0xBC00, 0x8800] + [0] * 13,
        [0x3C00, 0x3C00, 0x0800] + [0] * 13,
        0,
        "Negative 2^-26 truncates toward zero",
    )
    add(
        "f16-rz-final-truncation-pos",
        [0x3C00, 0x0800, 0x0800, 0x0800] + [0] * 12,
        [0x3C00, 0x0C00, 0x0C00, 0x0C00] + [0] * 12,
        0,
        "1.0 + 3*2^-25 rounds toward zero to 1.0",
    )
    add(
        "f16-rz-final-truncation-neg",
        [0xBC00, 0x8800, 0x8800, 0x8800] + [0] * 12,
        [0x3C00, 0x0C00, 0x0C00, 0x0C00] + [0] * 12,
        0,
        "-1.0 - 3*2^-25 rounds toward zero to -1.0",
    )

    # 2. Subnormal F16 products, max F16 products, extreme C, special values.
    add("f16-min-subnormal-squared", [0x0001] + [0] * 15, [0x0001] + [0] * 15, 0, "2^-24 * 2^-24 = 2^-48")
    add("f16-max-finite-sum", [0x7BFF] * 16, [0x7BFF] * 16, 0, "16 * (65504^2)")
    add("f16-max-finite-with-c-overflow", [0x7BFF] * 16, [0x7BFF] * 16, 0x7F7F_FFFF, "F16 products + max F32 C")
    add("f16-inf-plus-neg-inf-nan", [0x7C00, 0xFC00] + [0] * 14, [0x3C00, 0x3C00] + [0] * 14, 0, "+Inf + -Inf -> CanonicalNaN")
    add("f16-neg-inf-times-neg-one", [0xFC00] + [0] * 15, [0xBC00] + [0] * 15, 0, "-Inf * -1 -> +Inf")
    add("f16-inf-times-neg-zero", [0x7C00] + [0] * 15, [0x8000] + [0] * 15, 0, "+Inf * -0 -> CanonicalNaN")
    add("f16-c-nan", [0x3C00] * 16, [0x3C00] * 16, 0x7F80_0001, "Signaling NaN in C -> CanonicalNaN")
    add("f16-c-neg-inf", [0x3C00] * 16, [0x3C00] * 16, 0xFF80_0000, "C = -Inf -> -Inf")
    add("f16-c-min-subnormal-zero-prods", [0] * 16, [0] * 16, 0x0000_0001, "Zero products with C=min_subnormal")
    add("f16-exact-cancellation-pos-zero", [0x3C00, 0xBC00] + [0] * 14, [0x4000, 0x4000] + [0] * 14, 0x8000_0000, "Exact cancellation with C=-0 yields +0")

    # 3. 250 deterministic randomized stress vectors.
    rng = random.Random(2026112502)
    for i in range(250):
        mode = i % 5
        if mode == 0:
            # Uniform random finite F16 + finite F32 C.
            a = [rng.randrange(0x10000) for _ in range(16)]
            a = [w & 0x83FF if (w & 0x7C00) == 0x7C00 else w for w in a]
            b = [rng.randrange(0x10000) for _ in range(16)]
            b = [w & 0x83FF if (w & 0x7C00) == 0x7C00 else w for w in b]
            c = _finite_f32(rng)
        elif mode == 1:
            # Cancellation / 25-bit window stress around matched exponents.
            base_a = rng.randint(-12, 12)
            base_b = rng.randint(-12, 12)
            a = [_f16_with_exp(rng, base_a + rng.randint(-14, 2)) for _ in range(16)]
            b = [_f16_with_exp(rng, base_b + rng.randint(-14, 2)) for _ in range(16)]
            c = _f32_with_exp(rng, base_a + base_b + rng.randint(-3, 3))
        elif mode == 2:
            # Subnormal-heavy F16 inputs + subnormal/small C.
            a = [rng.randrange(0x0400) | (rng.getrandbits(1) << 15) for _ in range(16)]
            b = [rng.randrange(0x0400) | (rng.getrandbits(1) << 15) for _ in range(16)]
            c = _f32_with_exp(rng, rng.randint(-130, -35))
        elif mode == 3:
            # Large C dominating F16 products (tests right-shift > 64 and C-window).
            a = [_f16_with_exp(rng, rng.randint(-14, 15)) for _ in range(16)]
            b = [_f16_with_exp(rng, rng.randint(-14, 15)) for _ in range(16)]
            c = _f32_with_exp(rng, rng.randint(40, 127))
        else:
            # Sparse zeros mixed with normal/subnormal F16 and C = 0 / -0 / small.
            a = [0 if rng.randrange(3) == 0 else _f16_with_exp(rng, rng.randint(-15, 15)) for _ in range(16)]
            b = [0 if rng.randrange(3) == 0 else _f16_with_exp(rng, rng.randint(-15, 15)) for _ in range(16)]
            c = rng.choice([0, 0x8000_0000, _f32_with_exp(rng, rng.randint(-126, 20))])
        add(f"f16-rand-{i:03d}", a, b, c)

    return out


def _build_mxf8_model_vectors(DotProduct, make_model) -> list[dict]:
    model = make_model("e4m3", scaling="ue8m0", kind="mxf8f6f4", scale_vec=1)
    out = []

    def add(
        name: str,
        a8: list[int],
        b8: list[int],
        scale_a: int,
        scale_b: int,
        c: int,
        note: str = "",
    ) -> None:
        assert len(a8) == 32 and len(b8) == 32
        case = DotProduct(tuple(a8), tuple(b8), c, (scale_a,), (scale_b,))
        expected = model.eval(case)
        entry = {
            "name": name,
            "provenance": "sftensor_model_prediction",
            "a": [_hex8(w) for w in a8],
            "b": [_hex8(w) for w in b8],
            "scale_a": _hex8(scale_a),
            "scale_b": _hex8(scale_b),
            "c": _hex32(c),
            "expected": _hex32(expected),
        }
        if note:
            entry["note"] = note
        out.append(entry)

    # 1. Extreme UE8M0 scales: 0x00, 0x01, 0x7f, 0xfe, 0xff.
    add("mxf8-scale-00-00-underflow", [0x38] * 32, [0x38] * 32, 0x00, 0x00, 0, "scale 2^-254 underflows to +0")
    add("mxf8-scale-00-00-neg-underflow", [0xB8] * 32, [0x38] * 32, 0x00, 0x00, 0, "negative 2^-254 underflows to +0")
    add("mxf8-scale-00-01-with-subnormal-c", [0x38] * 32, [0x38] * 32, 0x00, 0x01, 0x0000_0001, "scale 2^-253 + min subnormal C")
    add("mxf8-scale-fe-fe-overflow-pos", [0x38] * 32, [0x38] * 32, 0xFE, 0xFE, 0, "scale 2^+254 overflows to +Inf")
    add("mxf8-scale-fe-fe-overflow-neg", [0xB8] * 32, [0x38] * 32, 0xFE, 0xFE, 0, "negative scale 2^+254 overflows to -Inf")
    add("mxf8-scale-00-fe-cancel-unit", [0x38] * 32, [0x38] * 32, 0x00, 0xFE, 0, "2^-127 * 2^+127 = 2^0 => 32.0")
    add("mxf8-scale-fe-00-cancel-unit", [0x38] * 32, [0x38] * 32, 0xFE, 0x00, 0, "2^+127 * 2^-127 = 2^0 => 32.0")
    add("mxf8-scale-a-nan-zero-data", [0x00] * 32, [0x00] * 32, 0xFF, 0x7F, 0, "UE8M0 scaleA=0xff yields NaN even with zero data")
    add("mxf8-scale-b-nan-zero-data", [0x00] * 32, [0x00] * 32, 0x7F, 0xFF, 0, "UE8M0 scaleB=0xff yields NaN even with zero data")
    add("mxf8-scale-both-nan", [0x38] * 32, [0x38] * 32, 0xFF, 0xFF, 0x3F80_0000, "Both scales 0xff -> CanonicalNaN")

    # 2. Prove NO -133 window clamp in MXF8:
    # scaleA=0x00 (-127), scaleB=0x77 (-8) => scale_raw = -135.
    # Product 0: 0x38 * 0x38 (raw_exp=0) => product_raw=-135, val=2^-135.
    # Product 1: 0xb8 * 0x38 => -2^-135 (cancels product 0).
    # Products 2..3: 0x01 * 0x01 (2^-9 * 2^-9 = 2^-18), scaled by 2^-135 = 2^-153.
    # With no clamp: window_exp = -135, quantum_exp = -160; 2^-153 = 2^7 quanta -> survives!
    # Wait: even sharper — put 2^-159 (would survive at q=-160, truncated at clamped q=-158)!
    # E4M3 0x01 = 2^-9, 0x01*0x01 = 2^-18. With scale_raw = -141 (0x00 + 0x71):
    # Product 0: 0x70 (2^7) * 0x38 (1.0) => product_raw = 7 - 141 = -134 (below -133!).
    # Wait: quantum_exp = -134 - 25 = -159 (vs clamped -133 - 25 = -158).
    # Product 2..3: 0x01 * 0x01 = 2^-18, scaled by 2^-141 = 2^-159!
    # With 1024 of them? Only 30 slots left, so 2^-149 is min F32 subnormal; let's use C or
    # 16 copies of 2^-159? 16 * 2^-159 = 2^-155 (still < 2^-149).
    # Instead, put product_raw = -134 with 2^-134 + (-2^-134 + 2^-149) + 2^-159?
    # Better: product 0 = +2^-134 (0x70*0x38), product 1 = -2^-134 (0xf0*0x38) -> cancel.
    # If we want visible F32 subnormal (2^-149), add a term at 2^-149 - 2^-159 (no, just C = 0x00000001 = 2^-149?
    # No, if C != 0 then c_raw = -126 > -134!).
    # With C = 0: product 0 = 0x70*0x38 = +2^-134, product 1 = 0xf0*0x38 = -2^-134,
    # product 2 = 0x10*0x08 (2^-5 * 2^-6 = 2^-11) -> scaled by 2^-141 = 2^-152;
    # Wait: at q=-159 vs q=-158, 2^-159 is 1 quantum at q=-159 and 0 at q=-158!
    # Sum 2^10? No, just use product 2 = 2^-149 - 2^-159? No:
    # product 2 = +2^-149 (0x18*0x20 = 2^-4 * 2^-3 = 2^-7? -7 - 141 = -148),
    # product 3 = -2^-149 (wait: if sum is 2^-149 - 2^-159, RZ truncates to 0! Whereas if 2^-159 was dropped by -133 clamp, sum stays 2^-149 -> 0x00000001!!).
    # GENIUS!! Let's check:
    #   scale_a = 0x00 (-127), scale_b = 0x71 (-14) => scale_raw = -141.
    #   p0: 0x70 (2^7) * 0x38 (2^0) => raw=-134, val = +2^-134
    #   p1: 0xf0 (-2^7) * 0x38 (2^0) => raw=-134, val = -2^-134
    #   p2: 0x18 (2^-4) * 0x18 (2^-4) => raw=-149, val = +2^-149 (exact min F32 subnormal!)
    #   p3: 0x81 (-2^-9) * 0x01 (2^-9) => raw=-153, val = -2^-159!
    #   With NO clamp: window_exp = -134, quantum_exp = -159.
    #     p0 + p1 = 0, p2 = +2^10 quanta, p3 = -1 quantum => units = 1023 * 2^-159 < 2^-149 => F32 RZ = 0x00000000!
    #   With BF16 -133 clamp: window_exp = -133, quantum_exp = -158.
    #     p3 (-2^-159) truncates to 0! units = 512 * 2^-158 = 2^-149 => F32 RZ = 0x00000001!
    add(
        "mxf8-no-minus133-window-clamp",
        [0x70, 0xF0, 0x18, 0x81] + [0] * 28,
        [0x38, 0x38, 0x18, 0x01] + [0] * 28,
        0x00,
        0x71,
        0,
        "Distinguishes MXF8 (no -133 clamp -> 0x00000000) from clamped -133 window (would give 0x00000001)",
    )

    # 3. All-zero products with various C values (model.py:926-927).
    add("mxf8-zero-prods-c-pos-zero", [0] * 32, [0] * 32, 0x7F, 0x7F, 0x0000_0000, "All-zero products, C=+0 -> +0")
    add("mxf8-zero-prods-c-neg-zero", [0] * 32, [0] * 32, 0x00, 0xFE, 0x8000_0000, "All-zero products, C=-0 -> +0")
    add("mxf8-zero-prods-c-min-subnormal", [0] * 32, [0] * 32, 0x7F, 0x7F, 0x0000_0001, "All-zero products preserve subnormal C verbatim")
    add("mxf8-zero-prods-c-neg-min-subnormal", [0] * 32, [0] * 32, 0x00, 0x00, 0x8000_0001, "All-zero products preserve neg subnormal C verbatim")
    add("mxf8-zero-prods-c-max-f32", [0] * 32, [0] * 32, 0xFE, 0xFE, 0x7F7F_FFFF, "All-zero products preserve max F32 C verbatim")
    add("mxf8-zero-prods-c-pos-inf", [0] * 32, [0] * 32, 0x7F, 0x7F, 0x7F80_0000, "All-zero products with C=+Inf -> +Inf")
    add("mxf8-zero-prods-c-neg-inf", [0] * 32, [0] * 32, 0x7F, 0x7F, 0xFF80_0000, "All-zero products with C=-Inf -> -Inf")
    add("mxf8-zero-prods-c-nan", [0] * 32, [0] * 32, 0x7F, 0x7F, 0x7FC0_0001, "All-zero products with C=NaN -> CanonicalNaN")

    # 4. E4M3 NaNs, extreme C vs extreme scale combinations, 25-bit window boundaries.
    add("mxf8-e4m3-neg-nan-a", [0xFF] + [0] * 31, [0x38] + [0] * 31, 0x7F, 0x7F, 0, "Negative E4M3 NaN (0xff) in A")
    add("mxf8-e4m3-pos-nan-b", [0x38] + [0] * 31, [0x7F] + [0] * 31, 0x7F, 0x7F, 0, "Positive E4M3 NaN (0x7f) in B")
    add("mxf8-c-max-f32-scale-00-00", [0x7E] * 32, [0x7E] * 32, 0x00, 0x00, 0x7F7F_FFFF, "Extreme C=max_f32 with scale=0x00/0x00")
    add("mxf8-c-min-subnormal-scale-fe-fe", [0x01] * 32, [0x01] * 32, 0xFE, 0xFE, 0x0000_0001, "Extreme C=min_subnormal with scale=0xfe/0xfe")
    # 25-bit window boundary in MXF8:
    # scale = 1.0 (0x7f, 0x7f), C = 2^8 (0x43800000, raw_exp=8 => quantum_exp = -17).
    # Product 0x01*0x02 = 2^-9 * 2^-8 = 2^-17 (survives); 0x01*0x01 = 2^-18 (truncated to 0!).
    add(
        "mxf8-window-25bit-kept-on-cancellation",
        [0x70, 0xF0, 0x01] + [0] * 29,
        [0x40, 0x40, 0x02] + [0] * 29,
        0x7F,
        0x7F,
        0,
        "2^8 - 2^8 + 2^-17 survives 25-bit window",
    )
    add(
        "mxf8-window-26bit-truncated-before-cancellation",
        [0x70, 0xF0, 0x01, 0x01] + [0] * 28,
        [0x40, 0x40, 0x01, 0x01] + [0] * 28,
        0x7F,
        0x7F,
        0,
        "Each 2^-18 term truncates to 0 in window_exp=8 (q=-17)",
    )
    add(
        "mxf8-window-26bit-neg-trunc-toward-zero",
        [0x70, 0xF0, 0x81] + [0] * 29,
        [0x40, 0x40, 0x01] + [0] * 29,
        0x7F,
        0x7F,
        0,
        "Negative 2^-18 truncates toward zero in window_exp=8",
    )

    # 5. 250 deterministic randomized stress vectors.
    rng = random.Random(2026112503)
    for i in range(250):
        mode = i % 5
        if mode == 0:
            # Full random finite E4M3 + moderate UE8M0 scales + finite F32 C.
            a = [_finite_e4m3(rng) for _ in range(32)]
            b = [_finite_e4m3(rng) for _ in range(32)]
            sa = rng.randrange(0, 0xFF)
            sb = rng.randrange(0, 0xFF)
            c = _finite_f32(rng)
        elif mode == 1:
            # Matched scale + C around product exponent to maximize cancellation & 25-bit window stress.
            a = [_finite_e4m3(rng) for _ in range(32)]
            b = [_finite_e4m3(rng) for _ in range(32)]
            sa = rng.randint(90, 165)
            sb = rng.randint(90, 165)
            prod_center = (sa - 127) + (sb - 127) + rng.randint(-6, 12)
            c = _f32_with_exp(rng, prod_center + rng.randint(-6, 6))
        elif mode == 2:
            # Subnormal-output regime (scale_raw around -145..-115).
            a = [_finite_e4m3(rng) for _ in range(32)]
            b = [_finite_e4m3(rng) for _ in range(32)]
            target = rng.randint(-145, -115)
            sa = rng.randint(0, 40)
            sb = max(0, min(0xFE, target + 254 - sa))
            c = 0 if rng.getrandbits(1) else _f32_with_exp(rng, rng.randint(-130, -120))
        elif mode == 3:
            # Near-overflow regime (scale_raw around 105..135).
            a = [_finite_e4m3(rng) for _ in range(32)]
            b = [_finite_e4m3(rng) for _ in range(32)]
            target = rng.randint(105, 135)
            sa = rng.randint(180, 0xFE)
            sb = max(0, min(0xFE, target + 254 - sa))
            c = _f32_with_exp(rng, rng.randint(115, 127))
        else:
            # Extreme scale pairs and sparse zeros.
            a = [0 if rng.randrange(3) == 0 else _finite_e4m3(rng) for _ in range(32)]
            b = [0 if rng.randrange(3) == 0 else _finite_e4m3(rng) for _ in range(32)]
            sa = rng.choice([0x00, 0x01, 0x40, 0x7F, 0xC0, 0xFD, 0xFE])
            sb = rng.choice([0x00, 0x01, 0x40, 0x7F, 0xC0, 0xFD, 0xFE])
            c = rng.choice([0, 0x8000_0000, 0x0000_0001, 0x7F7F_FFFF, _finite_f32(rng)])
        add(f"mxf8-rand-{i:03d}", a, b, sa, sb, c)

    return out


def _build_mxf4_model_vectors(DotProduct, make_model) -> dict:
    model = make_model("e2m1", scaling="ue8m0", kind="mxf4", scale_vec=2)
    vectors = []
    unit = (127, 127)

    def pack(nibbles):
        return bytes(a | (b << 4) for a, b in zip(nibbles[::2], nibbles[1::2])).hex()

    def add(name, a, b, sa=unit, sb=unit, c=0):
        case = DotProduct(tuple(a), tuple(b), c, sa, sb)
        word = model.eval(case)
        vectors.append(dict(name=name, a=pack(a), b=pack(b), scale_a=sa, scale_b=sb,
                            c=_hex32(c), expected=_hex32(word)))
        return case, word

    zeros = [0] * 64
    a = zeros.copy()
    b = zeros.copy()
    a[0], b[0] = 2, 2
    a[32], b[32] = 9, 1

    # The main group contributes 2**-140. Subtracting 2**-175 moves it
    # just below an FP32 subnormal boundary. The hardware's group floor
    # discards that term, so the result must stay at 0x00000200.
    witness, word = add("subnormal-resum-drops-tiny-group", a, b, (57, 40), (57, 41))
    floor = model.product_subnormal_group_floor_exp
    model.product_subnormal_group_floor_exp = None
    assert word == 0x200 and model.eval(witness) == 0x1ff
    model.product_subnormal_group_floor_exp = floor
    add("subnormal-resum-at-floor-keeps-group", a, b, (57, 41), (57, 41))
    a[0] ^= 8
    a[32] ^= 8
    add("negative-subnormal-resum", a, b, (57, 40), (57, 41))

    add("two-scale-blocks", [2] * 64, [2] * 64, (127, 129), unit)
    add("mixed-nibbles-and-signs", list(range(16)) * 4, [6] * 64)
    add("cancellation-with-c", [2, 10] * 32, [2] * 64, c=0x3f800001)
    add("c-dominates-group", a, b, (127, 83), unit, 0x43000001)
    add("positive-overflow", [7] * 64, [7] * 64, (254, 254), (254, 254))
    add("underflow-to-zero", [9] * 64, [1] * 64, (0, 0), (0, 0))
    add("negative-zero-c", zeros, zeros, c=0x80000000)
    add("subnormal-c", zeros, zeros, c=0x80000001)
    add("scale-nan-with-zero-operands", zeros, zeros, (127, 255), unit)
    add("accumulator-nan", [2] * 64, [2] * 64, c=0x7fc01234)
    add("accumulator-infinity", [2] * 64, [2] * 64, c=0xff800000)

    rng = random.Random(0x103A4)
    for i in range(32):
        center, width = [(127, 8), (62, 3), (127, 127)][i % 3]
        scales = lambda: tuple(rng.randint(center - width, center + width) for _ in range(2))
        a = [rng.randrange(16) for _ in range(64)]
        b = [rng.randrange(16) for _ in range(64)]
        c = rng.choice([0, 0x80000000, rng.randrange(1 << 23), rng.getrandbits(32)])
        add(f"random-{i:02d}", a, b, scales(), scales(), c)

    return dict(schema_version=1, provenance="sftensor_model_prediction",
                upstream_commit=UPSTREAM_COMMIT, vectors=vectors)


def main() -> int:
    DotProduct, make_model, validation = _import_tcgen05()
    report = validation.validate()
    if not report.passed:
        raise RuntimeError(f"upstream sf-tensor validation failed: {report.failures}")

    here = Path(__file__).resolve().parent
    testdata = here / "testdata"
    testdata.mkdir(parents=True, exist_ok=True)

    hw_doc = _build_b200_hardware_vectors(DotProduct, make_model, validation)
    hw_path = testdata / "b200_hardware_vectors.json"
    hw_path.write_text(json.dumps(hw_doc, indent=2) + "\n", encoding="utf-8")

    model_doc = {
        "schema_version": 1,
        "provenance": "sftensor_model_prediction",
        "upstream_repo": UPSTREAM_REPO,
        "upstream_commit": UPSTREAM_COMMIT,
        "bf16": _build_bf16_model_vectors(DotProduct, make_model),
        "f16": _build_f16_model_vectors(DotProduct, make_model),
        "mxf8": _build_mxf8_model_vectors(DotProduct, make_model),
    }
    model_path = testdata / "sftensor_model_vectors.json"
    model_path.write_text(json.dumps(model_doc, indent=2) + "\n", encoding="utf-8")

    print(
        f"wrote {hw_path.name} "
        f"(bf16={len(hw_doc['bf16'])}, f16={len(hw_doc['f16'])}, mxf8={len(hw_doc['mxf8'])})"
    )
    print(
        f"wrote {model_path.name} "
        f"(bf16={len(model_doc['bf16'])}, f16={len(model_doc['f16'])}, mxf8={len(model_doc['mxf8'])})"
    )
    mxf4_path = testdata / "mxf4_model_vectors.json"
    mxf4_doc = _build_mxf4_model_vectors(DotProduct, make_model)
    mxf4_path.write_text(json.dumps(mxf4_doc, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {mxf4_path.name} ({len(mxf4_doc['vectors'])} vectors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
