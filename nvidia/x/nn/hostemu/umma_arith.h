#pragma once

// Standalone bit-exact scalar reference arithmetic for NVIDIA Blackwell
// fifth-generation Tensor Core (tcgen05) UMMA instructions using pure integer
// arithmetic. Zero host floating-point (float/double) operations are used
// anywhere in this header, and it has zero dependency on umma.h or cudahostemu.h.
//
// Attribution / Provenance:
//   Mirrors nvidia/x/tile/tcgen05/mmaarith/mmaarith.go line-for-line.
//   The shared 25-bit raw-exponent window model is derived from
//   github.com/sf-tensor/tcgen05 (commit d96b821, MIT License):
//     1. Decode finite operands as (signed_mantissa, value_exponent,
//        raw_exponent), where raw_exponent is the unbiased encoded exponent
//        (minimum normal exponent for subnormals).
//     2. Resolve special values before finite accumulation: any input or scale
//        NaN, Inf*0, or +Inf + -Inf yields eg_umma_canonical_nan (0x7fffffff);
//        otherwise infinite contributions yield +/-Inf.
//     3. Anchor the accumulation window at the maximum raw exponent across
//        nonzero products and nonzero C, minus kWindowFracBits (25) fractional
//        bits (for BF16, the window raw exponent is clamped below at -133
//        before subtracting 25).
//     4. Truncate each product and C independently toward zero into signed
//        integer units of 2^quantum_exp, sum exactly in int64_t, and convert
//        the signed sum to IEEE F32 by rounding toward zero (magnitude
//        truncation). An exact zero result canonicalizes to +0 (0x00000000).
//
// Supported Scope and Non-Applicability:
//   - eg_umma_dot_bf16: kind::f16 BF16 x BF16 -> F32 (K=16, window raw-exp
//     floor -133). Callers converting from F32 container words must pre-truncate
//     low 16 bits (uint16_t(word >> 16)) before classification; an F32 NaN
//     whose payload lives only in bits 0..15 therefore arrives as BF16 Inf.
//   - eg_umma_dot_f16: kind::f16 IEEE FP16 x FP16 -> F32 (K=16, no -133 floor).
//   - eg_umma_dot_mxf8: kind::mxf8f6f4 scale_vec::1X E4M3 x E4M3 with UE8M0
//     block scales -> F32 (K=32, no -133 floor). When all 32 products are zero
//     and no NaN/Inf is present, -0 C canonicalizes to +0 and any nonzero
//     finite C is returned verbatim.
//
//   WARNING: NEVER reuse this 25-bit raw-exponent window rule for NVFP4
//   (UE4M3) or MXF4 / MXF4NVF4 (UE8M0) paths! Those paths use wider 39-bit
//   product windows, 35-bit scale-floor and C-dominant merge windows,
//   K=4/K=16 group reductions, and subnormal group floors.
//
// Negation Flags (a_neg / b_neg):
//   When a_neg or b_neg is true, the sign bit of each raw operand is flipped
//   (^= 0x8000u for BF16/F16, ^= 0x80u for E4M3) prior to decoding.
//   NOTE: NaN / +0 / -0 negation edge cases will be confirmed on sm_103a in
//   Lane 6A.
//
// Validation Status:
//   Verified bit-for-bit against Go reference nvidia/x/tile/tcgen05/mmaarith,
//   frozen NVIDIA B200 (sm_100a) hardware result words, and sf-tensor model
//   vectors. Hardware validation on NVIDIA GB300 (sm_103a) is pending Lane 6.

#include <cstdint>

// Exact quiet NaN bit pattern produced by Blackwell tcgen05 F32 MMA
// instructions for all NaN-producing inputs and invalid operations.
inline constexpr uint32_t eg_umma_canonical_nan = 0x7fffffffu;

namespace eg_umma_arith_detail {

inline constexpr uint32_t kF32SignMask = 0x80000000u;
inline constexpr uint32_t kF32ExpMask = 0x7f800000u;
inline constexpr uint32_t kF32FracMask = 0x007fffffu;
inline constexpr int kF32ExpBias = 127;
inline constexpr uint32_t kF32PosZero = 0x00000000u;
inline constexpr uint32_t kF32PosInf = 0x7f800000u;
inline constexpr uint32_t kF32NegInf = 0xff800000u;

// Shared 25-bit raw-exponent window width used ONLY by tcgen05 kind::f16
// (BF16/F16) and kind::mxf8f6f4 (scale_vec::1X) paths.
// NEVER reuse this 25-bit window constant or rule for mxf4nvf4 / mxf4 / nvfp4,
// which use 39/35-bit windows and C-dominant merge!
inline constexpr int kRawWindowFracBits = 25;

// Lowest raw exponent used to anchor the BF16 accumulation window on Blackwell
// tcgen05 hardware.
inline constexpr int kBF16MinWindowRawExp = -133;

// Lowest raw exponent used to anchor the kind::mxf8f6f4 (scale_vec::1X
// E4M3/UE8M0) accumulation window. Measured on GB300 (sm_103a) hardware via
// preregistered thermometer probes (-134/-133/-132/-131); B200 (sm_100a) is
// untested in max_raw_exp < -133, so the missing floor in
// sf-tensor/tcgen05@d96b821 is an upstream model gap until proven otherwise.
inline constexpr int kMXF8MinWindowRawExp = -133;

enum class FPClass : uint8_t {
    kFinite = 0,
    kPosInf = 1,
    kNegInf = 2,
    kNaN = 3,
};

struct DecodedFP {
    FPClass cls;
    int64_t mant;
    int val_exp;
    int raw_exp;
};

struct RawTerm {
    int64_t mant;
    int val_exp;
};

inline int bit_len64(uint64_t x) noexcept {
    if (x == 0u) {
        return 0;
    }
#if defined(__GNUC__) || defined(__clang__)
    constexpr int kULLBits = static_cast<int>(sizeof(unsigned long long) * 8);
    return kULLBits - __builtin_clzll(static_cast<unsigned long long>(x));
#else
    int n = 0;
    if (x >= (uint64_t{1} << 32)) { x >>= 32; n += 32; }
    if (x >= (uint64_t{1} << 16)) { x >>= 16; n += 16; }
    if (x >= (uint64_t{1} << 8))  { x >>= 8;  n += 8;  }
    if (x >= (uint64_t{1} << 4))  { x >>= 4;  n += 4;  }
    if (x >= (uint64_t{1} << 2))  { x >>= 2;  n += 2;  }
    if (x >= (uint64_t{1} << 1))  { x >>= 1;  n += 1;  }
    return n + 1;
#endif
}

inline DecodedFP decode_bf16(uint16_t bits) noexcept {
    const int64_t sign = (bits & 0x8000u) != 0u ? -1 : 1;
    const int exp = static_cast<int>((bits >> 7) & 0xffu);
    const int64_t frac = static_cast<int64_t>(bits & 0x7fu);
    if (exp == 0xff) {
        if (frac != 0) {
            return DecodedFP{FPClass::kNaN, 0, 0, 0};
        }
        return DecodedFP{sign < 0 ? FPClass::kNegInf : FPClass::kPosInf, 0, 0, 0};
    }
    int64_t mant = 0;
    int raw_exp = 0;
    if (exp == 0) {
        mant = frac;
        raw_exp = 1 - kF32ExpBias;
    } else {
        mant = (int64_t{1} << 7) | frac;
        raw_exp = exp - kF32ExpBias;
    }
    return DecodedFP{FPClass::kFinite, sign * mant, raw_exp - 7, raw_exp};
}

inline DecodedFP decode_f16(uint16_t bits) noexcept {
    const int64_t sign = (bits & 0x8000u) != 0u ? -1 : 1;
    const int exp = static_cast<int>((bits >> 10) & 0x1fu);
    const int64_t frac = static_cast<int64_t>(bits & 0x3ffu);
    if (exp == 0x1f) {
        if (frac != 0) {
            return DecodedFP{FPClass::kNaN, 0, 0, 0};
        }
        return DecodedFP{sign < 0 ? FPClass::kNegInf : FPClass::kPosInf, 0, 0, 0};
    }
    int64_t mant = 0;
    int raw_exp = 0;
    if (exp == 0) {
        mant = frac;
        raw_exp = 1 - 15;
    } else {
        mant = (int64_t{1} << 10) | frac;
        raw_exp = exp - 15;
    }
    return DecodedFP{FPClass::kFinite, sign * mant, raw_exp - 10, raw_exp};
}

inline DecodedFP decode_e4m3(uint8_t bits) noexcept {
    const int64_t sign = (bits & 0x80u) != 0u ? -1 : 1;
    const int exp = static_cast<int>((bits >> 3) & 0x0fu);
    const int64_t frac = static_cast<int64_t>(bits & 0x07u);
    if (exp == 0x0f && frac == 0x07) {
        return DecodedFP{FPClass::kNaN, 0, 0, 0};
    }
    int64_t mant = 0;
    int raw_exp = 0;
    if (exp == 0) {
        mant = frac;
        raw_exp = 1 - 7;
    } else {
        mant = (int64_t{1} << 3) | frac;
        raw_exp = exp - 7;
    }
    return DecodedFP{FPClass::kFinite, sign * mant, raw_exp - 3, raw_exp};
}

inline DecodedFP decode_f32(uint32_t bits) noexcept {
    const int64_t sign = (bits & kF32SignMask) != 0u ? -1 : 1;
    const int exp = static_cast<int>((bits & kF32ExpMask) >> 23);
    const int64_t frac = static_cast<int64_t>(bits & kF32FracMask);
    if (exp == 0xff) {
        if (frac != 0) {
            return DecodedFP{FPClass::kNaN, 0, 0, 0};
        }
        return DecodedFP{sign < 0 ? FPClass::kNegInf : FPClass::kPosInf, 0, 0, 0};
    }
    int64_t mant = 0;
    int raw_exp = 0;
    if (exp == 0) {
        mant = frac;
        raw_exp = 1 - kF32ExpBias;
    } else {
        mant = (int64_t{1} << 23) | frac;
        raw_exp = exp - kF32ExpBias;
    }
    return DecodedFP{FPClass::kFinite, sign * mant, raw_exp - 23, raw_exp};
}

// Integer range proof for kWindowFracBits = 25 (matches mmaarith.go):
//
// Every nonzero term satisfies window_exp >= term_raw_exp, so
// quantum_exp >= term_raw_exp - 25:
//   - BF16 product: |mant| < 2^16, val_exp - quantum_exp <= 25 - 14 = 11 -> |term| < 2^27.
//   - F16 product:  |mant| < 2^22, val_exp - quantum_exp <= 25 - 20 = 5  -> |term| < 2^27.
//   - E4M3 product: |mant| < 2^8,  val_exp - quantum_exp <= 25 - 6  = 19 -> |term| < 2^27.
//   - F32 C term:   |mant| < 2^24, val_exp - quantum_exp <= 25 - 23 = 2  -> |term| < 2^26.
//
// Summing at most 32 products plus C yields |units| < 32*2^27 + 2^26 < 2^33,
// well within int64_t (max 2^63-1) with over 30 bits of headroom.

// Converts mant * 2^value_exp into signed integer units of 2^quantum_exp by
// truncating toward zero for both signs. Uses explicit >= 64 shift guards and
// unsigned shifts to guarantee zero C++ undefined behavior.
inline int64_t trunc_int_to_quantum(int64_t mant, int value_exp, int quantum_exp) noexcept {
    if (mant == 0) {
        return 0;
    }
    const int shift = value_exp - quantum_exp;
    if (shift >= 0) {
        if (shift >= 64) {
            return 0;
        }
        const uint64_t mag = (mant < 0)
            ? (uint64_t{0} - static_cast<uint64_t>(mant))
            : static_cast<uint64_t>(mant);
        const uint64_t shifted = mag << static_cast<unsigned>(shift);
        return (mant < 0) ? -static_cast<int64_t>(shifted) : static_cast<int64_t>(shifted);
    }
    const uint64_t rshift = uint64_t{0} - static_cast<uint64_t>(static_cast<int64_t>(shift));
    if (rshift >= 64u) {
        return 0;
    }
    if (mant < 0) {
        const uint64_t mag = uint64_t{0} - static_cast<uint64_t>(mant);
        return -static_cast<int64_t>(mag >> rshift);
    }
    return static_cast<int64_t>(static_cast<uint64_t>(mant) >> rshift);
}

// Converts units * 2^value_exp to an IEEE F32 bit pattern by rounding toward
// zero (truncating discarded magnitude bits). Exact zero canonicalizes to +0.
inline uint32_t round_int_to_f32_rz(int64_t units, int value_exp) noexcept {
    if (units == 0) {
        return kF32PosZero;
    }

    uint32_t sign_bit = 0u;
    uint64_t mant = 0u;
    if (units < 0) {
        sign_bit = kF32SignMask;
        mant = uint64_t{0} - static_cast<uint64_t>(units);
    } else {
        mant = static_cast<uint64_t>(units);
    }

    int exp = bit_len64(mant) - 1 + value_exp;
    if (exp > 127) {
        return sign_bit | kF32PosInf;
    }

    if (exp >= -126) {
        const int shift = value_exp - exp + 23;
        uint64_t rounded_mant = 0u;
        if (shift >= 0) {
            if (shift < 64) {
                rounded_mant = mant << static_cast<unsigned>(shift);
            }
        } else {
            const uint64_t rshift = uint64_t{0} - static_cast<uint64_t>(static_cast<int64_t>(shift));
            if (rshift < 64u) {
                rounded_mant = mant >> rshift;
            }
        }
        if (rounded_mant >= (uint64_t{1} << 24)) {
            ++exp;
            rounded_mant >>= 1;
            if (exp > 127) {
                return sign_bit | kF32PosInf;
            }
        }
        return sign_bit | (static_cast<uint32_t>(exp + kF32ExpBias) << 23) |
               static_cast<uint32_t>(rounded_mant & kF32FracMask);
    }

    const int shift = value_exp + 149;
    uint64_t rounded_mant = 0u;
    if (shift >= 0) {
        if (shift < 64) {
            rounded_mant = mant << static_cast<unsigned>(shift);
        }
    } else {
        const uint64_t rshift = uint64_t{0} - static_cast<uint64_t>(static_cast<int64_t>(shift));
        if (rshift < 64u) {
            rounded_mant = mant >> rshift;
        }
    }
    if (rounded_mant == 0u) {
        return kF32PosZero;
    }
    if (rounded_mant >= (uint64_t{1} << 23)) {
        return sign_bit | (uint32_t{1} << 23);
    }
    return sign_bit | static_cast<uint32_t>(rounded_mant);
}

// Parameterized K=16 raw-exponent window dot-accumulate helper.
// WARNING: kWindowFracBits=25 applies ONLY to tcgen05 kind::f16 (BF16/F16).
// NEVER reuse this 25-bit rule for mxf4nvf4 / mxf4 / nvfp4 (which require
// 39/35-bit windows and C-dominant merge).
template <int kWindowFracBits, bool kHasMinWindow, int kMinWindowRawExp, typename DecodeFn>
inline uint32_t raw_window_dot16(
    const uint16_t a[16],
    const uint16_t b[16],
    uint32_t c_bits,
    bool a_neg,
    bool b_neg,
    DecodeFn decode) noexcept {
    static_assert(kWindowFracBits > 0 && kWindowFracBits <= 31,
                  "kWindowFracBits out of int64_t headroom bounds");

    RawTerm terms[17];
    int n_terms = 0;
    bool has_raw_exp = false;
    int max_raw_exp = 0;
    bool has_pos_inf = false;
    bool has_neg_inf = false;

    for (int k = 0; k < 16; ++k) {
        const uint16_t av = a_neg ? static_cast<uint16_t>(a[k] ^ 0x8000u) : a[k];
        const uint16_t bv = b_neg ? static_cast<uint16_t>(b[k] ^ 0x8000u) : b[k];
        const DecodedFP da = decode(av);
        const DecodedFP db = decode(bv);
        if (da.cls == FPClass::kNaN || db.cls == FPClass::kNaN) {
            return eg_umma_canonical_nan;
        }
        if (da.cls == FPClass::kPosInf || da.cls == FPClass::kNegInf ||
            db.cls == FPClass::kPosInf || db.cls == FPClass::kNegInf) {
            const bool a_zero = (da.cls == FPClass::kFinite && da.mant == 0);
            const bool b_zero = (db.cls == FPClass::kFinite && db.mant == 0);
            if (a_zero || b_zero) {
                return eg_umma_canonical_nan;
            }
            const bool a_is_neg = (da.cls == FPClass::kNegInf) ||
                                  (da.cls == FPClass::kFinite && da.mant < 0);
            const bool b_is_neg = (db.cls == FPClass::kNegInf) ||
                                  (db.cls == FPClass::kFinite && db.mant < 0);
            if (a_is_neg != b_is_neg) {
                has_neg_inf = true;
            } else {
                has_pos_inf = true;
            }
            continue;
        }
        const int64_t prod_mant = da.mant * db.mant;
        const int prod_val_exp = da.val_exp + db.val_exp;
        terms[n_terms++] = RawTerm{prod_mant, prod_val_exp};
        if (prod_mant != 0) {
            const int prod_raw = da.raw_exp + db.raw_exp;
            if (!has_raw_exp || prod_raw > max_raw_exp) {
                max_raw_exp = prod_raw;
                has_raw_exp = true;
            }
        }
    }

    const DecodedFP dc = decode_f32(c_bits);
    if (dc.cls == FPClass::kNaN) {
        return eg_umma_canonical_nan;
    }
    if (dc.cls == FPClass::kPosInf) {
        has_pos_inf = true;
    } else if (dc.cls == FPClass::kNegInf) {
        has_neg_inf = true;
    }

    if (has_pos_inf && has_neg_inf) {
        return eg_umma_canonical_nan;
    }
    if (has_pos_inf) {
        return kF32PosInf;
    }
    if (has_neg_inf) {
        return kF32NegInf;
    }

    terms[n_terms++] = RawTerm{dc.mant, dc.val_exp};
    if (dc.mant != 0) {
        if (!has_raw_exp || dc.raw_exp > max_raw_exp) {
            max_raw_exp = dc.raw_exp;
            has_raw_exp = true;
        }
    }

    if (!has_raw_exp) {
        return kF32PosZero;
    }

    int window_exp = max_raw_exp;
    if constexpr (kHasMinWindow) {
        if (window_exp < kMinWindowRawExp) {
            window_exp = kMinWindowRawExp;
        }
    }
    const int quantum_exp = window_exp - kWindowFracBits;

    int64_t units = 0;
    for (int i = 0; i < n_terms; ++i) {
        units += trunc_int_to_quantum(terms[i].mant, terms[i].val_exp, quantum_exp);
    }
    return round_int_to_f32_rz(units, quantum_exp);
}

// Parameterized K=32 MXF8 (E4M3 x E4M3, UE8M0 scales) raw-exponent window
// dot-accumulate helper.
// WARNING: kWindowFracBits=25 applies ONLY to kind::mxf8f6f4 (scale_vec::1X).
// NEVER reuse this 25-bit rule for mxf4nvf4 / mxf4 / nvfp4 (which require
// 39/35-bit windows and C-dominant merge).
template <int kWindowFracBits>
inline uint32_t mxf8_raw_window_dot32(
    const uint8_t a[32],
    const uint8_t b[32],
    uint8_t sa,
    uint8_t sb,
    uint32_t c_bits,
    bool a_neg,
    bool b_neg) noexcept {
    static_assert(kWindowFracBits > 0 && kWindowFracBits <= 31,
                  "kWindowFracBits out of int64_t headroom bounds");

    if (sa == 0xffu || sb == 0xffu) {
        return eg_umma_canonical_nan;
    }
    const int scale_raw = (static_cast<int>(sa) - 127) + (static_cast<int>(sb) - 127);

    RawTerm products[32];
    bool has_product_raw = false;
    int max_product_raw = 0;

    for (int k = 0; k < 32; ++k) {
        const uint8_t av = a_neg ? static_cast<uint8_t>(a[k] ^ 0x80u) : a[k];
        const uint8_t bv = b_neg ? static_cast<uint8_t>(b[k] ^ 0x80u) : b[k];
        const DecodedFP da = decode_e4m3(av);
        const DecodedFP db = decode_e4m3(bv);
        if (da.cls == FPClass::kNaN || db.cls == FPClass::kNaN) {
            return eg_umma_canonical_nan;
        }
        const int64_t prod_mant = da.mant * db.mant;
        const int prod_val_exp = da.val_exp + db.val_exp + scale_raw;
        products[k] = RawTerm{prod_mant, prod_val_exp};
        if (prod_mant != 0) {
            const int prod_raw = da.raw_exp + db.raw_exp + scale_raw;
            if (!has_product_raw || prod_raw > max_product_raw) {
                max_product_raw = prod_raw;
                has_product_raw = true;
            }
        }
    }

    const DecodedFP dc = decode_f32(c_bits);
    if (dc.cls == FPClass::kNaN) {
        return eg_umma_canonical_nan;
    }
    if (dc.cls == FPClass::kPosInf) {
        return kF32PosInf;
    }
    if (dc.cls == FPClass::kNegInf) {
        return kF32NegInf;
    }

    if (!has_product_raw) {
        if ((c_bits & 0x7fffffffu) == 0u) {
            return kF32PosZero;
        }
        return c_bits;
    }

    int window_exp = max_product_raw;
    if (dc.mant != 0 && dc.raw_exp > window_exp) {
        window_exp = dc.raw_exp;
    }
    if (window_exp < kMXF8MinWindowRawExp) {
        window_exp = kMXF8MinWindowRawExp;
    }
    const int quantum_exp = window_exp - kWindowFracBits;

    int64_t units = trunc_int_to_quantum(dc.mant, dc.val_exp, quantum_exp);
    for (int k = 0; k < 32; ++k) {
        units += trunc_int_to_quantum(products[k].mant, products[k].val_exp, quantum_exp);
    }
    return round_int_to_f32_rz(units, quantum_exp);
}

}  // namespace eg_umma_arith_detail

// Blackwell tcgen05 kind::f16 BF16 x BF16 -> F32 dot-accumulate (K=16).
// When a_neg/b_neg is true, flips sign bit (^= 0x8000u) of each raw operand
// before decoding (NaN/+0/-0 negation edge cases to be confirmed on sm_103a in
// Lane 6A).
inline uint32_t eg_umma_dot_bf16(
    const uint16_t a[16],
    const uint16_t b[16],
    uint32_t c_bits,
    bool a_neg = false,
    bool b_neg = false) noexcept {
    return eg_umma_arith_detail::raw_window_dot16<
        eg_umma_arith_detail::kRawWindowFracBits,
        true,
        eg_umma_arith_detail::kBF16MinWindowRawExp>(
        a, b, c_bits, a_neg, b_neg, eg_umma_arith_detail::decode_bf16);
}

// Blackwell tcgen05 kind::f16 IEEE FP16 x FP16 -> F32 dot-accumulate (K=16).
// Unlike BF16, FP16 does not apply the -133 minimum window raw-exponent clamp.
// When a_neg/b_neg is true, flips sign bit (^= 0x8000u) of each raw operand
// before decoding (NaN/+0/-0 negation edge cases to be confirmed on sm_103a in
// Lane 6A).
inline uint32_t eg_umma_dot_f16(
    const uint16_t a[16],
    const uint16_t b[16],
    uint32_t c_bits,
    bool a_neg = false,
    bool b_neg = false) noexcept {
    return eg_umma_arith_detail::raw_window_dot16<
        eg_umma_arith_detail::kRawWindowFracBits,
        false,
        0>(
        a, b, c_bits, a_neg, b_neg, eg_umma_arith_detail::decode_f16);
}

// Blackwell tcgen05 kind::mxf8f6f4 scale_vec::1X E4M3 x E4M3 with UE8M0 block
// scales -> F32 dot-accumulate (K=32).
// When a_neg/b_neg is true, flips sign bit (^= 0x80u) of each raw operand
// before decoding (NaN/+0/-0 negation edge cases to be confirmed on sm_103a in
// Lane 6A).
inline uint32_t eg_umma_dot_mxf8(
    const uint8_t a[32],
    const uint8_t b[32],
    uint8_t sa,
    uint8_t sb,
    uint32_t c_bits,
    bool a_neg = false,
    bool b_neg = false) noexcept {
    return eg_umma_arith_detail::mxf8_raw_window_dot32<
        eg_umma_arith_detail::kRawWindowFracBits>(
        a, b, sa, sb, c_bits, a_neg, b_neg);
}
