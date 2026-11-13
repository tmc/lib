# cudaquant conformance vectors

Exchangeable test vectors for the block quantizers and decoders of package
cudaquant. Another implementation passes when, for every case, it produces
the case's `want` from the case's inputs. Format version 1.

## Files

`manifest.json` lists every vector file with its op, case count and the
SHA-256 of its bytes. A reader checks each digest before using a file and
rejects files the manifest does not list.

Each vector file is a JSON object:

    {"format": "cudaquant-conformance", "version": 1, "op": OP, "cases": [CASE...]}

Every case has a `name`, a `provenance` and a `want`. Provenance `hand`
means the expected value was derived by hand from the format's definition
and the implementation agrees with it; `implementation` means the expected
value is the implementation's output, recorded to detect change.

Encodings: a float32 is the string `0x` followed by its eight hex digits
of IEEE 754 bits, so NaN payloads and signed zeros are exact. A byte
string is lowercase hex without a prefix. `want.error` is one of
`partial_block`, `non_finite` or `invalid`; a case with an error has no
other `want` field.

## Ops

`ue8m0_scale`: inputs `amax`, `fp8_max` (float32). `want.exponent` is the
UE8M0 (OCP E8M0) biased exponent of the smallest power of two not below
q = |amax| / fp8_max, with q the float32 quotient rounded to nearest even:
ceil(log2(q)) + 127, clamped to [0, 254]. This is what
cvt.rp.satfinite.ue8m0x2.f32 gives for q. Policy: an all-zero block (amax
0) and any q at or below 2^-127 give 0; an infinite amax gives 254; a NaN
amax gives 255, the E8M0 NaN; and a non-positive or non-finite fp8_max
means 448 (FP8 E4M3).

`fp8_e4m3_ue8m0_block`: inputs `rows`, `cols`, `block_size`, `x`
(row-major float32). Each run of `block_size` elements of a row is one
block, scaled by the UE8M0 scale of its largest magnitude and rounded to
FP8 E4M3 (round to nearest even, saturating at ±448). Exponent e means the
scale 2^(e-127), so 0 is 2^-127 and the zeros of an all-zero block keep
their signs. `want.q` is the
codes, `want.exponents` the block exponents in row-major block order.
Policy: `cols` not a multiple of `block_size` is `partial_block` (no
padding of a final block); a NaN or infinite input is `non_finite`.

`q8_0_decode`, `q4_0_decode`: inputs `n` (elements) and `data` (encoded
blocks of 32 elements: a little-endian binary16 scale, then 32 int8
values, or 16 bytes whose low nibbles are elements 0..15 and high nibbles
16..31, each minus 8). `want.values` is the decoded float32s, scale times
value. Policy: `n` not a multiple of 32 is `partial_block`; a NaN or
infinite scale is `non_finite`; data not exactly the encoded length is
`invalid`.

## Regenerating

The vectors are encoded by conformanceFiles in conformance_test.go:

    CUDAQUANT_CONFORMANCE_OUT=$PWD/testdata/conformance go test -run TestConformanceVectorsCurrent .
