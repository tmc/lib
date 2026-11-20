// Package kernelfuzz fuzzes GPU kernel code on the host CPU with fuzztape and
// coverage feedback (L1 clang branch counters and L2 conflict-pair interleaving
// counters).
//
// Each fuzz input is decoded front-to-back by a [fuzztape.Tape] into:
//   - ragged problem shapes (biased toward non-multiples of the tile size),
//   - float32 inputs with special IEEE values (NaN, ±Inf, -0, denormals) and
//     median-absmax-scaled outlier channels,
//   - launch configuration (grid, block, SM count 48 vs 188), and
//   - a deterministic fiber schedule sub-tape consumed by [hostemu.DetWorker].
//
// Oracles check outputs against an FP64 reference (including stateful
// differential checks via fuzztape/model), vector-clock race reports from
// detsched.h, a two-layer hang watchdog, and AddressSanitizer/UBSan under
// Route C (see the libfuzzer subpackage).
//
// Two engines share the same tape layout so crashes replay across engines:
//   - Route E (primary): native go test -fuzz feeding L1+L2 counters via
//     github.com/tmc/fuzztape/extcoverage (enabled under -tags=extcoverage when
//     built with a scratch go.work pointing at fuzztape's next branch).
//   - Route C: libFuzzer driving a Go c-archive (-tags=libfuzzer
//     -gcflags=all=-d=libfuzzer) linked with ASan/UBSan-instrumented C++ kernel
//     code and L2 registered as an extra counter module.
package kernelfuzz
