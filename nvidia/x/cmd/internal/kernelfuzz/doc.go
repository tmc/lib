// Package kernelfuzz fuzzes GPU kernel code on the host CPU with fuzztape and
// coverage feedback (L1 clang branch counters and L2 conflict-pair interleaving
// counters).
//
// Each fuzz input is decoded front-to-back by a [fuzztape.Tape] into:
//   - ragged problem shapes (biased toward non-multiples of the tile size),
//   - dtype-aware tensors ([DTypeF32], [DTypeF16], [DTypeBF16], [DTypeFP8E4M3],
//     [DTypeFP8E5M2]) with dtype-specific boundary/special values (NaN, ±Inf,
//     -0, subnormals, ±MinNormal, ±MaxFinite) and outlier channels,
//   - launch configuration (grid, block, SM count 48 vs 188), and
//   - a deterministic fiber schedule and fake-clock sub-tape consumed by
//     [hostemu.DetWorker].
//
// Oracles check outputs against an FP64 reference (including stateful
// differential checks via fuzztape/model), scope-aware vector-clock race
// reports, structural deadlock ([hostemu.DetDeadlock]), proved spin-stuck
// ([hostemu.DetSpinStuck]), a two-layer hang watchdog, and AddressSanitizer /
// UBSan under Route C (see the libfuzzer subpackage). [DefaultCheatCorpus] and
// [ScoreChecker] score checkers against seven planted cheat families and clean
// positive controls. [InspectCubin] and [FuzzCubinInputs] inspect and fuzz
// external third-party cubin binaries kept outside the repository under
// [github.com/tmc/lib/nvidia/x/obs/sanpatch.Oracle].
//
// Two engines share the same tape layout so crashes replay across engines:
//   - Route E (primary): native go test -fuzz feeding L1+L2 counters via
//     github.com/tmc/fuzztape/extcoverage (enabled under -tags=extcoverage when
//     built with a scratch go.work pointing at fuzztape's next branch).
//   - Route C: libFuzzer driving a Go c-archive (-tags=libfuzzer
//     -gcflags=all=-d=libfuzzer) linked with ASan/UBSan-instrumented C++ kernel
//     code and L2 registered as an extra counter module.
package kernelfuzz
