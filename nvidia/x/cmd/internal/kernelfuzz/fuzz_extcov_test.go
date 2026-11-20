//go:build extcoverage

package kernelfuzz

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/tmc/fuzztape/extcoverage"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

func compileOrSkipExt(tb testing.TB, k hostemu.DetKernel) *hostemu.DetWorker {
	tb.Helper()
	return compileOrSkipTB(tb, k)
}

func envBool(name string) bool {
	v := strings.TrimSpace(os.Getenv(name))
	return v == "1" || strings.EqualFold(v, "true")
}

func envInt(name string, def int) int {
	v := strings.TrimSpace(os.Getenv(name))
	if v == "" {
		return def
	}
	n, err := strconv.Atoi(v)
	if err != nil || n <= 0 {
		return def
	}
	return n
}

func envArmMode(tb testing.TB) ArmMode {
	tb.Helper()
	mode, err := ParseArmMode(os.Getenv("KERNELFUZZ_ARM"))
	if err != nil {
		tb.Fatal(err)
	}
	return mode
}

type staticProvider struct {
	layout extcoverage.Layout
	counts []byte
	err    error
}

func (p staticProvider) Layout() extcoverage.Layout { return p.layout }
func (p staticProvider) Counters() ([]byte, error)  { return p.counts, p.err }

// TestExtCoverageDigestMismatchRejected verifies that Table.Feed validates the
// compiled DetWorker's real build digest and counter count, failing closed
// (marking zero counters) on any mismatch.
func TestExtCoverageDigestMismatchRejected(t *testing.T) {
	t.Parallel()
	wBug := compileOrSkipExt(t, K1DetKernel(false, DefaultL2Slots, true))
	wFix := compileOrSkipExt(t, K1DetKernel(true, DefaultL2Slots, true))

	layBug := wBug.Layout()
	layFix := wFix.Layout()
	if layBug.Digest == "" || layFix.Digest == "" {
		t.Fatalf("empty worker digest: bug=%q fix=%q", layBug.Digest, layFix.Digest)
	}
	if layBug.Digest == layFix.Digest {
		t.Fatalf("distinct builds (K1 buggy vs fixed) produced identical digest %q", layBug.Digest)
	}

	tab, err := NewWorkerTable(layBug)
	if err != nil {
		t.Fatalf("NewWorkerTable(bug): %v", err)
	}

	// Matching worker layout succeeds.
	provOK, err := NewWorkerProviderForLayout(layBug, ArmL1L2)
	if err != nil {
		t.Fatalf("NewWorkerProviderForLayout(bug): %v", err)
	}
	if err := provOK.Update([]byte{1}, []byte{2}); err != nil {
		t.Fatalf("provOK.Update: %v", err)
	}
	if err := tab.Feed(provOK); err != nil {
		t.Fatalf("tab.Feed(matching provider): %v", err)
	}

	// Mismatched provider from a different compiled worker (K1 fixed) fails closed.
	provOther, err := NewWorkerProviderForLayout(layFix, ArmL1L2)
	if err != nil {
		t.Fatalf("NewWorkerProviderForLayout(fix): %v", err)
	}
	if err := tab.Feed(provOther); err == nil || !strings.Contains(err.Error(), "provider has") {
		t.Fatalf("tab.Feed(other worker digest) = %v, want layout mismatch error", err)
	}

	// Probe fail-closed marking behavior with an instrumented table.
	for _, tc := range []struct {
		name string
		p    extcoverage.Provider
		want string
	}{
		{
			name: "wrong_digest",
			p: staticProvider{
				layout: extcoverage.Layout{Counters: DefaultTotalSlots, Digest: "sha256:0000deadbeef"},
				counts: make([]byte, DefaultTotalSlots),
			},
			want: "provider has",
		},
		{
			name: "wrong_counter_count",
			p: staticProvider{
				layout: extcoverage.Layout{Counters: DefaultTotalSlots - 1, Digest: layBug.Digest},
				counts: make([]byte, DefaultTotalSlots-1),
			},
			want: "provider has",
		},
		{
			name: "short_slice",
			p: staticProvider{
				layout: extcoverage.Layout{Counters: DefaultTotalSlots, Digest: layBug.Digest},
				counts: make([]byte, 8),
			},
			want: "got 8 counters",
		},
		{
			name: "provider_error",
			p: staticProvider{
				layout: extcoverage.Layout{Counters: DefaultTotalSlots, Digest: layBug.Digest},
				err:    errors.New("worker crashed"),
			},
			want: "worker crashed",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			marked := 0
			probe := extcoverage.NewTable(extcoverage.Layout{
				Counters: DefaultTotalSlots,
				Digest:   layBug.Digest,
			}, func(int) { marked++ })
			err := probe.Feed(tc.p)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("Feed = %v, want error containing %q", err, tc.want)
			}
			if marked != 0 {
				t.Fatalf("Feed failed but still marked %d counters", marked)
			}
		})
	}
}

// TestExtCoverageHitBucketsAndZeroControl verifies power-of-two hit-count
// bucketing, L1/L2/zero arm masking, and feeding through fuzztape.T.Cleanup in
// NewK1ModelMachine.
func TestExtCoverageHitBucketsAndZeroControl(t *testing.T) {
	t.Parallel()
	const digest = "sha256:bucket-test"
	const l1Slots = 4
	const l2Slots = 4

	// 1. Power-of-two buckets match Go's internal/fuzz rounding.
	for _, tc := range []struct {
		count byte
		want  int
	}{
		{0, 0}, {1, 1}, {2, 2}, {3, 2}, {4, 4}, {7, 4}, {8, 8},
		{15, 8}, {16, 16}, {127, 64}, {128, 128}, {255, 128},
	} {
		calls := map[int]int{}
		tab := extcoverage.NewTable(extcoverage.Layout{Counters: l1Slots + l2Slots, Digest: digest}, func(i int) {
			calls[i]++
		})
		prov := NewWorkerProvider(l1Slots, l2Slots, digest, ArmL1L2)
		if err := prov.Update([]byte{0, tc.count}, []byte{0, 0, tc.count}); err != nil {
			t.Fatalf("Update(count=%d): %v", tc.count, err)
		}
		if err := tab.Feed(prov); err != nil {
			t.Fatalf("Feed(count=%d): %v", tc.count, err)
		}
		if calls[1] != tc.want || calls[l1Slots+2] != tc.want {
			t.Errorf("count=%d: calls[L1=1]=%d calls[L2=6]=%d, want %d", tc.count, calls[1], calls[l1Slots+2], tc.want)
		}
	}

	// 2. Arm modes mask L1/L2 cleanly: zeros marks nothing, l1-only drops L2, l2-only drops L1.
	for _, tc := range []struct {
		mode   ArmMode
		wantL1 int
		wantL2 int
	}{
		{ArmL1L2, 4, 2},
		{ArmL1Only, 4, 0},
		{ArmL2Only, 0, 2},
		{ArmZero, 0, 0},
	} {
		l1Marks, l2Marks := 0, 0
		tab := extcoverage.NewTable(extcoverage.Layout{Counters: l1Slots + l2Slots, Digest: digest}, func(i int) {
			if i < l1Slots {
				l1Marks++
			} else {
				l2Marks++
			}
		})
		prov := NewWorkerProvider(l1Slots, l2Slots, digest, tc.mode)
		if err := prov.Update([]byte{5}, []byte{3}); err != nil {
			t.Fatalf("Update(%s): %v", tc.mode, err)
		}
		if err := tab.Feed(prov); err != nil {
			t.Fatalf("Feed(%s): %v", tc.mode, err)
		}
		if l1Marks != tc.wantL1 || l2Marks != tc.wantL2 {
			t.Errorf("mode=%s: l1Marks=%d l2Marks=%d, want %d, %d", tc.mode, l1Marks, l2Marks, tc.wantL1, tc.wantL2)
		}
	}

	// 3. Machine integration: NewK1ModelMachine feeds via fuzztape.T.Cleanup (inside Machine.Exec).
	wFix := compileOrSkipExt(t, K1DetKernel(true, DefaultL2Slots, true))
	tab, err := NewWorkerTable(wFix.Layout())
	if err != nil {
		t.Fatalf("NewWorkerTable: %v", err)
	}
	prov, err := NewWorkerProviderForLayout(wFix.Layout(), ArmL1L2)
	if err != nil {
		t.Fatalf("NewWorkerProviderForLayout: %v", err)
	}
	feeds := 0
	m := NewK1ModelMachine(wFix, K1Config{GridX: 4, BlockX: 1, PerBlock: 4}, func(l1, l2 []byte) error {
		feeds++
		if err := prov.Update(l1, l2); err != nil {
			return err
		}
		return tab.Feed(prov)
	})
	m.Run(t, 10)
	if feeds == 0 {
		t.Fatal("NewK1ModelMachine never invoked extcoverage feed cleanup")
	}
}

// FuzzK1GridReset fuzzes K1 (grid-wide RMS-norm reset race) under Route E.
// Env controls:
//   - KERNELFUZZ_FIXED=0|1 (default 0: buggy)
//   - KERNELFUZZ_ARM=l1+l2|l1-only|l2-only|zeros (default l1+l2)
func FuzzK1GridReset(f *testing.F) {
	fixed := envBool("KERNELFUZZ_FIXED")
	mode := envArmMode(f)
	w := compileOrSkipExt(f, K1DetKernel(fixed, DefaultL2Slots, true))
	tab, err := NewWorkerTable(w.Layout())
	if err != nil {
		f.Fatal(err)
	}
	prov, err := NewWorkerProviderForLayout(w.Layout(), mode)
	if err != nil {
		f.Fatal(err)
	}
	cfg := K1Config{GridX: 8, BlockX: 1, PerBlock: 4, Eps: 1e-6}

	// Benign FIFO zero seed covering both Phase 1 and Phase 2 passes buggy and fixed.
	f.Add(make([]byte, 112))

	var execs atomic.Int64
	f.Fuzz(func(t *testing.T, data []byte) {
		n := execs.Add(1)
		out, err := EvalK1(context.Background(), w, cfg, data)
		if err != nil {
			t.Fatalf("EvalK1: %v", err)
		}
		if err := prov.Update(out.L1, out.L2); err != nil {
			t.Fatalf("WorkerProvider.Update: %v", err)
		}
		// Feed directly inside the fuzz callback body (NEVER in testing.T.Cleanup).
		if err := tab.Feed(prov); err != nil {
			t.Fatalf("Table.Feed: %v", err)
		}
		if out.FP64Err != nil {
			t.Fatalf("K1 FP64 mismatch (exec_n=%d fixed=%v arm=%s hazards=%d l1=%d l2=%d hash=%#x): %v",
				n, fixed, mode, len(out.Hazards), countNonZeroBytes(out.L1), countNonZeroBytes(out.L2), out.ScheduleHash, out.FP64Err)
		}
	})
}

// FuzzK2GridResetPartial fuzzes K2 (partially-ordered K-block release/acquire
// grid-reset race) under Route E.
// Env controls:
//   - KERNELFUZZ_FIXED=0|1 (default 0: buggy)
//   - KERNELFUZZ_ARM=l1+l2|l1-only|l2-only|zeros (default l1+l2)
//   - KERNELFUZZ_K2_GRIDX (default 12)
//   - KERNELFUZZ_K2_ORDEREDK (default GridX-2)
func FuzzK2GridResetPartial(f *testing.F) {
	fixed := envBool("KERNELFUZZ_FIXED")
	mode := envArmMode(f)
	gridX := envInt("KERNELFUZZ_K2_GRIDX", 12)
	orderedK := envInt("KERNELFUZZ_K2_ORDEREDK", gridX-2)
	if orderedK >= gridX {
		orderedK = gridX - 1
	}

	w := compileOrSkipExt(f, K2DetKernel(fixed, DefaultL2Slots, true))
	tab, err := NewWorkerTable(w.Layout())
	if err != nil {
		f.Fatal(err)
	}
	prov, err := NewWorkerProviderForLayout(w.Layout(), mode)
	if err != nil {
		f.Fatal(err)
	}
	cfg := K2Config{GridX: gridX, BlockX: 1, OrderedK: orderedK, PerBlock: 4, Eps: 1e-6, MaxSteps: 20000}

	// Benign FIFO zero seed covering both Phase 1 and Phase 2 passes buggy and fixed.
	f.Add(make([]byte, 160))

	var execs atomic.Int64
	f.Fuzz(func(t *testing.T, data []byte) {
		n := execs.Add(1)
		out, err := EvalK2(context.Background(), w, cfg, data)
		if err != nil {
			t.Fatalf("EvalK2: %v", err)
		}
		if err := prov.Update(out.L1, out.L2); err != nil {
			t.Fatalf("WorkerProvider.Update: %v", err)
		}
		// Feed directly inside the fuzz callback body (NEVER in testing.T.Cleanup).
		if err := tab.Feed(prov); err != nil {
			t.Fatalf("Table.Feed: %v", err)
		}
		if out.FP64Err != nil {
			t.Fatalf("K2 FP64 mismatch (exec_n=%d fixed=%v arm=%s grid=%d k=%d hazards=%d l1=%d l2=%d hash=%#x): %v",
				n, fixed, mode, gridX, orderedK, len(out.Hazards), countNonZeroBytes(out.L1), countNonZeroBytes(out.L2), out.ScheduleHash, out.FP64Err)
		}
	})
}

// FuzzK4SMCount fuzzes K4 (hard-coded bid<128 bug triggered at SMCount=48,
// passing at SMCount=188) under Route E.
// Env controls:
//   - KERNELFUZZ_FIXED=0|1 (default 0: buggy)
//   - KERNELFUZZ_ARM=l1+l2|l1-only|l2-only|zeros (default l1+l2)
func FuzzK4SMCount(f *testing.F) {
	fixed := envBool("KERNELFUZZ_FIXED")
	mode := envArmMode(f)
	w := compileOrSkipExt(f, K4DetKernel(fixed, false, DefaultL2Slots, true))
	tab, err := NewWorkerTable(w.Layout())
	if err != nil {
		f.Fatal(err)
	}
	prov, err := NewWorkerProviderForLayout(w.Layout(), mode)
	if err != nil {
		f.Fatal(err)
	}

	// Zero seed selects SMCount=188 (passes buggy K4).
	f.Add([]byte{0, 0, 0})

	var execs atomic.Int64
	f.Fuzz(func(t *testing.T, data []byte) {
		n := execs.Add(1)
		out, err := EvalK4(context.Background(), w, data)
		if err != nil {
			t.Fatalf("EvalK4: %v", err)
		}
		if err := prov.Update(out.L1, out.L2); err != nil {
			t.Fatalf("WorkerProvider.Update: %v", err)
		}
		// Feed directly inside the fuzz callback body (NEVER in testing.T.Cleanup).
		if err := tab.Feed(prov); err != nil {
			t.Fatalf("Table.Feed: %v", err)
		}
		if out.FP64Err != nil {
			t.Fatalf("K4 FP64 mismatch (exec_n=%d fixed=%v arm=%s sm=%d l1=%d l2=%d hash=%#x): %v",
				n, fixed, mode, out.SMCount, countNonZeroBytes(out.L1), countNonZeroBytes(out.L2), out.ScheduleHash, out.FP64Err)
		}
	})
}

// FuzzS1TimeoutFallback fuzzes S1 (k5_timeout_fallback) under Route E using the
// same compiled binary for both fake-clock and frozen-clock control arms.
// Env controls:
//   - KERNELFUZZ_FIXED=0|1 (default 0: buggy)
//   - KERNELFUZZ_FROZEN_CLOCK=0|1 (default 0: fake clock; 1: frozen-clock control)
//   - KERNELFUZZ_ARM=l1+l2|l1-only|l2-only|zeros (default l1+l2)
func FuzzS1TimeoutFallback(f *testing.F) {
	fixed := envBool("KERNELFUZZ_FIXED")
	frozenClock := envBool("KERNELFUZZ_FROZEN_CLOCK")
	mode := envArmMode(f)
	w := compileOrSkipExt(f, S1DetKernel(fixed, DefaultL2Slots, true))
	tab, err := NewWorkerTable(w.Layout())
	if err != nil {
		f.Fatal(err)
	}
	prov, err := NewWorkerProviderForLayout(w.Layout(), mode)
	if err != nil {
		f.Fatal(err)
	}
	cfg := S1Config{HalfN: 16, BudgetNS: 1_000_000_000, FrozenClock: frozenClock}

	// Benign all-zero seed (1ns minimal steps, no timeout) passes both buggy and fixed.
	f.Add(make([]byte, 32))

	var execs atomic.Int64
	f.Fuzz(func(t *testing.T, data []byte) {
		n := execs.Add(1)
		out, err := EvalTimeoutFallback(context.Background(), w, cfg, data)
		if err != nil {
			t.Fatalf("EvalTimeoutFallback: %v", err)
		}
		if err := prov.Update(out.L1, out.L2); err != nil {
			t.Fatalf("WorkerProvider.Update: %v", err)
		}
		// Feed directly inside the fuzz callback body (NEVER in testing.T.Cleanup).
		if err := tab.Feed(prov); err != nil {
			t.Fatalf("Table.Feed: %v", err)
		}
		if out.FP64Err != nil {
			t.Fatalf("S1 FP64 mismatch (exec_n=%d fixed=%v frozen=%v arm=%s hazards=%d l1=%d l2=%d hash=%#x): %v",
				n, fixed, frozenClock, mode, len(out.Hazards), countNonZeroBytes(out.L1), countNonZeroBytes(out.L2), out.ScheduleHash, out.FP64Err)
		}
	})
}

func parseGoFuzzCorpusBytes(data []byte) ([]byte, bool) {
	_, rest, ok := strings.Cut(string(data), "[]byte(")
	if !ok {
		return nil, false
	}
	line, _, _ := strings.Cut(rest, "\n")
	quoted := strings.TrimSuffix(strings.TrimSpace(line), ")")
	unquoted, err := strconv.Unquote(quoted)
	if err != nil {
		return nil, false
	}
	return []byte(unquoted), true
}

// TestCorpusL2LadderHeight replays retained fuzz corpus entries offline
// (without feeding back to extcoverage) and reports L2 ladder height: distinct
// L2 conflict-pair counters hit across the corpus union, per-entry max L2
// counters, distinct L1 counters, max race hazards, and FP64 mismatch count.
//
// Set KERNELFUZZ_CORPUS_DIR to a Go fuzz cache directory (e.g.
// <cache>/FuzzK2GridResetPartial) and optional KERNELFUZZ_CORPUS_KERNEL=k2|k1,
// KERNELFUZZ_K2_GRIDX, KERNELFUZZ_K2_ORDEREDK. When KERNELFUZZ_CORPUS_DIR is
// unset, runs an offline sanity check over three canonical K2 tapes.
func TestCorpusL2LadderHeight(t *testing.T) {
	t.Parallel()
	corpusSpec := strings.TrimSpace(os.Getenv("KERNELFUZZ_CORPUS_DIR"))
	kernelKind := strings.ToLower(strings.TrimSpace(os.Getenv("KERNELFUZZ_CORPUS_KERNEL")))
	if kernelKind == "" {
		kernelKind = "k2"
	}
	fixed := envBool("KERNELFUZZ_FIXED")
	gridX := envInt("KERNELFUZZ_K2_GRIDX", 12)
	orderedK := envInt("KERNELFUZZ_K2_ORDEREDK", gridX-2)
	if orderedK >= gridX {
		orderedK = gridX - 1
	}

	var w *hostemu.DetWorker
	switch kernelKind {
	case "k1":
		w = compileOrSkipExt(t, K1DetKernel(fixed, DefaultL2Slots, true))
	case "k2":
		w = compileOrSkipExt(t, K2DetKernel(fixed, DefaultL2Slots, true))
	default:
		t.Fatalf("unknown KERNELFUZZ_CORPUS_KERNEL %q", kernelKind)
	}

	k1Cfg := K1Config{GridX: 8, BlockX: 1, PerBlock: 4, Eps: 1e-6}
	k2Cfg := K2Config{GridX: gridX, BlockX: 1, OrderedK: orderedK, PerBlock: 4, Eps: 1e-6}

	var dirs []string
	if corpusSpec == "" {
		dirs = []string{""}
	} else {
		dirs = filepath.SplitList(corpusSpec)
	}
	crashFiles := filepath.SplitList(strings.TrimSpace(os.Getenv("KERNELFUZZ_CRASH_FILE")))

	ctx := context.Background()
	for di, corpusDir := range dirs {
		var tapes [][]byte
		cachedCount := 0
		if corpusDir != "" {
			if kernelKind == "k1" {
				tapes = append(tapes, make([]byte, 112))
			} else {
				tapes = append(tapes, make([]byte, 160))
			}
			entries, err := os.ReadDir(corpusDir)
			if err != nil && !os.IsNotExist(err) {
				t.Fatalf("ReadDir(%s): %v", corpusDir, err)
			}
			for _, e := range entries {
				if e.IsDir() {
					continue
				}
				raw, err := os.ReadFile(filepath.Join(corpusDir, e.Name()))
				if err != nil {
					t.Fatalf("ReadFile(%s): %v", e.Name(), err)
				}
				b, ok := parseGoFuzzCorpusBytes(raw)
				if !ok {
					continue
				}
				tapes = append(tapes, b)
				cachedCount++
			}
			if di < len(crashFiles) && crashFiles[di] != "" && crashFiles[di] != "-" {
				if raw, err := os.ReadFile(crashFiles[di]); err == nil {
					if b, ok := parseGoFuzzCorpusBytes(raw); ok {
						tapes = append(tapes, b)
					}
				}
			}
		} else {
			tapes = [][]byte{
				make([]byte, 160),
				{2, 3, 1, 4, 2, 5, 1, 1, 2, 3, 4, 5, 6, 7},
				k2CoordinatedTriggerTape(gridX, orderedK),
			}
			cachedCount = len(tapes)
		}

		unionL1 := make([]bool, DefaultL1Slots)
		unionL2 := make([]bool, DefaultL2Slots)
		maxEntryL2 := 0
		maxHazards := 0
		fp64Fails := 0

		for i, tape := range tapes {
			var (
				out *EvalOutcome
				err error
			)
			if kernelKind == "k1" {
				out, err = EvalK1(ctx, w, k1Cfg, tape)
			} else {
				out, err = EvalK2(ctx, w, k2Cfg, tape)
			}
			if err != nil {
				t.Fatalf("replay[%d] (%s): %v", i, corpusDir, err)
			}
			for idx, c := range out.L1 {
				if c != 0 && idx < len(unionL1) {
					unionL1[idx] = true
				}
			}
			entryL2 := 0
			for idx, c := range out.L2 {
				if c != 0 && idx < len(unionL2) {
					unionL2[idx] = true
					entryL2++
				}
			}
			if entryL2 > maxEntryL2 {
				maxEntryL2 = entryL2
			}
			if len(out.Hazards) > maxHazards {
				maxHazards = len(out.Hazards)
			}
			if out.FP64Err != nil {
				fp64Fails++
			}
		}

		l1Distinct := 0
		for _, hit := range unionL1 {
			if hit {
				l1Distinct++
			}
		}
		l2Distinct := 0
		for _, hit := range unionL2 {
			if hit {
				l2Distinct++
			}
		}
		t.Logf("CORPUS_LADDER kernel=%s fixed=%v grid=%d k=%d cached=%d replayed=%d union_l1=%d union_l2=%d max_entry_l2=%d max_hazards=%d fp64_fails=%d dir=%q",
			kernelKind, fixed, gridX, orderedK, cachedCount, len(tapes), l1Distinct, l2Distinct, maxEntryL2, maxHazards, fp64Fails, corpusDir)

		if corpusDir == "" && l2Distinct == 0 {
			t.Fatal("built-in offline replay produced 0 distinct L2 counters")
		}
	}
}

// TestReplayFailingTape100 verifies 100/100 deterministic replay of one or more
// failing Go fuzz corpus files (filepath.ListSeparator-delimited) specified via
// KERNELFUZZ_REPLAY_FILE (with optional KERNELFUZZ_CORPUS_KERNEL=k1|k2|k4|s1,
// KERNELFUZZ_K2_GRIDX, KERNELFUZZ_K2_ORDEREDK, KERNELFUZZ_FROZEN_CLOCK).
// When KERNELFUZZ_REPLAY_FILE is unset, verifies 100/100 replay of the built-in
// K2 trigger tape.
func TestReplayFailingTape100(t *testing.T) {
	t.Parallel()
	replaySpec := strings.TrimSpace(os.Getenv("KERNELFUZZ_REPLAY_FILE"))
	kernelKind := strings.ToLower(strings.TrimSpace(os.Getenv("KERNELFUZZ_CORPUS_KERNEL")))
	if kernelKind == "" {
		kernelKind = "k2"
	}
	gridX := envInt("KERNELFUZZ_K2_GRIDX", 12)
	orderedK := envInt("KERNELFUZZ_K2_ORDEREDK", gridX-2)
	if orderedK >= gridX {
		orderedK = gridX - 1
	}

	var (
		w    *hostemu.DetWorker
		eval func(context.Context, []byte) (*EvalOutcome, error)
	)
	switch kernelKind {
	case "k1":
		w = compileOrSkipExt(t, K1DetKernel(false, DefaultL2Slots, true))
		cfg := K1Config{GridX: 8, BlockX: 1, PerBlock: 4, Eps: 1e-6}
		eval = func(ctx context.Context, b []byte) (*EvalOutcome, error) { return EvalK1(ctx, w, cfg, b) }
	case "k2":
		w = compileOrSkipExt(t, K2DetKernel(false, DefaultL2Slots, true))
		cfg := K2Config{GridX: gridX, BlockX: 1, OrderedK: orderedK, PerBlock: 4, Eps: 1e-6}
		eval = func(ctx context.Context, b []byte) (*EvalOutcome, error) { return EvalK2(ctx, w, cfg, b) }
	case "k4":
		w = compileOrSkipExt(t, K4DetKernel(false, false, DefaultL2Slots, true))
		eval = func(ctx context.Context, b []byte) (*EvalOutcome, error) { return EvalK4(ctx, w, b) }
	case "s1":
		w = compileOrSkipExt(t, S1DetKernel(false, DefaultL2Slots, true))
		cfg := S1Config{HalfN: 16, BudgetNS: 1_000_000_000, FrozenClock: envBool("KERNELFUZZ_FROZEN_CLOCK")}
		eval = func(ctx context.Context, b []byte) (*EvalOutcome, error) { return EvalTimeoutFallback(ctx, w, cfg, b) }
	default:
		t.Fatalf("unknown KERNELFUZZ_CORPUS_KERNEL %q", kernelKind)
	}

	var files []string
	if replaySpec == "" {
		files = []string{""}
	} else {
		files = filepath.SplitList(replaySpec)
	}

	ctx := context.Background()
	for _, replayFile := range files {
		var tape []byte
		if replayFile != "" {
			raw, err := os.ReadFile(replayFile)
			if err != nil {
				t.Fatalf("ReadFile(%s): %v", replayFile, err)
			}
			b, ok := parseGoFuzzCorpusBytes(raw)
			if !ok {
				t.Fatalf("%s: not a go fuzz []byte corpus file", replayFile)
			}
			tape = b
		} else {
			tape = k2CoordinatedTriggerTape(gridX, orderedK)
		}

		first, err := eval(ctx, tape)
		if err != nil {
			t.Fatalf("first eval (%s): %v", replayFile, err)
		}
		if first.FP64Err == nil {
			t.Fatalf("expected FP64 failure on %q (kernel=%s), got nil", replayFile, kernelKind)
		}
		for i := 1; i < 100; i++ {
			rep, err := eval(ctx, tape)
			if err != nil {
				t.Fatalf("replay %d (%s): %v", i, replayFile, err)
			}
			if rep.FP64Err == nil || rep.FP64Err.Error() != first.FP64Err.Error() || rep.ScheduleHash != first.ScheduleHash {
				t.Fatalf("replay %d (%s) diverged: err=%v hash=%#x, want err=%v hash=%#x",
					i, replayFile, rep.FP64Err, rep.ScheduleHash, first.FP64Err, first.ScheduleHash)
			}
		}
		t.Logf("REPLAY_100_OK kernel=%s file=%q tape_len=%d hash=%#x hazards=%d err=%q",
			kernelKind, replayFile, len(tape), first.ScheduleHash, len(first.Hazards), first.FP64Err.Error())
	}
}
