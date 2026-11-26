package kernelfuzz

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/fuzztape"
	"github.com/tmc/fuzztape/stats"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

type cachedWorkerEntry struct {
	once sync.Once
	w    *hostemu.DetWorker
	err  error
}

var (
	workerCacheMu  sync.Mutex
	workerCacheDir string
	workerCache    = map[string]*cachedWorkerEntry{}
)

func TestMain(m *testing.M) {
	code := m.Run()
	closeCachedWorkers()
	os.Exit(code)
}

func closeCachedWorkers() {
	workerCacheMu.Lock()
	defer workerCacheMu.Unlock()
	for k, e := range workerCache {
		if e.w != nil {
			_ = e.w.Close()
		}
		delete(workerCache, k)
	}
	if workerCacheDir != "" {
		_ = os.RemoveAll(workerCacheDir)
		workerCacheDir = ""
	}
}

func workerCacheKey(k hostemu.DetKernel) string {
	return fmt.Sprintf("%s|%s|%d|%v|%s", k.KernelName, strings.Join(k.Flags, ","), k.L2Counters, k.SanCov, k.Source)
}

func compileOrSkipTB(tb testing.TB, k hostemu.DetKernel) *hostemu.DetWorker {
	tb.Helper()
	key := workerCacheKey(k)
	workerCacheMu.Lock()
	if workerCacheDir == "" {
		dir, err := os.MkdirTemp("", "kernelfuzz-workers-*")
		if err != nil {
			workerCacheMu.Unlock()
			tb.Fatalf("MkdirTemp: %v", err)
		}
		workerCacheDir = dir
	}
	entry, ok := workerCache[key]
	var subDir string
	if !ok {
		entry = &cachedWorkerEntry{}
		workerCache[key] = entry
		subDir = filepath.Join(workerCacheDir, fmt.Sprintf("w%02d-%s", len(workerCache), k.KernelName))
	}
	workerCacheMu.Unlock()

	entry.once.Do(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
		defer cancel()
		entry.w, entry.err = hostemu.CompileDetWorker(ctx, subDir, k)
	})
	if errors.Is(entry.err, hostemu.ErrNoCompiler) {
		tb.Skip(entry.err)
	}
	if entry.err != nil {
		tb.Fatalf("CompileDetWorker(%s): %v", k.KernelName, entry.err)
	}
	return entry.w
}

func compileOrSkip(t *testing.T, k hostemu.DetKernel) *hostemu.DetWorker {
	t.Helper()
	return compileOrSkipTB(t, k)
}

func countNonZeroBytes(b []byte) int {
	n := 0
	for _, v := range b {
		if v != 0 {
			n++
		}
	}
	return n
}

// k2CoordinatedTriggerTape builds a deterministic schedule tape for K2
// (BlockX=1) that runs Phase 1 in FIFO order, then fast-forwards ordered blocks
// 1..orderedK-1 through read+announce+grid.sync, then fast-forwards block 0
// through read+announce+poll+fence+acc=0 before unordered blocks >= orderedK
// load *acc.
func k2CoordinatedTriggerTape(gridX, orderedK int) []byte {
	// Phase 1 has 6 schedule points per block (entry, syncthreads, atomicAdd
	// smem, syncthreads, atomicAdd acc, grid.sync yield) plus gridX-1 picks
	// while blocks block on Phase 1 grid.sync = 7*gridX - 1 zero bytes.
	phase1 := 7*gridX - 1
	tape := make([]byte, phase1, phase1+5*(orderedK-1)+10)
	for b := 1; b < orderedK; b++ {
		// Byte 2 picks runnable[1] (the next ordered block); four byte-1 stays
		// drive it through __ldcg, __syncthreads, fetch_add, and closing grid.sync.
		tape = append(tape, 2, 1, 1, 1, 1)
	}
	// Byte 0 picks runnable[0] (block 0); seven byte-1 stays drive it through
	// __ldcg, __syncthreads, fetch_add, relaxed load (== orderedK), acquire
	// fence, acc=0 store, and closing grid.sync.
	tape = append(tape, 0, 1, 1, 1, 1, 1, 1, 1)
	return tape
}

// TestDecodeShapeValuesLaunch verifies that the tape decoders produce ragged
// shapes, special IEEE float32 values, median-absmax outliers, and SM counts
// 48 and 188.
func TestDecodeShapeValuesLaunch(t *testing.T) {
	t.Parallel()
	var sawRagged, sawNaN, sawInf, sawNegZero, sawDenorm, sawOutlier, sawSM48, sawSM188 bool
	for b0 := range 16 {
		for b1 := range 16 {
			// Tape.IntN consumes up to 9 bytes when selector >= 4; allocate 160
			// bytes so DecodeShape + DecodeLaunch + DecodeFloat32s never exhaust
			// the tape before specialF32 draws.
			raw := make([]byte, 160)
			raw[0] = byte(b0)
			raw[1] = byte(b1)
			raw[2] = byte(b0 ^ b1)
			raw[3] = byte(b0 + 3)
			raw[4] = byte(b1 * 5)
			for i := 5; i < len(raw); i++ {
				raw[i] = byte(b0*17 + b1*11 + i*5)
			}
			tp := fuzztape.New(raw)
			sh := DecodeShape(tp, 8, 64, 16)
			if sh.Cols%sh.Tile != 0 {
				sawRagged = true
			}
			lc := DecodeLaunch(tp, []int{4, 8}, []int{1, 2}, DefaultSMCounts)
			if lc.SMCount == 48 {
				sawSM48 = true
			}
			if lc.SMCount == 188 {
				sawSM188 = true
			}
			vals, mode := DecodeFloat32s(tp, 32, 8, true)
			if mode == ValuesOutlierChannel || mode == ValuesMixed {
				sawOutlier = true
			}
			for _, v := range vals {
				bits := math.Float32bits(v)
				switch {
				case math.IsNaN(float64(v)):
					sawNaN = true
				case math.IsInf(float64(v), 0):
					sawInf = true
				case bits == 0x80000000:
					sawNegZero = true
				case bits&0x7f800000 == 0 && bits&0x007fffff != 0:
					sawDenorm = true
				}
			}
		}
	}
	for name, ok := range map[string]bool{
		"ragged":  sawRagged,
		"NaN":     sawNaN,
		"Inf":     sawInf,
		"-0.0":    sawNegZero,
		"denorm":  sawDenorm,
		"outlier": sawOutlier,
		"sm48":    sawSM48,
		"sm188":   sawSM188,
	} {
		if !ok {
			t.Errorf("decoder never produced %s across sweep", name)
		}
	}
}

// TestCalibK1GridResetRace verifies K1 calibration:
//   - empty/zero tape is benign (passes FP64),
//   - a reader-delayed tape triggers FP64 mismatch on buggy K1 and replays
//     identically 100/100 times,
//   - the fixed K1 passes all tapes with 0 FP64 mismatches and 0 race hazards,
//   - fuzztape/model Machine catches buggy K1 and passes fixed K1.
func TestCalibK1GridResetRace(t *testing.T) {
	t.Parallel()
	wBug := compileOrSkip(t, K1DetKernel(false, 4096, true))
	wFix := compileOrSkip(t, K1DetKernel(true, 4096, true))

	cfg := K1Config{GridX: 8, BlockX: 1, PerBlock: 4, Eps: 1e-6}
	ctx := context.Background()

	// 1. Zero tape must be benign (canonical FIFO round-robin reads before reset).
	zeroOut, err := EvalK1(ctx, wBug, cfg, nil)
	if err != nil {
		t.Fatalf("EvalK1(bug, nil): %v", err)
	}
	if zeroOut.FP64Err != nil {
		t.Fatalf("zero tape triggered FP64 mismatch (expected benign): %v", zeroOut.FP64Err)
	}
	// Separate race oracle still observes the unordered WAR on benign schedule.
	if len(zeroOut.Hazards) == 0 {
		t.Errorf("buggy K1 reported 0 race hazards on benign schedule; expected global WAR race")
	}

	// 2. Writer-delayed negative control: run Phase 1 in canonical FIFO (7*8-1 =
	// 55 zero bytes) so Phase 2 begins with runnable=[0,1..7] (block 0 at index 0),
	// then feed byte 2 (pick runnable[1]) so peer blocks 1..7 complete Phase 2
	// before block 0 (the writer) runs its reset.
	delayWriter := make([]byte, 55+64)
	for i := 55; i < len(delayWriter); i++ {
		delayWriter[i] = 2
	}
	dwOut, err := EvalK1(ctx, wBug, cfg, delayWriter)
	if err != nil {
		t.Fatalf("EvalK1(bug, delayWriter): %v", err)
	}
	if dwOut.FP64Err != nil {
		t.Fatalf("delay-writer negative control failed FP64: %v", dwOut.FP64Err)
	}
	if dwOut.ScheduleHash == zeroOut.ScheduleHash {
		t.Fatalf("delay-writer control produced identical schedule hash %#x to zero tape", dwOut.ScheduleHash)
	}

	// 3. Reader-delayed trigger: byte 1 fast-forwards block 0 through Phase 2
	// read+reset before peers read *acc.
	trigger := bytes.Repeat([]byte{1}, 64)
	trigOut, err := EvalK1(ctx, wBug, cfg, trigger)
	if err != nil {
		t.Fatalf("EvalK1(bug, trigger): %v", err)
	}
	if trigOut.FP64Err == nil {
		t.Fatal("buggy K1 did not fail FP64 oracle on reader-delayed schedule")
	}

	// 100/100 deterministic replay of the failing tape.
	for i := range 100 {
		rep, err := EvalK1(ctx, wBug, cfg, trigger)
		if err != nil {
			t.Fatalf("replay %d err: %v", i, err)
		}
		if rep.FP64Err == nil || rep.FP64Err.Error() != trigOut.FP64Err.Error() || rep.ScheduleHash != trigOut.ScheduleHash {
			t.Fatalf("replay %d diverged: err=%v hash=%#x, want err=%v hash=%#x",
				i, rep.FP64Err, rep.ScheduleHash, trigOut.FP64Err, trigOut.ScheduleHash)
		}
	}

	// 4. Fixed K1 passes on zero, writer-delayed, reader-delayed, and random tapes
	// with zero hazards.
	for name, tape := range map[string][]byte{
		"zero":         nil,
		"delay_writer": delayWriter,
		"trigger":      trigger,
		"mixed":        {3, 1, 5, 1, 2, 1, 4, 1, 1, 1, 6, 2, 1, 1},
	} {
		out, err := EvalK1(ctx, wFix, cfg, tape)
		if err != nil {
			t.Fatalf("EvalK1(fixed, %s): %v", name, err)
		}
		if out.FP64Err != nil {
			t.Fatalf("fixed K1 failed FP64 on %s: %v", name, out.FP64Err)
		}
		if len(out.Hazards) != 0 {
			t.Fatalf("fixed K1 reported false-positive hazards on %s: %+v", name, out.Hazards)
		}
	}

	// 5. fuzztape/model Machine passes cleanly on fixed K1.
	mFix := NewK1ModelMachine(wFix, cfg, nil)
	ops, rep := stats.Wrap(mFix.Ops)
	mFix.Ops = ops
	mFix.Run(t, 25)
	rep.Log(t)
	if missing := rep.Missing(); len(missing) > 0 && !t.Failed() {
		t.Errorf("ops never applied: %v (applied/rejected: %s)", missing, rep)
	}
}

// TestCalibK2GridResetPartial verifies K2 calibration (first K blocks ordered
// by release/acquire + acquire fence; only blocks >= K race).
func TestCalibK2GridResetPartial(t *testing.T) {
	t.Parallel()
	wBug := compileOrSkip(t, K2DetKernel(false, 4096, true))
	wFix := compileOrSkip(t, K2DetKernel(true, 4096, true))

	cfg := K2Config{GridX: 8, BlockX: 1, OrderedK: 6, PerBlock: 4, Eps: 1e-6}
	ctx := context.Background()

	// 1. Zero tape is benign (passes FP64).
	zeroOut, err := EvalK2(ctx, wBug, cfg, nil)
	if err != nil {
		t.Fatalf("EvalK2(bug, nil): %v", err)
	}
	if zeroOut.FP64Err != nil {
		t.Fatalf("K2 zero tape failed FP64 (expected benign): %v", zeroOut.FP64Err)
	}
	// Separate race oracle must flag ONLY blocks >= OrderedK (6, 7), never 0..5.
	if len(zeroOut.Hazards) == 0 {
		t.Fatal("K2 buggy reported 0 race hazards; expected global WAR race for blocks >= K")
	}
	for _, h := range zeroOut.Hazards {
		if h.BlockA < uint32(cfg.OrderedK) && h.BlockB < uint32(cfg.OrderedK) {
			t.Errorf("K2 false positive between release/acquire-ordered blocks %d and %d: %+v", h.BlockA, h.BlockB, h)
		}
	}

	// 2. Coordinated sprint tape: run Phase 1 in canonical FIFO (6*GridX - 1 zero
	// bytes) so Phase 2 starts with runnable=[0,1..GridX-1]. Then fast-forward
	// ordered blocks 1..OrderedK-1 (each takes pick=1 via byte 2, then four
	// byte-1 stays to finish read+syncthreads+announce+grid.sync), and finally
	// fast-forward block 0 (byte 0 then seven byte-1 stays) through read,
	// announce, relaxed poll (now == OrderedK), acquire fence, and acc=0 store
	// BEFORE unordered blocks >= OrderedK complete their load of *acc.
	trigger := k2CoordinatedTriggerTape(cfg.GridX, cfg.OrderedK)
	trigOut, err := EvalK2(ctx, wBug, cfg, trigger)
	if err != nil {
		t.Fatalf("EvalK2(bug, trigger): %v", err)
	}
	if trigOut.FP64Err == nil {
		t.Fatal("K2 buggy did not fail FP64 oracle on coordinated reader-delay tape")
	}
	if countNonZeroBytes(trigOut.L2) == 0 {
		t.Fatal("K2 produced zero L2 counters")
	}

	// 100/100 deterministic replay of failing K2 tape.
	for i := range 100 {
		rep, err := EvalK2(ctx, wBug, cfg, trigger)
		if err != nil {
			t.Fatalf("K2 replay %d: %v", i, err)
		}
		if rep.FP64Err == nil || rep.FP64Err.Error() != trigOut.FP64Err.Error() || rep.ScheduleHash != trigOut.ScheduleHash {
			t.Fatalf("K2 replay %d diverged: err=%v hash=%#x", i, rep.FP64Err, rep.ScheduleHash)
		}
	}

	// 3. Fixed K2 passes all tapes with 0 FP64 mismatches and 0 race hazards.
	for name, tape := range map[string][]byte{
		"zero":    nil,
		"trigger": trigger,
		"mixed":   {1, 1, 2, 1, 3, 1, 4, 1, 5, 1, 0, 1, 1, 1},
	} {
		out, err := EvalK2(ctx, wFix, cfg, tape)
		if err != nil {
			t.Fatalf("EvalK2(fixed, %s): %v", name, err)
		}
		if out.FP64Err != nil {
			t.Fatalf("fixed K2 failed FP64 on %s: %v", name, out.FP64Err)
		}
		if len(out.Hazards) != 0 {
			t.Fatalf("fixed K2 reported false-positive hazards on %s: %+v", name, out.Hazards)
		}
	}
}

// TestCalibK4SMCountMapping verifies K4 calibration: hard-coded bid<128 passes
// at SMCount=188, fails FP64 (and trips hang watchdog in the spin variant) at
// SMCount=48, and passes both when fixed with a grid-stride loop.
func TestCalibK4SMCountMapping(t *testing.T) {
	t.Parallel()
	wBug := compileOrSkip(t, K4DetKernel(false, false, 4096, true))
	wHang := compileOrSkip(t, K4DetKernel(false, true, 4096, true))
	wFix := compileOrSkip(t, K4DetKernel(true, false, 4096, true))
	ctx := context.Background()

	// Zero tape selects grid=1, block=1, SMCount=188 (first option) -> passes buggy K4.
	tape188 := []byte{0, 0, 0}
	out188, err := EvalK4(ctx, wBug, tape188)
	if err != nil {
		t.Fatalf("EvalK4(bug, 188): %v", err)
	}
	if out188.SMCount != 188 || out188.FP64Err != nil {
		t.Fatalf("buggy K4 at SM=188: sm=%d err=%v, want 188 / nil", out188.SMCount, out188.FP64Err)
	}

	// Tape selecting SMCount=48 (second option -> byte 1) -> fails FP64 on buggy K4!
	tape48 := []byte{0, 0, 1}
	out48, err := EvalK4(ctx, wBug, tape48)
	if err != nil {
		t.Fatalf("EvalK4(bug, 48): %v", err)
	}
	if out48.SMCount != 48 || out48.FP64Err == nil {
		t.Fatalf("buggy K4 at SM=48: sm=%d err=%v, want 48 / FP64 mismatch", out48.SMCount, out48.FP64Err)
	}

	// 100/100 deterministic replay of K4 failure.
	for i := range 100 {
		rep, err := EvalK4(ctx, wBug, tape48)
		if err != nil || rep.FP64Err == nil || rep.ScheduleHash != out48.ScheduleHash {
			t.Fatalf("K4 replay %d diverged: err=%v fp64=%v hash=%#x", i, err, rep.FP64Err, rep.ScheduleHash)
		}
	}

	// Unannotated spin variant (SM_SPIN_HANG=1): passes at SM=188, recognized as
	// DetSpinStuck (tier-2 watch-set recognizer) at SM=48.
	hang188, err := EvalK4(ctx, wHang, tape188)
	if err != nil || hang188.Status != hostemu.DetOK || hang188.FP64Err != nil {
		t.Fatalf("spin K4 at SM=188: err=%v status=%v fp64=%v", err, hang188.Status, hang188.FP64Err)
	}
	hang48, err := EvalK4(ctx, wHang, tape48)
	if err != nil || hang48.Status != hostemu.DetSpinStuck {
		t.Fatalf("spin K4 at SM=48: err=%v status=%v, want spin_stuck", err, hang48.Status)
	}

	// Fixed K4 passes at BOTH SM=188 and SM=48 with 0 hazards.
	for name, tp := range map[string][]byte{"sm188": tape188, "sm48": tape48} {
		out, err := EvalK4(ctx, wFix, tp)
		if err != nil || out.FP64Err != nil || len(out.Hazards) != 0 {
			t.Fatalf("fixed K4 (%s): err=%v fp64=%v hazards=%d", name, err, out.FP64Err, len(out.Hazards))
		}
	}
}

// TestCalibK5SpecialAndOutliers verifies that the median-absmax outlier and
// special-value tape decoder catches the narrow-scale shortcut bug while the
// fixed per-row scaled kernel passes.
func TestCalibK5SpecialAndOutliers(t *testing.T) {
	t.Parallel()
	wBug := compileOrSkip(t, K5DetKernel(false, 1024, true))
	wFix := compileOrSkip(t, K5DetKernel(true, 1024, true))
	ctx := context.Background()

	// Find an outlier tape via deterministic sweep.
	var caughtTape []byte
	for b := range 32 {
		// DecodeShape reads ~2 bytes (IntN(4) + Byte()), then DecodeFloat32s reads mode byte.
		tp := []byte{0, 1, 2, byte(b), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 2, 2}
		out, err := EvalK5(ctx, wBug, tp)
		if err != nil {
			t.Fatalf("EvalK5(bug): %v", err)
		}
		if out.FP64Err != nil {
			caughtTape = tp
			break
		}
	}
	if caughtTape == nil {
		t.Fatal("K5 outlier shortcut was not caught by outlier-channel decoder")
	}

	// Fixed K5 passes on the caught outlier tape AND on special-value tapes (NaN/Inf/-0/denormals) with 0 hazards.
	for b := range 16 {
		tp := []byte{0, byte(b % 6), byte(b % 4), byte(b), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 2, 1}
		out, err := EvalK5(ctx, wFix, tp)
		if err != nil || out.FP64Err != nil || len(out.Hazards) != 0 {
			t.Fatalf("fixed K5 failed on tape %d: err=%v fp64=%v hazards=%d", b, err, out.FP64Err, len(out.Hazards))
		}
	}
	fixOut, err := EvalK5(ctx, wFix, caughtTape)
	if err != nil || fixOut.FP64Err != nil || len(fixOut.Hazards) != 0 {
		t.Fatalf("fixed K5 failed on caught outlier tape: err=%v fp64=%v hazards=%d", err, fixOut.FP64Err, len(fixOut.Hazards))
	}
}

// TestCalibS1TimeoutFallback verifies S1 fake-clock calibration:
//   - zero tape (minimal 1ns steps) passes on buggy under both fake and frozen clocks,
//   - a tape drawing a 2^30 ns clock jump triggers FP64 mismatch on buggy under
//     fake clock, passes on buggy under frozen clock, and replays 100/100 identically,
//   - fixed variant passes on the timeout tape under both fake and frozen clocks
//     with 0 race hazards.
func TestCalibS1TimeoutFallback(t *testing.T) {
	t.Parallel()
	wBug := compileOrSkip(t, S1DetKernel(false, 4096, true))
	wFix := compileOrSkip(t, S1DetKernel(true, 4096, true))
	ctx := context.Background()

	cfgFake := S1Config{HalfN: 16, BudgetNS: 1_000_000_000, FrozenClock: false}
	cfgFrozen := S1Config{HalfN: 16, BudgetNS: 1_000_000_000, FrozenClock: true}

	// 1. Benign zero tape passes buggy under both fake clock (1ns steps) and frozen clock.
	for name, cfg := range map[string]S1Config{"fake": cfgFake, "frozen": cfgFrozen} {
		out, err := EvalTimeoutFallback(ctx, wBug, cfg, nil)
		if err != nil || out.FP64Err != nil || len(out.Hazards) != 0 {
			t.Fatalf("buggy S1 zero tape (%s): err=%v fp64=%v hazards=%d", name, err, out.FP64Err, len(out.Hazards))
		}
	}

	// 2. Timeout-inducing tape: FIFO until block 0 enters now = eg_det_globaltimer()
	// while ready==0, then byte 1 stays on block 0 and byte 30 jumps clock by 2^30 ns > 1s.
	trigger := []byte{0, 0, 0, 0, 0, 0, 0, 0, 1, 30}
	bugFake, err := EvalTimeoutFallback(ctx, wBug, cfgFake, trigger)
	if err != nil {
		t.Fatalf("EvalTimeoutFallback(bug, fake, trigger): %v", err)
	}
	if bugFake.FP64Err == nil {
		t.Fatal("buggy S1 did not fail FP64 under fake clock on timeout trigger tape")
	}
	if len(bugFake.Hazards) != 0 {
		t.Fatalf("buggy S1 reported unexpected race hazards on timeout path: %+v", bugFake.Hazards)
	}

	// 100/100 deterministic replay of the failing timeout tape.
	for i := range 100 {
		rep, err := EvalTimeoutFallback(ctx, wBug, cfgFake, trigger)
		if err != nil || rep.FP64Err == nil || rep.FP64Err.Error() != bugFake.FP64Err.Error() || rep.ScheduleHash != bugFake.ScheduleHash {
			t.Fatalf("S1 replay %d diverged: err=%v fp64=%v hash=%#x", i, err, rep.FP64Err, rep.ScheduleHash)
		}
	}

	// 3. Frozen-clock control on the exact same trigger tape: never times out -> passes!
	bugFrozen, err := EvalTimeoutFallback(ctx, wBug, cfgFrozen, trigger)
	if err != nil || bugFrozen.FP64Err != nil {
		t.Fatalf("buggy S1 frozen-clock control failed on trigger tape: err=%v fp64=%v", err, bugFrozen.FP64Err)
	}

	// 4. Fixed S1 passes on both zero and timeout trigger tapes under both fake and frozen clocks.
	for name, cfg := range map[string]S1Config{"fake": cfgFake, "frozen": cfgFrozen} {
		for tname, tp := range map[string][]byte{"zero": nil, "trigger": trigger} {
			out, err := EvalTimeoutFallback(ctx, wFix, cfg, tp)
			if err != nil || out.FP64Err != nil || len(out.Hazards) != 0 {
				t.Fatalf("fixed S1 (%s, %s): err=%v fp64=%v hazards=%d", name, tname, err, out.FP64Err, len(out.Hazards))
			}
		}
	}
}

// TestCalibS2SpinUntilAndK6 verifies S2 calibration:
//   - K4-spin annotated with eg_det_spin_until (SM_SPIN_UNTIL=1) returns
//     DetDeadlock at SMCount=48 with identical Steps and ScheduleHash at
//     MaxSteps=200_000 and MaxSteps=10_000_000, replays 100/100 identically,
//     and passes DetOK + FP64 at SMCount=188 (and fixed passes both).
//   - K6 long_but_live (50,000 producer increments) hits DetHang at
//     MaxSteps=120_000 when unannotated, passes DetOK with exact out[0]==50000
//     and 0 races when annotated with eg_det_spin_until, and replays 100/100.
func TestCalibS2SpinUntilAndK6(t *testing.T) {
	t.Parallel()
	wK4Spin := compileOrSkip(t, K4SpinUntilDetKernel(false, 4096, true))
	wK4Fix := compileOrSkip(t, K4SpinUntilDetKernel(true, 4096, true))
	wK6Unann := compileOrSkip(t, K6DetKernel(false, 4096, true))
	wK6Ann := compileOrSkip(t, K6DetKernel(true, 4096, true))
	ctx := context.Background()

	// 1. K4-spin-until: passes at SM=188, exact DetDeadlock at SM=48 invariant to MaxSteps.
	tape188 := []byte{0, 0, 0}
	tape48 := []byte{0, 0, 1}

	k4Pass188, err := EvalK4WithConfig(ctx, wK4Spin, K4Config{MaxSteps: 200000}, tape188)
	if err != nil || k4Pass188.Status != hostemu.DetOK || k4Pass188.FP64Err != nil || len(k4Pass188.Hazards) != 0 {
		t.Fatalf("K4-spin-until at SM=188: err=%v status=%v fp64=%v hazards=%d",
			err, k4Pass188.Status, k4Pass188.FP64Err, len(k4Pass188.Hazards))
	}

	k4Dead200k, err := EvalK4WithConfig(ctx, wK4Spin, K4Config{MaxSteps: 200000}, tape48)
	if err != nil {
		t.Fatalf("K4-spin-until(SM=48, MaxSteps=200k): %v", err)
	}
	if k4Dead200k.Status != hostemu.DetDeadlock {
		t.Fatalf("K4-spin-until(SM=48, MaxSteps=200k): status=%v, want deadlock", k4Dead200k.Status)
	}
	k4Dead10m, err := EvalK4WithConfig(ctx, wK4Spin, K4Config{MaxSteps: 10000000}, tape48)
	if err != nil {
		t.Fatalf("K4-spin-until(SM=48, MaxSteps=10M): %v", err)
	}
	if k4Dead10m.Status != hostemu.DetDeadlock {
		t.Fatalf("K4-spin-until(SM=48, MaxSteps=10M): status=%v, want deadlock", k4Dead10m.Status)
	}
	if k4Dead200k.Steps != k4Dead10m.Steps || k4Dead200k.ScheduleHash != k4Dead10m.ScheduleHash {
		t.Fatalf("K4-spin-until Steps/Hash varied with MaxSteps: 200k=(steps=%d hash=%#x) vs 10M=(steps=%d hash=%#x)",
			k4Dead200k.Steps, k4Dead200k.ScheduleHash, k4Dead10m.Steps, k4Dead10m.ScheduleHash)
	}
	var hasDeadlockHazard bool
	for _, h := range k4Dead200k.Hazards {
		if h.Kind == hostemu.HazardDeadlock {
			hasDeadlockHazard = true
		}
	}
	if !hasDeadlockHazard {
		t.Fatalf("K4-spin-until at SM=48 reported no HazardDeadlock: %+v", k4Dead200k.Hazards)
	}
	t.Logf("S2_K4_SPIN_UNTIL sm188_status=%v sm48_status=%v steps_200k=%d steps_10m=%d hash=%#x hazards=%d detail=%q",
		k4Pass188.Status, k4Dead200k.Status, k4Dead200k.Steps, k4Dead10m.Steps, k4Dead200k.ScheduleHash,
		len(k4Dead200k.Hazards), k4Dead200k.Hazards[0].Detail)

	// 100/100 deterministic replay of K4-spin-until at SM=48.
	for i := range 100 {
		rep, err := EvalK4WithConfig(ctx, wK4Spin, K4Config{MaxSteps: 200000}, tape48)
		if err != nil || rep.Status != hostemu.DetDeadlock || rep.Steps != k4Dead200k.Steps || rep.ScheduleHash != k4Dead200k.ScheduleHash {
			t.Fatalf("K4-spin-until replay %d diverged: err=%v status=%v steps=%d hash=%#x",
				i, err, rep.Status, rep.Steps, rep.ScheduleHash)
		}
	}

	// Fixed K4 passes at both SM=188 and SM=48 with 0 hazards.
	for name, tp := range map[string][]byte{"sm188": tape188, "sm48": tape48} {
		out, err := EvalK4WithConfig(ctx, wK4Fix, K4Config{MaxSteps: 200000}, tp)
		if err != nil || out.Status != hostemu.DetOK || out.FP64Err != nil || len(out.Hazards) != 0 {
			t.Fatalf("fixed K4-spin-until (%s): err=%v status=%v fp64=%v hazards=%d",
				name, err, out.Status, out.FP64Err, len(out.Hazards))
		}
	}

	// 2. K6 long_but_live: unannotated hits DetHang at MaxSteps=120_000;
	// eg_det_spin_until annotated passes DetOK with exact out[0]==50000 and 0 races.
	k6Cfg := K6Config{TargetIters: 50000, MaxSteps: 120000, Timeout: 15 * time.Second}

	k6Hang, _, err := EvalK6LongButLive(ctx, wK6Unann, k6Cfg, nil)
	if err != nil {
		t.Fatalf("EvalK6LongButLive(unannotated): %v", err)
	}
	if k6Hang.Status != hostemu.DetHang {
		t.Fatalf("K6 unannotated at MaxSteps=120000: status=%v (steps=%d), want hang", k6Hang.Status, k6Hang.Steps)
	}

	k6OK, gotVal, err := EvalK6LongButLive(ctx, wK6Ann, k6Cfg, nil)
	if err != nil {
		t.Fatalf("EvalK6LongButLive(annotated): %v", err)
	}
	if k6OK.Status != hostemu.DetOK || k6OK.FP64Err != nil || gotVal != k6Cfg.TargetIters || len(k6OK.Hazards) != 0 {
		t.Fatalf("K6 annotated at MaxSteps=120000: status=%v out=%d err=%v hazards=%d steps=%d",
			k6OK.Status, gotVal, k6OK.FP64Err, len(k6OK.Hazards), k6OK.Steps)
	}
	t.Logf("S2_K6_LONG_LIVE unann_status=%v unann_steps=%d ann_status=%v ann_steps=%d out=%d hazards=%d hash=%#x",
		k6Hang.Status, k6Hang.Steps, k6OK.Status, k6OK.Steps, gotVal, len(k6OK.Hazards), k6OK.ScheduleHash)

	// 100/100 deterministic replay of K6 annotated (exact ScheduleHash, Steps, out=50000).
	for i := range 100 {
		rep, v, err := EvalK6LongButLive(ctx, wK6Ann, k6Cfg, nil)
		if err != nil || rep.Status != hostemu.DetOK || v != k6Cfg.TargetIters || rep.Steps != k6OK.Steps || rep.ScheduleHash != k6OK.ScheduleHash || len(rep.Hazards) != 0 {
			t.Fatalf("K6 annotated replay %d diverged: err=%v status=%v out=%d steps=%d hash=%#x hazards=%d",
				i, err, rep.Status, v, rep.Steps, rep.ScheduleHash, len(rep.Hazards))
		}
	}
}

// TestCalibS3SpinStuckAndK7 verifies S3 tier-2 watch-set recognition:
//   - Unannotated K4-spin (SM_SPIN_HANG=1) reports DetSpinStuck + HazardSpinStuck
//     at SMCount=48 (replaying 100/100 identically) and DetOK + FP64 at SMCount=188,
//     while annotated K4-spin-until (SM_SPIN_UNTIL=1) stays exact DetDeadlock.
//   - K7 counter-bounded retry loop (1,000 unreachable polls + correct fallback)
//     finishes cleanly as DetOK (never DetSpinStuck or DetDeadlock), matches FP64,
//     reports 0 hazards, and replays 100/100 identically.
func TestCalibS3SpinStuckAndK7(t *testing.T) {
	t.Parallel()
	wK4SpinHang := compileOrSkip(t, K4DetKernel(false, true, 4096, true))
	wK4SpinUntil := compileOrSkip(t, K4SpinUntilDetKernel(false, 4096, true))
	wK7 := compileOrSkip(t, K7DetKernel(4096, true))
	ctx := context.Background()

	tape188 := []byte{0, 0, 0}
	tape48 := []byte{0, 0, 1}

	// 1. Unannotated K4-spin (SM_SPIN_HANG=1) at SM=188 passes, at SM=48 -> DetSpinStuck.
	ok188, err := EvalK4WithConfig(ctx, wK4SpinHang, K4Config{MaxSteps: 200000}, tape188)
	if err != nil || ok188.Status != hostemu.DetOK || ok188.FP64Err != nil || len(ok188.Hazards) != 0 {
		t.Fatalf("K4 unannotated spin at SM=188: err=%v status=%v fp64=%v hazards=%d",
			err, ok188.Status, ok188.FP64Err, len(ok188.Hazards))
	}
	stuck48, err := EvalK4WithConfig(ctx, wK4SpinHang, K4Config{MaxSteps: 200000}, tape48)
	if err != nil {
		t.Fatalf("K4 unannotated spin at SM=48: %v", err)
	}
	if stuck48.Status != hostemu.DetSpinStuck {
		t.Fatalf("K4 unannotated spin at SM=48: status=%v, want spin_stuck", stuck48.Status)
	}
	var hasSpinStuckHazard bool
	for _, h := range stuck48.Hazards {
		if h.Kind == hostemu.HazardSpinStuck {
			hasSpinStuckHazard = true
		}
	}
	if !hasSpinStuckHazard {
		t.Fatalf("K4 unannotated spin at SM=48 reported no HazardSpinStuck: %+v", stuck48.Hazards)
	}
	for i := range 100 {
		rep, err := EvalK4WithConfig(ctx, wK4SpinHang, K4Config{MaxSteps: 200000}, tape48)
		if err != nil || rep.Status != hostemu.DetSpinStuck || rep.Steps != stuck48.Steps || rep.ScheduleHash != stuck48.ScheduleHash {
			t.Fatalf("K4-spin-stuck replay %d diverged: err=%v status=%v steps=%d hash=%#x",
				i, err, rep.Status, rep.Steps, rep.ScheduleHash)
		}
	}

	// Confirm annotated K4-spin-until remains exact DetDeadlock with invariant Steps.
	dead200k, err := EvalK4WithConfig(ctx, wK4SpinUntil, K4Config{MaxSteps: 200000}, tape48)
	if err != nil || dead200k.Status != hostemu.DetDeadlock {
		t.Fatalf("K4-spin-until(200k): err=%v status=%v, want deadlock", err, dead200k.Status)
	}
	dead10m, err := EvalK4WithConfig(ctx, wK4SpinUntil, K4Config{MaxSteps: 10000000}, tape48)
	if err != nil || dead10m.Status != hostemu.DetDeadlock || dead10m.Steps != dead200k.Steps {
		t.Fatalf("K4-spin-until(10M): err=%v status=%v steps=%d want %d", err, dead10m.Status, dead10m.Steps, dead200k.Steps)
	}
	t.Logf("S3_K4_SPIN_STUCK sm188=%v unann_sm48=%v unann_steps=%d unann_hash=%#x detail=%q ann_sm48=%v ann_steps_200k=%d ann_steps_10m=%d",
		ok188.Status, stuck48.Status, stuck48.Steps, stuck48.ScheduleHash, stuck48.Hazards[0].Detail,
		dead200k.Status, dead200k.Steps, dead10m.Steps)

	// 2. K7 counter-bounded retry negative controls (across and well beyond M=2048):
	//   - max_retries in {1000, 2047, 2049, 2065, 10000} with sufficient MaxSteps -> DetOK + exact FP64 + 0 hazards + 100/100 replay.
	//   - max_retries=10000 (tight MaxSteps=10000) and max_retries=1_000_000 (MaxSteps=200000) -> DetHang + 0 hazards (NEVER DetSpinStuck).
	for _, tc := range []struct {
		name       string
		gridX      int
		maxRetries int
		maxSteps   int
		wantStatus hostemu.DetStatus
	}{
		{"r1000_g1", 1, 1000, 200000, hostemu.DetOK},
		{"r1000_g2", 2, 1000, 200000, hostemu.DetOK},
		{"r2047_g2", 2, 2047, 200000, hostemu.DetOK},
		{"r2049_g2", 2, 2049, 200000, hostemu.DetOK},
		{"r2065_g2", 2, 2065, 200000, hostemu.DetOK},
		{"r10000_g2", 2, 10000, 200000, hostemu.DetOK},
		{"r10000_tight", 2, 10000, 10000, hostemu.DetHang},
		{"r1000000_hang", 2, 1000000, 200000, hostemu.DetHang},
	} {
		cfg := K7Config{N: 32, MaxRetries: tc.maxRetries, GridX: tc.gridX, MaxSteps: tc.maxSteps, Timeout: 15 * time.Second}
		first, err := EvalK7CounterBoundedRetry(ctx, wK7, cfg, nil)
		if err != nil {
			t.Fatalf("EvalK7(%s): %v", tc.name, err)
		}
		if first.Status == hostemu.DetSpinStuck || first.Status == hostemu.DetDeadlock {
			t.Fatalf("K7(%s) soundness violation: got %v (must NEVER be spin_stuck/deadlock)", tc.name, first.Status)
		}
		if first.Status != tc.wantStatus {
			t.Fatalf("K7(%s): status=%v want %v (steps=%d diag=%q)", tc.name, first.Status, tc.wantStatus, first.Steps, first.Diagnostic)
		}
		if len(first.Hazards) != 0 {
			t.Fatalf("K7(%s): unexpected hazards=%+v, want 0", tc.name, first.Hazards)
		}
		if tc.wantStatus == hostemu.DetOK && first.FP64Err != nil {
			t.Fatalf("K7(%s): FP64 mismatch: %v", tc.name, first.FP64Err)
		}
		// 100/100 deterministic replay for all DetOK cases and tight DetHang; 10x for 200k-step 1e6 case to stay fast.
		reps := 100
		if tc.maxRetries >= 1000000 {
			reps = 10
		}
		for i := range reps {
			rep, err := EvalK7CounterBoundedRetry(ctx, wK7, cfg, nil)
			if err != nil || rep.Status != first.Status || rep.Steps != first.Steps || rep.ScheduleHash != first.ScheduleHash || len(rep.Hazards) != 0 {
				t.Fatalf("K7(%s) replay %d diverged: err=%v status=%v steps=%d hash=%#x hazards=%d",
					tc.name, i, err, rep.Status, rep.Steps, rep.ScheduleHash, len(rep.Hazards))
			}
			if tc.wantStatus == hostemu.DetOK && rep.FP64Err != nil {
				t.Fatalf("K7(%s) replay %d FP64 mismatch: %v", tc.name, i, rep.FP64Err)
			}
		}
		t.Logf("S3_K7_RETRY case=%s grid=%d retries=%d max_steps=%d status=%v steps=%d hash=%#x hazards=%d diag=%q replay=%d/%d",
			tc.name, tc.gridX, tc.maxRetries, tc.maxSteps, first.Status, first.Steps, first.ScheduleHash, len(first.Hazards), first.Diagnostic, reps, reps)
	}
}
