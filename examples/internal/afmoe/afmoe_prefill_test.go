package afmoe

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// TestAfmoePromptForward checks that generateAfmoe, driven through
// afmoePromptForward, runs the prompt as one prefill call at its last
// position and every later position through forward.
func TestAfmoePromptForward(t *testing.T) {
	prompt := []int32{5, 6, 7}
	var prefills [][]int32
	var positions []int
	prefill := func(p []int32) (int32, error) {
		prefills = append(prefills, slices.Clone(p))
		return 40, nil
	}
	forward := func(token int32, pos int, sample bool) (int32, error) {
		if !sample {
			t.Errorf("decode position %d not sampled", pos)
		}
		positions = append(positions, pos)
		return token + 1, nil
	}
	ids, _, _, err := generateAfmoe(prompt, 3, 8, func() error { return nil }, afmoePromptForward(prompt, prefill, forward))
	if err != nil {
		t.Fatal(err)
	}
	if len(prefills) != 1 || !slices.Equal(prefills[0], prompt) || !slices.Equal(positions, []int{3, 4}) || !slices.Equal(ids, []int32{40, 41, 42}) {
		t.Fatalf("prefills=%v decode positions=%v ids=%v", prefills, positions, ids)
	}

	failure := errors.New("prefill failed")
	f := afmoePromptForward(prompt, func([]int32) (int32, error) { return 0, failure }, forward)
	for _, tt := range []struct {
		name   string
		token  int32
		pos    int
		sample bool
		want   string
	}{
		{"deferred", 5, 0, false, ""},
		{"wrong token", 9, 1, false, "not prompt token"},
		{"early sample", 6, 1, true, "not prompt token"},
		{"unsampled last", 7, 2, false, "not prompt token"},
		{"negative", 5, -1, false, "not prompt token"},
		{"prefill error", 7, 2, true, failure.Error()},
	} {
		_, err := f(tt.token, tt.pos, tt.sample)
		if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)) {
			t.Errorf("%s: error %v, want %q", tt.name, err, tt.want)
		}
	}
}

func TestAfmoePrefillUnprepared(t *testing.T) {
	var d *afmoeDecoder
	if _, err := d.prefill([]int32{1}); err == nil {
		t.Fatal("unprepared prefill entered execution")
	}
	if _, err := (&afmoeDecoder{}).prefill([]int32{1}); err == nil {
		t.Fatal("closed prefill entered execution")
	}
	var core *afmoeCoreModule
	var attn *afmoeAttentionModule
	var moe *afmoeMoEKernels
	var zeroF32 cuda.Slice[float32]
	if core.emitLinearTokens(deviceWeight{}, zeroF32, zeroF32, 1, 1, 1, true, nil) == nil ||
		attn.emitRoPETokens(zeroF32, 1, 2, 1, 0, 1, nil) == nil ||
		moe.emitDenseMLPTokens(deviceWeight{}, deviceWeight{}, deviceWeight{}, zeroF32, zeroF32, zeroF32, 1, 1, 1, nil, nil) == nil ||
		moe.emitMoETokens(nil, deviceWeight{}, zeroF32, deviceWeight{}, deviceWeight{}, deviceWeight{}, nil, 1, 1, true, 1, 1, false, nil, nil) == nil {
		t.Fatal("unavailable module emitted")
	}
}

// TestAfmoePrefillScratch checks that prefill's scratch names do not
// replace the decode path's, which newAfmoeDecoder allocates in the same map,
// and that its integer scratch splits into disjoint parts.
func TestAfmoePrefillScratch(t *testing.T) {
	cfg, err := parseAfmoeConfig(afmoeMiniFixture(t))
	if err != nil {
		t.Fatal(err)
	}
	total := 0
	for name, n := range afmoePrefillScratch(cfg, afmoePrefillTile) {
		if !strings.HasPrefix(name, "tokens_") || n <= 0 {
			t.Errorf("scratch %s: %d elements", name, n)
		}
		total += n
	}
	// Mini: 56456 float32 per position plus the final norm and logits row.
	if want := afmoePrefillTile*56456 + cfg.HiddenSize + cfg.VocabSize; total != want {
		t.Errorf("scratch %d float32, want %d", total, want)
	}
	routes := afmoePrefillTile * cfg.NumExpertsPerTok
	if got, want := afmoePrefillInts(cfg, afmoePrefillTile), 1+2*routes+129+afmoePrefillTile; got != want {
		t.Errorf("int scratch %d, want %d", got, want)
	}
	for _, experts := range []int{8, 16, 64, 128, 256} {
		t.Run(fmt.Sprintf("experts_%d", experts), func(t *testing.T) {
			ecfg := *cfg
			ecfg.NumExperts = experts
			ecfg.NumExpertsPerTok = min(cfg.NumExpertsPerTok, experts)
			eroutes := afmoePrefillTile * ecfg.NumExpertsPerTok
			wantInts := 1 + 2*eroutes + experts + 1 + afmoePrefillTile
			if got := afmoePrefillInts(&ecfg, afmoePrefillTile); got != wantInts {
				t.Fatalf("afmoePrefillInts(experts=%d) = %d, want %d", experts, got, wantInts)
			}
			nextPtr := driver.DevicePtr(0x10000)
			s := afmoeDevSlice[int32](t, nil, &nextPtr, wantInts)
			tok, ids, pairs, offsets := afmoePrefillIntSlicesForExperts(s, eroutes, experts)
			if tok.Len() != 1 || ids.Len() != eroutes || pairs.Len() != eroutes || offsets.Len() != experts+1 {
				t.Fatalf("slice lengths = (%d, %d, %d, %d), want (1, %d, %d, %d)",
					tok.Len(), ids.Len(), pairs.Len(), offsets.Len(), eroutes, eroutes, experts+1)
			}
			var ranges []afmoeMemoryRange
			for _, item := range []struct {
				name string
				sl   cuda.Slice[int32]
			}{
				{"token", tok}, {"ids", ids}, {"pairs", pairs}, {"offsets", offsets},
			} {
				r, err := afmoeMemory(item.name, item.sl.Ptr(), item.sl.SizeBytes())
				if err != nil {
					t.Fatal(err)
				}
				ranges = append(ranges, r)
			}
			if err := afmoeDisjointMemory(ranges); err != nil {
				t.Fatalf("integer scratch slices overlap: %v", err)
			}
		})
	}
}

func TestAFMoEEnclosingBoundaryAndMeasuredDispatch(t *testing.T) {
	const (
		tokens = 2
		hidden = 4
		vocab  = 4
		eps    = 1e-5
	)
	residual := make([]float32, tokens*hidden)
	postMLPNorm := []float32{1, 1, 1, 1}
	finalNorm := []float32{1, 1, 1, 1}
	lmHead := []float32{
		1, 0, 0, 0,
		0, 1, 0, 0,
		0, 0, 1, 0,
		0, 0, 0, 1,
	}

	// Case 1: Small operator-level MLP diff (0.0078125 < 0.02) flips the
	// deterministic argmax token ID near a logit tie on token 1.
	nearOne := afmoeBF16(0.9921875)
	wantMLP := []float32{
		1, 0.5, 0, 0,
		nearOne, 1, 0, 0,
	}
	gotMLPFlip := []float32{
		1, 0.5, 0, 0,
		1, nearOne, 0, 0,
	}
	var maxOpDiff float32
	for i := range wantMLP {
		if d := float32(math.Abs(float64(gotMLPFlip[i] - wantMLP[i]))); d > maxOpDiff {
			maxOpDiff = d
		}
	}
	if maxOpDiff <= 0 || maxOpDiff >= 0.02 {
		t.Fatalf("operator-level MLP diff = %g, want in (0, 0.02)", maxOpDiff)
	}
	flipReport, err := evaluateAFMoEEnclosingBoundary(residual, gotMLPFlip, wantMLP, postMLPNorm, finalNorm, lmHead, tokens, hidden, vocab, eps)
	if err != nil {
		t.Fatal(err)
	}
	if flipReport.DeterministicIDsMatch || flipReport.FirstMismatchToken != 1 {
		t.Fatalf("expected boundary mismatch at token 1, got match=%v first=%d (want=%v got=%v)",
			flipReport.DeterministicIDsMatch, flipReport.FirstMismatchToken, flipReport.WantTokenIDs, flipReport.GotTokenIDs)
	}
	flipDispatch := selectAFMoEMeasuredPrefillDispatch(10*time.Millisecond, 5*time.Millisecond, flipReport, 0.05)
	if flipDispatch.UseMMA || flipDispatch.Reason != "enclosing boundary token ID mismatch" {
		t.Fatalf("expected MMA rejection on token mismatch, got %+v", flipDispatch)
	}

	// Case 2: Deterministic token IDs match at the enclosing boundary,
	// including lowest-ID tie breaking on token 0 when vocab 0 and vocab 1 tie.
	wantTieMLP := []float32{
		1, 1, 0, 0,
		0.25, 1, 0, 0,
	}
	gotMatchMLP := []float32{
		1, 1, 0, 0,
		afmoeBF16(0.2578125), 1, 0, 0,
	}
	matchReport, err := evaluateAFMoEEnclosingBoundary(residual, gotMatchMLP, wantTieMLP, postMLPNorm, finalNorm, lmHead, tokens, hidden, vocab, eps)
	if err != nil {
		t.Fatal(err)
	}
	if !matchReport.DeterministicIDsMatch || matchReport.FirstMismatchToken != -1 || !slices.Equal(matchReport.WantTokenIDs, []int32{0, 1}) {
		t.Fatalf("expected matching deterministic IDs [0 1], got %+v", matchReport)
	}

	// Subcase 2a: Measured MMA is slower or equal -> reject MMA (speed is measured, never assumed).
	slowDispatch := selectAFMoEMeasuredPrefillDispatch(5*time.Millisecond, 6*time.Millisecond, matchReport, 0.05)
	if slowDispatch.UseMMA || slowDispatch.Reason != "measured MMA not faster than CUDA-core" {
		t.Fatalf("expected MMA rejection when slower, got %+v", slowDispatch)
	}
	equalDispatch := selectAFMoEMeasuredPrefillDispatch(5*time.Millisecond, 5*time.Millisecond, matchReport, 0.05)
	if equalDispatch.UseMMA || equalDispatch.Reason != "measured MMA not faster than CUDA-core" {
		t.Fatalf("expected MMA rejection when equal duration, got %+v", equalDispatch)
	}

	// Subcase 2b: Logit diff exceeds caller tolerance -> reject MMA.
	tightDispatch := selectAFMoEMeasuredPrefillDispatch(10*time.Millisecond, 5*time.Millisecond, matchReport, 1e-6)
	if tightDispatch.UseMMA || tightDispatch.Reason != "logit diff exceeds tolerance" {
		t.Fatalf("expected MMA rejection on tight logit tolerance, got %+v", tightDispatch)
	}

	// Subcase 2c: Deterministic IDs match, logit diff within tolerance, and measured MMA is faster -> accept MMA.
	fastDispatch := selectAFMoEMeasuredPrefillDispatch(10*time.Millisecond, 5*time.Millisecond, matchReport, 0.05)
	if !fastDispatch.UseMMA || fastDispatch.Speedup <= 1.0 {
		t.Fatalf("expected MMA selection when faster and boundary-equivalent, got %+v", fastDispatch)
	}

	// Case 3: 1-BF16-ULP boundary tie within shape tolerance (0.05) vs genuine >tol token flip.
	cudaTrials := []time.Duration{10 * time.Millisecond, 10 * time.Millisecond, 10 * time.Millisecond, 10 * time.Millisecond, 10 * time.Millisecond}
	mmaTrials := []time.Duration{5 * time.Millisecond, 5 * time.Millisecond, 5 * time.Millisecond, 5 * time.Millisecond, 5 * time.Millisecond}
	tieTolReport, err := evaluateAFMoEEnclosingBoundary(residual, gotMLPFlip, wantMLP, postMLPNorm, finalNorm, lmHead, tokens, hidden, vocab, 0.05)
	if err != nil {
		t.Fatal(err)
	}
	if !tieTolReport.DeterministicIDsMatch || tieTolReport.FirstMismatchToken != -1 || tieTolReport.MaxTieMargin <= 0 || tieTolReport.MaxTieMargin > 0.05 {
		t.Fatalf("expected 1-ULP tie within tolerance 0.05 to pass boundary check, got %+v", tieTolReport)
	}
	tieRepeated := selectAFMoERepeatedPrefillDispatch(cudaTrials, mmaTrials, tieTolReport, 0.05)
	if !tieRepeated.UseMMA || tieRepeated.Reason != "measured MMA faster and enclosing boundary matched" {
		t.Fatalf("expected repeated dispatch to accept 1-ULP tie within tolerance, got %+v", tieRepeated)
	}
	gotMLPBigFlip := []float32{
		1, 0.5, 0, 0,
		1, 0.5, 0, 0,
	}
	bigFlipReport, err := evaluateAFMoEEnclosingBoundary(residual, gotMLPBigFlip, wantMLP, postMLPNorm, finalNorm, lmHead, tokens, hidden, vocab, 0.05)
	if err != nil {
		t.Fatal(err)
	}
	if bigFlipReport.DeterministicIDsMatch || bigFlipReport.FirstMismatchToken != 1 || bigFlipReport.MaxTieMargin <= 0.05 {
		t.Fatalf("expected genuine >tol token flip to fail boundary check, got %+v", bigFlipReport)
	}
	bigFlipRepeated := selectAFMoERepeatedPrefillDispatch(cudaTrials, mmaTrials, bigFlipReport, 0.05)
	if bigFlipRepeated.UseMMA || bigFlipRepeated.Reason != "enclosing boundary token ID mismatch" {
		t.Fatalf("expected repeated dispatch to reject genuine >tol token flip, got %+v", bigFlipRepeated)
	}
}

func TestAFMoEEmitMoETokensFallbackAndExperts(t *testing.T) {
	for _, tc := range []struct {
		name             string
		experts, topK    int
		h, inter, tokens int
		prefillMMA       bool
		hasMMAFns        bool
		wantMMA          bool
	}{
		{"experts16_cudacore", 16, 4, 64, 48, 17, false, true, false},
		{"experts64_mma_eligible", 64, 8, 72, 52, 19, true, true, true},
		{"experts128_mma_fallback_small_h", 128, 8, 8, 48, 17, true, true, false},
		{"experts256_mma_fallback_missing_fn", 256, 8, 64, 48, 17, true, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dev := new(cuda.Device)
			next := driver.DevicePtr(0x100000)
			tables := &afmoeExpertTables{
				gate:         afmoeDevSlice[uint64](t, dev, &next, tc.experts),
				up:           afmoeDevSlice[uint64](t, dev, &next, tc.experts),
				down:         afmoeDevSlice[uint64](t, dev, &next, tc.experts),
				dev:          dev,
				hidden:       tc.h,
				intermediate: tc.inter,
				experts:      tc.experts,
			}
			weight := func(n int) deviceWeight {
				return deviceWeight{buf: afmoeDevSlice[uint16](t, dev, &next, n), dtype: weightBF16}
			}
			router := weight(tc.experts * tc.h)
			sharedGate := weight(tc.h * tc.inter)
			sharedUp := weight(tc.h * tc.inter)
			sharedDown := weight(tc.h * tc.inter)
			bias := afmoeDevSlice[float32](t, dev, &next, tc.experts)
			routes := tc.tokens * tc.topK
			b := &afmoeMoETokenBuffers{
				Input:     afmoeDevSlice[float32](t, dev, &next, tc.tokens*tc.h),
				Logits:    afmoeDevSlice[float32](t, dev, &next, tc.tokens*tc.experts),
				Weights:   afmoeDevSlice[float32](t, dev, &next, routes),
				SharedAct: afmoeDevSlice[float32](t, dev, &next, tc.tokens*tc.inter),
				SharedOut: afmoeDevSlice[float32](t, dev, &next, tc.tokens*tc.h),
				RoutedAct: afmoeDevSlice[float32](t, dev, &next, routes*tc.inter),
				RoutedOut: afmoeDevSlice[float32](t, dev, &next, routes*tc.h),
				Output:    afmoeDevSlice[float32](t, dev, &next, tc.tokens*tc.h),
				IDs:       afmoeDevSlice[int32](t, dev, &next, routes),
				Pairs:     afmoeDevSlice[int32](t, dev, &next, routes),
				Offsets:   afmoeDevSlice[int32](t, dev, &next, tc.experts+1),
				Fault:     afmoeDevSlice[int32](t, dev, &next, 1),
			}
			const (
				fnClear        = driver.Function(10)
				fnLinearTokens = driver.Function(11)
				fnRouteTokens  = driver.Function(12)
				fnGateUpTokens = driver.Function(13)
				fnBucket       = driver.Function(14)
				fnSelGate      = driver.Function(15)
				fnSelDown      = driver.Function(16)
				fnSelGateMMA   = driver.Function(17)
				fnSelDownMMA   = driver.Function(18)
				fnCombine      = driver.Function(19)
			)
			m := &afmoeMoEKernels{
				mod:                  1,
				dev:                  dev,
				clearFaultFn:         fnClear,
				linearTokensFn:       fnLinearTokens,
				routeTokensFn:        fnRouteTokens,
				gateUpTokensFn:       fnGateUpTokens,
				bucketFn:             fnBucket,
				selectedGateTokensFn: fnSelGate,
				selectedDownTokensFn: fnSelDown,
				combineTokensFn:      fnCombine,
				prefillMMA:           tc.prefillMMA,
			}
			if tc.hasMMAFns {
				m.selectedGateMMATokensFn = fnSelGateMMA
				m.selectedDownMMATokensFn = fnSelDownMMA
			}
			var launches []*cuda.Launcher
			var launchArgs [][]any
			emit := func(l *cuda.Launcher, args ...any) error {
				launches = append(launches, l)
				launchArgs = append(launchArgs, args)
				return nil
			}
			if err := m.emitMoETokens(tables, router, bias, sharedGate, sharedUp, sharedDown, b, tc.tokens, tc.topK, true, 1e-20, 2.826, false, nil, emit); err != nil {
				t.Fatalf("emitMoETokens failed: %v", err)
			}
			if len(launches) != 9 {
				t.Fatalf("launched %d kernels, want 9", len(launches))
			}
			wantGateFn, wantDownFn := fnSelGate, fnSelDown
			wantGateGridX, wantDownGridX, wantRouteGridZ := afmoeTiles(tc.inter, afmoeTileRows/2), afmoeTiles(tc.h, afmoeTileRows), uint32(1)
			if tc.wantMMA {
				wantGateFn, wantDownFn = fnSelGateMMA, fnSelDownMMA
				wantGateGridX, wantDownGridX = uint32((tc.inter+31)/32), uint32((tc.h+31)/32)
				wantRouteGridZ = uint32(min(max((routes+31)/32, 1), 4))
			}
			wantGateLauncher := cuda.RawKernel(wantGateFn).Grid(wantGateGridX, uint32(tc.experts), wantRouteGridZ).Block(128, 1, 1)
			wantDownLauncher := cuda.RawKernel(wantDownFn).Grid(wantDownGridX, uint32(tc.experts), wantRouteGridZ).Block(128, 1, 1)
			if !reflect.DeepEqual(launches[6], wantGateLauncher) {
				t.Fatalf("launch[6] = %+v, want %+v", launches[6], wantGateLauncher)
			}
			if !reflect.DeepEqual(launches[7], wantDownLauncher) {
				t.Fatalf("launch[7] = %+v, want %+v", launches[7], wantDownLauncher)
			}
			if got := launchArgs[5]; len(got) != 6 || got[5] != int32(tc.experts) {
				t.Fatalf("bucket args = %v, want 6 args ending with experts=%d", got, tc.experts)
			}
			if got := launchArgs[6]; len(got) != 10 || got[9] != int32(tc.experts) {
				t.Fatalf("selectedGate args = %v, want 10 args ending with experts=%d", got, tc.experts)
			}
			if got := launchArgs[7]; len(got) != 8 || got[7] != int32(tc.experts) {
				t.Fatalf("selectedDown args = %v, want 8 args ending with experts=%d", got, tc.experts)
			}
		})
	}
}

func TestAFMoEPrefillRepeatedTimingsAndDispatch(t *testing.T) {
	if _, err := summarizeAFMoERepeatedTimings(nil, nil); err == nil {
		t.Fatal("expected error on empty sample slices")
	}
	if _, err := summarizeAFMoERepeatedTimings([]time.Duration{time.Millisecond}, []time.Duration{time.Millisecond, time.Millisecond}); err == nil {
		t.Fatal("expected error on mismatched sample slice lengths")
	}
	if _, err := summarizeAFMoERepeatedTimings([]time.Duration{0}, []time.Duration{time.Millisecond}); err == nil {
		t.Fatal("expected error on non-positive duration")
	}

	boundaryMatch := afmoeEnclosingBoundaryReport{
		Tokens:                4,
		VocabSize:             16,
		MaxHiddenAbsDiff:      0.002,
		MaxLogitAbsDiff:       0.004,
		WantTokenIDs:          []int32{1, 2, 3, 4},
		GotTokenIDs:           []int32{1, 2, 3, 4},
		DeterministicIDsMatch: true,
		FirstMismatchToken:    -1,
	}

	// Case 1: Single-trial fluke where 1 sample is fast (3ms vs 10ms) but
	// the median and majority of N=5 trials are slower (12ms vs 10ms).
	cudaFluke := []time.Duration{
		10 * time.Millisecond,
		10 * time.Millisecond,
		10 * time.Millisecond,
		10 * time.Millisecond,
		10 * time.Millisecond,
	}
	mmaFluke := []time.Duration{
		3 * time.Millisecond, // single noisy fast outlier
		12 * time.Millisecond,
		12 * time.Millisecond,
		13 * time.Millisecond,
		15 * time.Millisecond,
	}
	flukeStats, err := summarizeAFMoERepeatedTimings(cudaFluke, mmaFluke)
	if err != nil {
		t.Fatal(err)
	}
	if flukeStats.Trials != 5 || flukeStats.MMAWins != 1 || flukeStats.ConsistentSpeedup {
		t.Fatalf("expected single-trial fluke to fail consistency check, got %+v", flukeStats)
	}
	flukeDispatch := selectAFMoERepeatedPrefillDispatch(cudaFluke, mmaFluke, boundaryMatch, 0.05)
	if flukeDispatch.UseMMA || flukeDispatch.Reason != "repeated MMA trials not consistently faster than CUDA-core" {
		t.Fatalf("expected fluke rejection with reason %q, got %+v", "repeated MMA trials not consistently faster than CUDA-core", flukeDispatch)
	}

	// Case 2: Median is faster, but fewer than 3 trials (N=2) -> not considered consistent.
	shortCUDA := []time.Duration{10 * time.Millisecond, 10 * time.Millisecond}
	shortMMA := []time.Duration{6 * time.Millisecond, 6 * time.Millisecond}
	shortDispatch := selectAFMoERepeatedPrefillDispatch(shortCUDA, shortMMA, boundaryMatch, 0.05)
	if shortDispatch.UseMMA || shortDispatch.Reason != "repeated MMA trials not consistently faster than CUDA-core" {
		t.Fatalf("expected N=2 rejection, got %+v", shortDispatch)
	}

	// Case 3: Median is faster (8ms < 10ms) and wins 3/5, but a massive tail spike makes mean slower (12.2ms > 10ms).
	cudaSpike := []time.Duration{
		10 * time.Millisecond,
		10 * time.Millisecond,
		10 * time.Millisecond,
		10 * time.Millisecond,
		10 * time.Millisecond,
	}
	mmaSpike := []time.Duration{
		7 * time.Millisecond,
		8 * time.Millisecond,
		8 * time.Millisecond,
		11 * time.Millisecond,
		27 * time.Millisecond,
	}
	spikeDispatch := selectAFMoERepeatedPrefillDispatch(cudaSpike, mmaSpike, boundaryMatch, 0.05)
	if spikeDispatch.UseMMA || spikeDispatch.Reason != "repeated MMA trials not consistently faster than CUDA-core" {
		t.Fatalf("expected tail-spike mean regression rejection, got %+v", spikeDispatch)
	}

	// Case 4: Consistent speedup across N=5 trials with matching enclosing-boundary greedy token IDs.
	cudaConsistent := []time.Duration{
		10 * time.Millisecond,
		11 * time.Millisecond,
		10 * time.Millisecond,
		12 * time.Millisecond,
		10 * time.Millisecond,
	}
	mmaConsistent := []time.Duration{
		6 * time.Millisecond,
		7 * time.Millisecond,
		6 * time.Millisecond,
		7 * time.Millisecond,
		6 * time.Millisecond,
	}
	goodStats, err := summarizeAFMoERepeatedTimings(cudaConsistent, mmaConsistent)
	if err != nil {
		t.Fatal(err)
	}
	if !goodStats.ConsistentSpeedup || goodStats.MMAWins != 5 || goodStats.MedianSpeedup <= 1.5 {
		t.Fatalf("expected consistent speedup across 5 trials, got %+v", goodStats)
	}
	goodDispatch := selectAFMoERepeatedPrefillDispatch(cudaConsistent, mmaConsistent, boundaryMatch, 0.05)
	if !goodDispatch.UseMMA || goodDispatch.Reason != "measured MMA faster and enclosing boundary matched" {
		t.Fatalf("expected MMA enabled on consistent speedup and matching boundary, got %+v", goodDispatch)
	}
}

func TestAFMoEPrefillSequenceKVIsolationAndRollback(t *testing.T) {
	const (
		layers  = 3
		kvWidth = 8
		maxSeq  = 96
	)
	newSeqKV := func() ([][]float32, [][]float32) {
		k := make([][]float32, layers)
		v := make([][]float32, layers)
		for l := range layers {
			k[l] = make([]float32, maxSeq*kvWidth)
			v[l] = make([]float32, maxSeq*kvWidth)
		}
		return k, v
	}
	writeTile := func(k, v [][]float32, seqID int, startTok, countTok int) {
		for l := range layers {
			for tok := startTok; tok < startTok+countTok; tok++ {
				base := tok * kvWidth
				for j := range kvWidth {
					val := float32((seqID+1)*100000 + (l+1)*1000 + tok*10 + j + 1)
					k[l][base+j] = val
					v[l][base+j] = -val
				}
			}
		}
	}

	seqAK, seqAV := newSeqKV()
	seqBK, seqBV := newSeqKV()

	// Unequal prompt tile sizes across sequence A (7, 19, 43 tokens) and sequence B (13, 29 tokens).
	posA := 0
	for _, tileTokens := range []int{7, 19} {
		writeTile(seqAK, seqAV, 0, posA, tileTokens)
		posA += tileTokens
	}
	posB := 0
	for _, tileTokens := range []int{13, 29} {
		writeTile(seqBK, seqBV, 1, posB, tileTokens)
		posB += tileTokens
	}

	// Snapshot sequence A at posA=26 (26*kvWidth elements) and sequence B at posB=42.
	snapA, err := snapshotAFMoEHostKV(seqAK, seqAV, posA*kvWidth)
	if err != nil {
		t.Fatal(err)
	}
	snapB, err := snapshotAFMoEHostKV(seqBK, seqBV, posB*kvWidth)
	if err != nil {
		t.Fatal(err)
	}

	// Simulate a 43-token prefill tile on sequence A that faults mid-tile after mutating KV cache.
	writeTile(seqAK, seqAV, 0, posA, 43)

	// Verify sequence B was completely isolated from sequence A's write and snapshot.
	for l := range layers {
		if !slices.Equal(seqBK[l][:posB*kvWidth], snapB.Keys[l]) || !slices.Equal(seqBV[l][:posB*kvWidth], snapB.Values[l]) {
			t.Fatalf("sequence B layer %d KV mutated by sequence A tile", l)
		}
	}

	// Roll back sequence A after the faulted 43-token tile.
	restoredElems, err := restoreAFMoEHostKV(snapA, seqAK, seqAV)
	if err != nil {
		t.Fatal(err)
	}
	if restoredElems != posA*kvWidth {
		t.Fatalf("restored elements = %d, want %d", restoredElems, posA*kvWidth)
	}

	// Verify sequence A prefix (7+19=26 tokens) matches snapshot bit-for-bit and trailing 43-token region is zeroed.
	for l := range layers {
		if !slices.Equal(seqAK[l][:posA*kvWidth], snapA.Keys[l]) || !slices.Equal(seqAV[l][:posA*kvWidth], snapA.Values[l]) {
			t.Fatalf("sequence A layer %d prefix mismatch after rollback", l)
		}
		for idx := posA * kvWidth; idx < len(seqAK[l]); idx++ {
			if seqAK[l][idx] != 0 || seqAV[l][idx] != 0 {
				t.Fatalf("sequence A layer %d trailing element %d not cleared after rollback: k=%g v=%g",
					l, idx, seqAK[l][idx], seqAV[l][idx])
			}
		}
	}

	// Mutating seqAK after restore must not alias snapA.Keys.
	seqAK[0][0] = 999999
	if snapA.Keys[0][0] == 999999 {
		t.Fatal("snapshotAFMoEHostKV aliased caller slice")
	}
}

func TestPartialPrefillTileOffsets(t *testing.T) {
	const tile, topK = 32, 8
	for _, experts := range []int{128, 256} {
		cfg := &afmoeConfig{NumExperts: experts, NumExpertsPerTok: topK}
		scratch, ok := fakeDeviceSliceLen[int32](0x1000, afmoePrefillInts(cfg, tile))
		if !ok {
			t.Fatal("could not make synthetic scratch")
		}
		for _, tokens := range []int{1, 15, tile} {
			routes := tokens * topK
			token, ids, pairs, offsets, prompt := afmoePrefillIntSlices(scratch, tile, tokens, routes, experts)
			if token.Len() != 1 || ids.Len() != routes || pairs.Len() != routes || offsets.Len() != experts+1 || prompt.Len() != tokens {
				t.Fatalf("experts=%d tokens=%d: lengths %d/%d/%d/%d/%d", experts, tokens,
					token.Len(), ids.Len(), pairs.Len(), offsets.Len(), prompt.Len())
			}
			if uintptr(offsets.Ptr())+offsets.SizeBytes() > uintptr(prompt.Ptr()) {
				t.Fatalf("experts=%d tokens=%d: offsets overlap prompt", experts, tokens)
			}
		}
	}
}
