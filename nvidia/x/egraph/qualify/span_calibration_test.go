package qualify

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/egraph"
)

// plantedOps are op classes with known corrections: the kernel really takes
// Factor times the analytical prediction. Their geometric mean is 1, so no
// bias is shared by every op.
var plantedOps = []struct {
	Op     string
	BaseNs float64 // analytical time at bucket 1
	Factor float64
}{
	{"skinny_gemm", 9000, 2.0},
	{"row_kernel", 800, 0.5},
	{"paged_attn", 3000, 1.0},
}

// plantedSamples generates reps samples per op per bucket. Predicted time
// grows with the bucket; measured time is predicted times the op's factor
// times lognormal noise of sigma.
func plantedSamples(r *rand.Rand, buckets []int, reps int, sigma, bias float64) []SpanSample {
	var out []SpanSample
	for _, b := range buckets {
		for _, op := range plantedOps {
			pred := op.BaseNs * (1 + 0.25*float64(b))
			for range reps {
				out = append(out, SpanSample{
					Op:          op.Op,
					Bucket:      b,
					PredictedNs: pred,
					MeasuredNs:  pred * op.Factor * bias * math.Exp(sigma*r.NormFloat64()),
				})
			}
		}
	}
	return out
}

var spanBuckets = []int{1, 2, 4, 8, 16, 32, 64}

func heldOutLarge(b int) bool { return b >= 32 }

// TestHoldOutSpanCalibrationRecoversPlanted is the positive control.
// Preregistered before the first run: with 10% noise the uncorrected
// held-out error is near mean|log factor| = 0.46, and the fit recovers every
// factor within 5% and cuts held-out error below 0.12 and below a third of
// the uncorrected error.
func TestHoldOutSpanCalibrationRecoversPlanted(t *testing.T) {
	samples := plantedSamples(rand.New(rand.NewPCG(1, 2)), spanBuckets, 8, 0.10, 1)
	r, err := HoldOutSpanCalibration(samples, heldOutLarge)
	if err != nil {
		t.Fatal(err)
	}
	if len(r.TestBuckets) != 2 || len(r.TrainBuckets) != 5 || r.Train+r.Test != len(samples) {
		t.Fatalf("split: train %v (%d), test %v (%d)", r.TrainBuckets, r.Train, r.TestBuckets, r.Test)
	}
	for _, op := range plantedOps {
		if got := r.Fit.Factor[op.Op]; math.Abs(got/op.Factor-1) > 0.05 {
			t.Errorf("%s factor = %.3f, planted %.3f", op.Op, got, op.Factor)
		}
	}
	var test []SpanSample
	for _, s := range samples {
		if heldOutLarge(s.Bucket) {
			test = append(test, s)
		}
	}
	if before, err := SpanLogError(SpanCalibration{}, test); err != nil || before != r.Before {
		t.Fatalf("Before %.3f is not the held-out analytical error %.3f (%v)", r.Before, before, err)
	}
	t.Logf("held-out log error: before %.3f, after %.3f", r.Before, r.After)
	if !r.Improved() || r.After > 0.12 || r.After > r.Before/3 {
		t.Fatalf("held-out error before %.3f, after %.3f", r.Before, r.After)
	}
}

// TestHoldOutSpanCalibrationShuffledControl permutes the span-to-kernel
// assignment within each bucket before fitting. The held-out error must not
// improve for any seed; if it did, the fit would be learning something other
// than the kernels.
// TestFitSpanCalibrationExact fits noiseless samples: every planted factor
// must come back to rounding.
func TestFitSpanCalibrationExact(t *testing.T) {
	c, err := FitSpanCalibration(plantedSamples(rand.New(rand.NewPCG(1, 2)), spanBuckets, 2, 0, 1))
	if err != nil {
		t.Fatal(err)
	}
	for _, op := range plantedOps {
		if got := c.Factor[op.Op]; math.Abs(got/op.Factor-1) > 1e-12 || c.Count[op.Op] != 2*len(spanBuckets) {
			t.Errorf("%s factor = %v (n=%d), planted %v", op.Op, got, c.Count[op.Op], op.Factor)
		}
	}
}

func TestHoldOutSpanCalibrationShuffledControl(t *testing.T) {
	samples := plantedSamples(rand.New(rand.NewPCG(1, 2)), spanBuckets, 8, 0.10, 1)
	for seed := range uint64(20) {
		shuffled := ShuffleSpanMeasurements(samples, rand.New(rand.NewPCG(seed, 7)))
		// Score on the real held-out spans: only the training side is permuted.
		var train []SpanSample
		for _, s := range shuffled {
			if !heldOutLarge(s.Bucket) {
				train = append(train, s)
			}
		}
		for _, s := range samples {
			if heldOutLarge(s.Bucket) {
				train = append(train, s)
			}
		}
		r, err := HoldOutSpanCalibration(train, heldOutLarge)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("seed %d: shuffled fit %.3f -> %.3f", seed, r.Before, r.After)
		if r.Improved() {
			t.Errorf("seed %d: shuffled fit improved held-out error %.3f -> %.3f", seed, r.Before, r.After)
		}
	}
}

func TestShuffleSpanMeasurementsDeterministic(t *testing.T) {
	samples := plantedSamples(rand.New(rand.NewPCG(1, 2)), spanBuckets, 4, 0.10, 1)
	a := ShuffleSpanMeasurements(samples, rand.New(rand.NewPCG(9, 9)))
	for range 10 {
		b := ShuffleSpanMeasurements(samples, rand.New(rand.NewPCG(9, 9)))
		if !slices.Equal(a, b) {
			t.Fatal("same seed gave a different permutation")
		}
	}
	moved := 0
	for i := range a {
		if a[i].Bucket != samples[i].Bucket || a[i].Op != samples[i].Op || a[i].PredictedNs != samples[i].PredictedNs {
			t.Fatalf("sample %d: shuffle changed more than the measured time", i)
		}
		if a[i].MeasuredNs != samples[i].MeasuredNs {
			moved++
		}
	}
	if moved == 0 {
		t.Fatal("shuffle moved no measured time")
	}
}

// TestShuffledControlPassesSharedBias pins the control's documented limit:
// a bias shared by every op survives the shuffle, so a shuffled fit can
// reduce held-out error. The control fails only a per-op correction.
func TestShuffledControlPassesSharedBias(t *testing.T) {
	samples := plantedSamples(rand.New(rand.NewPCG(3, 4)), spanBuckets, 8, 0.10, 3)
	shuffled := ShuffleSpanMeasurements(samples, rand.New(rand.NewPCG(5, 6)))
	shuffledFit, err := HoldOutSpanCalibration(shuffled, heldOutLarge)
	if err != nil {
		t.Fatal(err)
	}
	if !shuffledFit.Improved() {
		t.Fatalf("shared 3x bias: shuffled fit %.3f -> %.3f, expected the bias to survive", shuffledFit.Before, shuffledFit.After)
	}
	real, err := HoldOutSpanCalibration(samples, heldOutLarge)
	if err != nil {
		t.Fatal(err)
	}
	if real.After >= shuffledFit.After {
		t.Fatalf("per-op fit %.3f not better than shuffled %.3f", real.After, shuffledFit.After)
	}
}

func TestHoldOutSpanCalibrationUnseenOp(t *testing.T) {
	samples := plantedSamples(rand.New(rand.NewPCG(1, 2)), spanBuckets, 4, 0.10, 1)
	// skinny_gemm appears only in held-out buckets: it must keep its
	// analytical prediction, so its held-out error is unchanged.
	var in []SpanSample
	for _, s := range samples {
		if s.Op != "skinny_gemm" || heldOutLarge(s.Bucket) {
			in = append(in, s)
		}
	}
	r, err := HoldOutSpanCalibration(in, heldOutLarge)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := r.Fit.Factor["skinny_gemm"]; ok {
		t.Fatal("held-out op leaked into the fit")
	}
	var gemm []SpanSample
	for _, s := range in {
		if s.Op == "skinny_gemm" {
			gemm = append(gemm, s)
		}
	}
	before, err := SpanLogError(SpanCalibration{}, gemm)
	if err != nil {
		t.Fatal(err)
	}
	after, err := SpanLogError(r.Fit, gemm)
	if err != nil || before != after {
		t.Fatalf("unseen op error %.3f -> %.3f (%v)", before, after, err)
	}
}

func TestSpanCalibrationRefusals(t *testing.T) {
	bad := []SpanSample{
		{Op: "a", PredictedNs: 0, MeasuredNs: 1},
		{Op: "a", PredictedNs: 1, MeasuredNs: math.NaN()},
		{Op: "a", PredictedNs: math.Inf(1), MeasuredNs: 1},
		{Op: "a", PredictedNs: 1, MeasuredNs: -1},
	}
	for _, s := range bad {
		if _, err := FitSpanCalibration([]SpanSample{s}); err == nil {
			t.Errorf("FitSpanCalibration(%+v) accepted", s)
		}
	}
	ok := []SpanSample{{Op: "a", Bucket: 1, PredictedNs: 1, MeasuredNs: 2}}
	if _, err := HoldOutSpanCalibration(ok, heldOutLarge); err == nil {
		t.Error("hold out with no held-out samples accepted")
	}
	if _, err := SpanLogError(SpanCalibration{}, nil); err == nil {
		t.Error("error over no samples accepted")
	}
}

func TestSpanSamplesFromIKET(t *testing.T) {
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 8},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 3000, ID: 1},
			{Start: 3000, End: 7000, ID: 1},
			{Start: 7000, End: 7500, ID: 2},
		},
	}
	it, err := iket.FromSpanTraceWithInfo(tr, iket.LaunchInfo{
		KernelName: "decode",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      map[uint16]string{1: "gemm_stage", 2: "norm_stage"},
	})
	if err != nil {
		t.Fatal(err)
	}
	bindings := []IKETRegionBinding{
		{Region: "gemm_stage", Op: "skinny_gemm", AnalyticalCost: 1500},
		{Region: "norm_stage", Node: egraph.ENode{Op: "row_kernel"}, AnalyticalCost: 1000},
		{Region: "unrecorded", Op: "paged_attn", AnalyticalCost: 2000},
	}
	got, err := SpanSamplesFromIKET(it, bindings, 4)
	if err != nil {
		t.Fatal(err)
	}
	want := []SpanSample{
		{Op: "skinny_gemm", Bucket: 4, PredictedNs: 1500, MeasuredNs: 3000},
		{Op: "row_kernel", Bucket: 4, PredictedNs: 1000, MeasuredNs: 500},
	}
	if len(got) != len(want) {
		t.Fatalf("got %+v, want %+v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("sample %d = %+v, want %+v", i, got[i], want[i])
		}
	}
}
