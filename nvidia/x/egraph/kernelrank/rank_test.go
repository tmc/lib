package kernelrank_test

import (
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
	"github.com/tmc/lib/nvidia/x/egraph/stepplan"
)

const l4 = "NVIDIA L4"

func readCorpus(t testing.TB) []kernelrank.Decision {
	t.Helper()
	return readFile(t, "testdata/l4-planted.jsonl")
}

func readFile(t testing.TB, path string) []kernelrank.Decision {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	ds, err := kernelrank.Read(f)
	if err != nil {
		t.Fatal(err)
	}
	return ds
}

// totals are what the stock models read: bytes, FLOPs and launches, with
// no memory level, geometry or compiled resource.
func totals(c kernelrank.Candidate) (bytes, flops, launches float64) {
	for _, l := range c.Launches {
		launches += float64(l.Count)
	}
	return float64(c.Work.ReadBytes + c.Work.WriteBytes), c.Work.TensorFLOPs + c.Work.ScalarFLOPs, launches
}

// byEstimate turns a time estimate into a ranker with no band: it picks
// the smaller estimate and calls identical estimates equal.
func byEstimate(ns func(kernelrank.Candidate) float64) kernelrank.Ranker { return withMargin(0, ns) }

// tieMargin is the relative difference under which two time estimates are
// called equal when a corpus is scored by decision rather than by kernel:
// twice the largest difference the external ledger itself treats as noise.
const tieMargin = 0.005

// withMargin is byEstimate with estimates within a relative margin of each
// other called equal.
func withMargin(margin float64, ns func(kernelrank.Candidate) float64) kernelrank.Ranker {
	return func(_ kernelrank.Decision, a, b kernelrank.Candidate) kernelrank.Verdict {
		ta, tb := ns(a), ns(b)
		v := kernelrank.Verdict{Call: kernelrank.Equal}
		if tb > 0 {
			v.Ratio = ta / tb
		}
		switch {
		case math.Abs(ta-tb) <= margin*min(ta, tb):
		case ta < tb:
			v.Call = kernelrank.PickFirst
		case tb < ta:
			v.Call = kernelrank.PickSecond
		}
		return v
	}
}

// stockStepplan is the form of stepplan.LocalCostModel with its default
// constants: launches at KernelLaunchUs, bytes over HBMGBps, FLOPs over
// TensorCoreTFLOPS. The model itself prices step-plan nodes, not kernel
// launches, so it cannot be called on a candidate; this is its arithmetic.
func stockStepplan() kernelrank.Ranker { return stockStepplanMargin(0) }

func stockStepplanMargin(margin float64) kernelrank.Ranker {
	cm := stepplan.DefaultLocalCostModel(stepplan.ModelDims{})
	return withMargin(margin, func(c kernelrank.Candidate) float64 {
		bytes, flops, launches := totals(c)
		return launches*cm.KernelLaunchUs*1e3 + bytes/cm.HBMGBps + flops/(cm.TensorCoreTFLOPS*1e3)
	})
}

// stockCudalower is the form of cudalower.Plan.EstimateNs under
// CostConfig{Device: "NVIDIA L4"}: max(bytes/bandwidth, FLOPs/tensor peak)
// plus 2000 ns per launch, with the ceiling cudaroofline holds for the L4.
func stockCudalower() kernelrank.Ranker {
	return func(d kernelrank.Decision, a, b kernelrank.Candidate) kernelrank.Verdict {
		c, err := cudaroofline.LookupDeviceCeiling(d.Device.Product, cudaroofline.DeviceResident)
		if err != nil {
			return kernelrank.Verdict{Call: kernelrank.Unknown, Reason: err.Error()}
		}
		peak, _, err := cudaroofline.NewModelWithCeiling(c).PeakTFLOPSFor(cudaroofline.BF16Tensor)
		if err != nil {
			return kernelrank.Verdict{Call: kernelrank.Unknown, Reason: err.Error()}
		}
		return byEstimate(func(cand kernelrank.Candidate) float64 {
			bytes, flops, launches := totals(cand)
			return max(bytes/c.PeakMemoryGBps, flops/(peak*1e3)) + 2000*launches
		})(d, a, b)
	}
}

// fewerLaunches always prefers the candidate with fewer launches.
func fewerLaunches() kernelrank.Ranker {
	return byEstimate(func(c kernelrank.Candidate) float64 { _, _, n := totals(c); return n })
}

// fewerBytes always prefers the candidate that moves fewer bytes.
func fewerBytes() kernelrank.Ranker {
	return byEstimate(func(c kernelrank.Candidate) float64 { b, _, _ := totals(c); return b })
}

func logResults(t *testing.T, name string, tally kernelrank.Tally, rs []kernelrank.PairResult) {
	t.Helper()
	t.Logf("%s: %v", name, tally)
	if testing.Verbose() {
		for _, r := range rs {
			t.Logf("  %v [%s ratio %.3g band %.3g]", r, r.Verdict.Class, r.Verdict.Ratio, r.Verdict.Band)
		}
	}
}

// right and wrong fold a tally into the two numbers a mutant is judged on:
// calls that match the measurement, and confident calls that contradict it.
func right(t kernelrank.Tally) int { return t.Correct + t.TieAgreed }
func wrong(t kernelrank.Tally) int { return t.Backwards + t.Overclaim }

// TestStockBaseline scores the stock cost forms on every pair of the
// corpus. This is the count later models are judged against. It is not
// the "2 of 17" of the campaign notes: that ledger is not in this tree.
func TestStockBaseline(t *testing.T) {
	ds := readCorpus(t)
	for _, tt := range []struct {
		name string
		rank kernelrank.Ranker
		want kernelrank.Tally
	}{
		{"stepplan form", stockStepplan(), kernelrank.Tally{Pairs: 130, Correct: 67, Backwards: 3, Tied: 35, TieAgreed: 13, Overclaim: 12}},
		{"cudalower form", stockCudalower(), kernelrank.Tally{Pairs: 130, Correct: 64, Backwards: 3, Tied: 38, TieAgreed: 13, Overclaim: 12}},
	} {
		got, rs := kernelrank.Score(ds, tt.rank, nil)
		logResults(t, tt.name+", all pairs", got, rs)
		if got != tt.want {
			t.Errorf("%s:\n got %v\nwant %v", tt.name, got, tt.want)
		}
	}
}

// TestHeldOut calibrates on the fit candidates and scores pairs with a
// held-out candidate. The split is the one recorded in the corpus file.
func TestHeldOut(t *testing.T) {
	ds := readCorpus(t)
	m := kernelrank.Calibrate(l4, ds, true)
	for _, r := range []struct {
		name string
		rate kernelrank.Rate
	}{{"DRAM", m.DRAM}, {"L2", m.L2}, {"bf16 tensor", m.Tensor[cudaroofline.BF16Tensor]}, {"fp16 tensor", m.Tensor[cudaroofline.FP16Tensor]}, {"scalar", m.Scalar}, {"local frame", m.Local}, {"launch floor", m.LaunchFloor}, {"launch gap", m.Launch}} {
		t.Logf("rate %-12s %.4g ns/unit, %s: %s", r.name, r.rate.NsPerUnit, r.rate.Basis, r.rate.Note)
	}
	var classes []string
	for c, b := range m.Bands {
		classes = append(classes, fmt.Sprintf("band %s: x%.2f over %d fit pairs", c, math.Exp(b.Log), b.Pairs))
	}
	sort.Strings(classes)
	t.Logf("%s\nblind to x%.2f among fit pairs with identical features\nrefuted: %s", strings.Join(classes, "\n"), m.Blind, strings.Join(m.Refuted, "; "))
	if m.DRAM.Basis != kernelrank.Measured || m.Tensor[cudaroofline.BF16Tensor].Basis != kernelrank.Measured {
		t.Errorf("DRAM and bf16 tensor rates are %s and %s; want the measured device records", m.DRAM.Basis, m.Tensor[cudaroofline.BF16Tensor].Basis)
	}
	// The planted tensor kernel uses FP16 operands, and the L4 has no
	// measured FP16 record: its pairs must be unknown, not priced at the
	// BF16 rate.
	if r, ok := m.Tensor[cudaroofline.FP16Tensor]; ok {
		t.Errorf("fp16 tensor rate %+v on a device with no fp16 record", r)
	}

	model, rs := kernelrank.Score(ds, m.Rank, kernelrank.HeldOutPairs)
	logResults(t, "structural model, held-out pairs", model, rs)
	var tensorPairs, tensorUnknown int
	for _, r := range rs {
		if !strings.Contains(r.Decision, "compute-bound-mma") {
			continue
		}
		tensorPairs++
		if r.Verdict.Call == kernelrank.Unknown && strings.Contains(r.Verdict.Reason, "no fp16_tensor rate") {
			tensorUnknown++
		}
	}
	t.Logf("pairs with an fp16 tensor candidate: %d, declined for want of an fp16 rate: %d", tensorPairs, tensorUnknown)
	if tensorPairs == 0 || tensorUnknown != tensorPairs {
		t.Errorf("%d of %d fp16 tensor pairs declined for want of an fp16 rate; want all", tensorUnknown, tensorPairs)
	}
	t.Logf("benchmark these:\n%s", kernelrank.BenchmarkQueue(rs))
	if want := (kernelrank.Tally{Pairs: 94, Correct: 30, TooClose: 29, TieAgreed: 18, Unknown: 17}); model != want {
		t.Errorf("structural model:\n got %v\nwant %v", model, want)
	}
	if model.Correct+model.Backwards == 0 || model.TieAgreed+model.Overclaim == 0 {
		t.Fatal("held-out pairs hold no ordered pair or no tie: nothing was tested")
	}

	stock, _ := kernelrank.Score(ds, stockStepplan(), kernelrank.HeldOutPairs)
	t.Logf("stepplan form, held-out pairs: %v", stock)
	if wrong(stock) == 0 {
		t.Error("the stock form makes no wrong call: beating it shows nothing")
	}
	if wrong(model) >= wrong(stock) {
		t.Errorf("structural model makes %d wrong calls, stock form %d", wrong(model), wrong(stock))
	}

	// Without unverified capacities nothing on an L4 can be ranked: its
	// SM count and residency limits are datasheet rows.
	strict, _ := kernelrank.Score(ds, kernelrank.Calibrate(l4, ds, false).Rank, kernelrank.HeldOutPairs)
	t.Logf("structural model, probed capacities only: %v", strict)
	if strict.Unknown != strict.Pairs {
		t.Errorf("probed-only model ranked %d of %d pairs on unverified capacities", strict.Pairs-strict.Unknown, strict.Pairs)
	}

	// Mutants. Each must be measurably worse than the model on the same
	// held-out pairs: fewer matching calls, and more contradicted ones.
	flipped := *m
	flipped.DRAM.NsPerUnit = -m.DRAM.NsPerUnit
	for _, mut := range []struct {
		name string
		rank kernelrank.Ranker
	}{
		{"always prefers fewer bytes", fewerBytes()},
		{"DRAM rate sign flipped", flipped.Rank},
	} {
		got, _ := kernelrank.Score(ds, mut.rank, kernelrank.HeldOutPairs)
		t.Logf("mutant %s: %v", mut.name, got)
		if right(got) >= right(model) || wrong(got) <= wrong(model) {
			t.Errorf("mutant %s: right %d wrong %d, model right %d wrong %d; the test cannot tell them apart",
				mut.name, right(got), wrong(got), right(model), wrong(model))
		}
	}
}

// TestLeaveOneExperimentOut holds out each experiment in turn. A feature
// only the held-out experiment exercises has no rate and no band, so its
// pairs must come back unknown rather than ranked on a default.
func TestLeaveOneExperimentOut(t *testing.T) {
	ds := readCorpus(t)
	all := func(ds []kernelrank.Decision) []kernelrank.Decision {
		// Every candidate of a training experiment may be fitted.
		out := make([]kernelrank.Decision, len(ds))
		for i, d := range ds {
			d.Candidates = append([]kernelrank.Candidate(nil), d.Candidates...)
			for j := range d.Candidates {
				d.Candidates[j].Split = kernelrank.Fit
			}
			out[i] = d
		}
		return out
	}
	got, rs := kernelrank.LeaveOneOut(ds, func(train []kernelrank.Decision) kernelrank.Ranker {
		return kernelrank.Calibrate(l4, all(train), true).Rank
	})
	logResults(t, "structural model, leave one experiment out", got, rs)
	stock, _ := kernelrank.Score(ds, stockStepplan(), nil)
	t.Logf("stepplan form, same pairs: %v", stock)
	// Recorded, not endorsed: the five confident wrong calls are bands
	// fitted on other experiments and applied here. Three are
	// launch-overhead splits 0 against 1, 2 and 3 under a dram|l2 band of
	// x3.77; two are uncoalesced-load strides under an l2|l2 band of x1.02.
	// A band does not transfer across experiments on this corpus.
	want := kernelrank.Tally{Pairs: 130, Correct: 26, Backwards: 3, TooClose: 23, TieAgreed: 23, Overclaim: 2, Unknown: 53}
	if got != want {
		t.Errorf("leave one experiment out:\n got %v\nwant %v", got, want)
	}
}
