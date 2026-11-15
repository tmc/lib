package main

// Cross-precision agreement. These need a real model, so they skip unless
// LAYA_MODEL names a directory holding one:
//
//	LAYA_MODEL=$HOME/laya go test -run Precision
//
// The point of the comparison is the continuous output, not the choice. A
// choice that agrees proves nothing on its own: these questions are decided by
// wide margins, and no rounding of a GEMM operand moves an argmax that is not
// close. So the margin is reported alongside every verdict, and the threshold
// is on the numbers a reply reports: the calibrated probabilities, the
// confidence and a score question's score.

import (
	"math"
	"os"
	"testing"
)

// scored is what one precision produced for one request: the rendered reply,
// which is the decision as a caller sees it, and the numbers in it at full
// width, per question.
type scored struct {
	reply string
	probs [][]float64
	conf  []float64
	score []float64 // the expected index for a score question, NaN for others
}

// runPrecision loads the model at prec, answers testdata/bench.json, and
// closes it again before returning. The model is closed eagerly rather than
// through t.Cleanup so that two precisions never hold a context at once.
func runPrecision(t *testing.T, prec precision) scored {
	t.Helper()
	dir := os.Getenv("LAYA_MODEL")
	if dir == "" {
		t.Skip("set LAYA_MODEL to a directory holding model.safetensors")
	}
	m, err := newModel(dir, prec)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := m.Close(); err != nil {
			t.Error(err)
		}
	}()

	req := benchRequest(t)
	reply, err := m.Predict(req)
	if err != nil {
		t.Fatal(err)
	}

	r, err := parseRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	rows, err := m.forward(benchBatch(t, m, req))
	if err != nil {
		t.Fatal(err)
	}
	sc := scored{reply: string(reply)}
	for i, q := range r.questions {
		logits, _ := m.score(rows[i], len(q.opts))
		p, conf := m.cfg.calibrate(q.typ, logits)
		sc.probs = append(sc.probs, p)
		sc.conf = append(sc.conf, conf)
		score := math.NaN()
		if q.typ == 1 {
			score = expectedScore(p)
		}
		sc.score = append(sc.score, score)
	}
	return sc
}

// compare reports how far want and got drifted apart, and fails if any
// probability, confidence or score moved by more than tol or if a choice
// flipped.
func compare(t *testing.T, name string, want, got scored, tol float64) {
	t.Helper()
	if len(want.probs) != len(got.probs) {
		t.Fatalf("%s: %d questions, want %d", name, len(got.probs), len(want.probs))
	}
	var dp, dc, ds, tightest float64 = 0, 0, 0, 1
	for i := range want.probs {
		w, g := want.probs[i], got.probs[i]
		if len(w) != len(g) {
			t.Fatalf("%s: question %d has %d options, want %d", name, i, len(g), len(w))
		}
		top, second, am, gm := 0.0, 0.0, 0, 0
		for j := range w {
			dp = math.Max(dp, math.Abs(w[j]-g[j]))
			if w[j] > top {
				top, second, am = w[j], top, j
			} else if w[j] > second {
				second = w[j]
			}
			if g[j] > g[gm] {
				gm = j
			}
		}
		tightest = math.Min(tightest, top-second)
		dc = math.Max(dc, math.Abs(want.conf[i]-got.conf[i]))
		if !math.IsNaN(want.score[i]) {
			ds = math.Max(ds, math.Abs(want.score[i]-got.score[i]))
		}
		if am != gm {
			t.Errorf("%s: question %d chose option %d, want %d", name, i, gm, am)
		}
	}
	t.Logf("%s: largest shift in a probability %.2e, a confidence %.2e, a score %.2e; "+
		"tightest top-1 margin %.3f; reply %s",
		name, dp, dc, ds, tightest, sameOrNot(want.reply == got.reply))
	if tightest > 0.5 {
		t.Logf("%s: every question is decided by a margin wider than 0.5, so the "+
			"agreeing choices above are not evidence -- the probability shift is", name)
	}
	if worst := max(dp, dc, ds); worst > tol {
		t.Errorf("%s: largest shift %.2e exceeds %.2e", name, worst, tol)
	}
}

func sameOrNot(same bool) string {
	if same {
		return "identical"
	}
	return "differs"
}

// TestPrecisionFastAgreesWithExact measures the drift the default and half
// paths carry, so that a later change to the compute type has a recorded
// figure to be judged against rather than an absolute threshold pulled from
// nowhere.
//
// The bound is 3e-3 for both, derived from the rounding rather than from one
// run. Both paths round every product operand to an 11-bit significand
// (u = 2^-11; cuBLAS FastTF32 rounds to nearest), which over 60 residual
// blocks predicts a relative error near sqrt(60)*u/sqrt(3) = 2e-3 in the
// final hidden state; 1.2e-3 to 2.1e-3 is measured. Which way each rounding
// goes is fixed by the input bits, so the shift below is one draw: over 12
// one-ulp perturbations of the embedding output, the largest shift has mean
// 1.3e-3 and deviation 4e-4 for fast, and 1.0e-3 and 4.5e-4 for half. 3e-3 is
// four deviations above the mean.
func TestPrecisionFastAgreesWithExact(t *testing.T) {
	const tol = 3e-3
	want := runPrecision(t, exact)
	compare(t, "fast vs exact", want, runPrecision(t, fast), tol)
	compare(t, "half vs exact", want, runPrecision(t, half), tol)
}
