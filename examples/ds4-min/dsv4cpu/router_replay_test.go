package dsv4cpu

import (
	"fmt"
	"math"
	"reflect"
	"testing"
)

func ExampleRecordRouting() {
	rec, err := RecordRouting(42, []float32{0.5, 2.0, -0.5, 1.0}, nil, 2, 1.5)
	fmt.Printf("err=%v experts=%v margin_nonneg=%v\n", err, rec.Experts, rec.Margin >= 0)
	// Output: err=<nil> experts=[1 3] margin_nonneg=true
}

func ExampleReplayRouting() {
	ref, _ := RecordRouting(7, []float32{1.0, 0.999, 0.2}, nil, 1, 1.5)
	perturbed := []float32{0.998, 1.001, 0.2}
	dyn, _ := ReplayRouting(7, perturbed, nil, 1, 1.5, &ref, ReplayNone)
	r2, _ := ReplayRouting(7, perturbed, nil, 1, 1.5, &ref, ReplayExpertIDs)
	r3, _ := ReplayRouting(7, perturbed, nil, 1, 1.5, &ref, ReplayExpertsAndWeights)
	fmt.Println(dyn.Experts, r2.Experts, r3.Experts, r3.Margin < 0)
	// Output: [1] [0] [0] true
}

func TestRouterRecordMultiTokenSequence(t *testing.T) {
	const (
		tokens  = 16
		experts = 256
		topK    = 6
		scale   = float32(1.5)
	)
	bias := make([]float32, experts)
	for i := range bias {
		bias[i] = float32((i%13)-6) / 16
	}
	records := make([]RouterRecord, tokens)
	for tok := 0; tok < tokens; tok++ {
		logits := make([]float32, experts)
		for e := range logits {
			logits[e] = float32(((tok*37+e*19)%97)-48) / 8
		}
		origLogits := append([]float32(nil), logits...)
		rec, err := RecordRouting(tok, logits, bias, topK, scale)
		if err != nil {
			t.Fatalf("token %d: %v", tok, err)
		}
		// Mutate caller slice to confirm detachment.
		logits[0] = 999

		wantProbs := make([]float32, experts)
		if err := RouterProbabilities(wantProbs, origLogits); err != nil {
			t.Fatal(err)
		}
		wantIDs, wantW := make([]int, topK), make([]float32, topK)
		if err := SelectExperts(wantIDs, wantW, wantProbs, bias, scale); err != nil {
			t.Fatal(err)
		}
		if rec.Token != tok || !reflect.DeepEqual(rec.Scores, origLogits) ||
			!reflect.DeepEqual(rec.Probs, wantProbs) || !reflect.DeepEqual(rec.Experts, wantIDs) ||
			!reflect.DeepEqual(rec.Weights, wantW) {
			t.Fatalf("token %d record mismatch", tok)
		}
		if rec.Margin < 0 || math.IsNaN(float64(rec.Margin)) {
			t.Fatalf("token %d invalid margin %g", tok, rec.Margin)
		}
		records[tok] = rec
	}
	diff, err := CompareRouting(records[0], records[0])
	if err != nil || diff != (RoutingDiff{}) {
		t.Fatalf("self compare = %+v, err=%v", diff, err)
	}
}

type replayTestExpert struct {
	gate, up, down []float32
}

func makeReplayTestMoE(numExperts, dim, inter int) []replayTestExpert {
	state := uint64(0x526f7574657235)
	next := func() float32 {
		state = state*6364136223846793005 + 1442695040888963407
		v := int32(state >> 40)
		return float32(v) / float32(1<<23) * 0.4
	}
	out := make([]replayTestExpert, numExperts)
	for e := range out {
		gate := make([]float32, inter*dim)
		up := make([]float32, inter*dim)
		down := make([]float32, dim*inter)
		for i := range gate {
			gate[i] = next()
			up[i] = next()
		}
		for i := range down {
			down[i] = next()
		}
		// Give each expert a distinct signature so routing flips produce
		// unmistakable output jumps.
		sign := float32(1)
		if e%2 == 1 {
			sign = -1
		}
		for r := 0; r < dim; r++ {
			down[r*inter+(e%inter)] += sign * float32(0.8+0.1*float64(e%5))
		}
		out[e] = replayTestExpert{gate: gate, up: up, down: down}
	}
	return out
}

func evalReplayTestMoE(t *testing.T, experts []replayTestExpert, x []float32, rec RouterRecord, dim, inter int, expertDelta float32) []float32 {
	t.Helper()
	out := make([]float32, dim)
	gate := make([]float32, inter)
	up := make([]float32, inter)
	mid := make([]float32, inter)
	for slot, id := range rec.Experts {
		e := experts[id]
		for r := 0; r < inter; r++ {
			var g, u float32
			for c := 0; c < dim; c++ {
				g += (e.gate[r*dim+c] + expertDelta) * x[c]
				u += e.up[r*dim+c] * x[c]
			}
			gate[r], up[r] = g, u
		}
		if err := SwiGLU(mid, gate, up, 10); err != nil {
			t.Fatal(err)
		}
		for r := 0; r < inter; r++ {
			mid[r] *= rec.Weights[slot]
		}
		for r := 0; r < dim; r++ {
			var sum float32
			for c := 0; c < inter; c++ {
				sum += e.down[r*inter+c] * mid[c]
			}
			out[r] += sum
		}
	}
	return out
}

func maxAbsVec(a, b []float32) float64 {
	var m float64
	for i := range a {
		if d := math.Abs(float64(a[i]) - float64(b[i])); d > m {
			m = d
		}
	}
	return m
}

// TestRoutingReplaySeparatesFlipsFromExpertDrift verifies Row 5:
// a tiny router logit perturbation near a top-k boundary flips selected experts
// and creates a large MoE output jump, R2 (ReplayExpertIDs) removes the jump
// down to smooth weight drift, and R3 (ReplayExpertsAndWeights) zeroes router
// drift completely so pure expert numerical drift is isolated without masking
// real expert bugs.
func TestRoutingReplaySeparatesFlipsFromExpertDrift(t *testing.T) {
	const (
		numExperts = 16
		topK       = 6
		dim        = 16
		inter      = 12
		scale      = float32(1.5)
		numTokens  = 12
	)
	experts := makeReplayTestMoE(numExperts, dim, inter)
	bias := make([]float32, numExperts)
	for i := range bias {
		bias[i] = float32(i%4-2) * 0.05
	}

	inputs := make([][]float32, numTokens)
	refLogits := make([][]float32, numTokens)
	pertLogits := make([][]float32, numTokens)
	refRecords := make([]RouterRecord, numTokens)
	refOutputs := make([][]float32, numTokens)

	for tok := 0; tok < numTokens; tok++ {
		x := make([]float32, dim)
		for d := range x {
			x[d] = float32(((tok+1)*(d+3)%11)-5) * 0.25
		}
		inputs[tok] = x

		logits := make([]float32, numExperts)
		for e := range logits {
			logits[e] = float32(numExperts-e)*0.25 - 1.5
		}
		// Put even tokens right on the rank-(topK-1)/topK boundary so a tiny
		// router perturbation flips expert topK-1 with expert topK.
		if tok%2 == 0 {
			// Make biased probs[topK-1] and probs[topK] nearly tied.
			logits[topK-1] = 1.0002
			logits[topK] = 1.0000
			bias[topK-1] = 0
			bias[topK] = 0
		}
		refLogits[tok] = logits

		pert := append([]float32(nil), logits...)
		for e := range pert {
			if e%2 == 0 {
				pert[e] += 1e-3
			} else {
				pert[e] -= 1e-3
			}
		}
		pertLogits[tok] = pert

		rec, err := RecordRouting(tok, logits, bias, topK, scale)
		if err != nil {
			t.Fatal(err)
		}
		refRecords[tok] = rec
		refOutputs[tok] = evalReplayTestMoE(t, experts, x, rec, dim, inter, 0)
	}

	t.Run("clean_experts_separate_flips", func(t *testing.T) {
		var dynFlips, r2Flips, r3Flips int
		var dynMax, r2Max, r3Max float64
		var negMargins int
		for tok := 0; tok < numTokens; tok++ {
			dynRec, err := ReplayRouting(tok, pertLogits[tok], bias, topK, scale, &refRecords[tok], ReplayNone)
			if err != nil {
				t.Fatal(err)
			}
			r2Rec, err := ReplayRouting(tok, pertLogits[tok], bias, topK, scale, &refRecords[tok], ReplayExpertIDs)
			if err != nil {
				t.Fatal(err)
			}
			r3Rec, err := ReplayRouting(tok, pertLogits[tok], bias, topK, scale, &refRecords[tok], ReplayExpertsAndWeights)
			if err != nil {
				t.Fatal(err)
			}
			dDyn, err := CompareRouting(refRecords[tok], dynRec)
			if err != nil {
				t.Fatal(err)
			}
			dR2, err := CompareRouting(refRecords[tok], r2Rec)
			if err != nil {
				t.Fatal(err)
			}
			dR3, err := CompareRouting(refRecords[tok], r3Rec)
			if err != nil {
				t.Fatal(err)
			}
			dynFlips += dDyn.SetFlips
			r2Flips += dR2.SetFlips
			r3Flips += dR3.SetFlips
			if r3Rec.Margin < 0 {
				negMargins++
			}
			if dR3.MaxWeightAbs != 0 {
				t.Fatalf("token %d R3 changed weights by %g", tok, dR3.MaxWeightAbs)
			}
			outDyn := evalReplayTestMoE(t, experts, inputs[tok], dynRec, dim, inter, 0)
			outR2 := evalReplayTestMoE(t, experts, inputs[tok], r2Rec, dim, inter, 0)
			outR3 := evalReplayTestMoE(t, experts, inputs[tok], r3Rec, dim, inter, 0)
			dynMax = max(dynMax, maxAbsVec(refOutputs[tok], outDyn))
			r2Max = max(r2Max, maxAbsVec(refOutputs[tok], outR2))
			r3Max = max(r3Max, maxAbsVec(refOutputs[tok], outR3))
		}
		if dynFlips == 0 || negMargins == 0 {
			t.Fatalf("expected boundary routing flips: dynFlips=%d negMargins=%d", dynFlips, negMargins)
		}
		if r2Flips != 0 || r3Flips != 0 {
			t.Fatalf("forced replay had flips: r2=%d r3=%d", r2Flips, r3Flips)
		}
		if dynMax < 0.05 {
			t.Fatalf("routing flip jump too small: dynMax=%g", dynMax)
		}
		if r2Max >= dynMax/10 {
			t.Fatalf("R2 did not collapse flip jump: r2Max=%g dynMax=%g", r2Max, dynMax)
		}
		if r3Max != 0 {
			t.Fatalf("R3 with identical experts had non-zero output diff %g", r3Max)
		}
		t.Logf("clean experts: dynFlips=%d dynMax=%g r2Max=%g r3Max=%g", dynFlips, dynMax, r2Max, r3Max)
	})

	t.Run("drifted_experts_isolated_by_R3", func(t *testing.T) {
		const expertDelta = float32(2e-3)
		var r3VsPureExpert, r3Max, dynMax float64
		for tok := 0; tok < numTokens; tok++ {
			dynRec, err := ReplayRouting(tok, pertLogits[tok], bias, topK, scale, &refRecords[tok], ReplayNone)
			if err != nil {
				t.Fatal(err)
			}
			r3Rec, err := ReplayRouting(tok, pertLogits[tok], bias, topK, scale, &refRecords[tok], ReplayExpertsAndWeights)
			if err != nil {
				t.Fatal(err)
			}
			pureExpertOut := evalReplayTestMoE(t, experts, inputs[tok], refRecords[tok], dim, inter, expertDelta)
			r3Out := evalReplayTestMoE(t, experts, inputs[tok], r3Rec, dim, inter, expertDelta)
			dynOut := evalReplayTestMoE(t, experts, inputs[tok], dynRec, dim, inter, expertDelta)
			r3VsPureExpert = max(r3VsPureExpert, maxAbsVec(pureExpertOut, r3Out))
			r3Max = max(r3Max, maxAbsVec(refOutputs[tok], r3Out))
			dynMax = max(dynMax, maxAbsVec(refOutputs[tok], dynOut))
		}
		// R3 must exactly equal pure expert numerical drift (neither hiding it
		// nor contaminating it with routing flips).
		if r3VsPureExpert != 0 {
			t.Fatalf("R3 diverged from pure expert drift by %g", r3VsPureExpert)
		}
		if r3Max <= 1e-4 {
			t.Fatalf("R3 masked planted expert drift: r3Max=%g", r3Max)
		}
		if dynMax <= r3Max*5 {
			t.Fatalf("expected unforced flips to dwarf pure expert drift: dynMax=%g r3Max=%g", dynMax, r3Max)
		}
		t.Logf("drifted experts (delta=%g): dynMax=%g r3Max=%g r3_vs_pure=%g", expertDelta, dynMax, r3Max, r3VsPureExpert)
	})
}

func TestRoutingReplayValidation(t *testing.T) {
	ref, err := RecordRouting(0, []float32{1, 2, 3}, nil, 2, 1.5)
	if err != nil {
		t.Fatal(err)
	}
	badID := ref
	badID.Experts = []int{0, 3}
	dupID := ref
	dupID.Experts = []int{1, 1}
	badWeight := ref
	badWeight.Weights = []float32{1, -0.1}
	shortWeight := ref
	shortWeight.Weights = []float32{1}

	for _, tc := range []struct {
		name   string
		forced *RouterRecord
		mode   RoutingReplayMode
		logits []float32
	}{
		{"nil forced R2", nil, ReplayExpertIDs, []float32{1, 2, 3}},
		{"nil forced R3", nil, ReplayExpertsAndWeights, []float32{1, 2, 3}},
		{"unknown mode", &ref, RoutingReplayMode(99), []float32{1, 2, 3}},
		{"out of range expert", &badID, ReplayExpertIDs, []float32{1, 2, 3}},
		{"duplicate expert", &dupID, ReplayExpertIDs, []float32{1, 2, 3}},
		{"negative forced weight", &badWeight, ReplayExpertsAndWeights, []float32{1, 2, 3}},
		{"short forced weight", &shortWeight, ReplayExpertsAndWeights, []float32{1, 2, 3}},
		{"nan logit in R3", &ref, ReplayExpertsAndWeights, []float32{1, float32(math.NaN()), 3}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := ReplayRouting(0, tc.logits, nil, 2, 1.5, tc.forced, tc.mode); err == nil {
				t.Fatal("accepted invalid replay input")
			}
		})
	}
	if _, err := CompareRouting(ref, RouterRecord{}); err == nil {
		t.Fatal("CompareRouting accepted mismatched records")
	}
}
