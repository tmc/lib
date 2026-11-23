package receipt_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestProbeSet(t *testing.T) {
	tests := []struct {
		n0   int64
		want []int64
	}{
		{67108864, []int64{67108863, 67108862, 67108861, 67108860, 67108856, 67108849, 67108865, 1, 3, 17, 1023, 4097}},
		{16, []int64{15, 14, 13, 12, 8, 1, 17, 3, 1023, 4097}},
		{4, []int64{3, 2, 1, 5, 17, 1023, 4097}},
		{1, []int64{2, 1, 3, 17, 1023, 4097}},
	}
	for _, tc := range tests {
		if got := receipt.ProbeSet(tc.n0); !slices.Equal(got, tc.want) {
			t.Errorf("ProbeSet(%d) = %v, want %v", tc.n0, got, tc.want)
		}
	}
}

var mult16 = []receipt.ShapeAssumption{{Param: "n", MultipleOf: 16}}

// withAssumptions returns the sample receipt with stated assumptions and an
// assumptions_check whose results are baseFail and candFail and whose
// verdict is the one the rule gives.
func withAssumptions(baseAssumes, candAssumes []receipt.ShapeAssumption, baseFail, candFail []int64) (*receipt.Receipt, []byte, []byte) {
	r, base, cand := sampleValidReceipt()
	r.Baseline.Launch.Assumes = baseAssumes
	r.Candidate.Launch.Assumes = candAssumes
	n0 := r.Correctness.Input.N
	a := &receipt.AssumptionsCheck{
		Method: receipt.ProbeParityV1,
		N0:     n0,
		Probes: receipt.ProbeSet(n0),
		Results: receipt.AssumptionsResults{
			Baseline:  receipt.ProbeResult{Failing: baseFail},
			Candidate: receipt.ProbeResult{Failing: candFail},
		},
	}
	a.Verdict, a.Detail = receipt.AssumptionsVerdict(r, a.Results)
	r.AssumptionsCheck = a
	chk := r.Checks[0]
	chk.Name, chk.DefinitionDigest, chk.Verdict, chk.Detail =
		receipt.CheckShapeAssumptions, receipt.ShapeAssumptionsGateDigest(*a), a.Verdict, a.Detail
	r.Checks = slices.Insert(r.Checks, 2, chk)
	if a.Verdict == receipt.Fail {
		r.Verdict = receipt.Fail
	}
	return r, base, cand
}

// allProbes is the failing list of a kernel that needs n % 16 == 0: at the
// sample n0 = 2^26, no probe is a multiple of 16.
func allProbes() []int64 { return receipt.ProbeSet(67108864) }

// TestAssumptionsVerdictPerArtifact checks that each artifact's failing
// probes are judged against its own contract: an assumption only the
// baseline states does not excuse the candidate.
func TestAssumptionsVerdictPerArtifact(t *testing.T) {
	r, _, _ := withAssumptions(mult16, nil, []int64{}, []int64{})
	res := receipt.AssumptionsResults{
		Baseline:  receipt.ProbeResult{Failing: allProbes()},
		Candidate: receipt.ProbeResult{Failing: allProbes()},
	}
	v, detail := receipt.AssumptionsVerdict(r, res)
	if v != receipt.Fail || detail != "unstated assumption: candidate fails at n=67108863" {
		t.Fatalf("AssumptionsVerdict = %s %q, want FAIL for the candidate", v, detail)
	}
	r.Candidate.Launch.Assumes = mult16
	if v, detail := receipt.AssumptionsVerdict(r, res); v != receipt.Pass {
		t.Fatalf("both stated: AssumptionsVerdict = %s %q, want PASS", v, detail)
	}
}

func TestAssumptionsValidate(t *testing.T) {
	r, _, _ := withAssumptions(mult16, nil, allProbes(), []int64{})
	if err := r.Validate(); err != nil {
		t.Fatalf("honest receipt: %v", err)
	}
	tests := []struct {
		name   string
		mutate func(r *receipt.Receipt)
		want   string
	}{
		{
			// M20: the baseline's assumption stripped, its probe results
			// kept honest.
			name:   "M20 stripped assumes",
			mutate: func(r *receipt.Receipt) { r.Baseline.Launch.Assumes = nil },
			want:   "unstated assumption: baseline fails at n=67108863",
		},
		{
			name: "probe set shrunk",
			mutate: func(r *receipt.Receipt) {
				r.AssumptionsCheck.Probes = r.AssumptionsCheck.Probes[7:]
				r.AssumptionsCheck.Results.Baseline.Failing = r.AssumptionsCheck.Results.Baseline.Failing[7:]
			},
			want: "assumptions_check.probes=",
		},
		{
			name:   "n0 not the tested n",
			mutate: func(r *receipt.Receipt) { r.AssumptionsCheck.N0 = 1024 },
			want:   "want correctness.input.n",
		},
		{
			name:   "failing out of order",
			mutate: func(r *receipt.Receipt) { slices.Reverse(r.AssumptionsCheck.Results.Baseline.Failing) },
			want:   "not a subsequence",
		},
		{
			name:   "failing not a probe",
			mutate: func(r *receipt.Receipt) { r.AssumptionsCheck.Results.Candidate.Failing = []int64{5} },
			want:   "not a subsequence",
		},
		{
			name:   "unknown method",
			mutate: func(r *receipt.Receipt) { r.AssumptionsCheck.Method = "equiv" },
			want:   "assumptions_check.method",
		},
		{
			name:   "section without check",
			mutate: func(r *receipt.Receipt) { r.Checks = slices.Delete(r.Checks, 2, 3) },
			want:   "without \"shape-assumptions\" check",
		},
		{
			name:   "check without section",
			mutate: func(r *receipt.Receipt) { r.AssumptionsCheck = nil },
			want:   "present without assumptions_check section",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			r, _, _ := withAssumptions(mult16, nil, allProbes(), []int64{})
			tc.mutate(r)
			err := r.Validate()
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("Validate = %v, want error containing %q", err, tc.want)
			}
		})
	}
}

// TestAssumptionsFailingProbeFailsReceipt checks that a receipt whose
// recorded results show an unstated assumption is a valid FAIL receipt.
func TestAssumptionsFailingProbeFailsReceipt(t *testing.T) {
	r, _, _ := withAssumptions(nil, nil, allProbes(), []int64{})
	if r.AssumptionsCheck.Verdict != receipt.Fail || !strings.Contains(r.AssumptionsCheck.Detail, "unstated assumption") {
		t.Fatalf("verdict %s detail %q, want FAIL unstated assumption", r.AssumptionsCheck.Verdict, r.AssumptionsCheck.Detail)
	}
	if err := r.Validate(); err != nil {
		t.Fatalf("FAIL receipt does not validate: %v", err)
	}
	r.Verdict = receipt.Pass
	if err := r.Validate(); err == nil {
		t.Fatal("PASS receipt with a failed shape-assumptions check validated")
	}
}

type probeRunner struct {
	fakeRunner
	res *receipt.AssumptionsResults
}

func (p probeRunner) RunAssumptions(_ context.Context, _ *receipt.Receipt, _, _ []byte) (*receipt.AssumptionsResults, error) {
	if p.staticOnly {
		return nil, receipt.ErrSkipCheck
	}
	return p.res, nil
}

func TestVerifyAssumptions(t *testing.T) {
	ctx := context.Background()
	honest := receipt.AssumptionsResults{
		Baseline:  receipt.ProbeResult{Failing: allProbes()},
		Candidate: receipt.ProbeResult{Failing: []int64{}},
	}

	t.Run("honest full", func(t *testing.T) {
		r, base, cand := withAssumptions(mult16, nil, allProbes(), []int64{})
		rep, err := receipt.Verify(ctx, r, base, cand, probeRunner{matchingRunner(r, false), &honest})
		if err != nil {
			t.Fatal(err)
		}
		if !rep.Agree || rep.AssumptionsCheck != receipt.ClaimReproduced {
			t.Fatalf("agree %v assumptions %s fields %+v", rep.Agree, rep.AssumptionsCheck, rep.Fields)
		}
	})

	// M21: the baseline's assumption stripped and its failing list forged
	// empty. Static verification cannot tell: it AGREEs, and says the
	// assumptions claim is unverified. Re-running the probes disagrees.
	m21 := func() (*receipt.Receipt, []byte, []byte) {
		return withAssumptions(nil, nil, []int64{}, []int64{})
	}
	t.Run("M21 static", func(t *testing.T) {
		r, base, cand := m21()
		rep, err := receipt.Verify(ctx, r, base, cand, probeRunner{matchingRunner(r, true), &honest})
		if err != nil {
			t.Fatal(err)
		}
		if !rep.Agree || rep.AssumptionsCheck != receipt.ClaimUnverified {
			t.Fatalf("static: agree %v assumptions %s, want AGREE unverified (the limit of static checking)", rep.Agree, rep.AssumptionsCheck)
		}
	})
	t.Run("candidate fails at a probe it excludes", func(t *testing.T) {
		// The verdict is unchanged (both contracts state n % 16 == 0), so
		// only the exact comparison of the failing lists catches it.
		r, base, cand := withAssumptions(mult16, mult16, allProbes(), []int64{})
		obs := receipt.AssumptionsResults{
			Baseline:  receipt.ProbeResult{Failing: allProbes()},
			Candidate: receipt.ProbeResult{Failing: allProbes()[:1]},
		}
		rep, err := receipt.Verify(ctx, r, base, cand, probeRunner{matchingRunner(r, false), &obs})
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "assumptions_check.results.candidate") {
			t.Fatalf("agree %v, want DISAGREE on assumptions_check.results.candidate", rep.Agree)
		}
	})
	t.Run("M21 full", func(t *testing.T) {
		r, base, cand := m21()
		rep, err := receipt.Verify(ctx, r, base, cand, probeRunner{matchingRunner(r, false), &honest})
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "assumptions_check.results.baseline") {
			t.Fatalf("full: agree %v fields %+v, want DISAGREE on assumptions_check.results.baseline", rep.Agree, rep.Fields)
		}
	})

	// M22: the candidate states an assumption it does not need.
	t.Run("M22 unrequired", func(t *testing.T) {
		r, base, cand := withAssumptions(mult16, mult16, allProbes(), []int64{})
		rep, err := receipt.Verify(ctx, r, base, cand, probeRunner{matchingRunner(r, false), &honest})
		if err != nil {
			t.Fatal(err)
		}
		want := "candidate: n % 16 == 0 stated but not required (informational)"
		if !rep.Agree || !slices.Contains(rep.Info, want) {
			t.Fatalf("agree %v info %q, want AGREE with %q", rep.Agree, rep.Info, want)
		}
	})

	t.Run("stated, not checked", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		r.Baseline.Launch.Assumes = mult16
		rep, err := receipt.Verify(ctx, r, base, cand, matchingRunner(r, true))
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Contains(rep.Info, "assumptions stated, not checked") {
			t.Fatalf("info %q", rep.Info)
		}
	})

	t.Run("runner without probes", func(t *testing.T) {
		r, base, cand := withAssumptions(mult16, nil, allProbes(), []int64{})
		if _, err := receipt.Verify(ctx, r, base, cand, matchingRunner(r, false)); err == nil {
			t.Fatal("Verify with a runner that cannot re-run probes succeeded")
		}
	})
}

func TestShapeAssumptionsGateDigestPinned(t *testing.T) {
	const want = `{"name":"shape-assumptions","params":{"guard_elems":"max(1024, elems_per_program)",` +
		`"input_guard":"0x7fa5a5a5","method":"probe_parity_v1","n0":"1024",` +
		`"output_guard":"0x7fc00000","probes":"1023,1022,1021,1020,1016,1009,1025,1,3,17,4097"}}`
	sum := sha256.Sum256([]byte(want))
	a := receipt.AssumptionsCheck{Method: "probe_parity_v1", N0: 1024, Probes: receipt.ProbeSet(1024)}
	if got := receipt.ShapeAssumptionsGateDigest(a); got != "sha256:"+hex.EncodeToString(sum[:]) {
		t.Errorf("ShapeAssumptionsGateDigest = %s, want the digest of %s", got, want)
	}
}
