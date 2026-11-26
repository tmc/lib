package lean_test

import (
	"context"
	"os/exec"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/ir/lean"
)

func TestObligationMutations(t *testing.T) {
	mod, c := buildBF16MatmulModule(t)
	site := func(i int) contract.Site { return contract.Site{PTXEntry: c.KernelName, PC: &i} }
	c.Assumptions = []contract.Assumption{{
		ID: "resident", Kind: "required_coresidency", Target: c.TargetArch,
		Params: contract.AssumptionParams{ResidentCTAs: 2}, Rationale: "test launch premise",
	}}
	c.Obligations = []contract.Obligation{
		{ID: "phase", Kind: "mbarrier_phase", MBarrierPhase: &contract.MBarrierPhase{
			Init: site(0), Arrive: site(1), Wait: site(2), Barrier: "barrier", Scope: "cta", Arrivals: 1,
		}},
		{ID: "residency", Kind: "cta_residency", AssumptionIDs: []string{"resident"}, CTAResidency: &contract.CTAResidency{
			CTAs: 4, Waits: []contract.CTAWait{{Waiter: 0, Producer: 1}},
		}},
	}
	src := ".version 9.4\n.target " + c.TargetArch + "\n.address_size 64\n.visible .entry " + c.KernelName + `() {
	.shared .align 8 .b64 barrier;
	.reg .b64 %state;
	.reg .pred %done;
	mbarrier.init.shared::cta.b64 [barrier], 1;
	mbarrier.arrive.release.cta.shared::cta.b64 %state, [barrier];
	mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %done, [barrier], 0;
	ret;
}`
	for _, tt := range []struct{ name, from, to, want string }{
		{"dropped-wait", "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %done, [barrier], 0;", "", "acquire parity wait"},
		{"wrong-phase", "%done, [barrier], 0", "%done, [barrier], 1", "phase or transaction mismatch"},
		{"wrong-scope", "acquire.cta", "acquire.cluster", "scope different"},
		{"unbacked-residency", "", "", "no residency guarantee"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			mutant := c
			mutant.Obligations = append([]contract.Obligation(nil), c.Obligations...)
			code := src
			if tt.from != "" {
				code = strings.Replace(src, tt.from, tt.to, 1)
				if code == src {
					t.Fatal("mutation did not change PTX")
				}
			} else {
				mutant.Obligations[1].AssumptionIDs = nil
			}
			cert, err := lean.Verify(context.Background(), mod, mutant, lean.VerifyOptions{PTX: []byte(code), DisableLean: true})
			if err == nil || !strings.Contains(err.Error(), tt.want) || cert != nil {
				t.Fatalf("mutant returned certificate %+v and error %v, want %q", cert, err, tt.want)
			}
		})
	}
	t.Run("live-lean", func(t *testing.T) {
		if _, err := exec.LookPath("lean"); err != nil {
			t.Skip("Lean unavailable")
		}
		cert, err := lean.Verify(context.Background(), mod, c, lean.VerifyOptions{PTX: []byte(src), RequireLean: true})
		if err != nil {
			t.Fatal(err)
		}
		digest, err := c.CanonicalDigest()
		if err != nil {
			t.Fatal(err)
		}
		if err := cert.VerifyContractDigest(c, []byte(src)); err != nil {
			t.Fatal(err)
		}
		if err := cert.VerifyContractDigest(c, []byte(src+" ")); err == nil {
			t.Fatal("accepted mismatched artifact")
		}

		if !cert.ZeroSorryAx || cert.AxiomAllowlist != "passed" || cert.ContractDigest != digest ||
			cert.ArtifactDigest != contract.SHA256Hex([]byte(src)) || len(cert.ObligationEvidence) != 2 || cert.ObligationEvidence[0].Kind != "event_model" {
			t.Fatalf("incomplete evidence: %+v", cert)
		}
	})
}
