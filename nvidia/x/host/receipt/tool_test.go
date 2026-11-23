package receipt_test

import (
	"context"
	"fmt"
	"math/rand/v2"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// withoutToolInfo returns rep with the tool_sha256 info lines and the
// verifier identity removed: everything tool_sha256 must not affect.
func withoutToolInfo(rep *receipt.VerifyReport) receipt.VerifyReport {
	out := *rep
	out.Verifier = nil
	out.Info = nil
	for _, s := range rep.Info {
		if !strings.Contains(s, ".tool_sha256 ") {
			out.Info = append(out.Info, s)
		}
	}
	return out
}

func randomDigest(rng *rand.Rand) string {
	return fmt.Sprintf("sha256:%016x%016x%016x%016x", rng.Uint64(), rng.Uint64(), rng.Uint64(), rng.Uint64())
}

// TestVerifyIgnoresToolDigest (M26, M27): forging every recorded
// tool_sha256, or setting it to this verifier's own digest, changes nothing
// in the report but the tool info lines, in full and static mode.
func TestVerifyIgnoresToolDigest(t *testing.T) {
	self, err := receipt.ToolDigest("")
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	res := receipt.AssumptionsResults{Baseline: receipt.ProbeResult{Failing: []int64{}}, Candidate: receipt.ProbeResult{Failing: []int64{}}}
	runner := func(r *receipt.Receipt, static bool) receipt.Runner {
		f := matchingRunner(r, static)
		if r.Timing.GateVersion() < 3 {
			return f
		}
		tim := *r.Timing
		f.timObs = &tim
		return probeRunner{f, &res}
	}
	for _, static := range []bool{false, true} {
		for _, sample := range []func() (*receipt.Receipt, []byte, []byte){sampleValidReceipt, sampleV3Receipt} {
			r, base, cand := sample()
			want, err := receipt.Verify(context.Background(), r, base, cand, runner(r, static))
			if err != nil {
				t.Fatal(err)
			}
			if !want.Agree {
				t.Fatalf("static=%v: the honest receipt disagrees: %+v", static, want.Fields)
			}
			for name, digest := range map[string]func() string{
				"forged":         func() string { return randomDigest(rng) },
				"verifier's own": func() string { return self },
			} {
				f := cloneReceipt(r)
				for i := range f.Checks {
					f.Checks[i].ToolSHA256 = digest()
				}
				got, err := receipt.Verify(context.Background(), f, base, cand, runner(f, static))
				if err != nil {
					t.Fatal(err)
				}
				if g, w := withoutToolInfo(got), withoutToolInfo(want); !reflect.DeepEqual(g, w) {
					t.Errorf("static=%v, %s tool_sha256 changed the report:\n got %+v\nwant %+v", static, name, g, w)
				}
				if name == "verifier's own" && !strings.Contains(strings.Join(got.Info, "\n"), "matches this verifier (not a check)") {
					t.Errorf("static=%v: no info line says the digest matches this verifier: %q", static, got.Info)
				}
			}
		}
	}
}

func TestVerifyToolInfo(t *testing.T) {
	r, base, cand := sampleValidReceipt()
	for i := range r.Checks {
		r.Checks[i].ToolSHA256 = "sha256:" + strings.Repeat("ab", 32)
	}
	r.Checks[1].ToolSHA256 = "sha256:" + strings.Repeat("cd", 32)
	rep, err := receipt.Verify(context.Background(), r, base, cand, matchingRunner(r, true))
	if err != nil {
		t.Fatal(err)
	}
	if !rep.Agree || rep.Verifier == nil || !receipt.ValidDigest(rep.Verifier.ToolSHA256) {
		t.Fatalf("agree %v verifier %+v", rep.Agree, rep.Verifier)
	}
	want := []string{
		"checks[0,2].tool_sha256 sha256:" + strings.Repeat("ab", 32) + " recorded by producer, not checked; this verify ran " +
			rep.Verifier.Tool + " " + rep.Verifier.ToolSHA256,
		"checks[1].tool_sha256 sha256:" + strings.Repeat("cd", 32) + " recorded by producer, not checked; this verify ran " +
			rep.Verifier.Tool + " " + rep.Verifier.ToolSHA256,
	}
	var got []string
	for _, s := range rep.Info {
		if strings.Contains(s, ".tool_sha256 ") {
			got = append(got, s)
		}
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("tool info = %q, want %q", got, want)
	}
}
