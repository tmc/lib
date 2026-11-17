package rank

import (
	"slices"
	"strings"
	"testing"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	ptxasinfo "github.com/tmc/lib/nvidia/x/isa/ptx"
)

func TestCubinRegisters(t *testing.T) {
	// The largest "register count" cuobjdump lists for each image.
	for name, want := range map[string]int{
		"kernels_sm90a":  22,
		"kernels_sm121a": 22,
		"reqntid_sm90a":  8,
		"reqntid_sm121a": 8,
	} {
		if got, err := CubinRegisters(fixtureCubin(t, name)); err != nil || got != want {
			t.Errorf("%s: %d registers, error %v; want %d", name, got, err, want)
		}
	}
	if got, err := CubinRegisters([]byte("junk")); err == nil || !strings.Contains(err.Error(), "cubin registers") {
		t.Errorf("junk: %d registers, error %v; want an error", got, err)
	}
}

// TestStaticGateHintResources checks that a megakernel with a load hint
// passes the beam filter only with a recorded register count within the
// launch's limit and on a target its spelling assembles for, and that a
// megakernel without one is not held to either.
func TestStaticGateHintResources(t *testing.T) {
	hinted := func(name string, regs int, s cudalower.LoadSpelling) StructuralBeamCandidate {
		c := withImpl(implTestCandidate(t, name), name, func(m *cudalower.Megakernel) {
			m.Stages[0].Impl.Hints = []cudalower.LoadHint{{Tensor: "w2", Policy: cudalower.L2PolicyEvictFirst, Spelling: s}}
		})
		c.Registers = regs
		return c
	}
	plain := implTestCandidate(t, "plain") // no hint, no count
	multi := implTestCandidate(t, "multi")
	multi.Megakernel = nil
	beam := []StructuralBeamCandidate{
		plain, multi,
		hinted("unmeasured", 0, cudalower.SpellCSNC),
		hinted("r40", 40, cudalower.SpellCSNC),
		hinted("r128", 128, cudalower.SpellCSNC),
		hinted("r129", 129, cudalower.SpellCSNC),
		hinted("r255", 255, cudalower.SpellCSNC),
		hinted("policy", 40, cudalower.SpellPolicyNC),
	}
	reports := map[string]ptxasinfo.Report{}
	for _, c := range beam {
		reports[c.Name] = cleanReport(t, c.Variants())
	}
	tests := []struct {
		name     string
		arch     string
		gate     StaticGate
		kept     []string
		rejected map[string]string
	}{
		{"default", "sm_90a", StaticGate{}, []string{"plain", "multi", "r40", "r128", "r129", "r255", "policy"}, map[string]string{
			"unmeasured": "registers not recorded for a megakernel with load hints, limit 255",
		}},
		{"two blocks an SM", "sm_90a", StaticGate{MinCTAsPerSM: 2}, []string{"plain", "multi", "r40", "r128", "policy"}, map[string]string{
			"unmeasured": "registers not recorded for a megakernel with load hints, limit 128",
			"r129":       "registers 129 > limit 128 with load hints (256 threads a block)",
			"r255":       "registers 255 > limit 128 with load hints (256 threads a block)",
		}},
		// cleanReport gives every kernel 64 registers, so the limit stays above that.
		{"max registers", "sm_90a", StaticGate{MaxRegisters: 100}, []string{"plain", "multi", "r40", "policy"}, map[string]string{
			"unmeasured": "registers not recorded for a megakernel with load hints, limit 100",
			"r128":       "registers 128 > limit 100 with load hints (256 threads a block)",
			"r129":       "registers 129 > limit 100 with load hints (256 threads a block)",
			"r255":       "registers 255 > limit 100 with load hints (256 threads a block)",
		}},
	}
	for _, tt := range tests {
		kept, rejected := FilterStructuralBeamByPTXAS(beam, reports, tt.arch, tt.gate)
		var names []string
		for _, c := range kept {
			names = append(names, c.Name)
		}
		if !slices.Equal(names, tt.kept) {
			t.Errorf("%s: kept %v, want %v", tt.name, names, tt.kept)
		}
		if len(rejected) != len(tt.rejected) {
			t.Errorf("%s: rejected %d candidates, want %d", tt.name, len(rejected), len(tt.rejected))
		}
		for _, r := range rejected {
			if want := tt.rejected[r.Candidate.Name]; r.Reason() != want {
				t.Errorf("%s: %s rejected for %q, want %q", tt.name, r.Candidate.Name, r.Reason(), want)
			}
		}
	}

	// A target the policy spellings do not assemble for. The fixture's
	// ptxas reports are for sm_90a, so ask the gate directly.
	for _, tt := range []struct {
		c    StructuralBeamCandidate
		want []string
	}{
		{hinted("policy", 40, cudalower.SpellPolicyNC), []string{"stage 0: Hint w2 evict_first policy_nc: policy_nc needs sm_90 or later, not sm_89"}},
		{hinted("cs", 40, cudalower.SpellCSNC), nil},
		{plain, nil},
		{multi, nil},
	} {
		if got := (StaticGate{}).resourceRefusals(tt.c, "sm_89"); !slices.Equal(got, tt.want) {
			t.Errorf("%s on sm_89: refused %q, want %q", tt.c.Name, got, tt.want)
		}
	}
}
