package servestrategy

import (
	"slices"
	"testing"
)

// illegalCases has at least one strategy per reason, each illegal on
// one GB10 for that reason.
func illegalCases() []struct {
	name string
	s    Strategy
	want Reason
} {
	b := Baseline()
	with := func(f func(*Strategy)) Strategy { s := b; f(&s); return s }
	return []struct {
		name string
		s    Strategy
		want Reason
	}{
		{"chunk-over-alloc", with(func(s *Strategy) { s.ChunkRows = 1024 }), ReasonSettings},
		{"green-prefix", with(func(s *Strategy) { s.GreenDecodeSMs, s.Prefix = "24", "block" }), ReasonSettings},
		{"green-fp8-weights", with(func(s *Strategy) { s.GreenDecodeSMs, s.WeightDType = "24", "fp8" }), ReasonSettings},
		{"slots-over-64", with(func(s *Strategy) { s.Slots = 65 }), ReasonSettings},
		{"f32-prefix", with(func(s *Strategy) { s.Precision, s.Prefix = "f32", "block" }), ReasonGenericPrefix},
		{"f16-prefix", with(func(s *Strategy) { s.Precision, s.Prefix = "f16", "block" }), ReasonGenericPrefix},
		{"bf16-paged-prefix", with(func(s *Strategy) { s.Prefix = "paged" }), ReasonBF16PagedPrefix},
		{"fp8-paged-prefix", with(func(s *Strategy) { s.Precision, s.Prefix = "fp8", "paged" }), ReasonBF16PagedPrefix},
		{"f32-paged-prefix-dense-kv", with(func(s *Strategy) { s.Precision, s.Prefix = "f32", "paged" }), ReasonPagedPrefixKV},
		{"f32-tp", with(func(s *Strategy) { s.Precision, s.TensorParallel = "f32", 2 }), ReasonGenericTP},
		{"pd-fp8-weights", with(func(s *Strategy) { s.PDRoles, s.WeightDType = "split", "fp8" }), ReasonPD},
		{"pd-one-gpu", with(func(s *Strategy) { s.PDRoles = "split" }), ReasonPDGPUs},
		{"f32-green", with(func(s *Strategy) { s.Precision, s.GreenDecodeSMs = "f32", "24" }), ReasonGenericGreen},
		{"f16-green", with(func(s *Strategy) { s.Precision, s.GreenDecodeSMs = "f16", "24" }), ReasonGenericGreen},
		{"batch-invariant", with(func(s *Strategy) { s.BatchInvariant = true }), ReasonBatchInvariant},
		{"batch-invariant-f32", with(func(s *Strategy) { s.Precision, s.BatchInvariant = "f32", true }), ReasonBatchInvariant},
		{"fp8-kv", with(func(s *Strategy) { s.KV = "fp8" }), ReasonFP8KV},
		{"pp", with(func(s *Strategy) { s.Stages = 2 }), ReasonPPFlag},
		{"pp-block-prefix", with(func(s *Strategy) { s.Stages, s.Prefix = 2, "block" }), ReasonPPPrefix},
		{"wavepp-block-prefix", with(func(s *Strategy) { s.Stages, s.Waves, s.Microbatches = 2, 2, 4 }), ReasonWavePP},
		{"wavepp-leases", with(func(s *Strategy) {
			s.Precision, s.KV, s.Prefix, s.Stages, s.Waves, s.Microbatches = "f32", "paged", "paged", 2, 2, 9
		}), ReasonWavePP},
		{"wavepp-gpu", with(func(s *Strategy) { s.Stages, s.Waves, s.Microbatches = 2, 2, 4 }), ReasonWavePPGPU},
		{"tp2", with(func(s *Strategy) { s.TensorParallel = 2 }), ReasonTP},
		{"tp2-one-gpu", with(func(s *Strategy) { s.TensorParallel = 2 }), ReasonGPUs},
		{"kv-over-capacity", with(func(s *Strategy) { s.Slots, s.MaxSeqLen = 64, 131072 }), ReasonMemory},
	}
}

func TestCheckNamesReasons(t *testing.T) {
	hw := GB10()
	if v := Check(Baseline(), hw); len(v) != 0 {
		t.Fatalf("baseline illegal: %v", v)
	}
	covered := map[Reason]bool{}
	for _, c := range illegalCases() {
		v := Check(c.s, hw)
		if !slices.Contains(Reasons(v), c.want) {
			t.Errorf("%s: %s: got %v, want reason %s", c.name, c.s, v, c.want)
		}
		covered[c.want] = true
	}
	for _, l := range checks {
		if !covered[l.reason] {
			t.Errorf("reason %s has no illegal case", l.reason)
		}
	}
}

// TestCheckMutantsKilled drops each legality rule in turn and checks
// that its cases are then no longer refused for that reason: every rule
// is load-bearing for at least one case.
func TestCheckMutantsKilled(t *testing.T) {
	hw := GB10()
	for i, l := range checks {
		mutant := slices.Delete(slices.Clone(checks), i, i+1)
		killed := false
		for _, c := range illegalCases() {
			if c.want != l.reason {
				continue
			}
			if !slices.Contains(Reasons(check(mutant, c.s, hw)), c.want) {
				killed = true
			}
		}
		if !killed {
			t.Errorf("dropping %s changes no case", l.reason)
		}
	}
}

// TestStaticPruneSound checks that every node Options.Prune excludes
// makes Check refuse any strategy containing it, for a reason of its own.
func TestStaticPruneSound(t *testing.T) {
	hw := GB10()
	for _, n := range []struct{ op, arg string }{
		{"tp", "2"}, {"pd", "split"}, {"pd", "mixed2"}, {"layers", "2"}, {"wavepp", "stages=2,waves=2,micro=4"}, {"kv", "fp8"}, {"invariant", "on"},
		{"tp", "1"}, {"pd", "off"}, {"layers", "1"}, {"kv", "dense"}, {"chunk", "rows=256,prompt=256"},
	} {
		for _, ctx := range ruleContexts() {
			s := ctx
			if err := ops[n.op](&s, n.arg); err != nil {
				t.Fatal(err)
			}
			if staticIllegal(n.op, n.arg, hw) && len(Check(s, hw)) == 0 {
				t.Errorf("%s(%s) pruned but %s is legal", n.op, n.arg, s)
			}
		}
	}
}

func TestPagedPrefixCandidateIsLossy(t *testing.T) {
	// ais candidates/llama-serve/prefix-cache-paged.flags: no -precision
	// (f32), LLAMA_INFER_PAGED_KV=1 LLAMA_INFER_PAGED_PREFIX=1.
	s := Baseline()
	s.Precision, s.KV, s.Prefix = "f32", "paged", "paged"
	if v := Check(s, GB10()); len(v) != 0 {
		t.Fatalf("paged prefix candidate illegal: %v", v)
	}
	got := Required(Baseline(), s)
	if !slices.Equal(got.Lossy, []string{"precision"}) {
		t.Errorf("paged prefix candidate tolerance %s, want lossy(precision)", got)
	}
}

// TestKernelPlan pins the kernel plan legality and form tolerances are
// decided on.
func TestKernelPlan(t *testing.T) {
	b := Baseline()
	untiled := b
	untiled.UntiledAttention = true
	f32 := b
	f32.Precision = "f32"
	f32untiled := f32
	f32untiled.UntiledAttention = true
	green := b
	green.GreenDecodeSMs = "24"
	for _, tt := range []struct {
		name         string
		s            Strategy
		engine       Engine
		prefill, ctx string
	}{
		{"baseline", b, ServeStep, "tiled", "device"},
		{"untiled", untiled, ServeStep, "single-row", "device"},
		{"f32", f32, GenericForward, "generic", "device"},
		{"f32-untiled", f32untiled, GenericForward, "generic", "device"},
		{"green", green, ServeStep, "tiled", "green-decode"},
	} {
		p := Kernels(tt.s)
		if p.Engine != tt.engine || p.Kernel("prefill", "attention").Impl != tt.prefill || p.Kernel("decode", "context").Impl != tt.ctx {
			t.Errorf("%s: %s", tt.name, p)
		}
		if d := p.Kernel("decode", "attention").Impl; tt.engine == ServeStep && d != "single-row" {
			t.Errorf("%s: decode attention %s", tt.name, d)
		}
	}
	// Moving prefill rows onto the decode kernel is a form change, never
	// exact or batch-variant alone; on the generic engine the setting
	// changes no kernel.
	if got := Required(b, untiled); !slices.Equal(got.Forms, []string{"prefill-attention"}) {
		t.Errorf("tiled -> untiled requires %s, want form(prefill-attention)", got)
	}
	if got := Required(f32, f32untiled); len(got.Forms) != 0 || !got.Batch {
		t.Errorf("f32 tiled -> untiled requires %s, want batch-variant", got)
	}
}
