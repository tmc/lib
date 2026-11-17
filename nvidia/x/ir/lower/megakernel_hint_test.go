package lower

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// stageFunc returns the device function of the stage named name in src,
// up to the next device function or the megakernel's entry.
func stageFunc(t *testing.T, src, name string) string {
	t.Helper()
	start := strings.Index(src, "EG_DEV void "+name+"_dev(")
	if start < 0 {
		t.Fatalf("source has no device function for stage %s", name)
	}
	rest := src[start+1:]
	end := len(rest)
	for _, next := range []string{"\nEG_DEV void ", "\n__" + "global__ void "} {
		if i := strings.Index(rest, next); i >= 0 && i < end {
			end = i
		}
	}
	return src[start : start+1+end]
}

// entry returns src from the megakernel's entry on.
func entry(t *testing.T, src string) string {
	t.Helper()
	i := strings.LastIndex(src, "\n__"+"global__ void ")
	if i < 0 {
		t.Fatal("source has no entry")
	}
	return src[i:]
}

// TestHintSource checks that a hint rewrites every load of its tensor in
// its stage, as its spelling writes it, and nothing else: not the stage's
// other loads, another stage, or the entry.
func TestHintSource(t *testing.T) {
	const (
		ef = "createpolicy.fractional.L2::evict_first.b64"
		el = "createpolicy.fractional.L2::evict_last.b64"
	)
	tests := []struct {
		hint   LoadHint
		call   string // the hinted load, up to the address
		asm    string // the instruction the helper issues
		policy string // the descriptor declared at the top of the stage, if any
	}{
		{LoadHint{"w", L2PolicyEvictFirst, SpellPolicyNC}, "eg_ldg_hint_nc(eg_l2_ef, w + ",
			`"ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"`, "const uint64_t eg_l2_ef = eg_l2_policy_evict_first();"},
		{LoadHint{"w", L2PolicyEvictFirst, SpellPolicy}, "eg_ldg_hint(eg_l2_ef, w + ",
			`"ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"`, "const uint64_t eg_l2_ef = eg_l2_policy_evict_first();"},
		{LoadHint{"w", L2PolicyEvictFirst, SpellCSNC}, "eg_ldg_cs_nc(w + ", `"ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];"`, ""},
		{LoadHint{"w", L2PolicyEvictFirst, SpellCS}, "eg_ldg_cs(w + ", `"ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"`, ""},
		{LoadHint{"w", L2PolicyEvictFirst, SpellBuiltinCS}, "eg_ldg_ldcs(w + ", "__ldcs(reinterpret_cast<const uint4*>(p))", ""},
		{LoadHint{"x", L2PolicyEvictLast, SpellPolicy}, "eg_ldg_hint(eg_l2_el, x + ",
			`"ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"`, "const uint64_t eg_l2_el = eg_l2_policy_evict_last();"},
		{LoadHint{"x", L2PolicyEvictLast, SpellPolicyNC}, "eg_ldg_hint_nc(eg_l2_el, x + ",
			`"ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"`, "const uint64_t eg_l2_el = eg_l2_policy_evict_last();"},
	}
	base := implGEMMRow(t)
	plain, err := base.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	gemm, row := base.Stages[0].Name, base.Stages[1].Name
	plainGEMM := stageFunc(t, plain, gemm)
	for _, load := range []string{"eg_ldg_stream(w + ", "eg_ldg16(x + "} {
		if !strings.Contains(plainGEMM, load) {
			t.Fatalf("the plain gemm stage has no load %q", load)
		}
	}
	if strings.Contains(plain, "createpolicy") || strings.Contains(plain, "eg_ldg_hint") || strings.Contains(plain, "eg_ldg_cs") {
		t.Fatal("the plain source defines hinted loads")
	}
	for _, tt := range tests {
		t.Run(tt.hint.String(), func(t *testing.T) {
			m := base
			m.Stages = slices.Clone(base.Stages)
			m.Stages[0].Impl.Hints = []LoadHint{tt.hint}
			src, err := m.CUDA()
			if err != nil {
				t.Fatal(err)
			}
			old, kept := "eg_ldg_stream(w + ", "eg_ldg16(x + "
			if tt.hint.Tensor == "x" {
				old, kept = kept, old
			}
			got := stageFunc(t, src, gemm)
			if n, want := strings.Count(got, tt.call), strings.Count(plainGEMM, old); n != want || strings.Contains(got, old) {
				t.Errorf("%d loads %q and %d left as %q, want all %d rewritten", n, tt.call, strings.Count(got, old), old, want)
			}
			if n, want := strings.Count(got, kept), strings.Count(plainGEMM, kept); n != want {
				t.Errorf("%d loads %q, want the %d of the plain stage", n, kept, want)
			}
			// Undoing the rewrite must give back the plain stage.
			undone := strings.ReplaceAll(got, tt.call, old)
			if tt.policy != "" {
				if strings.Count(src, tt.policy) != 1 {
					t.Errorf("source declares %q %d times, want once", tt.policy, strings.Count(src, tt.policy))
				}
				undone = strings.Replace(undone, "\n    "+tt.policy, "", 1)
			}
			if undone != plainGEMM {
				t.Errorf("the hinted stage differs from the plain one in more than its hinted loads")
			}
			if stageFunc(t, src, row) != stageFunc(t, plain, row) {
				t.Errorf("the hint changed stage %s", row)
			}
			if entry(t, src) != entry(t, plain) {
				t.Errorf("the hint changed the entry")
			}
			if !strings.Contains(src, tt.asm) {
				t.Errorf("source lacks %s", tt.asm)
			}
			for _, create := range []string{ef, el} {
				want := tt.policy != ""
				if got := strings.Contains(src, create); got != want {
					t.Errorf("source defines %s: %v, want %v", create, got, want)
				}
			}
			// A spelling without a policy must not bring in the policy
			// loads, which do not compile before sm_90.
			if got, want := strings.Contains(src, "EG_LOAD_HINT_POLICY_HELPERS"), tt.policy != ""; got != want {
				t.Errorf("source defines the policy loads: %v, want %v", got, want)
			}
			l, err := m.Launcher()
			if err != nil {
				t.Fatal(err)
			}
			if pl, _ := base.Launcher(); l != pl {
				t.Errorf("the hint changed the launcher")
			}
		})
	}
}

// TestHintEmitters checks that only the plain source methods take a hint,
// and that they refuse one that is not legal.
func TestHintEmitters(t *testing.T) {
	hinted := func(h LoadHint) Megakernel {
		m := implGEMMRow(t)
		m.Stages[0].Impl.Hints = []LoadHint{h}
		return m
	}
	legal := LoadHint{"w", L2PolicyEvictFirst, SpellCSNC}
	const name = "stage 0: Hint w evict_first cs_nc"
	for _, e := range []struct {
		name  string
		plain bool
		emit  func(m Megakernel) error
	}{
		{"CUDA", true, func(m Megakernel) error { _, err := m.CUDA(); return err }},
		{"LineInfoCUDA", true, func(m Megakernel) error { _, _, err := m.LineInfoCUDA(); return err }},
		{"Launcher", true, func(m Megakernel) error { _, err := m.Launcher(); return err }},
		{"Source", true, func(m Megakernel) error { _, err := m.Source(); return err }},
		{"LineInfoSource", true, func(m Megakernel) error { _, _, err := m.LineInfoSource(); return err }},
		{"TracedCUDA", false, func(m Megakernel) error { _, err := m.TracedCUDA(); return err }},
		{"TracedLauncher", false, func(m Megakernel) error { _, err := m.TracedLauncher(); return err }},
		{"TracedSource", false, func(m Megakernel) error { _, err := m.TracedSource(); return err }},
		{"InstrumentedSource", false, func(m Megakernel) error { _, _, err := m.InstrumentedSource(); return err }},
		{"BuildWarpSpecializedMegakernel", false, func(m Megakernel) error {
			_, err := BuildWarpSpecializedMegakernel(&m, DefaultWarpSpecializedConfig())
			return err
		}},
	} {
		err := e.emit(hinted(legal))
		switch {
		case e.plain && err != nil:
			t.Errorf("%s: %v", e.name, err)
		case !e.plain && (err == nil || !strings.Contains(err.Error(), name+" is not implemented")):
			t.Errorf("%s: error %v, want one saying the hint is not implemented", e.name, err)
		}
	}
	_, err := hinted(LoadHint{"x", L2PolicyEvictFirst, SpellCSNC}).CUDA()
	if want := "stage 0: Hint x evict_first cs_nc: the stage does not load x as a stream"; err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("CUDA with an illegal hint: error %v, want %q", err, want)
	}
}

func TestImplHint(t *testing.T) {
	hint := func(stage int, h ...LoadHint) func(m *Megakernel) {
		return func(m *Megakernel) { m.Stages[stage].Impl.Hints = h }
	}
	first := func(tensor string, s LoadSpelling) LoadHint { return LoadHint{tensor, L2PolicyEvictFirst, s} }
	last := func(tensor string, s LoadSpelling) LoadHint { return LoadHint{tensor, L2PolicyEvictLast, s} }

	gr := implGEMMRow(t) // stage 0 gemm reads x, w; stage 1 row reads its output and gain
	rg := implRowGEMM(t) // stage 1 gemm reads stage 0's output, w and bias
	y := rg.Stages[0].Outputs[0].Name
	if !slices.Contains(rg.Stages[1].Reads, y) {
		t.Fatalf("the gemm of rg reads %v, want %s among them", rg.Stages[1].Reads, y)
	}
	for _, s := range LoadSpellings() {
		h := first("w", s.Spelling)
		checkImpl(t, "stream "+s.Name, gr, hint(0, h), 0, h.String(), "")
		checkImpl(t, "stream of a waiting stage "+s.Name, rg, hint(1, h), 1, h.String(), "")
	}
	for _, s := range []LoadSpelling{SpellPolicy, SpellPolicyNC} {
		h := last("x", s)
		checkImpl(t, "stay "+s.String(), gr, hint(0, h), 0, h.String(), "")
	}

	// A hint on a tensor that is neither written nor an input: only a
	// spelling that keeps the stream's path is legal.
	orphan := implGEMMRow(t)
	orphan.Inputs = slices.DeleteFunc(slices.Clone(orphan.Inputs), func(t Tensor) bool { return t.Name == "w" })

	tests := []struct {
		name  string
		m     Megakernel
		stage int
		h     LoadHint
		want  string
	}{
		{"no spelling", gr, 0, first("w", 0), "unknown spelling LoadSpelling(0)"},
		{"unknown spelling", gr, 0, first("w", 99), "unknown spelling LoadSpelling(99)"},
		{"no policy", gr, 0, LoadHint{"w", "", SpellCSNC}, `"" is not an eviction hint`},
		{"normal", gr, 0, LoadHint{"w", L2PolicyNormal, SpellPolicyNC}, `"normal" is not an eviction hint`},
		{"streaming", gr, 0, LoadHint{"w", L2PolicyStreaming, SpellCSNC}, `"streaming" is not an eviction hint`},
		{"cs cannot stay", gr, 0, last("x", SpellCSNC), "cs_nc cannot ask for evict_last"},
		{"builtin cannot stay", gr, 0, last("x", SpellBuiltinCS), "ldcs cannot ask for evict_last"},
		{"not read", gr, 0, first("gain", SpellCSNC), "the stage does not record that it reads gain"},
		{"written", rg, 1, last(y, SpellPolicy), fmt.Sprintf("stage 0 may write %s during the launch", y)},
		{"written, path kept", rg, 1, first(y, SpellCSNC), fmt.Sprintf("stage 0 may write %s during the launch", y)},
		{"first on a load that is no stream", gr, 0, first("x", SpellCSNC), "the stage does not load x as a stream"},
		{"last on a stream", gr, 0, last("w", SpellPolicyNC), "the stage reads w once, as a stream"},
		{"row stage", gr, 1, first("gain", SpellCSNC), "the stage does not load gain as a stream"},
		{"row stage stay", gr, 1, last("gain", SpellPolicy), "the stage has no load of gain that takes a hint"},
		{"path change off an input", orphan, 0, first("w", SpellCS), "cs changes the load's coherence path and w is not a read-only input"},
		{"builtin off an input", orphan, 0, first("w", SpellBuiltinCS), "ldcs changes the load's coherence path and w is not a read-only input"},
		{"policy off an input", orphan, 0, first("w", SpellPolicy), "policy changes the load's coherence path and w is not a read-only input"},
	}
	for _, tt := range tests {
		checkImpl(t, tt.name, tt.m, hint(tt.stage, tt.h), tt.stage, tt.h.String(), tt.want)
	}
	for _, s := range []LoadSpelling{SpellCSNC, SpellPolicyNC} {
		h := first("w", s)
		checkImpl(t, "path kept off an input "+s.String(), orphan, hint(0, h), 0, h.String(), "")
	}

	twice := []LoadHint{first("w", SpellCSNC), first("w", SpellPolicyNC)}
	checkImpl(t, "twice", gr, hint(0, twice...), 0, twice[1].String(), "w is hinted twice")
}

func TestHintObligations(t *testing.T) {
	m := implGEMMRow(t)
	if m.NeedsResourceCheck() || m.PersistsL2() {
		t.Errorf("the plain megakernel: NeedsResourceCheck %v, PersistsL2 %v; want neither", m.NeedsResourceCheck(), m.PersistsL2())
	}
	with := func(h LoadHint) Megakernel {
		v := m
		v.Stages = slices.Clone(m.Stages)
		v.Stages[0].Impl.Hints = []LoadHint{h}
		return v
	}
	first := with(LoadHint{"w", L2PolicyEvictFirst, SpellCSNC})
	if !first.NeedsResourceCheck() || first.PersistsL2() {
		t.Errorf("evict-first: NeedsResourceCheck %v, PersistsL2 %v; want true, false", first.NeedsResourceCheck(), first.PersistsL2())
	}
	last := with(LoadHint{"x", L2PolicyEvictLast, SpellPolicy})
	if !last.NeedsResourceCheck() || !last.PersistsL2() {
		t.Errorf("evict-last: NeedsResourceCheck %v, PersistsL2 %v; want both", last.NeedsResourceCheck(), last.PersistsL2())
	}
	pre := m
	pre.Stages = slices.Clone(m.Stages)
	pre.Stages[1].Impl.DryPass = true
	if pre.NeedsResourceCheck() {
		t.Error("a dry pass needs a resource check, want only hints to")
	}

	policy := with(LoadHint{"w", L2PolicyEvictFirst, SpellPolicyNC})
	for _, tt := range []struct {
		m    Megakernel
		arch string
		want string
	}{
		{policy, "sm_121a", ""},
		{policy, "sm_90a", ""},
		{policy, "sm_90", ""},
		{policy, "sm_100f", ""},
		{policy, "sm_89", "policy_nc needs sm_90 or later, not sm_89"},
		{policy, "sm_80", "policy_nc needs sm_90 or later, not sm_80"},
		{policy, "", `unknown target ""`},
		{policy, "hopper", `unknown target "hopper"`},
		{last, "sm_86", "policy needs sm_90 or later, not sm_86"},
		{first, "sm_80", ""},
		{first, "", ""},
		{m, "sm_80", ""},
	} {
		refused := tt.m.ImplArchRefusals(tt.arch)
		switch {
		case tt.want == "" && len(refused) != 0:
			t.Errorf("arch %q: refused %v, want nothing", tt.arch, refused)
		case tt.want != "" && (len(refused) != 1 || refused[0].Stage != 0 || refused[0].Reason != tt.want):
			t.Errorf("arch %q: refused %v, want stage 0 with %q", tt.arch, refused, tt.want)
		}
	}
}

func TestImplVariantsHints(t *testing.T) {
	m := implGEMMRow(t)
	axes := ImplAxes{Hints: []LoadHint{
		{Policy: L2PolicyEvictFirst, Spelling: SpellCSNC},
		{Policy: L2PolicyEvictLast, Spelling: SpellPolicy},
	}}
	variants, refused := m.ImplVariants(axes)
	var got []string
	for i, v := range variants {
		if v.NeedsResourceCheck() != (i > 0) {
			t.Errorf("variant %d: NeedsResourceCheck %v, want it of the hinted variants only", i, v.NeedsResourceCheck())
		}
		if r := v.ImplRefusals(); len(r) != 0 {
			t.Errorf("variant %d is not legal: %v", i, r)
		}
		for j, st := range v.Stages {
			for _, c := range st.Impl.choices(false) {
				got = append(got, fmt.Sprintf("stage %d: %s", j, c))
			}
		}
	}
	want := []string{"stage 0: Hint x evict_last policy", "stage 0: Hint w evict_first cs_nc"}
	if !slices.Equal(got, want) {
		t.Errorf("hinted variants %q, want %q", got, want)
	}
	// Two hints for each tensor each stage reads, less the two variants.
	tried := 0
	for _, st := range m.Stages {
		tried += 2 * len(st.Reads)
	}
	if len(refused) != tried-len(want) {
		t.Errorf("%d refusals, want %d: %v", len(refused), tried-len(want), refused)
	}
	next, _ := variants[1].ImplVariants(axes)
	if len(next) != 2 {
		t.Errorf("varying a hinted megakernel gave %d variants, want it and one with the other tensor hinted", len(next))
	}
}

// TestHintHostEmu checks that a hinted megakernel compiles and computes
// what the plain one does.
func TestHintHostEmu(t *testing.T) {
	m := implGEMMRow(t)
	r := rand.New(rand.NewPCG(31, 32))
	envs := []map[string]Value{randEnv(r, m.Inputs...)}
	want, _, err := runMegakernelEpochs(t, m, envs)
	if err != nil {
		t.Fatal(err)
	}
	for _, hints := range [][]LoadHint{
		{{"w", L2PolicyEvictFirst, SpellPolicyNC}, {"x", L2PolicyEvictLast, SpellPolicy}},
		{{"w", L2PolicyEvictFirst, SpellCSNC}},
		{{"w", L2PolicyEvictFirst, SpellCS}},
		{{"w", L2PolicyEvictFirst, SpellBuiltinCS}},
	} {
		v := m
		v.Stages = slices.Clone(m.Stages)
		v.Stages[0].Impl.Hints = hints
		got, _, err := runMegakernelEpochs(t, v, envs)
		if err != nil {
			t.Fatalf("%v: %v", hints, err)
		}
		if !slices.Equal(got[0], want[0]) {
			t.Errorf("%v: output differs from the plain megakernel's", hints)
		}
	}
}
