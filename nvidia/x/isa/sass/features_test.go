package sass

import (
	"fmt"
	"strings"
	"testing"
)

func makeInsts(opcodes ...string) []Instruction {
	out := make([]Instruction, len(opcodes))
	for i, op := range opcodes {
		out[i] = Instruction{
			Address: uint64(i * 16),
			Opcode:  op,
		}
	}
	return out
}

func repeatOp(op string, n int) []string {
	out := make([]string, n)
	for i := range out {
		out[i] = op
	}
	return out
}

func TestArchFeaturesBySM(t *testing.T) {
	hasID := func(feats []ArchFeature, id string) bool {
		for _, f := range feats {
			if f.ID == id {
				return true
			}
		}
		return false
	}

	// sm_100, sm_103, sm_107 must expose tcgen05 + TMA + clusters + mbarrier + fp8_fp4_mma.
	for _, arch := range []string{"sm_100", "sm_100a", "sm_103", "sm_103a", "sm_107", "gb300"} {
		feats := ArchFeatures(arch)
		for _, want := range []string{"tma", "tcgen05", "fp8_fp4_mma", "clusters_dsmem", "mbarrier", "cp_async", "wide_loads"} {
			if !hasID(feats, want) {
				t.Errorf("ArchFeatures(%q) missing %q", arch, want)
			}
		}
		if hasID(feats, "wgmma") {
			t.Errorf("ArchFeatures(%q) unexpectedly contains wgmma", arch)
		}
	}

	// CRITICAL: sm_120 and sm_121 (GB10) do NOT have tcgen05!
	for _, arch := range []string{"sm_120", "sm_120a", "sm_121", "sm_121a", "gb10"} {
		feats := ArchFeatures(arch)
		if hasID(feats, "tcgen05") {
			t.Fatalf("ArchFeatures(%q) must NOT include tcgen05 (GB10/sm_120/sm_121 has no tcgen05)", arch)
		}
		for _, want := range []string{"tma", "tensor_mma", "fp8_fp4_mma", "clusters_dsmem", "mbarrier", "cp_async", "wide_loads"} {
			if !hasID(feats, want) {
				t.Errorf("ArchFeatures(%q) missing %q", arch, want)
			}
		}
	}

	// sm_90 exposes wgmma + TMA + clusters + mbarrier, not tcgen05.
	sm90 := ArchFeatures("sm_90a")
	for _, want := range []string{"tma", "wgmma", "fp8_fp4_mma", "clusters_dsmem", "mbarrier", "cp_async", "wide_loads"} {
		if !hasID(sm90, want) {
			t.Errorf("ArchFeatures(sm_90a) missing %q", want)
		}
	}
	if hasID(sm90, "tcgen05") {
		t.Errorf("ArchFeatures(sm_90a) must not include tcgen05")
	}

	// sm_80 exposes cp_async + tensor_mma + wide_loads, not TMA or clusters.
	sm80 := ArchFeatures("sm_80")
	for _, want := range []string{"tensor_mma", "cp_async", "wide_loads"} {
		if !hasID(sm80, want) {
			t.Errorf("ArchFeatures(sm_80) missing %q", want)
		}
	}
	for _, noWant := range []string{"tma", "tcgen05", "wgmma", "clusters_dsmem", "mbarrier"} {
		if hasID(sm80, noWant) {
			t.Errorf("ArchFeatures(sm_80) must not include %q", noWant)
		}
	}
}

func TestAuditFeaturesRelevanceGating(t *testing.T) {
	findStatus := func(rep FeatureAuditReport, id string) (FeatureEntry, bool) {
		for _, e := range rep.Features {
			if e.Feature.ID == id {
				return e, true
			}
		}
		return FeatureEntry{}, false
	}

	t.Run("small utility kernel has no unused warnings", func(t *testing.T) {
		fn := &Function{
			Name: "bias_add",
			Instructions: makeInsts(
				"S2R", "IMAD", "LDG.E.128", "LDG.E.128", "FADD", "FADD", "STG.E.128", "EXIT",
			),
		}
		rep := AuditFeatures("sm_103", fn, FeatureAuditOptions{})
		if len(rep.Unused) != 0 {
			t.Fatalf("small utility kernel should have 0 unused features, got %+v", rep.Unused)
		}
		if e, ok := findStatus(rep, "wide_loads"); !ok || e.Status != FeatureUsed {
			t.Errorf("wide_loads = %+v, want used", e)
		}
	})

	t.Run("FA52 tile kernel on sm_103 flags unused TMA and tcgen05 with exact counts", func(t *testing.T) {
		var ops []string
		ops = append(ops, repeatOp("LDG.E.128", 16)...)
		ops = append(ops, repeatOp("STS.128", 12)...)
		ops = append(ops, repeatOp("FFMA", 32)...)
		ops = append(ops, "EXIT")
		fn := &Function{Name: "fa52_tile_kernel", Instructions: makeInsts(ops...)}
		rep := AuditFeatures("sm_103", fn, FeatureAuditOptions{SharedMemBytes: 32768})

		tma, ok := findStatus(rep, "tma")
		if !ok || tma.Status != FeatureUnused {
			t.Fatalf("tma = %+v, want unused", tma)
		}
		for _, want := range []string{"ldg=16", "sts=12", "utmaldg=0"} {
			if !strings.Contains(tma.Evidence, want) {
				t.Errorf("tma evidence %q missing %q", tma.Evidence, want)
			}
		}

		tc, ok := findStatus(rep, "tcgen05")
		if !ok || tc.Status != FeatureUnused {
			t.Fatalf("tcgen05 = %+v, want unused", tc)
		}
		for _, want := range []string{"ffma=32", "utcmma=0"} {
			if !strings.Contains(tc.Evidence, want) {
				t.Errorf("tcgen05 evidence %q missing %q", tc.Evidence, want)
			}
		}
	})

	t.Run("sm_121 GB10 with HMMA does NOT flag tcgen05", func(t *testing.T) {
		var ops []string
		ops = append(ops, repeatOp("UTMALDG.2D", 4)...)
		ops = append(ops, repeatOp("HMMA.16816.F32", 24)...)
		ops = append(ops, "SYNCS.PHASECHK.TRYWAIT", "EXIT")
		fn := &Function{Name: "gb10_gemm", Instructions: makeInsts(ops...)}
		rep := AuditFeatures("sm_121a", fn, FeatureAuditOptions{SharedMemBytes: 32768})

		if _, ok := findStatus(rep, "tcgen05"); ok {
			t.Fatalf("sm_121 must never report tcgen05 feature")
		}
		if e, ok := findStatus(rep, "tensor_mma"); !ok || e.Status != FeatureUsed {
			t.Errorf("tensor_mma = %+v, want used", e)
		}
		if e, ok := findStatus(rep, "tma"); !ok || e.Status != FeatureUsed {
			t.Errorf("tma = %+v, want used", e)
		}
		if e, ok := findStatus(rep, "mbarrier"); !ok || e.Status != FeatureUsed {
			t.Errorf("mbarrier = %+v, want used", e)
		}
		if len(rep.Unused) != 0 {
			t.Errorf("unexpected unused features on clean sm_121 kernel: %+v", rep.Unused)
		}
	})

	t.Run("narrow loads gated by count and 25pct ratio", func(t *testing.T) {
		// 1 narrow load out of 16 -> must NOT flag.
		var ops1 []string
		ops1 = append(ops1, "LDG.E.U8")
		ops1 = append(ops1, repeatOp("LDG.E.128", 15)...)
		fn1 := &Function{Name: "mostly_wide", Instructions: makeInsts(ops1...)}
		rep1 := AuditFeatures("sm_103", fn1, FeatureAuditOptions{})
		if e, ok := findStatus(rep1, "wide_loads"); !ok || e.Status != FeatureUsed {
			t.Errorf("1/16 narrow load should remain used, got %+v", e)
		}

		// 6 narrow loads out of 12 (50% >= 25%, >= 4) -> MUST flag.
		var ops2 []string
		ops2 = append(ops2, repeatOp("LDG.E.U8", 4)...)
		ops2 = append(ops2, repeatOp("LDG.E.U16", 2)...)
		ops2 = append(ops2, repeatOp("LDG.E.128", 6)...)
		fn2 := &Function{Name: "narrow_heavy", Instructions: makeInsts(ops2...)}
		rep2 := AuditFeatures("sm_103", fn2, FeatureAuditOptions{})
		e2, ok := findStatus(rep2, "wide_loads")
		if !ok || e2.Status != FeatureUnused {
			t.Fatalf("6/12 narrow loads should be unused, got %+v", e2)
		}
		for _, want := range []string{"ldg=12", "ldg_narrow=6"} {
			if !strings.Contains(e2.Evidence, want) {
				t.Errorf("narrow loads evidence %q missing %q", e2.Evidence, want)
			}
		}
	})

	t.Run("PM evidence flags idle tensor pipe on active SM", func(t *testing.T) {
		var ops []string
		ops = append(ops, repeatOp("LDG.E.128", 6)...)
		ops = append(ops, repeatOp("FFMA", 6)...)
		ops = append(ops, repeatOp("STG.E.128", 6)...)
		fn := &Function{Name: "pm_starved", Instructions: makeInsts(ops...)}

		// Without PM evidence, 6 FFMA is below the 16-inst math-heavy floor.
		repNoPM := AuditFeatures("sm_103", fn, FeatureAuditOptions{})
		if e, _ := findStatus(repNoPM, "tcgen05"); e.Status == FeatureUnused {
			t.Fatalf("expected tcgen05 available without PM evidence, got %+v", e)
		}

		// With PM evidence (SM active 82%, tensor pipe 1.2%), flag tcgen05 unused.
		smActive := 82.0
		tensorPct := 1.2
		repPM := AuditFeatures("sm_103", fn, FeatureAuditOptions{
			PMActivePct: &smActive,
			PMTensorPct: &tensorPct,
		})
		e, ok := findStatus(repPM, "tcgen05")
		if !ok || e.Status != FeatureUnused {
			t.Fatalf("expected tcgen05 unused with PM evidence, got %+v", e)
		}
		if !strings.Contains(e.Evidence, fmt.Sprintf("pm_sm=%.1f%%", smActive)) {
			t.Errorf("evidence %q should cite PM SM active %%", e.Evidence)
		}
	})

	t.Run("used features detected across categories", func(t *testing.T) {
		fn := &Function{
			Name: "full_blackwell",
			Instructions: makeInsts(
				"UTMALDG.2D",
				"UTCHMMA.16816",
				"UTCOMMA.16864",
				"MEMBAR.CLUSTER",
				"SYNCS.ARRIVE",
				"LDGSTS.E.128",
				"LDG.E.128",
				"EXIT",
			),
		}
		rep := AuditFeatures("sm_103a", fn, FeatureAuditOptions{SharedMemBytes: 65536})
		if len(rep.Unused) != 0 {
			t.Fatalf("expected 0 unused features, got %+v", rep.Unused)
		}
		for _, id := range []string{"tma", "tcgen05", "fp8_fp4_mma", "clusters_dsmem", "mbarrier", "cp_async", "wide_loads"} {
			if e, ok := findStatus(rep, id); !ok || e.Status != FeatureUsed {
				t.Errorf("feature %q = %+v, want used", id, e)
			}
		}
	})
}
