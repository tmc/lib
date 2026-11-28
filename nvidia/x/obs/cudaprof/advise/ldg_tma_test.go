package advise

import (
	"fmt"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func buildSASS(kernel string, lines []string) []byte {
	var sb strings.Builder
	fmt.Fprintf(&sb, ".section .text.%s,\"ax\",@progbits\n%s:\n", kernel, kernel)
	for i, line := range lines {
		fmt.Fprintf(&sb, "/*%04x*/ %s ;\n", i*16, line)
	}
	fmt.Fprintf(&sb, "/*%04x*/ EXIT ;\n", len(lines)*16)
	return []byte(sb.String())
}

func TestAuditLDGAndTMA_NoTMA(t *testing.T) {
	ldgLines := make([]string, 0, 12)
	for i := range 12 {
		ldgLines = append(ldgLines, fmt.Sprintf("LDG.E.128 R%d, [R2+0x%x]", (i%4)*4, i*16))
	}

	for _, arch := range []string{"sm_90", "sm_100", "sm_103", "sm_103a", "sm_120", "sm_121a"} {
		t.Run("fires_"+arch, func(t *testing.T) {
			cap := &obsprofcore.Capture{
				Metadata: []byte(fmt.Sprintf(`{"architecture":%q}`, arch)),
				Files: map[string][]byte{
					"kernels.sass": buildSASS("tile_kernel", ldgLines),
				},
			}
			rep, err := Analyze(cap)
			if err != nil {
				t.Fatalf("Analyze: %v", err)
			}
			var found *Item
			for i := range rep.Items {
				if rep.Items[i].Rule == "no-tma-utmaldg" {
					found = &rep.Items[i]
					break
				}
			}
			if found == nil {
				t.Fatalf("expected no-tma-utmaldg finding for %s, got items: %+v", arch, rep.Items)
			}
			if !strings.Contains(found.Finding, "12") || !strings.Contains(found.Finding, "UTMALDG") {
				t.Errorf("finding %q missing LDG count or UTMALDG mention", found.Finding)
			}
		})
	}

	t.Run("silent_when_utmaldg_present", func(t *testing.T) {
		lines := append([]string{"UTMALDG.2D [UR12], [UR10]"}, ldgLines...)
		cap := &obsprofcore.Capture{
			Metadata: []byte(`{"architecture":"sm_103a"}`),
			Files: map[string][]byte{
				"kernels.sass": buildSASS("tma_kernel", lines),
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		for _, it := range rep.Items {
			if it.Rule == "no-tma-utmaldg" {
				t.Errorf("unexpected no-tma-utmaldg finding when UTMALDG is present: %+v", it)
			}
		}
	})

	t.Run("silent_on_pre_hopper", func(t *testing.T) {
		cap := &obsprofcore.Capture{
			Metadata: []byte(`{"architecture":"sm_80"}`),
			Files: map[string][]byte{
				"kernels.sass": buildSASS("ampere_kernel", ldgLines),
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		for _, it := range rep.Items {
			if it.Rule == "no-tma-utmaldg" {
				t.Errorf("unexpected no-tma-utmaldg finding on sm_80: %+v", it)
			}
		}
	})
}

func TestAuditLDGAndTMA_NarrowLDG(t *testing.T) {
	lines := []string{
		"LDG.E.U8 R0, [R2]",
		"LDG.E.U8.CONSTANT R1, [R2+0x1]",
		"LDG.E.U8 R3, [R2+0x2]",
		"LDG.E.S8 R4, [R2+0x3]",
		"LDG.E.U16 R5, [R2+0x4]",
		"LDG.E.S16 R6, [R2+0x6]",
		"LDG.E.128 R8, [R2+0x10]",
		"LDG.E.128 R12, [R2+0x20]",
	}
	cap := &obsprofcore.Capture{
		Metadata: []byte(`{"architecture":"sm_103a"}`),
		Files: map[string][]byte{
			"kernels.sass": buildSASS("narrow_tile", lines),
		},
	}
	rep, err := Analyze(cap)
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	var found *Item
	for i := range rep.Items {
		if rep.Items[i].Rule == "narrow-ldg-loads" {
			found = &rep.Items[i]
			break
		}
		for j := range rep.Items[i].Patterns {
			if rep.Items[i].Patterns[j].Rule == "narrow-ldg-loads" {
				found = &rep.Items[i].Patterns[j]
				break
			}
		}
	}
	if found == nil {
		t.Fatalf("expected narrow-ldg-loads finding, got items: %+v", rep.Items)
	}
	for _, want := range []string{"6/8", "75.0%", "LDG.E.128"} {
		if !strings.Contains(found.Finding, want) {
			t.Errorf("finding %q missing %q", found.Finding, want)
		}
	}
}

func TestHighPriorityFindingsRankAboveGeneric(t *testing.T) {
	// Distinct kernels with equal device time: specific observed SASS findings
	// must rank above generic gpr-cliff, occupancy, and tensor-path findings.
	const ns = 50_000_000
	times := map[string]int64{
		"k_cliff":  ns,
		"k_occ":    ns,
		"k_tensor": ns,
		"k_notma":  ns,
		"k_narrow": ns,
	}
	rep := &Report{
		Items: []Item{
			{
				Rule:          "gpr-cliff",
				Severity:      SeverityCost,
				Category:      CategoryRegisterPressure,
				EvidenceLevel: EvidenceSuspected,
				Location:      Location{Kernel: "k_cliff"},
				Finding:       "generic register occupancy cliff",
			},
			{
				Rule:          "occupancy",
				Severity:      SeverityCost,
				Category:      CategoryRegisterPressure,
				EvidenceLevel: EvidenceSuspected,
				Location:      Location{Kernel: "k_occ"},
				Finding:       "generic theoretical occupancy",
			},
			{
				Rule:          "tensor-path",
				Severity:      SeverityContext,
				Category:      CategoryArchitectureCompute,
				EvidenceLevel: EvidenceObserved,
				Location:      Location{Kernel: "k_tensor"},
				Finding:       "generic tensor path",
			},
			{
				Rule:          "no-tma-utmaldg",
				Severity:      SeverityCost,
				Category:      CategoryMemory,
				EvidenceLevel: EvidenceObserved,
				Location:      Location{Kernel: "k_notma"},
				Finding:       "zero TMA UTMALDG",
			},
			{
				Rule:          "narrow-ldg-loads",
				Severity:      SeverityCost,
				Category:      CategoryMemory,
				EvidenceLevel: EvidenceObserved,
				Location:      Location{Kernel: "k_narrow"},
				Finding:       "narrow byte/half-word LDG loads",
			},
			{
				Rule:           "tensor-pipe-starved",
				Severity:       SeverityReadFirst,
				severityByKind: true,
				Category:       CategoryCompute,
				EvidenceLevel:  EvidenceObserved,
				Finding:        "tensor pipe starved while SM active is high",
			},
		},
	}
	finalizeAndRankFindingsWithTiming(rep, times, 5*ns, true)

	pos := make(map[string]int, len(rep.Items))
	for i, it := range rep.Items {
		pos[it.Rule] = i
	}
	for _, high := range []string{"tensor-pipe-starved", "narrow-ldg-loads", "no-tma-utmaldg"} {
		for _, generic := range []string{"gpr-cliff", "occupancy", "tensor-path"} {
			if pos[high] >= pos[generic] {
				t.Errorf("expected %q (pos %d) to rank above %q (pos %d)", high, pos[high], generic, pos[generic])
			}
		}
	}

	// Same-kernel folding: inside kernel-patterns, narrow-ldg-loads and
	// no-tma-utmaldg must appear before gpr-cliff and tensor-path.
	p := &profile.Profile{
		SampleType: []*profile.ValueType{{Type: "gpu_time", Unit: "nanoseconds"}},
		Sample: []*profile.Sample{{
			Value: []int64{ns},
			Label: map[string][]string{"kernel": {"tile_k"}},
		}},
	}
	foldRep := &Report{
		Items: []Item{
			{Rule: "gpr-cliff", Severity: SeverityCost, Category: CategoryRegisterPressure, Location: Location{Kernel: "tile_k"}, Finding: "cliff"},
			{Rule: "tensor-path", Severity: SeverityContext, Category: CategoryArchitectureCompute, Location: Location{Kernel: "tile_k"}, Finding: "tensor"},
			{Rule: "no-tma-utmaldg", Severity: SeverityCost, Category: CategoryMemory, Location: Location{Kernel: "tile_k"}, Finding: "no tma"},
			{Rule: "narrow-ldg-loads", Severity: SeverityCost, Category: CategoryMemory, Location: Location{Kernel: "tile_k"}, Finding: "narrow ldg"},
		},
	}
	kTimes, total := computeProfileTimes(&obsprofcore.Capture{Profile: p})
	finalizeAndRankFindingsWithTiming(foldRep, kTimes, total, true)
	if len(foldRep.Items) != 1 || foldRep.Items[0].Rule != "kernel-patterns" {
		t.Fatalf("expected 1 folded kernel-patterns item, got %+v", foldRep.Items)
	}
	pPos := make(map[string]int)
	for i, pat := range foldRep.Items[0].Patterns {
		pPos[pat.Rule] = i
	}
	for _, high := range []string{"narrow-ldg-loads", "no-tma-utmaldg"} {
		for _, generic := range []string{"gpr-cliff", "tensor-path"} {
			if pPos[high] >= pPos[generic] {
				t.Errorf("folded pattern %q (pos %d) should rank before %q (pos %d)", high, pPos[high], generic, pPos[generic])
			}
		}
	}
}
