package advise

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func allRuleIDs(rep *Report) []string {
	var out []string
	for _, it := range rep.Items {
		if it.Rule == "kernel-patterns" {
			for _, pat := range it.Patterns {
				out = append(out, pat.Rule)
			}
			continue
		}
		out = append(out, it.Rule)
	}
	return out
}

func firstFindingByRule(rep *Report, rule string) *Item {
	for i := range rep.Items {
		if rep.Items[i].Rule == rule {
			return &rep.Items[i]
		}
		for j := range rep.Items[i].Patterns {
			if rep.Items[i].Patterns[j].Rule == rule {
				return &rep.Items[i].Patterns[j]
			}
		}
	}
	return nil
}

func TestA3_OrderedRootCausePriorityTiers(t *testing.T) {
	// Verify the exact ordered root-cause tier table for equal-cost items.
	const ns = 50_000_000
	order := []string{
		"missing-work",
		"no-tma-utmaldg",
		"narrow-ldg-loads",
		"no-tcgen05-mma",
		"warp-mma-tcgen05",
		"spill",
		"wave-quantization",
		"tileir-occupancy-overcommit",
		"fp4-dequant",
		"gpr-cliff",
		"occupancy",
	}
	times := make(map[string]int64, len(order))
	items := make([]Item, 0, len(order))
	// Insert in reverse order to prove sorting enforces the tier table.
	for i := len(order) - 1; i >= 0; i-- {
		r := order[i]
		k := fmt.Sprintf("k_%02d_%s", i, r)
		times[k] = ns
		items = append(items, Item{
			Rule:            r,
			Severity:        SeverityCost,
			Category:        CategoryArchitectureCompute,
			EvidenceLevel:   EvidenceObserved,
			Location:        Location{Kernel: k},
			Finding:         "finding " + r,
			DeviceTimeNanos: ns,
		})
	}
	rep := &Report{Items: items}
	finalizeAndRankFindingsWithTiming(rep, times, int64(len(order))*ns, true)

	pos := make(map[string]int, len(rep.Items))
	for i, it := range rep.Items {
		pos[it.Rule] = i
	}
	checks := [][2]string{
		{"missing-work", "no-tma-utmaldg"},
		{"no-tma-utmaldg", "narrow-ldg-loads"},
		{"narrow-ldg-loads", "no-tcgen05-mma"},
		{"narrow-ldg-loads", "warp-mma-tcgen05"},
		{"no-tcgen05-mma", "spill"},
		{"warp-mma-tcgen05", "spill"},
		{"spill", "wave-quantization"},
		{"wave-quantization", "tileir-occupancy-overcommit"},
		{"tileir-occupancy-overcommit", "fp4-dequant"},
		{"fp4-dequant", "gpr-cliff"},
		{"fp4-dequant", "occupancy"},
	}
	for _, pair := range checks {
		if pos[pair[0]] >= pos[pair[1]] {
			t.Errorf("expected %q (pos %d) to rank ahead of %q (pos %d); full order: %v",
				pair[0], pos[pair[0]], pair[1], pos[pair[1]], allRuleIDs(rep))
		}
	}
}

func TestA3_Swarm2BeforeAfterTMAAndNarrowLoads(t *testing.T) {
	// Swarm 2 before: Tile GEMM on GB300 (sm_103a) with raw narrow LDG.E.U8/U16
	// loads, zero UTMALDG, plus secondary register pressure (>128 GPRs).
	beforeLines := []string{
		"LDG.E.U8 R0, [R2]",
		"LDG.E.U8 R1, [R2+0x1]",
		"LDG.E.U8 R3, [R2+0x2]",
		"LDG.E.S8 R4, [R2+0x3]",
		"LDG.E.U16 R5, [R2+0x4]",
		"LDG.E.S16 R6, [R2+0x6]",
		"LDG.E.128 R8, [R2+0x10]",
		"LDG.E.128 R12, [R2+0x20]",
		"@P0 BRA 0x0000",
	}
	// Inject a synthetic high-GPR instruction via pressure JSON or SASS; here
	// we verify both no-tma-utmaldg (#1) and narrow-ldg-loads (#2) fire and
	// rank ahead of generic gpr-cliff/occupancy.
	beforeCap := &obsprofcore.Capture{
		Metadata: []byte(`{"architecture":"sm_103a"}`),
		Files: map[string][]byte{
			"kernels.sass": buildSASS("tile_gemm_bf16_kernel", beforeLines),
		},
	}
	beforeRep, err := Analyze(beforeCap)
	if err != nil {
		t.Fatalf("Analyze(before): %v", err)
	}
	gotRules := allRuleIDs(beforeRep)
	if len(gotRules) < 2 || gotRules[0] != "no-tma-utmaldg" || gotRules[1] != "narrow-ldg-loads" {
		t.Fatalf("Swarm 2 before: want [no-tma-utmaldg, narrow-ldg-loads, ...], got %v", gotRules)
	}
	narrowItem := firstFindingByRule(beforeRep, "narrow-ldg-loads")
	if narrowItem == nil || !strings.Contains(narrowItem.Finding, "inner loop backedge") {
		t.Errorf("expected narrow-ldg-loads to note inner loop backedge, got: %+v", narrowItem)
	}

	// Swarm 2 after: TMA UTMALDG.2D + UTCHMMA, zero narrow LDGs.
	afterLines := []string{
		"UTMALDG.2D [UR12], [UR10]",
		"UTMALDG.2D [UR16], [UR14]",
		"UTCHMMA.128x128x16.BF16 [R0], [R4], [R8]",
		"UTCHMMA.128x128x16.BF16 [R0], [R4], [R8]",
		"UTMASTG.2D [UR20], [UR18]",
	}
	afterCap := &obsprofcore.Capture{
		Metadata: []byte(`{"architecture":"sm_103a"}`),
		Files: map[string][]byte{
			"kernels.sass": buildSASS("tile_gemm_bf16_kernel", afterLines),
		},
	}
	afterRep, err := Analyze(afterCap)
	if err != nil {
		t.Fatalf("Analyze(after): %v", err)
	}
	for _, forbidden := range []string{"no-tma-utmaldg", "narrow-ldg-loads", "no-tcgen05-mma", "warp-mma-tcgen05"} {
		if it := firstFindingByRule(afterRep, forbidden); it != nil {
			t.Errorf("Swarm 2 after: unexpected %s finding: %+v", forbidden, it)
		}
	}
}

func TestA3_EGraphM3_BF16_HMMAFallbackVsTCGen05(t *testing.T) {
	// E-graph M3 BF16 BM<64 emits 20 SM80 HMMA instructions instead of UTCHMMA.
	hmmaLines := []string{"UTMALDG.2D [UR12], [UR10]"}
	for range 20 {
		hmmaLines = append(hmmaLines, "HMMA.16816.F32.BF16 R0, R4, R8, R0")
	}
	fmaLines := []string{"UTMALDG.2D [UR12], [UR10]"}
	for range 20 {
		fmaLines = append(fmaLines, "FFMA R0, R4, R8, R0")
	}
	utcmmaLines := []string{"UTMALDG.2D [UR12], [UR10]"}
	for range 20 {
		utcmmaLines = append(utcmmaLines, "UTCHMMA.128x128x16.BF16 [R0], [R4], [R8]")
	}

	tests := []struct {
		name      string
		arch      string
		kernel    string
		lines     []string
		wantRule  string
		forbidAll []string
	}{
		{
			name:     "sm103a_hmma_fallback",
			arch:     "sm_103a",
			kernel:   "egraph_m3_bf16_gemm_bm32",
			lines:    hmmaLines,
			wantRule: "warp-mma-tcgen05",
		},
		{
			name:     "sm103a_fma_no_tcgen05",
			arch:     "sm_103a",
			kernel:   "egraph_m3_bf16_gemm_scalar",
			lines:    fmaLines,
			wantRule: "no-tcgen05-mma",
		},
		{
			name:      "sm103a_utchmma_clean",
			arch:      "sm_103a",
			kernel:    "egraph_m3_bf16_gemm_bm64",
			lines:     utcmmaLines,
			forbidAll: []string{"warp-mma-tcgen05", "no-tcgen05-mma", "no-tma-utmaldg"},
		},
		{
			// CRITICAL: sm_120 and sm_121 (GB10) do NOT have tcgen05!
			name:      "sm121a_gb10_no_tcgen05_false_positive_hmma",
			arch:      "sm_121a",
			kernel:    "egraph_m3_bf16_gemm_bm32",
			lines:     hmmaLines,
			forbidAll: []string{"warp-mma-tcgen05", "no-tcgen05-mma"},
		},
		{
			name:      "sm120a_no_tcgen05_false_positive_fma",
			arch:      "sm_120a",
			kernel:    "egraph_m3_bf16_gemm_scalar",
			lines:     fmaLines,
			forbidAll: []string{"warp-mma-tcgen05", "no-tcgen05-mma"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cap := &obsprofcore.Capture{
				Metadata: []byte(fmt.Sprintf(`{"architecture":%q}`, tt.arch)),
				Files: map[string][]byte{
					"kernels.sass": buildSASS(tt.kernel, tt.lines),
				},
			}
			rep, err := Analyze(cap)
			if err != nil {
				t.Fatalf("Analyze: %v", err)
			}
			if tt.wantRule != "" {
				got := allRuleIDs(rep)
				if len(got) == 0 || got[0] != tt.wantRule {
					t.Fatalf("want top rule %q, got rules %v", tt.wantRule, got)
				}
			}
			for _, f := range tt.forbidAll {
				if it := firstFindingByRule(rep, f); it != nil {
					t.Errorf("unexpected %q on %s: %+v", f, tt.arch, it)
				}
			}
		})
	}
}

func TestA3_MXFP8_SANarrowLoadsVsUTMALDG(t *testing.T) {
	// MXFP8 scaled attention kernel with narrow LDG.E.U8 inside inner loop
	// alongside UTMALDG.2D and UTCQMMA: narrow-ldg-loads must rank #1.
	lines := []string{
		"UTMALDG.2D [UR12], [UR10]",
		"LDG.E.U8 R0, [R2]",
		"LDG.E.U8 R1, [R2+0x1]",
		"LDG.E.U8 R3, [R2+0x2]",
		"LDG.E.U8 R4, [R2+0x3]",
		"UTCQMMA.128x128x32.E4M3 [R0], [R4], [R8]",
		"@P0 BRA 0x0010",
	}
	cap := &obsprofcore.Capture{
		Metadata: []byte(`{"architecture":"sm_103a"}`),
		Files: map[string][]byte{
			"kernels.sass": buildSASS("mxfp8_flash_attention_fwd", lines),
		},
	}
	rep, err := Analyze(cap)
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	got := allRuleIDs(rep)
	if len(got) == 0 || got[0] != "narrow-ldg-loads" {
		t.Fatalf("want narrow-ldg-loads at rank #1, got %v", got)
	}
	if it := firstFindingByRule(rep, "no-tma-utmaldg"); it != nil {
		t.Errorf("unexpected no-tma-utmaldg when UTMALDG.2D is present: %+v", it)
	}
}

func TestA3_WaveQuantizationGB300(t *testing.T) {
	count, ok := profileSMCount(mustLookup(t, "GB300"))
	if !ok {
		t.Fatal("GB300 has no configured SM count")
	}
	// A third wave with one CTA has efficiency just above two thirds.
	badCTAs := 2*count.n + 1
	goodCTAs := 2 * count.n
	var badKernels []timedKernel
	for range 10 {
		badKernels = append(badKernels, timedKernel{
			name:  "gemm_128x3840_bf16",
			durNs: 180_000,
			grid:  fmt.Sprintf("%d,1,1", badCTAs),
		})
	}
	badCap := streamCapture(badKernels, 500, 0)
	badRep, err := AnalyzeWithOptions(badCap, Options{DeviceOverride: "gb300"})
	if err != nil {
		t.Fatalf("AnalyzeWithOptions(bad): %v", err)
	}
	wq := firstFindingByRule(badRep, "wave-quantization")
	if wq == nil {
		t.Fatalf("expected wave-quantization on %d CTAs / %d SMs, got rules: %v", badCTAs, count.n, allRuleIDs(badRep))
	}
	for _, want := range []string{fmt.Sprintf("%d CTAs", badCTAs), "3 waves", fmt.Sprintf("%d SMs", count.n)} {
		if !strings.Contains(wq.Finding, want) {
			t.Errorf("wave-quantization finding missing %q: %s", want, wq.Finding)
		}
	}

	// Two full waves should produce no finding.
	var goodKernels []timedKernel
	for range 10 {
		goodKernels = append(goodKernels, timedKernel{
			name:  "gemm_128x3840_bf16_splitk",
			durNs: 40_000,
			grid:  fmt.Sprintf("%d,1,1", goodCTAs),
		})
	}
	goodCap := streamCapture(goodKernels, 500, 0)
	goodRep, err := AnalyzeWithOptions(goodCap, Options{DeviceOverride: "gb300"})
	if err != nil {
		t.Fatalf("AnalyzeWithOptions(good): %v", err)
	}
	if it := firstFindingByRule(goodRep, "wave-quantization"); it != nil {
		t.Errorf("unexpected wave-quantization on full 2-wave grid: %+v", it)
	}
}

func TestA3_TileIROccupancyOvercommit(t *testing.T) {
	t.Run("occupancy_hint_2_exceeds_65536_budget", func(t *testing.T) {
		var nv bytes.Buffer
		// 160 regs/thread * 256 threads = 40960 regs/CTA > 65536/2 (32768).
		nv.Write([]byte{0x04, sass.EIATTR_REGCOUNT, 0x04, 0x00})
		binary.Write(&nv, binary.LittleEndian, uint32(160))
		nv.Write([]byte{0x04, sass.EIATTR_REQ_NTID, 0x0c, 0x00})
		binary.Write(&nv, binary.LittleEndian, uint32(256))
		binary.Write(&nv, binary.LittleEndian, uint32(1))
		binary.Write(&nv, binary.LittleEndian, uint32(1))
		cubin := synthesizeTestELFForAdvise(map[string][]byte{
			".text.tileir_gemm_occ2":    make([]byte, 32),
			".nv.info.tileir_gemm_occ2": nv.Bytes(),
		})
		remarksYAML := []byte(`--- !Analysis
Pass:            Hints
Name:            RemarkOccupancyHint
Function:        tileir_gemm_occ2
Args:
  - Remark:      'Tile IR occupancy=2 requested for kernel'
  - Occupancy:   '2'
`)
		cap := &obsprofcore.Capture{
			Metadata: []byte(`{"architecture":"sm_103a"}`),
			Code:     obsprofcore.CodeFiles{CUBIN: "kernels.cubin"},
			Files: map[string][]byte{
				"kernels.cubin": cubin,
				"remarks.yaml":  remarksYAML,
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		got := allRuleIDs(rep)
		if len(got) == 0 || got[0] != "tileir-occupancy-overcommit" {
			t.Fatalf("want tileir-occupancy-overcommit ranked #1 ahead of occupancy, got %v", got)
		}
		it := firstFindingByRule(rep, "tileir-occupancy-overcommit")
		if !strings.Contains(it.Finding, "40960") || !strings.Contains(it.Finding, "32768") {
			t.Errorf("unexpected finding text: %s", it.Finding)
		}
	})

	t.Run("usetmaxreg_try_alloc_alone_does_not_false_alarm", func(t *testing.T) {
		// Stock CUTLASS FA4 / clean warp-specialized GEMM kernels legitimately
		// emit USETMAXREG.DEC / TRY_ALLOC / INC within the 65536 reg/SM budget.
		lines := []string{
			"UTMALDG.2D [UR12], [UR10]",
			"USETMAXREG.DEC 0x28",
			"USETMAXREG.TRY_ALLOC 0xe8",
			"USETMAXREG.INC 0x28",
			"UTCHMMA.128x128x16.BF16 [R0], [R4], [R8]",
		}
		cap := &obsprofcore.Capture{
			Metadata: []byte(`{"architecture":"sm_103a"}`),
			Files: map[string][]byte{
				"kernels.sass": buildSASS("cutlass_fa4_warp_specialized", lines),
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		if it := firstFindingByRule(rep, "tileir-occupancy-overcommit"); it != nil {
			t.Fatalf("unexpected tileir-occupancy-overcommit false alarm on USETMAXREG.TRY_ALLOC alone: %+v", it)
		}
	})

	t.Run("occupancy_hint_2_within_65536_budget_is_clean", func(t *testing.T) {
		var nv bytes.Buffer
		// 128 regs/thread * 256 threads = 32768 regs/CTA; 32768 * 2 == 65536 <= 65536.
		nv.Write([]byte{0x04, sass.EIATTR_REGCOUNT, 0x04, 0x00})
		binary.Write(&nv, binary.LittleEndian, uint32(128))
		nv.Write([]byte{0x04, sass.EIATTR_REQ_NTID, 0x0c, 0x00})
		binary.Write(&nv, binary.LittleEndian, uint32(256))
		binary.Write(&nv, binary.LittleEndian, uint32(1))
		binary.Write(&nv, binary.LittleEndian, uint32(1))
		cubin := synthesizeTestELFForAdvise(map[string][]byte{
			".text.tileir_gemm_occ2_ok":    make([]byte, 32),
			".nv.info.tileir_gemm_occ2_ok": nv.Bytes(),
		})
		cap := &obsprofcore.Capture{
			Metadata: []byte(`{"architecture":"sm_103a","occupancy_hint":2}`),
			Code:     obsprofcore.CodeFiles{CUBIN: "kernels.cubin"},
			Files: map[string][]byte{
				"kernels.cubin": cubin,
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		if it := firstFindingByRule(rep, "tileir-occupancy-overcommit"); it != nil {
			t.Fatalf("unexpected tileir-occupancy-overcommit when regsPerCTA*hint <= 65536: %+v", it)
		}
	})
}

func TestA3_SpillSASSVsFrameSizeOnly(t *testing.T) {
	var nv bytes.Buffer
	nv.Write([]byte{0x04, sass.EIATTR_REGCOUNT, 0x04, 0x00})
	binary.Write(&nv, binary.LittleEndian, uint32(96))
	nv.Write([]byte{0x04, sass.EIATTR_FRAME_SIZE, 0x04, 0x00})
	binary.Write(&nv, binary.LittleEndian, uint32(128))
	cubin := synthesizeTestELFForAdvise(map[string][]byte{
		".text.cubin_spill_kernel":    make([]byte, 32),
		".nv.info.cubin_spill_kernel": nv.Bytes(),
	})

	// With SASS STL/LDL spills: spill fires and ranks ahead of occupancy.
	spillSASSCap := &obsprofcore.Capture{
		Metadata: []byte(`{"architecture":"sm_103a"}`),
		Code:     obsprofcore.CodeFiles{CUBIN: "kernels.cubin"},
		Files: map[string][]byte{
			"kernels.cubin": cubin,
			"kernels.sass": buildSASS("cubin_spill_kernel", []string{
				"UTMALDG.2D [UR12], [UR10]",
				"STL [R1+0x10], R20",
				"LDL R20, [R1+0x10]",
				"UTCHMMA.128x128x16.BF16 [R0], [R4], [R8]",
			}),
		},
	}
	rep, err := Analyze(spillSASSCap)
	if err != nil {
		t.Fatalf("Analyze(with spill SASS): %v", err)
	}
	got := allRuleIDs(rep)
	if len(got) == 0 || got[0] != "spill" {
		t.Fatalf("want spill ranked #1 ahead of occupancy, got %v", got)
	}

	// With SASS confirming 0 LDL/STL: frame-size stays Context and spill does NOT fire.
	withSASSCap := &obsprofcore.Capture{
		Metadata: []byte(`{"architecture":"sm_103a"}`),
		Code:     obsprofcore.CodeFiles{CUBIN: "kernels.cubin"},
		Files: map[string][]byte{
			"kernels.cubin": cubin,
			"kernels.sass":  buildSASS("cubin_spill_kernel", []string{"UTMALDG.2D [UR12], [UR10]", "UTCHMMA.128x128x16.BF16 [R0], [R4], [R8]"}),
		},
	}
	rep2, err := Analyze(withSASSCap)
	if err != nil {
		t.Fatalf("Analyze(with clean SASS): %v", err)
	}
	if sp2 := firstFindingByRule(rep2, "spill"); sp2 != nil {
		t.Errorf("unexpected spill finding when SASS confirms zero LDL/STL: %+v", sp2)
	}
	if fs := firstFindingByRule(rep2, "frame-size"); fs == nil || fs.Severity != SeverityContext {
		t.Errorf("expected frame-size at SeverityContext, got %+v", fs)
	}
}

func TestA3_CleanNullControlZeroFalseAlarms(t *testing.T) {
	// Clean GB300 sm_103a GEMM: UTMALDG.2D + UTCHMMA + 0 narrow LDG + 0 spills
	// + 0 USETMAXREG.TRY_ALLOC + full waves (304 CTAs on 152 SMs).
	cleanSASS := buildSASS("clean_gb300_gemm", []string{
		"UTMALDG.2D [UR12], [UR10]",
		"UTMALDG.2D [UR16], [UR14]",
		"UTCHMMA.128x128x16.BF16 [R0], [R4], [R8]",
		"UTCHMMA.128x128x16.BF16 [R0], [R4], [R8]",
		"UTMASTG.2D [UR20], [UR18]",
	})
	var ks []timedKernel
	for range 10 {
		ks = append(ks, timedKernel{name: "clean_gb300_gemm", durNs: 50_000, grid: "304,1,1"})
	}
	cap := streamCapture(ks, 500, 0)
	cap.Metadata = []byte(`{"architecture":"sm_103a"}`)
	if cap.Files == nil {
		cap.Files = map[string][]byte{}
	}
	cap.Files["kernels.sass"] = cleanSASS

	rep, err := AnalyzeWithOptions(cap, Options{DeviceOverride: "gb300"})
	if err != nil {
		t.Fatalf("AnalyzeWithOptions(clean): %v", err)
	}
	a3Rules := []string{
		"no-tma-utmaldg",
		"narrow-ldg-loads",
		"no-tcgen05-mma",
		"warp-mma-tcgen05",
		"spill",
		"wave-quantization",
		"tileir-occupancy-overcommit",
	}
	for _, r := range a3Rules {
		if it := firstFindingByRule(rep, r); it != nil {
			t.Errorf("null-control false alarm for %q: %+v", r, it)
		}
	}

	// Non-GEMM elementwise utility kernel with 12 LDG.E.128 on sm_103a must not
	// trigger no-tma-utmaldg or no-tcgen05-mma.
	var vecLines []string
	for i := range 12 {
		vecLines = append(vecLines, fmt.Sprintf("LDG.E.128 R%d, [R2+0x%x]", (i%4)*4, i*16))
	}
	for range 20 {
		vecLines = append(vecLines, "FFMA R0, R4, R8, R0")
	}
	vecCap := &obsprofcore.Capture{
		Metadata: []byte(`{"architecture":"sm_103a"}`),
		Files: map[string][]byte{
			"kernels.sass": buildSASS("elementwise_add_vec", vecLines),
		},
	}
	vecRep, err := Analyze(vecCap)
	if err != nil {
		t.Fatalf("Analyze(elementwise): %v", err)
	}
	for _, r := range []string{"no-tma-utmaldg", "no-tcgen05-mma", "narrow-ldg-loads"} {
		if it := firstFindingByRule(vecRep, r); it != nil {
			t.Errorf("elementwise utility kernel triggered %q: %+v", r, it)
		}
	}
}

func TestA3_GroupedKernelPatternsPreservesPriority(t *testing.T) {
	// Bug 1 regression: when 2+ kernels fold into kernel-patterns and get
	// grouped by groupRules, itemPriority must recurse into nested Patterns so
	// grouped kernel-patterns carrying tier-1 no-tma-utmaldg stays ranked #1
	// ahead of spill (tier 4) and wave-quantization (tier 5).
	const ns = 50_000_000
	times := map[string]int64{
		"tile_gemm_a": ns,
		"tile_gemm_b": ns,
		"other_spill": ns * 2,
		"other_wave":  ns * 3,
	}
	rep := &Report{
		Items: []Item{
			{Rule: "wave-quantization", Severity: SeverityCost, Category: CategoryArchitectureDispatch, Location: Location{Kernel: "other_wave"}, Finding: "wave tail", DeviceTimeNanos: ns * 3},
			{Rule: "spill", Severity: SeverityReadFirst, Category: CategoryRegisterPressure, Location: Location{Kernel: "other_spill"}, Finding: "spill in other"},
			{Rule: "no-tma-utmaldg", Severity: SeverityCost, Category: CategoryMemory, Location: Location{Kernel: "tile_gemm_a"}, Finding: "no tma a"},
			{Rule: "narrow-ldg-loads", Severity: SeverityCost, Category: CategoryMemory, Location: Location{Kernel: "tile_gemm_a"}, Finding: "narrow a"},
			{Rule: "no-tma-utmaldg", Severity: SeverityCost, Category: CategoryMemory, Location: Location{Kernel: "tile_gemm_b"}, Finding: "no tma b"},
			{Rule: "gpr-cliff", Severity: SeverityCost, Category: CategoryRegisterPressure, Location: Location{Kernel: "tile_gemm_b"}, Finding: "cliff b"},
		},
	}
	finalizeAndRankFindingsWithTiming(rep, times, ns*7, true)
	if len(rep.Items) < 3 {
		t.Fatalf("expected >= 3 ranked items, got %d: %+v", len(rep.Items), rep.Items)
	}
	if rep.Items[0].Rule != "kernel-patterns" {
		t.Fatalf("expected grouped kernel-patterns at rank #1, got %q (full order: %v)", rep.Items[0].Rule, func() []string {
			var r []string
			for _, it := range rep.Items {
				r = append(r, it.Rule)
			}
			return r
		}())
	}
}

func TestA3_NoTMAAndNarrowLDGOutrankSpill(t *testing.T) {
	// Bug 2 regression: spill is emitted with SeverityReadFirst (without
	// severityByKind). Before folding kernel-patterns, spill must be demoted to
	// SeverityCost so no-tma-utmaldg (tier 1) and narrow-ldg-loads (tier 2)
	// ALWAYS outrank spill (tier 4) on Tile IR / sm_103a kernels.
	lines := []string{
		"STL [R1+0x10], R20",
		"LDL R20, [R1+0x10]",
		"LDG.E.U8 R0, [R2]",
		"LDG.E.U8 R1, [R2+0x1]",
		"LDG.E.U8 R3, [R2+0x2]",
		"LDG.E.U16 R4, [R2+0x4]",
		"LDG.E.128 R8, [R2+0x10]",
		"LDG.E.128 R12, [R2+0x20]",
		"LDG.E.128 R16, [R2+0x30]",
		"LDG.E.128 R20, [R2+0x40]",
	}
	cap := &obsprofcore.Capture{
		Metadata: []byte(`{"architecture":"sm_103a"}`),
		Files: map[string][]byte{
			"kernels.sass": buildSASS("tile_gemm_spill_raw_ldg", lines),
		},
	}
	rep, err := Analyze(cap)
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	got := allRuleIDs(rep)
	if len(got) < 3 || got[0] != "no-tma-utmaldg" || got[1] != "narrow-ldg-loads" || got[2] != "spill" {
		t.Fatalf("want [no-tma-utmaldg, narrow-ldg-loads, spill, ...], got %v", got)
	}
}

func TestA3_LDGAndTMASkipsUnexecutedFatbinKernels(t *testing.T) {
	// Bug 4 regression: when a capture has runtime executed kernel records,
	// unexecuted fatbin elementwise/GEMM kernels must be skipped by
	// auditLDGAndTMA, while executed kernels are still audited.
	narrowElem := []string{
		"LDG.E.U8 R0, [R2]",
		"LDG.E.U8 R1, [R2+0x1]",
		"LDG.E.U8 R3, [R2+0x2]",
		"LDG.E.U8 R4, [R2+0x3]",
		"LDG.E.U16 R5, [R2+0x4]",
		"LDG.E.U16 R6, [R2+0x6]",
		"LDG.E.U16 R7, [R2+0x8]",
		"LDG.E.U16 R8, [R2+0xa]",
	}
	cleanExecuted := []string{
		"UTMALDG.2D [UR12], [UR10]",
		"UTCHMMA.128x128x16.BF16 [R0], [R4], [R8]",
		"UTMASTG.2D [UR20], [UR18]",
	}
	var sassBuf bytes.Buffer
	sassBuf.Write(buildSASS("executed_clean_gemm", cleanExecuted))
	sassBuf.Write(buildSASS("unexecuted_pytorch_elementwise_u8", narrowElem))
	sassBuf.Write(buildSASS("unexecuted_gemm_no_tma", narrowElem))

	cap := streamCapture([]timedKernel{{name: "executed_clean_gemm", durNs: 100_000, grid: "304,1,1"}}, 500, 0)
	cap.Metadata = []byte(`{"architecture":"sm_103a"}`)
	cap.Files = map[string][]byte{"kernels.sass": sassBuf.Bytes()}

	rep, err := AnalyzeWithOptions(cap, Options{DeviceOverride: "gb300"})
	if err != nil {
		t.Fatalf("AnalyzeWithOptions: %v", err)
	}
	for _, r := range []string{"narrow-ldg-loads", "no-tma-utmaldg"} {
		if it := firstFindingByRule(rep, r); it != nil {
			t.Errorf("unexecuted fatbin kernel triggered %q: %+v", r, it)
		}
	}

	// Cubin/SASS-only capture (no runtime launches) must still audit all kernels.
	staticCap := &obsprofcore.Capture{
		Metadata: []byte(`{"architecture":"sm_103a"}`),
		Files:    map[string][]byte{"kernels.sass": sassBuf.Bytes()},
	}
	staticRep, err := Analyze(staticCap)
	if err != nil {
		t.Fatalf("Analyze(static): %v", err)
	}
	if firstFindingByRule(staticRep, "narrow-ldg-loads") == nil {
		t.Errorf("static cubin-only capture lost narrow-ldg-loads finding")
	}
	if firstFindingByRule(staticRep, "no-tma-utmaldg") == nil {
		t.Errorf("static cubin-only capture lost no-tma-utmaldg finding")
	}
}

func TestA3_TensorPathM1HMMAAndSpillDilutedFFMA(t *testing.T) {
	t.Run("hmma_8_at_m1_fires_on_sm103a_gemm", func(t *testing.T) {
		lines := []string{"UTMALDG.2D [UR12], [UR10]"}
		for range 8 {
			lines = append(lines, "HMMA.16816.F32.BF16 R0, R4, R8, R0")
		}
		cap := &obsprofcore.Capture{
			Metadata: []byte(`{"architecture":"sm_103a"}`),
			Files: map[string][]byte{
				"kernels.sass": buildSASS("tile_gemm_m1_bf16", lines),
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		if it := firstFindingByRule(rep, "warp-mma-tcgen05"); it == nil {
			t.Fatalf("expected warp-mma-tcgen05 for HMMA=8 at M=1, got rules %v", allRuleIDs(rep))
		}
	})

	t.Run("hmma_8_non_gemm_reduction_stays_silent", func(t *testing.T) {
		lines := []string{"LDG.E.128 R0, [R2]"}
		for range 8 {
			lines = append(lines, "HMMA.16816.F32.BF16 R0, R4, R8, R0")
		}
		cap := &obsprofcore.Capture{
			Metadata: []byte(`{"architecture":"sm_103a"}`),
			Files: map[string][]byte{
				"kernels.sass": buildSASS("epilogue_reduce_kernel", lines),
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		if it := firstFindingByRule(rep, "warp-mma-tcgen05"); it != nil {
			t.Fatalf("unexpected warp-mma-tcgen05 on non-GEMM reduction kernel: %+v", it)
		}
	})

	t.Run("ffma_share_excludes_spill_instructions", func(t *testing.T) {
		// 20 FFMA + 40 non-spill + 200 LDL/STL spill instructions:
		// raw share is 20/261 = 7.7% (<20%), non-spill share is 20/61 = 32.8% (>=20%).
		lines := []string{"UTMALDG.2D [UR12], [UR10]"}
		for range 20 {
			lines = append(lines, "FFMA R0, R4, R8, R0")
		}
		for range 39 {
			lines = append(lines, "IADD3 R2, R2, 0x4, RZ")
		}
		for range 100 {
			lines = append(lines, "STL [R1+0x10], R20")
			lines = append(lines, "LDL R20, [R1+0x10]")
		}
		cap := &obsprofcore.Capture{
			Metadata: []byte(`{"architecture":"sm_103a"}`),
			Files: map[string][]byte{
				"kernels.sass": buildSASS("swap_ab_m1_gemm_kernel", lines),
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		it := firstFindingByRule(rep, "no-tcgen05-mma")
		if it == nil {
			t.Fatalf("expected no-tcgen05-mma despite heavy spills, got rules %v", allRuleIDs(rep))
		}
		if !strings.Contains(it.Finding, "excluding 200 spill instructions") {
			t.Errorf("expected finding to note excluded spill instructions, got: %s", it.Finding)
		}
	})
}

func TestA3_NarrowLDGGatedToTileKernels(t *testing.T) {
	// Executed stock PyTorch BF16 elementwise/copy kernels legitimately emit
	// LDG.E.U16 and must not trigger narrow-ldg-loads.
	bf16CopyLines := []string{
		"LDG.E.U16 R0, [R2]",
		"LDG.E.U16 R1, [R2+0x2]",
		"LDG.E.U16 R3, [R2+0x4]",
		"LDG.E.U16 R4, [R2+0x6]",
		"LDG.E.U16 R5, [R2+0x8]",
		"LDG.E.U16 R6, [R2+0xa]",
		"LDG.E.U16 R7, [R2+0xc]",
		"LDG.E.U16 R8, [R2+0xe]",
	}
	pytorchCopy := "at::native::vectorized_elementwise_kernel<4, BFloat16CopyFunctor>"
	pytorchElem := "at::native::unrolled_elementwise_kernel<BFloat16AddFunctor>"
	var sassBuf bytes.Buffer
	sassBuf.Write(buildSASS(pytorchCopy, bf16CopyLines))
	sassBuf.Write(buildSASS(pytorchElem, bf16CopyLines))

	cap := streamCapture([]timedKernel{
		{name: pytorchCopy, durNs: 20_000, grid: "304,1,1"},
		{name: pytorchElem, durNs: 20_000, grid: "304,1,1"},
	}, 500, 0)
	cap.Metadata = []byte(`{"architecture":"sm_103a"}`)
	cap.Files = map[string][]byte{"kernels.sass": sassBuf.Bytes()}

	rep, err := AnalyzeWithOptions(cap, Options{DeviceOverride: "gb300"})
	if err != nil {
		t.Fatalf("AnalyzeWithOptions(pytorch bf16): %v", err)
	}
	if it := firstFindingByRule(rep, "narrow-ldg-loads"); it != nil {
		t.Errorf("executed stock PyTorch BF16 elementwise/copy kernel triggered narrow-ldg-loads: %+v", it)
	}

	// Executed GEMM/attention/tile kernel with narrow LDG.E.U8/U16 must still fire.
	gemmKernel := "tile_gemm_bf16_narrow_ldg"
	gemmCap := streamCapture([]timedKernel{
		{name: gemmKernel, durNs: 100_000, grid: "304,1,1"},
	}, 500, 0)
	gemmCap.Metadata = []byte(`{"architecture":"sm_103a"}`)
	gemmCap.Files = map[string][]byte{
		"kernels.sass": buildSASS(gemmKernel, bf16CopyLines),
	}
	gemmRep, err := AnalyzeWithOptions(gemmCap, Options{DeviceOverride: "gb300"})
	if err != nil {
		t.Fatalf("AnalyzeWithOptions(gemm): %v", err)
	}
	if it := firstFindingByRule(gemmRep, "narrow-ldg-loads"); it == nil {
		t.Fatalf("expected narrow-ldg-loads on GEMM/tile kernel, got rules %v", allRuleIDs(gemmRep))
	}
}

func TestA3_NamelessTileKernelTensorPathFallback(t *testing.T) {
	// Name-less Tile IR GEMM (no gemm/matmul/tile token in name) with
	// spill-diluted FFMA must trigger no-tcgen05-mma via structural fallback:
	// either tmaLoads > 0 or smem >= minTMASmemBytes.
	buildSpillFFMA := func(prefix ...string) []string {
		lines := append([]string{}, prefix...)
		for range 20 {
			lines = append(lines, "FFMA R0, R4, R8, R0")
		}
		for range 39 {
			lines = append(lines, "IADD3 R2, R2, 0x4, RZ")
		}
		for range 100 {
			lines = append(lines, "STL [R1+0x10], R20")
			lines = append(lines, "LDL R20, [R1+0x10]")
		}
		return lines
	}

	const nameless = "sched_mxfp8_m1_n960_k3840_swap_ab"

	t.Run("tma_loads_structural_fallback_no_tcgen05_mma", func(t *testing.T) {
		cap := &obsprofcore.Capture{
			Metadata: []byte(`{"architecture":"sm_103a"}`),
			Files: map[string][]byte{
				"kernels.sass": buildSASS(nameless, buildSpillFFMA("UTMALDG.2D [UR12], [UR10]")),
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		it := firstFindingByRule(rep, "no-tcgen05-mma")
		if it == nil {
			t.Fatalf("expected no-tcgen05-mma for name-less kernel with UTMALDG, got rules %v", allRuleIDs(rep))
		}
		if it.Location.Kernel != nameless {
			t.Errorf("expected kernel %q, got %q", nameless, it.Location.Kernel)
		}
	})

	t.Run("smem_structural_fallback_no_tcgen05_mma", func(t *testing.T) {
		p := &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "gpu_time", Unit: "nanoseconds"}},
			Sample: []*profile.Sample{{
				Value: []int64{100_000},
				Label: map[string][]string{
					"subtype": {"kernel"},
					"kernel":  {nameless},
					"smem":    {"32768"},
				},
			}},
		}
		cap := &obsprofcore.Capture{
			Metadata: []byte(`{"architecture":"sm_103a"}`),
			Profile:  p,
			Files: map[string][]byte{
				"kernels.sass": buildSASS(nameless, buildSpillFFMA("LDG.E.128 R0, [R2]")),
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		if it := firstFindingByRule(rep, "no-tcgen05-mma"); it == nil {
			t.Fatalf("expected no-tcgen05-mma for name-less kernel with 32 KiB smem, got rules %v", allRuleIDs(rep))
		}
	})

	t.Run("tma_loads_structural_fallback_warp_mma_tcgen05", func(t *testing.T) {
		lines := []string{"UTMALDG.2D [UR12], [UR10]"}
		for range 8 {
			lines = append(lines, "HMMA.16816.F32.BF16 R0, R4, R8, R0")
		}
		cap := &obsprofcore.Capture{
			Metadata: []byte(`{"architecture":"sm_103a"}`),
			Files: map[string][]byte{
				"kernels.sass": buildSASS(nameless, lines),
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		if it := firstFindingByRule(rep, "warp-mma-tcgen05"); it == nil {
			t.Fatalf("expected warp-mma-tcgen05 for name-less kernel with UTMALDG + 8 HMMA, got rules %v", allRuleIDs(rep))
		}
	})

	t.Run("plain_elementwise_ffma_without_smem_or_tma_stays_silent", func(t *testing.T) {
		cap := &obsprofcore.Capture{
			Metadata: []byte(`{"architecture":"sm_103a"}`),
			Files: map[string][]byte{
				"kernels.sass": buildSASS("at::native::elementwise_ffma_bf16", buildSpillFFMA("LDG.E.128 R0, [R2]")),
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		if it := firstFindingByRule(rep, "no-tcgen05-mma"); it != nil {
			t.Fatalf("unexpected no-tcgen05-mma on plain elementwise kernel: %+v", it)
		}
	})
}
