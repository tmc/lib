package sass

import (
	"os"
	"strings"
	"testing"
)

// readTCGen05 returns the PTX and SASS fixtures for one tcgen05.cu build
// (see testdata/gen-tcgen05.sh).
func readTCGen05(t *testing.T, name string) (ptx, sass string) {
	t.Helper()
	p, err := os.ReadFile("testdata/tcgen05." + name + ".ptx")
	if err != nil {
		t.Fatal(err)
	}
	s, err := os.ReadFile("testdata/tcgen05." + name + ".sass")
	if err != nil {
		t.Fatal(err)
	}
	return string(p), string(s)
}

// dropSASS removes the SASS lines containing any of opcodes.
func dropSASS(sass string, opcodes ...string) string {
	var b strings.Builder
	for line := range strings.Lines(sass) {
		drop := false
		for _, op := range opcodes {
			drop = drop || strings.Contains(line, " "+op+" ") || strings.Contains(line, " "+op+".")
		}
		if !drop {
			b.WriteString(line)
		}
	}
	return b.String()
}

func TestSM100ComparePTXAndSASS(t *testing.T) {
	tests := []struct {
		name  string
		check func(t *testing.T, r *SM100LoweringReport)
	}{
		{"cta1.sm_100a", func(t *testing.T, r *SM100LoweringReport) {
			if r.PTX.MMA != 2 || r.PTX.MMACTAGroup1 != 2 || r.PTX.MMATMEMSourceA != 1 || r.PTX.Commit != 1 || r.PTX.Ld != 1 || r.PTX.Elect != 1 {
				t.Errorf("PTX summary: %+v", r.PTX)
			}
			if r.SASS.UTMMA != 2 || r.SASS.CTAGroup1 != 2 || r.SASS.TMEMSourceA != 1 || r.SASS.UTMACMDFLUSH != 1 || r.SASS.LDTM != 1 {
				t.Errorf("SASS summary: %+v", r.SASS)
			}
		}},
		{"cta2.sm_100a", func(t *testing.T, r *SM100LoweringReport) {
			if r.PTX.MMACTAGroup2 != 2 || r.SASS.CTAGroup2 != 2 || r.SASS.CTAGroup1 != 0 || r.SASS.TMEMSourceA != 1 {
				t.Errorf("PTX %+v, SASS %+v", r.PTX, r.SASS)
			}
		}},
		{"cta2.mxf4.sm_100a", func(t *testing.T, r *SM100LoweringReport) {
			if r.PTX.MMACTAGroup2 != 3 || r.PTX.MMABlockScaled != 1 || r.PTX.MMAScaleVec2X != 1 || r.PTX.Cp != 1 {
				t.Errorf("PTX summary: %+v", r.PTX)
			}
			// ptxas writes no scale-vector modifier for scale_vec::2X.
			if r.SASS.CTAGroup2 != 3 || r.SASS.BlockScaled != 1 || r.SASS.ScaleVec2X != 0 || r.SASS.UTMACP != 1 {
				t.Errorf("SASS summary: %+v", r.SASS)
			}
		}},
		{"cta2.mxf4.sm_103a", func(t *testing.T, r *SM100LoweringReport) {
			if r.Target != "sm_103a" || r.PTX.MMAScaleVec4X != 1 || r.SASS.ScaleVec4X != 1 || r.SASS.CTAGroup2 != 3 {
				t.Errorf("target %q, PTX %+v, SASS %+v", r.Target, r.PTX, r.SASS)
			}
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ptx, sass := readTCGen05(t, tt.name)
			r, err := CompareSM100PTXAndSASS(ptx, sass)
			if err != nil {
				t.Fatal(err)
			}
			if err := r.Err(); err != nil || !r.OK() {
				t.Fatalf("report not OK: %v, audit %v", err, r.AuditIssues)
			}
			for _, c := range r.Correlations {
				if !c.Matched {
					t.Errorf("unmatched correlation: %+v", c)
				}
			}
			tt.check(t, r)
		})
	}
}

// TestSM100ComparePTXAndSASSFamilyTargets retargets the sm_103a PTX to each
// other accepted target.
func TestSM100ComparePTXAndSASSFamilyTargets(t *testing.T) {
	ptx, sass := readTCGen05(t, "cta2.mxf4.sm_103a")
	for _, target := range []string{"sm_107a", "sm_100f", "sm_103f", "sm_107f"} {
		p := strings.Replace(ptx, ".target sm_103a", ".target "+target, 1)
		r, err := CompareSM100PTXAndSASS(p, sass)
		if err != nil {
			t.Fatalf("%s: %v", target, err)
		}
		if !r.OK() || r.Target != target {
			t.Errorf("%s: target %q, divergences %v", target, r.Target, r.Divergences)
		}
	}
	r, err := CompareSM100PTXAndSASS(strings.Replace(ptx, ".target sm_103a", ".target sm_90a", 1), sass)
	if err != nil {
		t.Fatal(err)
	}
	if r.OK() {
		t.Error("sm_90a PTX accepted")
	}
}

// TestSM100ComparePTXAndSASSDivergences mutates the recorded SASS and
// requires each mutation to be reported.
func TestSM100ComparePTXAndSASSDivergences(t *testing.T) {
	ptx, sass := readTCGen05(t, "cta2.mxf4.sm_100a")
	tests := []struct {
		name string
		sass string
		want string
	}{
		{"missing commit", dropSASS(sass, "UTCBAR"), "UTMACMDFLUSH"},
		{"missing scale copy", dropSASS(sass, "UTCCP"), "UTMACP"},
		{"missing readback", dropSASS(sass, "LDTM"), "LDTM"},
		{"missing elect", dropSASS(sass, "ELECT"), "ELECT"},
		{"one-CTA MMA", strings.Replace(sass, "UTCHMMA.2CTA tmem", "UTCHMMA tmem", 1), "cta_group::2"},
		{"shared memory A", strings.Replace(sass, "UTCHMMA.2CTA tmem[UR10]", "UTCHMMA.2CTA gdesc[UR10]", 1), "TMEM-sourced"},
		{"spill", strings.Replace(sass, "EXIT ;", "EXIT ;\n        /*0a40*/                   STL [R1+0x10], R4 ;\n        /*0a50*/                   LDL R5, [R1+0x10] ;", 1), "spill"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.sass == sass {
				t.Fatal("mutation changed nothing")
			}
			r, err := CompareSM100PTXAndSASS(ptx, tt.sass)
			if err != nil {
				t.Fatal(err)
			}
			if r.OK() {
				t.Fatal("mutated SASS accepted")
			}
			if !strings.Contains(r.String(), tt.want) {
				t.Errorf("report does not mention %q:\n%s", tt.want, r)
			}
		})
	}
}

// TestSM100ComparePTXAndSASSTMAUnrolling checks that ptxas loop unrolling of
// TMA loads/stores (more SASS UTMALDG/UTMASTG than PTX cp.async.bulk.tensor)
// is accepted, while a dropped TMA instruction still reports a divergence.
func TestSM100ComparePTXAndSASSTMAUnrolling(t *testing.T) {
	ptxBase, sassBase := readTCGen05(t, "cta2.mxf4.sm_103a")
	ptxWithTMA := strings.Replace(ptxBase, "ret;",
		"\tcp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes [s0], [tmap, {c0, r0, r1, r2, r3}], [bar];\n"+
			"\tcp.async.bulk.tensor.2d.global.shared::cta.tile::scatter4 [tmap, {c0, r0, r1, r2, r3}], [s0];\n"+
			"\tret;", 1)
	if ptxWithTMA == ptxBase {
		t.Fatal("failed to inject TMA ops into PTX")
	}

	sassUnrolled := strings.Replace(sassBase, "EXIT ;",
		"UTMALDG.2D.GATHER4 [UR8], [UR4] ;\n"+
			"        /*0a40*/                   UTMALDG.2D.GATHER4 [UR8], [UR6] ;\n"+
			"        /*0a50*/                   UTMALDG.2D.MULTICAST [UR10], [UR12] ;\n"+
			"        /*0a60*/                   UTMASTG.2D.SCATTER4 [UR14], [UR16] ;\n"+
			"        /*0a70*/                   UTMASTG.2D.SCATTER4 [UR14], [UR18] ;\n"+
			"        /*0a80*/                   EXIT ;", 1)
	r, err := CompareSM100PTXAndSASS(ptxWithTMA, sassUnrolled)
	if err != nil {
		t.Fatal(err)
	}
	if !r.OK() {
		t.Fatalf("unrolled TMA SASS rejected: %v", r.Divergences)
	}
	if r.PTX.TMALoad != 1 || r.SASS.UTMALDG != 3 || r.PTX.TMAStore != 1 || r.SASS.UTMASTG != 2 {
		t.Errorf("counts = PTX(%d,%d) SASS(%d,%d), want PTX(1,1) SASS(3,2)",
			r.PTX.TMALoad, r.PTX.TMAStore, r.SASS.UTMALDG, r.SASS.UTMASTG)
	}

	// Dropping all UTMALDG or UTMASTG must still fail.
	rDropLoad, err := CompareSM100PTXAndSASS(ptxWithTMA, dropSASS(sassUnrolled, "UTMALDG"))
	if err != nil {
		t.Fatal(err)
	}
	if rDropLoad.OK() || !strings.Contains(rDropLoad.String(), "UTMALDG") {
		t.Errorf("dropped UTMALDG not reported: %s", rDropLoad)
	}
	rDropStore, err := CompareSM100PTXAndSASS(ptxWithTMA, dropSASS(sassUnrolled, "UTMASTG"))
	if err != nil {
		t.Fatal(err)
	}
	if rDropStore.OK() || !strings.Contains(rDropStore.String(), "UTMASTG") {
		t.Errorf("dropped UTMASTG not reported: %s", rDropStore)
	}
}
