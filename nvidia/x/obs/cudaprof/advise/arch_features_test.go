package advise

import (
	"fmt"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func buildSASSListing(target string, kernels map[string][]string) []byte {
	var b strings.Builder
	fmt.Fprintf(&b, "\t.headerflags @\"EF_CUDA_TEXMODE_UNIFIED\"\n\t.target %s\n", target)
	for name, ops := range kernels {
		fmt.Fprintf(&b, ".text.%s:\n", name)
		for i, op := range ops {
			fmt.Fprintf(&b, "        /*%04x*/                   %s R0, R1, R2 ;\n", i*16, op)
		}
	}
	return []byte(b.String())
}

func makeTimedProfile(kernels map[string]int64) *profile.Profile {
	p := &profile.Profile{
		SampleType: []*profile.ValueType{
			{Type: "kernel_time", Unit: "nanoseconds"},
		},
	}
	var id uint64 = 1
	for name, ns := range kernels {
		fn := &profile.Function{ID: id, Name: name}
		loc := &profile.Location{ID: id, Line: []profile.Line{{Function: fn, Line: 1}}}
		p.Function = append(p.Function, fn)
		p.Location = append(p.Location, loc)
		p.Sample = append(p.Sample, &profile.Sample{
			Location: []*profile.Location{loc},
			Value:    []int64{ns},
			Label:    map[string][]string{"kernel": {name}},
		})
		id++
	}
	return p
}

func TestAuditArchFeatures(t *testing.T) {
	t.Run("FA52 sm_103 tile kernel emits arch-features-unused with counts and time rank", func(t *testing.T) {
		var tileOps []string
		for range 16 {
			tileOps = append(tileOps, "LDG.E.128")
		}
		for range 12 {
			tileOps = append(tileOps, "STS.128")
		}
		for range 32 {
			tileOps = append(tileOps, "FFMA")
		}
		tileOps = append(tileOps, "EXIT")

		utilOps := []string{"LDG.E.128", "FADD", "STG.E.128", "EXIT"}

		sassBytes := buildSASSListing("sm_103", map[string][]string{
			"tile_gemm": tileOps,
			"bias_add":  utilOps,
		})
		cap := &obsprofcore.Capture{
			SystemInfo: &obsprofcore.SystemInfo{SMArch: "sm_103"},
			Profile: makeTimedProfile(map[string]int64{
				"tile_gemm": 8_000_000,
				"bias_add":  2_000_000,
			}),
			Files: map[string][]byte{
				"kernel.sass": sassBytes,
			},
		}
		cap.Code.SASS = "kernel.sass"

		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}

		var foundTile, foundUtil bool
		for _, it := range rep.Items {
			check := func(item Item) {
				if item.Rule != "arch-features-unused" {
					return
				}
				switch item.Location.Kernel {
				case "tile_gemm":
					foundTile = true
					for _, want := range []string{"TMA", "tcgen05", "sm_103", "ldg=16", "sts=12", "utmaldg=0", "ffma=32", "utcmma=0"} {
						if !strings.Contains(item.Finding, want) {
							t.Errorf("finding %q missing %q", item.Finding, want)
						}
					}
				case "bias_add":
					foundUtil = true
				}
			}
			check(it)
			for _, p := range it.Patterns {
				check(p)
			}
		}
		if !foundTile {
			t.Fatalf("expected arch-features-unused finding for tile_gemm; items=%+v", rep.Items)
		}
		if foundUtil {
			t.Fatalf("utility kernel bias_add must not emit arch-features-unused")
		}
	})

	t.Run("sm_121 GB10 with HMMA does NOT flag tcgen05", func(t *testing.T) {
		var ops []string
		for range 4 {
			ops = append(ops, "UTMALDG.2D")
		}
		for range 24 {
			ops = append(ops, "HMMA.16816.F32")
		}
		ops = append(ops, "EXIT")

		cap := &obsprofcore.Capture{
			SystemInfo: &obsprofcore.SystemInfo{SMArch: "sm_121a"},
			Profile:    makeTimedProfile(map[string]int64{"gb10_gemm": 5_000_000}),
			Files: map[string][]byte{
				"kernel.sass": buildSASSListing("sm_121a", map[string][]string{"gb10_gemm": ops}),
			},
		}
		cap.Code.SASS = "kernel.sass"

		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		for _, it := range rep.Items {
			if it.Rule == "arch-features-unused" {
				t.Fatalf("unexpected arch-features-unused on sm_121 HMMA+TMA kernel: %+v", it)
			}
			for _, p := range it.Patterns {
				if p.Rule == "arch-features-unused" {
					t.Fatalf("unexpected nested arch-features-unused on sm_121: %+v", p)
				}
			}
		}
	})
}
