package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudasass"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
	"github.com/tmc/lib/nvidia/x/ptxasinfo"
)

// TestBuildEgraphPlansTCGen05 builds Llama-3-8B's plans for the datacenter
// Blackwell targets and checks that every projection, decode and prefill,
// is a tcgen05 UMMAGEMM.
func TestBuildEgraphPlansTCGen05(t *testing.T) {
	for _, target := range []string{"sm_100a", "sm_103a"} {
		t.Run(target, func(t *testing.T) {
			p, err := buildEgraphPlans(&llama3_8B, false, egraphOptions{Attn: true, PrefillRows: -1, Profile: targetProfile(t, target)})
			if err != nil {
				t.Fatal(err)
			}
			tests := []struct {
				plan         *cudalower.Plan
				decode, fill int // UMMAGEMMs in the decode and prefill forms
			}{
				{p.norm, 0, 0},
				{p.attnIn, 1, 0},
				{p.post, 3, 0},
				{p.head, 1, 0},
				{p.pf.attnIn, 0, 1},
				{p.pf.post, 0, 3},
			}
			for _, tt := range tests {
				var decode, fill int
				for _, k := range tt.plan.Kernels {
					switch {
					case k.UMMA != nil && k.UMMA.MaxM > 0:
						decode++
					case k.UMMA != nil:
						fill++
					case k.GEMM != nil, k.Tile != nil:
						t.Errorf("%s: gemm not lowered to tcgen05", tt.plan.Name)
					}
				}
				if decode != tt.decode || fill != tt.fill {
					t.Errorf("%s: %d decode and %d prefill UMMAGEMMs, want %d and %d", tt.plan.Name, decode, fill, tt.decode, tt.fill)
				}
				if _, err := tt.plan.Source(); err != nil {
					t.Errorf("%s: %v", tt.plan.Name, err)
				}
			}
		})
	}
}

// TestEgraphPlansTCGen05Compiled compiles the sm_100a and sm_103a plans of
// TestBuildEgraphPlansTCGen05 with nvcc (no GPU needed) and checks that
// every UMMAGEMM kernel compiles without spills to tcgen05 MMAs, TMA loads,
// commits and TMEM loads. Without nvcc it skips.
func TestEgraphPlansTCGen05Compiled(t *testing.T) {
	nvcc, err := exec.LookPath("nvcc")
	if err != nil {
		t.Skip("nvcc not on PATH: COMPILED evidence not produced")
	}
	for _, target := range []string{"sm_100a", "sm_103a"} {
		p, err := buildEgraphPlans(&llama3_8B, false, egraphOptions{Attn: true, PrefillRows: -1, Profile: targetProfile(t, target)})
		if err != nil {
			t.Fatal(err)
		}
		for _, pl := range []*cudalower.Plan{p.norm, p.attnIn, p.post, p.head, p.pf.attnIn, p.pf.post} {
			t.Run(target+"/"+pl.Name, func(t *testing.T) {
				src, err := pl.Source()
				if err != nil {
					t.Fatal(err)
				}
				dir := t.TempDir()
				cu, cubin := filepath.Join(dir, "plan.cu"), filepath.Join(dir, "plan.cubin")
				if err := os.WriteFile(cu, []byte(src), 0o644); err != nil {
					t.Fatal(err)
				}
				var stderr bytes.Buffer
				cmd := exec.CommandContext(t.Context(), nvcc, "-arch="+target, "-cubin", "-Xptxas", "-v", "-o", cubin, cu)
				cmd.Stderr = &stderr
				if err := cmd.Run(); err != nil {
					t.Fatalf("nvcc: %v\n%s", err, stderr.Bytes())
				}
				rep, err := ptxasinfo.Parse(&stderr)
				if err != nil {
					t.Fatal(err)
				}
				regs := make(map[string]int)
				for _, f := range rep.Functions() {
					if f.Spills() {
						t.Errorf("%s spills %d/%d bytes", f.Name, f.SpillStores, f.SpillLoads)
					}
					regs[f.Name] = f.Registers
				}
				bin, err := os.ReadFile(cubin)
				if err != nil {
					t.Fatal(err)
				}
				d, err := cudasass.DisassembleCUBIN(bin)
				if err != nil {
					t.Fatal(err)
				}
				for _, k := range pl.Kernels {
					if k.UMMA == nil {
						continue
					}
					var fn *cudasass.Function
					for _, f := range d.Functions {
						if strings.Contains(f.Name, k.UMMA.Name+"i14CUtensorMap") {
							fn = f
						}
					}
					if fn == nil {
						t.Errorf("no SASS for %s", k.UMMA.Name)
						continue
					}
					s := cudasass.SummarizeSM100Function(*fn)
					t.Logf("COMPILED %s %s: %d registers; %d MMAs (%d block-scaled), %d TMA loads, %d scale copies, %d commits, %d TMEM loads",
						target, k.UMMA.Name, regs[fn.Name], s.UTMMA, s.BlockScaled, s.UTMALDG, s.UTMACP, s.UTMACMDFLUSH, s.LDTM)
					if s.UTMMA == 0 || s.UTMALDG == 0 || s.UTMACMDFLUSH == 0 || s.LDTM == 0 {
						t.Errorf("%s: SASS lacks tcgen05 MMA, TMA, commit or TMEM load: %+v", k.UMMA.Name, s)
					}
					if f := cudasass.AuditSM100Function(*fn); len(f) != 0 {
						t.Errorf("%s: SASS audit: %v", k.UMMA.Name, f)
					}
				}
			})
		}
	}
}

// TestEgraphSourceNVRTCTCGen05 compiles the source the e-graph decoder hands
// NVRTC at run time, with its tcgen05 plans, for sm_100a and sm_103a (no GPU
// needed), and checks that every UMMAGEMM kernel's SASS issues tcgen05
// MMAs, TMA loads, commits and TMEM loads. Without NVRTC it skips.
func TestEgraphSourceNVRTCTCGen05(t *testing.T) {
	if err := nvrtc.Load(""); err != nil {
		t.Skipf("no NVRTC: %v", err)
	}
	for _, target := range []string{"sm_100a", "sm_103a"} {
		t.Run(target, func(t *testing.T) {
			p, err := buildEgraphPlans(&llama3_8B, false, egraphOptions{Attn: true, PrefillRows: -1, Profile: targetProfile(t, target)})
			if err != nil {
				t.Fatal(err)
			}
			eg := &egraphDecoder{plans: p, megas: make(map[*cudalower.Plan]cudalower.Megakernel)}
			src, names, err := eg.source()
			if err != nil {
				t.Fatal(err)
			}
			cm, err := nvrtcx.Compile(src,
				nvrtcx.WithName("llama_egraph.cu"),
				nvrtcx.WithPhysicalArchTarget(target),
				nvrtcx.WithStandard("c++20"),
				nvrtcx.WithNameExpressions(names...))
			if err != nil {
				t.Fatalf("nvrtc: %v", releaseErrorOwner(err))
			}
			d, err := cudasass.DisassembleCUBIN(cm.CUBIN())
			if err != nil {
				t.Skipf("no SASS disassembler: %v", err)
			}
			n := 0
			for _, pl := range eg.planList() {
				for _, k := range pl.Kernels {
					if k.UMMA == nil {
						continue
					}
					var fn *cudasass.Function
					for _, f := range d.Functions {
						if strings.Contains(f.Name, k.UMMA.Name+"i7eg_tmap") {
							fn = f
						}
					}
					if fn == nil {
						t.Errorf("no SASS for %s", k.UMMA.Name)
						continue
					}
					s := cudasass.SummarizeSM100Function(*fn)
					if s.UTMMA == 0 || s.UTMALDG == 0 || s.UTMACMDFLUSH == 0 || s.LDTM == 0 {
						t.Errorf("%s: SASS lacks tcgen05 MMA, TMA, commit or TMEM load: %+v", k.UMMA.Name, s)
					}
					n++
				}
			}
			t.Logf("COMPILED (NVRTC) %s: %d kernels, %d UMMAGEMMs with tcgen05 MMA, TMA, commit and TMEM load", target, len(names), n)
		})
	}
}

// targetProfile returns the profile LookupProfile gives target, or the
// profile of the product targetProducts names for it where the target's
// products differ in SM count.
func targetProfile(t *testing.T, target string) cudadevicetable.Profile {
	t.Helper()
	name := target
	if product, ok := targetProducts[target]; ok {
		name = product
	}
	p, err := cudadevicetable.LookupProfile(name)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// targetProducts names a product for each target whose products differ
// in SM count: sm_103a's GB300 has 160, its GB300 Max-Q 152.
var targetProducts = map[string]string{"sm_103a": "GB300"}
