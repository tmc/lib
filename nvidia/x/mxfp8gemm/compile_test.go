package mxfp8gemm

import (
	"context"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cudacompilecheck"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

var record = flag.Bool("record", false, "compile the kernels with nvcc and rewrite testdata/census (see testdata/gen.sh)")

const census = "testdata/census"

// compiled are the configurations the census records, for both targets:
// the shapes of a 512-expert MoE model's expert projections (gate and up together,
// down) at the tiles prefill and verification use.
var compiled = []GroupedGEMM{
	{Name: "mxg_gate_up_t64", N: 3840, K: 1920, Tile: 64, Out: BF16},
	{Name: "mxg_down_t128", N: 1920, K: 1920, Tile: 128, Out: F32},
	{Name: "mxg_down_t256", N: 1920, K: 1920, Tile: 256, Out: BF16},
	{Name: "mxg_verify_t16", N: 1920, K: 1920, Tile: 16, Out: F32},
}

var targets = []string{"sm_100a", "sm_103a"}

// tu is g's source as nvcc compiles it, with its budget: no stack, no
// spills, no static shared memory, at most 64 registers, the dynamic
// shared memory its launches request, and the tcgen05 instructions.
func tu(t *testing.T, g GroupedGEMM, arch string) *cudacompilecheck.TU {
	t.Helper()
	src, err := g.Source()
	if err != nil {
		t.Fatal(err)
	}
	smem, err := g.SharedBytes()
	if err != nil {
		t.Fatal(err)
	}
	return &cudacompilecheck.TU{
		Source: []byte(src),
		Arch:   arch,
		Flags:  []string{"-std=c++17", "-O3"},
		Budgets: map[string]cudacompilecheck.Budget{
			g.Name: {
				Registers:        64,
				DynamicSharedMem: smem,
				Opcodes:          []string{"UTCQMMA", "UTCCP", "UTCBAR", "UTMALDG"},
			},
		},
	}
}

// TestRecordCensus compiles every configuration with a real nvcc into
// testdata/census.
func TestRecordCensus(t *testing.T) {
	if !*record {
		t.Skip("-record not set")
	}
	if err := os.RemoveAll(census); err != nil {
		t.Fatal(err)
	}
	tc := &cudacompilecheck.Toolchain{Cache: census}
	for _, g := range compiled {
		for _, arch := range targets {
			res, err := tc.Compile(context.Background(), tu(t, g, arch))
			if err != nil {
				t.Fatal(err)
			}
			if res.Cached {
				t.Fatalf("%s %s: recorded result read from the cache", g.Name, arch)
			}
			tc.Toolkit = res.Toolkit
		}
	}
	if err := os.WriteFile(filepath.Join(census, "toolkit.txt"), []byte(tc.Toolkit+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestCompiled checks each configuration's recorded compilation against
// its budget. The census holds nvcc's output for the current source; a
// change to the kernel fails here until testdata/gen.sh records it again.
func TestCompiled(t *testing.T) {
	toolkit, err := os.ReadFile(filepath.Join(census, "toolkit.txt"))
	if err != nil {
		t.Fatal(err)
	}
	tc := &cudacompilecheck.Toolchain{NVCC: "/nonexistent/nvcc", Toolkit: strings.TrimSpace(string(toolkit)), Cache: census}
	for _, g := range compiled {
		for _, arch := range targets {
			rep, err := cudacompilecheck.CheckTU(context.Background(), tc, tu(t, g, arch))
			if err != nil {
				t.Fatalf("%s %s: %v (rerun testdata/gen.sh after changing the kernel)", g.Name, arch, err)
			}
			for _, f := range rep.PTXAS.Functions() {
				t.Logf("%s %s: %d registers, %d bytes stack", g.Name, arch, f.Registers, f.StackFrame)
			}
		}
	}
}

// TestNVRTC compiles each configuration as NVRTC does at run time,
// for sm_103a. It needs libnvrtc and skips without it; testdata/gen.sh
// runs it in the census image.
func TestNVRTC(t *testing.T) {
	if err := nvrtc.Load(""); err != nil {
		t.Skipf("no NVRTC: %v", err)
	}
	major, minor, err := nvrtc.Version()
	if err != nil {
		t.Fatal(err)
	}
	for _, g := range compiled {
		src, err := g.Source()
		if err != nil {
			t.Fatal(err)
		}
		m, err := nvrtcx.Compile(src, nvrtcx.WithName(g.Name+".cu"), nvrtcx.WithPhysicalArchTarget("sm_103a"),
			nvrtcx.WithStandard("c++17"), nvrtcx.WithNoCache())
		if err != nil {
			t.Fatalf("%s: %v", g.Name, err)
		}
		const mma = "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X"
		if n := strings.Count(m.PTX(), mma); n == 0 || len(m.CUBIN()) == 0 {
			t.Fatalf("%s: PTX holds the MMA %d times, CUBIN %d bytes", g.Name, n, len(m.CUBIN()))
		}
		t.Logf("NVRTC %d.%d %s sm_103a: %d bytes of CUBIN", major, minor, g.Name, len(m.CUBIN()))
	}
}

func ExampleGroupedGEMM_Grid() {
	g := GroupedGEMM{Name: "experts_gate_up", N: 3840, K: 1920, Tile: 64, Out: BF16}
	grid, block, _ := g.Grid(8192*4, 512) // 8192 tokens, top-4 of 512 experts
	smem, _ := g.SharedBytes()
	fmt.Println(grid, block, smem)
	// Output: [30 1016 1] [128 1 1] 181248
}
