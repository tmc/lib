package cudalower_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

func cfg12Inputs() cudalower.MMACfg6RawProducer {
	p := rawIRInputs()
	p.ABI = cudalower.MMACfg12RawABI
	p.Tokens, p.Hidden.Shape[0], p.RawTopKIDs.Shape[0], p.Inter.Shape[0] = 32, 32, 32, 256
	return p
}

func cfg12Kernel() cudalower.MMACfg6 {
	return cudalower.MMACfg6{Name: "cfg12_m32_g1", Schedule: cudalower.MMACfg12HandSchedule(), FastScales: true}
}

func TestCfg12M32SourceAndIR(t *testing.T) {
	k, p := cfg12Kernel(), cfg12Inputs()
	if k.Schedule == cudalower.MMACfg6Stage3Schedule() || k.Schedule == cudalower.MMACfg6HandSchedule() {
		t.Fatal("cfg12 identity aliases cfg6")
	}
	if k.Schedule.GEMM != 1 || k.Schedule.NTN != 4 || k.Schedule.Units != 4 || k.Schedule.KPartitions != 1 || k.Schedule.Stages != 3 || k.Schedule.ProducerWarps != 1 {
		t.Fatal("original cfg12 schedule differs")
	}
	plan, err := k.Plan(p)
	if err != nil {
		t.Fatal(err)
	}
	if plan.ABI != cudalower.MMACfg12RawABI || plan.Tokens != 32 || plan.Measurement != "UNMEASURED" {
		t.Fatalf("plan: %+v", plan)
	}
	b := cudalower.NewBuilder()
	id, err := b.RawRouteMMACfg6(k, p)
	if err != nil {
		t.Fatal(err)
	}
	lower, err := cudalower.ExtractRawMMACfg6(b.G, id)
	if err != nil {
		t.Fatal(err)
	}
	info, err := lower.Info()
	if err != nil {
		t.Fatal(err)
	}
	if info.ABI != cudalower.MMACfg12RawABI || info.Selection != "EXPLICIT_M32_CFG12_G1_ONLY_G2_CFG23_NOT_SUPPLIED" || info.Tokens != 32 || info.Output.Shape[0] != 256 || !strings.Contains(info.DefinedRows, "nonlocal unspecified") {
		t.Fatalf("info: %+v", info)
	}
	geometry, err := lower.Geometry(132, 1) // declared CPU inputs, not occupancy observations.
	if err != nil {
		t.Fatal(err)
	}
	if geometry.ABI != cudalower.MMACfg12RawABI || geometry.DynamicSharedBytes != 104960 || geometry.Block != [3]int{160, 1, 1} || geometry.Grid != [3]int{132, 1, 1} {
		t.Fatalf("geometry: %+v", geometry)
	}
	source, err := lower.Source()
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"M != 32", "3 * (4 * 4608 + 32 * 512)", "4, true, true, 4, 1, 3, 5, 1>", "original_M != 32 || local_start != 0", "cfg12_m32_g1_raw_ir_run", "cudaOccupancyMaxActiveBlocksPerMultiprocessor", "cfg.dynamicSmemBytes = bytes", "configured_bytes != bytes", "local_start != 0", "const cfg12_m32_g1_detail::Norm null_norm"} {
		if !strings.Contains(source, want) {
			t.Fatal("missing cfg12 boundary", want)
		}
	}
	if strings.Contains(source, "cudaError_t moe_forward(") || strings.Contains(source, "gemm<false>(") {
		t.Fatal("full forward/G2 silently supplied")
	}
	for _, bad := range [][2]int{{0, 1}, {132, 0}, {-1, 1}, {132, -1}, {2147483647, 2}} {
		if _, err := lower.Geometry(bad[0], bad[1]); err == nil {
			t.Fatal("invalid declared geometry", bad)
		}
	}
}

func TestCfg12M32Refusals(t *testing.T) {
	for _, m := range []int{-1, 0, 1, 8, 16, 31, 33, 64, 65, 128, 256, 8192} {
		if _, err := cfg12Kernel().SharedBytes(m); err == nil {
			t.Fatal("non-M32 accepted", m)
		}
	}
	for _, kind := range []string{"G2", "NTN", "U", "KS", "stages", "P", "ABI", "name", "source", "packing", "scale", "local", "tokens", "shape", "ids", "output", "cfg6-producer"} {
		t.Run(kind, func(t *testing.T) {
			k, p := cfg12Kernel(), cfg12Inputs()
			switch kind {
			case "G2":
				k.Schedule.GEMM = 2
			case "NTN":
				k.Schedule.NTN = 2
			case "U":
				k.Schedule.Units = 2
			case "KS":
				k.Schedule.KPartitions = 2
			case "stages":
				k.Schedule.Stages = 2
			case "P":
				k.Schedule.ProducerWarps = 2
			case "ABI":
				k.Schedule.ABI = "foreign"
			case "name":
				k.Name = "bad-name"
			case "source":
				p.OriginContractSHA256 = "missing"
			case "packing":
				p.Packing = "sorted"
			case "scale":
				p.GlobalScaleMultiplier = 1
			case "local":
				p.LocalStart = 32
			case "tokens":
				p.Tokens = 128
			case "shape":
				p.Hidden.Shape[0] = 128
			case "ids":
				p.RawTopKIDs.Shape = []int{256}
			case "output":
				p.Inter.Shape[0] = 32
			case "cfg6-producer":
				p.ABI = cudalower.MMACfg6RawABI
			}
			if _, err := k.Plan(p); err == nil {
				t.Fatal("foreign plan accepted")
			}
			b := cudalower.NewBuilder()
			if _, err := b.RawRouteMMACfg6(k, p); err == nil {
				t.Fatal("foreign IR accepted")
			}
		})
	}
	// Neither accepted cfg6 source family acquires M32 support.
	for _, s := range []cudalower.MMACfg6Schedule{cudalower.MMACfg6HandSchedule(), cudalower.MMACfg6Stage3Schedule()} {
		k := cfg12Kernel()
		k.Schedule = s
		if _, err := k.SharedBytes(32); err == nil {
			t.Fatal("cfg6 entry broadened")
		}
	}
}

func TestCfg12PreservesTemplateAndFastSelection(t *testing.T) {
	k := cfg12Kernel()
	got, err := k.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	old := rawIRKernel()
	old.Name = k.Name
	want, err := old.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	if got != want {
		t.Fatal("hand helper/template changed")
	}
	k.FastScales = false
	source, err := k.Source()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(source, "4, true, false, 4, 1, 3, 5, 1>") {
		t.Fatal("actual FAST choice lost")
	}
}

func ExampleMMACfg12HandSchedule() {
	k := cudalower.MMACfg6{Name: "cfg12_m32_g1", Schedule: cudalower.MMACfg12HandSchedule(), FastScales: true}
	g, err := k.Geometry(32, 132, 1) // declared values; no CUDA calls.
	fmt.Println(g.Tokens, g.Block, g.DynamicSharedBytes, err)
	// Output: 32 [160 1 1] 104960 <nil>
}

func ExampleMMACfg12RawABI() {
	fmt.Println(cudalower.MMACfg12RawABI)
	// Output: moe8-v16-cfg12-G1-M32-raw-topk-pairs-v1
}
