package lower_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

type smallG1Test struct {
	cfg, m, g2, threads, bytes int
	schedule                   cudalower.MMACfg6Schedule
	tuple                      [6]int
	expression                 string
}

func smallG1Tests() []smallG1Test {
	return []smallG1Test{
		{20, 1, 20, 224, 83984, cudalower.MMACfg20HandSchedule(), [6]int{1, 2, 2, 6, 5, 3}, "6 * (2 * 4608 + 8 * 512) + 4096 + (size_t)M * 8 * 2"},
		{21, 8, 21, 192, 39040, cudalower.MMACfg21HandSchedule(), [6]int{1, 1, 4, 4, 5, 2}, "4 * (1 * 4608 + 8 * 512) + 4096 + (size_t)M * 8 * 2"},
		{22, 16, 3, 224, 67840, cudalower.MMACfg22HandSchedule(), [6]int{1, 4, 1, 3, 5, 3}, "3 * (4 * 4608 + 8 * 512) + (size_t)M * 8 * 2"},
	}
}

func smallProducer(c smallG1Test) cudalower.MMACfg6RawProducer {
	p := rawIRInputs()
	p.ABI = c.schedule.ABI
	p.Tokens, p.Hidden.Shape[0], p.RawTopKIDs.Shape[0], p.Inter.Shape[0] = c.m, c.m, c.m, c.m*8
	return p
}

func TestOriginalSmallG1SourceIR(t *testing.T) {
	for _, c := range smallG1Tests() {
		t.Run(fmt.Sprint(c.cfg), func(t *testing.T) {
			s := c.schedule
			if s.GEMM != 1 || [6]int{s.NTN, s.Units, s.KPartitions, s.Stages, 5, s.ProducerWarps} != c.tuple || s.Stages%s.KPartitions != 0 || s.Stages%s.ProducerWarps != 0 {
				t.Fatal("wrong original schedule", s)
			}
			k := cudalower.MMACfg6{Name: fmt.Sprintf("cfg%d_m%d_g1", c.cfg, c.m), Schedule: s, FastScales: true}
			p := smallProducer(c)
			plan, err := k.Plan(p)
			if err != nil {
				t.Fatal(err)
			}
			if plan.ABI != s.ABI || plan.Tokens != c.m || plan.Measurement != "UNMEASURED" {
				t.Fatal("wrong plan", plan)
			}
			b := cudalower.NewBuilder()
			id, err := b.RawRouteMMACfg6(k, p)
			if err != nil {
				t.Fatal(err)
			}
			l, err := cudalower.ExtractRawMMACfg6(b.G, id)
			if err != nil {
				t.Fatal(err)
			}
			info, err := l.Info()
			if err != nil {
				t.Fatal(err)
			}
			if info.Selection != fmt.Sprintf("EXPLICIT_M%d_CFG%d_G1_ONLY_G2_CFG%d_NOT_SUPPLIED", c.m, c.cfg, c.g2) || info.ABI != s.ABI || info.Output.Shape[0] != c.m*8 || !strings.Contains(info.DefinedRows, "nonlocal unspecified") {
				t.Fatal("wrong scope", info)
			}
			geo, err := l.Geometry(132, 1)
			if err != nil {
				t.Fatal(err)
			}
			if geo.Block != [3]int{c.threads, 1, 1} || geo.Grid != [3]int{132, 1, 1} || geo.DynamicSharedBytes != c.bytes || geo.ABI != s.ABI {
				t.Fatal("wrong source geometry", geo)
			}
			body, err := l.Source()
			if err != nil {
				t.Fatal(err)
			}
			symbol := fmt.Sprintf("moe_gemm<%d, true, true, %d, %d, %d, 5, %d>", s.NTN, s.Units, s.KPartitions, s.Stages, s.ProducerWarps)
			for _, want := range []string{symbol, c.expression, fmt.Sprintf("M != %d", c.m), fmt.Sprintf("original_M != %d || local_start != 0", c.m), fmt.Sprintf("kernel, %d, bytes", c.threads), fmt.Sprintf("cfg.blockDim = dim3(%d)", c.threads), "configured_bytes != bytes", "actual_sms > 2147483647 / fresh_fit_per", "cudaOccupancyMaxActiveBlocksPerMultiprocessor", "const " + k.Name + "_detail::Norm null_norm", "STAGES % KS == 0", "STAGES % P == 0", "if (KS > 1)", "bar.sync 1"} {
				if !strings.Contains(body, want) {
					t.Fatal("missing original source boundary", want)
				}
			}
			// Generic template content is not a G2/full-forward entry.
			if strings.Contains(body, "cudaError_t moe_forward(") || strings.Contains(body, "gemm<false>(") {
				t.Fatal("unexpected full-forward/G2 entry")
			}
			expr, _, err := egraph.ExtractBest(b.G, id, egraph.AstSizeCost{})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := cudalower.Compile(expr, "ordinary", cudalower.BF16); err == nil {
				t.Fatal("raw partial output promoted into ordinary compiler")
			}
			for _, bad := range [][2]int{{0, 1}, {132, 0}, {132, -1}, {2147483647, 2}} {
				if _, err := l.Geometry(bad[0], bad[1]); err == nil {
					t.Fatal("unknown actual geometry accepted", bad)
				}
			}
		})
	}
}

func TestOriginalSmallG1Refusals(t *testing.T) {
	for _, c := range smallG1Tests() {
		for _, kind := range []string{"G2", "NTN", "U", "KS", "S", "P", "ABI", "cfg6-ABI", "cfg12-ABI", "source", "packing", "scale", "local", "hidden", "ids", "inter", "alias"} {
			t.Run(fmt.Sprintf("%d/%s", c.cfg, kind), func(t *testing.T) {
				k := cudalower.MMACfg6{Name: "small_g1", Schedule: c.schedule, FastScales: true}
				p := smallProducer(c)
				switch kind {
				case "G2":
					k.Schedule.GEMM = 2
				case "NTN":
					k.Schedule.NTN++
				case "U":
					k.Schedule.Units++
				case "KS":
					k.Schedule.KPartitions++
				case "S":
					k.Schedule.Stages++
				case "P":
					k.Schedule.ProducerWarps++
				case "ABI":
					k.Schedule.ABI = "unknown"
				case "cfg6-ABI":
					p.ABI = cudalower.MMACfg6RawABI
				case "cfg12-ABI":
					p.ABI = cudalower.MMACfg12RawABI
				case "source":
					p.OriginContractSHA256 = "foreign"
				case "packing":
					p.Packing = "sorted"
				case "scale":
					p.GlobalScaleMultiplier = 1
				case "local":
					p.LocalStart = 32
				case "hidden":
					p.Hidden.Shape[1] = 4095
				case "ids":
					p.RawTopKIDs.Shape = []int{c.m * 8}
				case "inter":
					p.Inter.Shape[0] = c.m
				case "alias":
					p.Inter.Name = p.Hidden.Name
				}
				if _, err := k.Plan(p); err == nil {
					t.Fatal("foreign plan accepted")
				}
				b := cudalower.NewBuilder()
				if _, err := b.RawRouteMMACfg6(k, p); err == nil {
					t.Fatal("foreign raw IR accepted")
				}
			})
		}
		for _, m := range []int{-1, 0, 1, 2, 8, 16, 32, 64, 65, 128, 256, 8192} {
			if m == c.m {
				continue
			}
			k := cudalower.MMACfg6{Name: "small_g1", Schedule: c.schedule}
			if _, err := k.SharedBytes(m); err == nil {
				t.Fatal("wrong original shape accepted", c.cfg, m)
			}
		}
	}
}

func TestOriginalSmallG1FastAndTemplate(t *testing.T) {
	for _, c := range smallG1Tests() {
		k := cudalower.MMACfg6{Name: "same_namespace", Schedule: c.schedule, FastScales: false}
		prefix, err := k.CUDA()
		if err != nil {
			t.Fatal(err)
		}
		old := rawIRKernel()
		old.Name = k.Name
		want, err := old.CUDA()
		if err != nil {
			t.Fatal(err)
		}
		if prefix != want {
			t.Fatal("hand template changed")
		}
		source, err := k.Source()
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(source, fmt.Sprintf("moe_gemm<%d, true, false, %d, %d, %d, 5, %d>", c.schedule.NTN, c.schedule.Units, c.schedule.KPartitions, c.schedule.Stages, c.schedule.ProducerWarps)) {
			t.Fatal("actual FAST selection lost")
		}
	}
}

func ExampleMMACfg20HandSchedule() {
	k := cudalower.MMACfg6{Name: "cfg20_m1_g1", Schedule: cudalower.MMACfg20HandSchedule(), FastScales: true}
	g, err := k.Geometry(1, 132, 1)
	fmt.Println(g.Tokens, g.Block, g.DynamicSharedBytes, err)
	// Output: 1 [224 1 1] 83984 <nil>
}
func ExampleMMACfg21HandSchedule() {
	k := cudalower.MMACfg6{Name: "cfg21_m8_g1", Schedule: cudalower.MMACfg21HandSchedule(), FastScales: true}
	g, err := k.Geometry(8, 132, 1)
	fmt.Println(g.Tokens, g.Block, g.DynamicSharedBytes, err)
	// Output: 8 [192 1 1] 39040 <nil>
}
func ExampleMMACfg22HandSchedule() {
	k := cudalower.MMACfg6{Name: "cfg22_m16_g1", Schedule: cudalower.MMACfg22HandSchedule(), FastScales: true}
	g, err := k.Geometry(16, 132, 1)
	fmt.Println(g.Tokens, g.Block, g.DynamicSharedBytes, err)
	// Output: 16 [224 1 1] 67840 <nil>
}
func ExampleMMACfg20RawABI() {
	fmt.Println(cudalower.MMACfg20RawABI)
	// Output: moe8-v16-cfg20-G1-M1-raw-topk-pairs-v1
}
func ExampleMMACfg21RawABI() {
	fmt.Println(cudalower.MMACfg21RawABI)
	// Output: moe8-v16-cfg21-G1-M8-raw-topk-pairs-v1
}
func ExampleMMACfg22RawABI() {
	fmt.Println(cudalower.MMACfg22RawABI)
	// Output: moe8-v16-cfg22-G1-M16-raw-topk-pairs-v1
}
