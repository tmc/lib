package cudalower_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

func TestCfg6Stage3OnlyOptIn(t *testing.T) {
	base := cudalower.MMACfg6HandSchedule()
	got := cudalower.MMACfg6Stage3Schedule()
	base.Stages = 3
	if got != base || cudalower.MMACfg6HandSchedule().Stages != 2 {
		t.Fatal("stage3 changed another knob or the default")
	}
	k := rawIRKernel()
	prefix, err := k.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	old, err := k.SourceIdentity()
	if err != nil {
		t.Fatal(err)
	}
	if old != "0c98f897c33dfb16b5cec839f045733d285c7b72b96f74124df68928b81fa46c" {
		t.Fatal("default source changed", old)
	}
	k.Schedule = got
	next, err := k.SourceIdentity()
	if err != nil {
		t.Fatal(err)
	}
	body, err := k.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	if body != prefix || next == old {
		t.Fatal("hand template changed or source identity did not change")
	}
	source, err := k.Source()
	if err != nil {
		t.Fatal(err)
	}
	for _, anchor := range []string{"3 * (4 * 4608 + 32 * 512)", "4, true, true, 4, 1, 3, 5, 1>", "cudaOccupancyMaxActiveBlocksPerMultiprocessor", "if (n < 1) return cudaErrorInvalidConfiguration", "(M != 128 && M != 256)"} {
		if !strings.Contains(source, anchor) {
			t.Fatal("stage3 source contract missing", anchor)
		}
	}
}
func TestCfg6Stage3GeometryIRAndProducer(t *testing.T) {
	for _, m := range []int{128, 256} {
		t.Run(fmt.Sprint(m), func(t *testing.T) {
			k := rawIRKernel()
			k.Schedule = cudalower.MMACfg6Stage3Schedule()
			p := rawIRInputs()
			p.Tokens = m
			p.Hidden.Shape[0] = m
			p.RawTopKIDs.Shape[0] = m
			p.Inter.Shape[0] = m * 8
			b := cudalower.NewBuilder()
			root, err := b.RawRouteMMACfg6(k, p)
			if err != nil {
				t.Fatal(err)
			}
			l, err := cudalower.ExtractRawMMACfg6(b.G, root)
			if err != nil {
				t.Fatal(err)
			}
			info, err := l.Info()
			if err != nil {
				t.Fatal(err)
			}
			geo, err := l.Geometry(132, 1)
			if err != nil {
				t.Fatal(err)
			}
			if geo.DynamicSharedBytes != 104448+16*m || geo.Block != [3]int{160, 1, 1} || geo.Grid != [3]int{132, 1, 1} || info.ABI != cudalower.MMACfg6RawABI || info.Output.Shape[0] != m*8 || info.Measurement != "UNMEASURED" {
				t.Fatalf("raw contract changed: %+v %+v", geo, info)
			}
			if _, err := l.Geometry(132, 0); err == nil {
				t.Fatal("absent fresh fit accepted")
			}
			p.GlobalScaleMultiplier = 1
			if _, err := k.Plan(p); err == nil {
				t.Fatal("foreign scale contract accepted")
			}
		})
	}
	k := rawIRKernel()
	k.Schedule = cudalower.MMACfg6Stage3Schedule()
	for _, m := range []int{64, 65, 129, 8192} {
		if _, err := k.SharedBytes(m); err == nil {
			t.Fatal("unenrolled stage3 shape accepted", m)
		}
	}
	for _, kind := range []string{"G2", "P2", "KS2", "NTN2", "U2", "stage4", "sorted"} {
		c := k
		switch kind {
		case "G2":
			c.Schedule.GEMM = 2
		case "P2":
			c.Schedule.ProducerWarps = 2
		case "KS2":
			c.Schedule.KPartitions = 2
		case "NTN2":
			c.Schedule.NTN = 2
		case "U2":
			c.Schedule.Units = 2
		case "stage4":
			c.Schedule.Stages = 4
		case "sorted":
			c.Schedule.ABI = "sorted"
		}
		if _, err := c.Source(); err == nil {
			t.Fatal("unsupported experiment emitted", kind)
		}
	}
}
func TestCfg6Stage3SourceRingCoordinates(t *testing.T) {
	k := rawIRKernel()
	k.Schedule = cudalower.MMACfg6Stage3Schedule()
	source, err := k.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	for _, anchor := range []string{"STAGES % KS == 0", "STAGES % P == 0", "(q % KS) * D + (q / KS) % D", "q0 += NSTAGE_UNIT", "(q / KS / D) & 1", "(n - 1) & 1", "s_list ="} {
		if !strings.Contains(source, anchor) {
			t.Fatal("original ring anchor changed", anchor)
		}
	}
	// Coordinate checks only, not an execution/barrier or numerical model.
	for _, stages := range []int{2, 3} {
		visits := make([]int, stages)
		for q := 0; q < 16*6; q++ {
			slot := q % stages
			epoch := q / stages
			if epoch != visits[slot] {
				t.Fatal("slot epoch skips at an item boundary")
			}
			if q >= stages && ((epoch-1)&1) == (epoch&1) {
				t.Fatal("reuse parity did not advance")
			}
			visits[slot]++
			if (slot+1)*34816 > stages*34816 {
				t.Fatal("ring overlaps route list")
			}
		}
	}
}
func ExampleMMACfg6Stage3Schedule() {
	s := cudalower.MMACfg6Stage3Schedule()
	fmt.Printf("G%d stages=%d producer=%d partitions=%d\n", s.GEMM, s.Stages, s.ProducerWarps, s.KPartitions)
	// Output: G1 stages=3 producer=1 partitions=1
}
