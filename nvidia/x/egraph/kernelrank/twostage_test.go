package kernelrank_test

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// The two-stage record is nvidia/x/cudaplan/testdata/gb10-twostage.json
// at 59ef05f51 on work/subgpu-twostage: TestTwoStage of package cudaplan
// at 716d01ea6 on one GB10, a memory stage (two read streams of 256 MiB
// and a slice) beside a compute stage (two steps of dependent FMAs),
// each on its own pool of whole 8-SM units, against all five steps one
// after another on 48 SMs. The constants below are read from it.
const (
	twoStageSHA256 = "3c4e232b115a1badd60001792d99929156c6d4d4615e07bc3225f4ec26b61450"

	// One compute step: 5760 blocks of 256 threads, 12288 dependent
	// FMAs each.
	twoStageComputeBlocks = 5760
	twoStageComputeFLOPs  = 5760 * 256 * 12288 * 2

	// char/comp/48: the compute stage alone on 48 SMs, per microbatch.
	twoStageComputeMs48 = 2.4926
)

// twoStageComputeMs is char/comp/k, the compute stage alone on k SMs,
// per microbatch, median over 12 processes.
var twoStageComputeMs = map[int]float64{8: 14.8749, 16: 7.4458, 24: 4.9710, 32: 3.7325, 40: 2.9885, 48: 2.4926}

var twoStageRecord = flag.String("kernelrank.twostage", "", "cudaplan two-stage record, to check the constants the calibration reads from it")

// twoStageModel returns a strict model on the GB10's own record whose
// scalar rate is the compute stage's on all 48 SMs, char/comp/48 over
// its FLOPs: the record's characterization, not a fit to its ratios.
func twoStageModel(t *testing.T) (kernelrank.Decision, *kernelrank.Model) {
	dev := gb10Device(t)
	d := kernelrank.Decision{Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.DeviceSpan}}
	m := &kernelrank.Model{Product: dev.Product,
		Scalar: kernelrank.Rate{NsPerUnit: twoStageComputeMs48 * 1e6 / (2 * twoStageComputeFLOPs), Basis: kernelrank.Measured,
			Note: "char/comp/48 of the two-stage record over its FLOPs"},
		LaunchFloor: kernelrank.Rate{NsPerUnit: 0, Basis: kernelrank.CorpusFit, Note: "invented; arms compared launch alike"}}
	return d, m
}

// computeStep is one compute step's launch: FLOPs and no DRAM traffic,
// as the record describes it (its element and a 32-byte header aside).
// Its compiled resources are not in the record; they are given as zero
// and only decide that every block fits.
func computeStep(i, count, sms int) kernelrank.Launch {
	zero := 0
	return kernelrank.Launch{Kernel: fmt.Sprintf("c%d", i), Count: count, Grid: [3]uint32{twoStageComputeBlocks, 1, 1}, Block: [3]uint32{256, 1, 1},
		Registers: &zero, StaticShared: &zero, FrameBytes: &zero, SMs: sms,
		Work: &kernelrank.Work{ScalarFLOPs: float64(count) * twoStageComputeFLOPs, Derivation: "two-stage record workload: 5760*256 threads, 12288 FMAs"}}
}

// memoryStep is one memory step's launch: reads of 256 MiB of side input
// once. The chain each step adds to and the slice step are left out:
// how the stage's bytes divide between DRAM and L2 is not in the record.
func memoryStep(i, count, sms int) kernelrank.Launch {
	zero := 0
	const side = 256 << 20
	return kernelrank.Launch{Kernel: fmt.Sprintf("m%d", i), Count: count, Grid: [3]uint32{8192, 1, 1}, Block: [3]uint32{256, 1, 1},
		Registers: &zero, StaticShared: &zero, FrameBytes: &zero, SMs: sms,
		Work: &kernelrank.Work{ReadBytes: int64(count) * side, WorkingSetBytes: int64(count) * side, Access: kernelrank.Sweep, Derivation: "two-stage record workload: side input read once"}}
}

// TestTwoStageCompute prices the compute stage alone on each pool the
// record characterized. Its time scales inversely with the SMs it
// reaches, from the 48-SM time; the record measured that to hold within
// 0.6% (compute_scaling 0.9946 to 0.9991).
func TestTwoStageCompute(t *testing.T) {
	d, m := twoStageModel(t)
	for k, ms := range twoStageComputeMs {
		c := kernelrank.Candidate{Name: fmt.Sprintf("char/comp/%d", k), Launches: []kernelrank.Launch{computeStep(0, 1, k), computeStep(1, 1, k)}}
		c.Work = kernelrank.Work{ScalarFLOPs: 2 * twoStageComputeFLOPs, Derivation: "sum"}
		ns, err := m.Predict(d, c)
		if err != nil {
			t.Errorf("%s: %v", c.Name, err)
			continue
		}
		if r := ns / (ms * 1e6); math.Abs(r-1) > 0.006 {
			t.Errorf("%s: priced %.4f ms, record %.4f ms (%.4f)", c.Name, ns/1e6, ms, r)
		}
	}
}

// TestTwoStageStagings checks that kernelrank declines every staged arm
// of the record, by the record each lacks. In every step after the first
// but one, a compute lane runs beside the memory lane, and no device
// record holds compute beside DRAM traffic: the bwprobe arm that measured
// it was withdrawn. The swapped arms put the memory stage on 40 or 32
// SMs, which have no alone record. Pricing them would take a fact of
// compute beside DRAM traffic that is not the record being matched.
func TestTwoStageStagings(t *testing.T) {
	d, m := twoStageModel(t)
	arm := func(mem, comp, b int) kernelrank.Candidate {
		c := kernelrank.Candidate{Name: fmt.Sprintf("m%d+c%d/%d", mem, comp, b),
			Launches: []kernelrank.Launch{memoryStep(0, b, mem), memoryStep(1, b, mem), computeStep(0, b, comp), computeStep(1, b, comp)},
			Staging:  &kernelrank.Staging{Microbatches: b, Segments: []kernelrank.Segment{{Pool: 0, Launches: []int{0, 1}}, {Pool: 1, Launches: []int{2, 3}}}}}
		c.Launches[2].Follows = kernelrank.EventWait
		for _, l := range c.Launches {
			c.Work.ReadBytes += l.Work.ReadBytes
			c.Work.WorkingSetBytes += l.Work.WorkingSetBytes
			c.Work.ScalarFLOPs += l.Work.ScalarFLOPs
		}
		c.Work.Derivation = "sum"
		return c
	}
	for _, b := range []int{2, 4} {
		for _, tt := range []struct {
			mem, comp int
			reason    string
		}{
			{8, 40, "c0 moves no DRAM bytes in staging step 2 of 3"},
			{16, 32, "c0 moves no DRAM bytes in staging step 2 of 3"},
			{24, 24, "c0 moves no DRAM bytes in staging step 2 of 3"},
			{40, 8, "m0 is confined to 40 SMs, and dram_bytes_per_ns_alone:40 of NVIDIA GB10 is not recorded"},
			{32, 16, "m0 is confined to 32 SMs, and dram_bytes_per_ns_alone:32 of NVIDIA GB10 is not recorded"},
		} {
			c := arm(tt.mem, tt.comp, b)
			reason := tt.reason
			if b == 4 {
				reason = strings.Replace(reason, "step 2 of 3", "step 2 of 5", 1)
			}
			_, err := m.Predict(d, c)
			if !errors.Is(err, kernelrank.ErrUnknown) || !strings.Contains(err.Error(), reason) {
				t.Errorf("%s: %v, want ErrUnknown naming %q", c.Name, err, reason)
			}
			if tt.mem < 32 && !strings.Contains(fmt.Sprint(err), "no record holds compute beside DRAM traffic") {
				t.Errorf("%s: %v, want it declined for want of compute beside DRAM traffic", c.Name, err)
			}
		}
	}
}

// TestTwoStageRecord checks the constants above against the record named
// by -kernelrank.twostage.
func TestTwoStageRecord(t *testing.T) {
	if *twoStageRecord == "" {
		t.Skip("NOT CHECKED: -kernelrank.twostage is not set; the constants stand as read from the record")
	}
	b, err := os.ReadFile(*twoStageRecord)
	if err != nil {
		t.Fatal(err)
	}
	if sum := sha256.Sum256(b); hex.EncodeToString(sum[:]) != twoStageSHA256 {
		t.Fatalf("record sha256 %x, want %s", sum, twoStageSHA256)
	}
	var r struct {
		Workload struct {
			ComputeElements int `json:"compute_elements"`
			ComputeFMAs     int `json:"compute_fmas"`
		}
		Characterization struct {
			ComputeMs []struct {
				SMs   int
				Value struct{ Median float64 }
			} `json:"compute_ms"`
		}
	}
	if err := json.Unmarshal(b, &r); err != nil {
		t.Fatal(err)
	}
	if got := r.Workload.ComputeElements * r.Workload.ComputeFMAs * 2; got != twoStageComputeFLOPs {
		t.Errorf("compute step FLOPs %d, constant %d", got, twoStageComputeFLOPs)
	}
	if len(r.Characterization.ComputeMs) != len(twoStageComputeMs) {
		t.Errorf("%d compute counts in the record, %d here", len(r.Characterization.ComputeMs), len(twoStageComputeMs))
	}
	for _, x := range r.Characterization.ComputeMs {
		if math.Abs(twoStageComputeMs[x.SMs]-x.Value.Median) > 5e-5 {
			t.Errorf("char/comp/%d: constant %g, record %g", x.SMs, twoStageComputeMs[x.SMs], x.Value.Median)
		}
	}
}
