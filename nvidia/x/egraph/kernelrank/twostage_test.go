package kernelrank_test

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// The two-stage record, testdata/gb10-twostage.json, is the same bytes
// as nvidia/x/cudaplan/testdata/gb10-twostage.json at 59ef05f51: what
// TestTwoStage of package cudaplan at 716d01ea6 measured on one GB10, a
// memory stage (two steps that each read 256 MiB of side input, then a
// slice) beside a
// compute stage (two steps of dependent FMAs), each on its own pool of
// whole 8-SM units, against all five steps one after another on 48 SMs.
// The constants below are read from it.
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

// twoStage is what the tests read of the record.
type twoStage struct {
	Workload struct {
		ComputeElements int `json:"compute_elements"`
		ComputeFMAs     int `json:"compute_fmas"`
		MemoryStepBytes int `json:"memory_step_bytes"`
		MemoryElements  int `json:"memory_elements"`
		SliceElements   int `json:"slice_elements"`
	}
	Characterization struct {
		ComputeMs []struct {
			SMs   int
			Value struct{ Median float64 }
		} `json:"compute_ms"`
		MemoryMs []struct {
			SMs   int
			Value struct{ Median float64 }
		} `json:"memory_ms"`
	}
	Ratios []struct {
		Arm          string
		Of           string
		Microbatches int
		Ratio        struct{ Median, Min, Max float64 }
		Verdict      string
	}
	Rows []struct {
		Arm      string
		DeviceMs struct{ Median float64 } `json:"device_ms"`
	}
}

// readTwoStage reads the record after checking its digest.
func readTwoStage(t *testing.T) twoStage {
	t.Helper()
	b, err := os.ReadFile("testdata/gb10-twostage.json")
	if err != nil {
		t.Fatal(err)
	}
	if sum := sha256.Sum256(b); hex.EncodeToString(sum[:]) != twoStageSHA256 {
		t.Fatalf("record sha256 %x, want %s", sum, twoStageSHA256)
	}
	var r twoStage
	if err := json.Unmarshal(b, &r); err != nil {
		t.Fatal(err)
	}
	return r
}

// twoStageModel returns a strict model on the GB10's own record whose
// scalar rate is the compute stage's on all 48 SMs, char/comp/48 over
// its FLOPs: the record's characterization, not a fit to its ratios.
// Its DRAM bytes are priced by the device's records alone.
func twoStageModel(t *testing.T) (kernelrank.Decision, *kernelrank.Model) {
	dev := gb10Device(t)
	d := kernelrank.Decision{Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.DeviceSpan}}
	m := &kernelrank.Model{Product: dev.Product,
		Scalar: kernelrank.Rate{NsPerUnit: twoStageComputeMs48 * 1e6 / (2 * twoStageComputeFLOPs), Basis: kernelrank.Measured,
			Note: "char/comp/48 of the two-stage record over its FLOPs"},
		LaunchFloor: kernelrank.Rate{NsPerUnit: 0, Basis: kernelrank.CorpusFit, Note: "invented; arms compared launch alike"}}
	return d, m
}

// computeStep is one compute step's launch: the dependent FMAs, and the
// 4-byte element of the chain each thread loads and stores (twoCompPTX
// at 59ef05f51; its header stamps aside). It is bound by its FLOPs.
// Its compiled resources are not in the record; they are given as zero
// and only decide that every block fits.
func computeStep(i, count, sms int) kernelrank.Launch {
	zero := 0
	n := int64(count) * twoStageSliceBytes
	return kernelrank.Launch{Kernel: fmt.Sprintf("c%d", i), Count: count, Grid: [3]uint32{twoStageComputeBlocks, 1, 1}, Block: [3]uint32{256, 1, 1},
		Registers: &zero, StaticShared: &zero, FrameBytes: &zero, SMs: sms,
		Work: &kernelrank.Work{ScalarFLOPs: float64(count) * twoStageComputeFLOPs, ReadBytes: n, WriteBytes: n, WorkingSetBytes: 2 * n,
			Access: kernelrank.Sweep, Derivation: "two-stage compute step PTX: 5760*256 threads, 12288 FMAs, one element read and written"}}
}

// Bytes the memory stage's kernels move, read from their PTX in package
// cudaplan (twoMemPTX and twoSlicePTX at 59ef05f51). A memory step's
// 2^21 threads each load eight 16-byte words of side input and one
// 4-byte element of the chain, and store one; the slice's 5760*256
// threads each load and store one 4-byte element. The header stamps,
// four atomics per block on 32 bytes, are left out.
const (
	twoStageSideBytes  = 256 << 20
	twoStageChainBytes = 4 << 21
	twoStageSliceBytes = 4 * 5760 * 256
)

// memoryStepScaled is one memory step's launch over count microbatches:
// 256 MiB of side input and the chain element read once, the chain
// element written, all bytes scaled by f to price the stage at another
// rate than the stream's record. It reads more than it writes, so it is
// priced by the read-only stream's record, its writes as a copy's.
func memoryStepScaled(i, count, sms int, f float64) kernelrank.Launch {
	read, write := scaled(count, twoStageSideBytes+twoStageChainBytes, f), scaled(count, twoStageChainBytes, f)
	return confined(fmt.Sprintf("m%d", i), count, 8192, sms, kernelrank.Work{ReadBytes: read, WriteBytes: write, WorkingSetBytes: read + write,
		Access: kernelrank.Sweep, Derivation: "two-stage memory step PTX: side input and chain element read, chain element written"})
}

// sliceStepScaled is the slice's launch, the chain's first 5760*256
// elements copied, with its bytes scaled by f.
func sliceStepScaled(count, sms int, f float64) kernelrank.Launch {
	n := scaled(count, twoStageSliceBytes, f)
	return confined("sl", count, 5760, sms, kernelrank.Work{ReadBytes: n, WriteBytes: n, WorkingSetBytes: 2 * n,
		Access: kernelrank.Sweep, Derivation: "two-stage slice PTX: one element read and written per thread"})
}

func scaled(count int, bytes int64, f float64) int64 {
	return int64(math.Round(float64(count) * float64(bytes) * f))
}

// confined returns count launches of blocks blocks of 256 threads on
// sms SMs.
// Its compiled resources are not in the record; they are given as zero
// and only decide that every block fits.
func confined(name string, count int, blocks uint32, sms int, w kernelrank.Work) kernelrank.Launch {
	zero := 0
	return kernelrank.Launch{Kernel: name, Count: count, Grid: [3]uint32{blocks, 1, 1}, Block: [3]uint32{256, 1, 1},
		Registers: &zero, StaticShared: &zero, FrameBytes: &zero, SMs: sms, Work: &w}
}

// memoryStage returns the memory stage's launches over count
// microbatches on sms SMs, bytes scaled by f: two memory steps, then the
// slice.
func memoryStage(count, sms int, f float64) []kernelrank.Launch {
	return []kernelrank.Launch{memoryStepScaled(0, count, sms, f), memoryStepScaled(1, count, sms, f), sliceStepScaled(count, sms, f)}
}

// twoStageArm returns the record's arm of b microbatches with the memory
// stage on mem SMs and the compute stage on comp: staged when both are
// below 48, the temporal arm on all 48 otherwise. The pool that took the
// device's first SMs in the record has the lower number. The memory
// steps' bytes are scaled by f.
func twoStageArm(name string, mem, comp, b int, memFirst bool, f float64) kernelrank.Candidate {
	c := kernelrank.Candidate{Name: name, Launches: append(memoryStage(b, mem, f), computeStep(0, b, comp), computeStep(1, b, comp))}
	if mem < 48 {
		memPool, compPool := 0, 1
		if !memFirst {
			memPool, compPool = 1, 0
		}
		c.Staging = &kernelrank.Staging{Microbatches: b, Segments: []kernelrank.Segment{{Pool: memPool, Launches: []int{0, 1, 2}}, {Pool: compPool, Launches: []int{3, 4}}}}
		c.Launches[3].Follows = kernelrank.EventWait
	}
	c.Work = totalWork(c.Launches)
	return c
}

// TestTwoStageCompute prices the compute stage alone on each pool the
// record characterized. Its time scales inversely with the SMs it
// reaches, from the 48-SM time; the record measured that to hold within
// 0.6% (compute_scaling 0.9946 to 0.9991).
func TestTwoStageCompute(t *testing.T) {
	d, m := twoStageModel(t)
	for k, ms := range twoStageComputeMs {
		c := kernelrank.Candidate{Name: fmt.Sprintf("char/comp/%d", k), Launches: []kernelrank.Launch{computeStep(0, 1, k), computeStep(1, 1, k)}}
		c.Work = totalWork(c.Launches)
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

// TestTwoStageMemory prices the memory stage alone on each pool the
// record characterized, from the read-only stream's record of the mix
// run: every byte the stage's kernels move, its writes as a copy's from
// the same run. Priced so, it is 1.006 to 1.017 of the record, as
// preregistered. Priced from the side input alone, as it was before the
// chain and slice traffic was counted, it was 0.924 to 0.933; the shape
// record (testdata/gb10-shape.json) refutes the other explanation, that
// the stream ran in other blocks. This test holds the price within 0 to
// 2% over the record, a bound set from the preregistered prediction.
func TestTwoStageMemory(t *testing.T) {
	r := readTwoStage(t)
	if len(r.Characterization.MemoryMs) != 6 {
		t.Fatalf("%d memory counts in the record, want 6", len(r.Characterization.MemoryMs))
	}
	for k, miss := range memoryMiss(t, r) {
		if miss < 1/1.02 || miss > 1 {
			t.Errorf("char/mem/%d: record over price %.4f, want the price 1 to 1.02 of the record", k, miss)
		}
	}
}

// memoryMiss returns, for each SM count the record characterized, its
// time for the memory stage alone over the price from the stream's
// record.
func memoryMiss(t *testing.T, r twoStage) map[int]float64 {
	t.Helper()
	d, m := twoStageModel(t)
	miss := make(map[int]float64)
	for _, x := range r.Characterization.MemoryMs {
		c := kernelrank.Candidate{Name: fmt.Sprintf("char/mem/%d", x.SMs), Launches: memoryStage(1, x.SMs, 1)}
		c.Work = totalWork(c.Launches)
		ns, err := m.Predict(d, c)
		if err != nil {
			t.Fatalf("%s: %v", c.Name, err)
		}
		miss[x.SMs] = x.Value.Median * 1e6 / ns
	}
	return miss
}

// TestTwoStageStagings prices every staged arm of the record and its
// temporal arm, all five steps one after another on 48 SMs, and checks
// each against what the record measured.
//
// A step runs the memory lane, the compute lane, or both: then it takes
// the slower at the share of its alone rate the mix record kept for it
// beside the other (fma_of_alone_beside_dram, dram_of_alone_beside_fma).
// The memory lane, two memory steps and the slice, is priced by the
// read-only stream's record with its writes as a copy's from the same
// run, and the compute lane by char/comp/48. The mix record's
// beside shares are of a copy, not of the read-only stream; with these
// arms the compute lane is the slower in every step that runs both, so
// the stream's share would have to fall below 0.76 to change a price.
//
// Priced so, every arm's time is within 1.5% of the record and its ratio
// to the temporal arm within 1.5%, on the side of 1 the record's verdict
// names: the preregistered predictions are within 0.7% and 1.1%. Priced
// again with the stage at the record's own time alone on its pool
// (char/mem, as the compute stage is priced from char/comp), every arm
// is within 1%, the record's A/A spread; that bound was set after the
// comparison was first run.
func TestTwoStageStagings(t *testing.T) {
	d, m := twoStageModel(t)
	r := readTwoStage(t)
	measured := make(map[string]float64)
	for _, row := range r.Rows {
		measured[row.Arm] = row.DeviceMs.Median
	}
	miss := memoryMiss(t, r)
	type arm struct {
		name, of, verdict string
		mem, comp, b      int
		memFirst          bool
		ratio             float64 // the record's, to its temporal arm
	}
	var arms []arm
	for _, b := range []int{2, 4} {
		arms = append(arms, arm{name: fmt.Sprintf("temporal/%d", b), mem: 48, comp: 48, b: b, memFirst: true})
	}
	for _, x := range r.Ratios {
		// spatial/m<mem>+c<comp>/<b> took the first SMs for memory,
		// swapped/c<comp>+m<mem>/<b> for compute.
		a := arm{name: x.Arm, of: x.Of, verdict: x.Verdict, memFirst: strings.HasPrefix(x.Arm, "spatial/"), ratio: x.Ratio.Median}
		format, p, q := "spatial/m%d+c%d/%d", &a.mem, &a.comp
		if !a.memFirst {
			format, p, q = "swapped/c%d+m%d/%d", &a.comp, &a.mem
		}
		if _, err := fmt.Sscanf(x.Arm, format, p, q, &a.b); err != nil || a.b != x.Microbatches {
			t.Fatalf("arm %q: %v", x.Arm, err)
		}
		arms = append(arms, a)
	}
	if len(arms) != 12 {
		t.Fatalf("%d arms, want 2 temporal and 10 staged", len(arms))
	}
	price := func(a arm, f float64) float64 {
		ns, err := m.Predict(d, twoStageArm(a.name, a.mem, a.comp, a.b, a.memFirst, f))
		if err != nil {
			t.Fatalf("%s: %v", a.name, err)
		}
		return ns / 1e6
	}
	temporal := make(map[string]float64)
	for _, a := range arms {
		got, want := price(a, 1), measured[a.name]
		fixed := price(a, miss[a.mem])
		t.Logf("%-18s priced %8.4f ms (%.4f of the record %8.4f); at char/mem %8.4f (%.4f)", a.name, got, got/want, want, fixed, fixed/want)
		if math.Abs(got/want-1) > 0.015 {
			t.Errorf("%s: priced %.4f ms, record %.4f ms (%.4f)", a.name, got, want, got/want)
		}
		if math.Abs(fixed/want-1) > 0.01 {
			t.Errorf("%s: priced %.4f ms with the memory stage at char/mem, record %.4f ms (%.4f)", a.name, fixed, want, fixed/want)
		}
		if a.of == "" {
			temporal[a.name] = got
			continue
		}
		ratio := got / temporal[a.of]
		t.Logf("%-18s ratio  %8.4f to %s (%.4f of the record %.4f, %s)", a.name, ratio, a.of, ratio/a.ratio, a.ratio, a.verdict)
		if math.Abs(ratio/a.ratio-1) > 0.015 {
			t.Errorf("%s: ratio %.4f to %s, record %.4f", a.name, ratio, a.of, a.ratio)
		}
		if (a.verdict == "faster" && ratio >= 1) || (a.verdict == "slower" && ratio <= 1) {
			t.Errorf("%s: ratio %.4f, record %s", a.name, ratio, a.verdict)
		}
	}
}

// TestTwoStageRecord checks the constants above against the record.
func TestTwoStageRecord(t *testing.T) {
	r := readTwoStage(t)
	if got := r.Workload.ComputeElements * r.Workload.ComputeFMAs * 2; got != twoStageComputeFLOPs {
		t.Errorf("compute step FLOPs %d, constant %d", got, twoStageComputeFLOPs)
	}
	if r.Workload.MemoryStepBytes != twoStageSideBytes {
		t.Errorf("memory step bytes %d, want %d", r.Workload.MemoryStepBytes, twoStageSideBytes)
	}
	if got := 4 * r.Workload.MemoryElements; got != twoStageChainBytes {
		t.Errorf("memory step chain bytes %d, constant %d", got, twoStageChainBytes)
	}
	if got := 4 * r.Workload.SliceElements; got != twoStageSliceBytes {
		t.Errorf("slice bytes %d, constant %d", got, twoStageSliceBytes)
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
