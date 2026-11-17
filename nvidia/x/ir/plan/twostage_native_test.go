package plan_test

import (
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"fmt"
	nvrtcx "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudagreen "github.com/tmc/lib/nvidia/x/cuda/graph"
	cudakernel "github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/cuda/lock"

	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
	cudaplan "github.com/tmc/lib/nvidia/x/ir/plan"
)

// Environment of TestTwoStage. The test runs only if twoOutEnv names a
// new directory; twoChildEnv names the job file of a TestTwoStageChild
// process it starts.
const (
	twoOutEnv       = "TWOSTAGE_OUT"         // new directory for samples.jsonl and record.json
	twoProcessesEnv = "TWOSTAGE_PROCESSES"   // fresh processes, default 12
	twoFMAsEnv      = "TWOSTAGE_FMAS"        // dependent FMAs per thread of a compute step, default 8192
	twoLoadsEnv     = "TWOSTAGE_LOADS"       // 16-byte loads per thread of a memory step, default 8
	twoArmsEnv      = "TWOSTAGE_ARMS"        // "char" for the characterization arms only, default all
	twoCommitEnv    = "TWOSTAGE_COMMIT"      // revision of this code, for the record
	twoCalibEnv     = "TWOSTAGE_CALIBRATION" // the calibration run's record digest and values, for the record
	twoChildEnv     = "TWOSTAGE_CHILD"
)

// twoPrereg is the preregistration of the two-stage experiment.
//
//go:embed testdata/twostage-prereg.txt
var twoPrereg []byte

const twoPreregAt = "nvidia/x/cudaplan/testdata/twostage-prereg.txt"

const (
	twoMemElems   = 1 << 21    // chain elements of a memory step: 8192 blocks
	twoCompElems  = 5760 * 256 // elements of a compute step: 5760 blocks
	twoHeader     = 64         // float32 words of stamp header ahead of a side input's data
	twoUnits      = 6          // pools are made of 6 units of 4 driver groups
	twoChar       = 4          // microbatches of a characterization run
	twoTries      = 3          // runs of an arm before it is given up as discarded
	twoReps       = 2          // timed runs of each arm in each process
	twoMemSteps   = 2          // memory steps, then the slice, form stage 0
	twoCompSteps  = 2          // compute steps form stage 1
	twoFullSteps  = twoMemSteps + 1 + twoCompSteps
	twoBlocksMem  = twoMemElems / 256
	twoBlocksComp = twoCompElems / 256
)

// twoConstant is the constant added by the step reading side input s<k>.
func twoConstant(k int) float32 { return float32(k+1) * 0.375 }

// twoStamp is the PTX that stamps the step's header at pb: thread 0 of each
// block lowers the start to its %globaltimer before the work, and after
// the work raises the end, sets its %smid bit and counts the block.
const (
	twoStampStart = ` mov.u32 tid, %tid.x;
 mov.u32 ctaid, %ctaid.x;
 ld.param.u64 pb, [b];
 setp.eq.u32 lead, tid, 0;
 @!lead bra body;
 mov.u64 t, %globaltimer;
 red.global.min.u64 [pb], t;
body:
 mad.lo.u32 gid, ctaid, 256, tid;
 ld.param.u64 pa, [a];
 ld.param.u64 po, [out];
 mul.wide.u32 off, gid, 4;
 add.u64 pa, pa, off;
 add.u64 po, po, off;
`
	twoStampEnd = ` bar.sync 0;
 @!lead bra done;
 mov.u32 smid, %smid;
 mov.u64 mask, 1;
 shl.b64 mask, mask, smid;
 mov.u64 t, %globaltimer;
 red.global.max.u64 [pb+8], t;
 red.global.or.b64 [pb+16], mask;
 red.global.add.u64 [pb+24], 1;
done:
 ret;
}
`
)

// twoMemPTX is the kernel of the memory step reading side input s<k>:
// out = a + c[k] + 0*sum, where each thread reads loads 16-byte words of
// the side input's data, at a stride of twoMemElems words, and sum is
// their total. The data are 16*loads*twoMemElems bytes per step, read
// once per run, ten L2 sizes or more on the device the test was written
// for.
func twoMemPTX(target string, k, loads int) string {
	var b strings.Builder
	fmt.Fprintf(&b, (`.version 9.0
.target %s
.address_size 64
` + nvrtcx.PTXEntryDirective + ` apply(.param .u64 a, .param .u64 b, .param .u64 out) {
 .reg .pred lead;
 .reg .b32 tid, ctaid, gid, smid;
 .reg .b64 pa, pb, po, ps, off, t, mask;
 .reg .f32 v, s, q<%d>;
%s mul.wide.u32 off, gid, 16;
 add.u64 ps, pb, off;
 add.u64 ps, ps, %d;
`), target, 4*loads, twoStampStart, 4*twoHeader)
	for j := range loads {
		if j > 0 {
			fmt.Fprintf(&b, " add.u64 ps, ps, %d;\n", 16*twoMemElems)
		}
		fmt.Fprintf(&b, " ld.global.v4.f32 {q%d, q%d, q%d, q%d}, [ps];\n", 4*j, 4*j+1, 4*j+2, 4*j+3)
	}
	b.WriteString(" ld.global.f32 v, [pa];\n mov.f32 s, q0;\n")
	for i := 1; i < 4*loads; i++ {
		fmt.Fprintf(&b, " add.rn.f32 s, s, q%d;\n", i)
	}
	fmt.Fprintf(&b, ` mul.rn.f32 s, s, 0f00000000;
 add.rn.f32 v, v, 0f%08X;
 add.rn.f32 v, v, s;
 st.global.f32 [po], v;
%s`, math.Float32bits(twoConstant(k)), twoStampEnd)
	return b.String()
}

// twoCompPTX is the kernel of the compute step with side input s<k>:
// out = a + c[k] + 0*x, where x is the result of fmas dependent FMAs from
// a. It touches no memory but its element of a and of out and the header.
func twoCompPTX(target string, k, fmas int) string {
	return fmt.Sprintf((`.version 9.0
.target %s
.address_size 64
` + nvrtcx.PTXEntryDirective + ` apply(.param .u64 a, .param .u64 b, .param .u64 out) {
 .reg .pred lead, p;
 .reg .b32 tid, ctaid, gid, smid, i;
 .reg .b64 pa, pb, po, off, t, mask;
 .reg .f32 v, x;
%s ld.global.f32 v, [pa];
 mov.f32 x, v;
 mov.u32 i, 0;
loop:
%s add.u32 i, i, 16;
 setp.lt.u32 p, i, %d;
 @p bra loop;
 mul.rn.f32 x, x, 0f00000000;
 add.rn.f32 v, v, 0f%08X;
 add.rn.f32 v, v, x;
 st.global.f32 [po], v;
%s`), target, twoStampStart, strings.Repeat(" fma.rn.f32 x, x, 0f3F000000, 0f3F800000;\n", 16), fmas, math.Float32bits(twoConstant(k)), twoStampEnd)
}

// twoSlicePTX copies the first twoCompElems elements of a to out.
func twoSlicePTX(target string) string {
	return fmt.Sprintf((`.version 9.0
.target %s
.address_size 64
` + nvrtcx.PTXEntryDirective + ` apply(.param .u64 a, .param .u64 out) {
 .reg .b32 gid, tid;
 .reg .b64 pa, po, off;
 .reg .f32 v;
 mov.u32 tid, %%tid.x;
 mov.u32 gid, %%ctaid.x;
 mad.lo.u32 gid, gid, 256, tid;
 ld.param.u64 pa, [a];
 ld.param.u64 po, [out];
 mul.wide.u32 off, gid, 4;
 add.u64 pa, pa, off;
 add.u64 po, po, off;
 ld.global.f32 v, [pa];
 st.global.f32 [po], v;
 ret;
}
`), target)
}

// The plans of the experiment: full is the two-stage plan; mem and comp
// are its stage 0 and stage 1 alone, for the characterization arms.
const (
	twoFull = "full"
	twoMem  = "mem"
	twoComp = "comp"
)

// twoStamped lists the side inputs whose steps stamp, in step order.
var twoStamped = map[string][]string{
	twoFull: {"s0", "s1", "s2", "s3"},
	twoMem:  {"s0", "s1"},
	twoComp: {"s2", "s3"},
}

// twoFixture returns plan kind's graph, its kernels and its output name.
// The full plan is x[M] -> m0 = x+s0 -> m1 = m0+s1 -> sl = m1[0:C] ->
// c0 = sl+s2 -> c1 = c0+s3, with memory steps m0 and m1, compute steps c0
// and c1. The mem plan stops at sl; the comp plan starts from input y[C].
func twoFixture(t testing.TB, target, kind string, fmas, loads int) (*cudair.Snapshot, *cudaplan.KernelRegistry, string) {
	t.Helper()
	ptr := func(name string) cudakernel.Param { return cudakernel.Param{Name: name, Type: "ptr", IsPointer: true} }
	binary, err := cudakernel.NewSchema(ptr("a"), ptr("b"), ptr("out"))
	if err != nil {
		t.Fatal(err)
	}
	unary, err := cudakernel.NewSchema(ptr("a"), ptr("out"))
	if err != nil {
		t.Fatal(err)
	}
	registry := cudaplan.NewKernelRegistry()
	register := func(n *cudair.Node, ptx string, schema cudakernel.Schema) {
		art, err := cudakernel.NewArtifact(cudakernel.KindPTX, []byte(ptx), "apply", schema, target)
		if err != nil {
			t.Fatal(err)
		}
		if err := registry.Register(n.Name, art); err != nil {
			t.Fatal(err)
		}
	}
	g := cudair.NewGraph()
	mem, comp := []int{twoMemElems}, []int{twoCompElems}
	var n *cudair.Node
	if kind == twoComp {
		n = g.AddInput("y", comp, cudair.Float32)
	} else {
		n = g.AddInput("x", mem, cudair.Float32)
		for k := range twoMemSteps {
			n = g.AddBinary("add", n, g.AddInput(fmt.Sprintf("s%d", k), mem, cudair.Float32))
			register(n, twoMemPTX(target, k, loads), binary)
		}
		n = g.AddSlice(n, []int{0}, []int{twoCompElems}, []int{1})
		register(n, twoSlicePTX(target), unary)
	}
	if kind != twoMem {
		for k := twoMemSteps; k < twoMemSteps+twoCompSteps; k++ {
			n = g.AddBinary("add", n, g.AddInput(fmt.Sprintf("s%d", k), comp, cudair.Float32))
			register(n, twoCompPTX(target, k, fmas), binary)
		}
	}
	if err := g.SetOutputs(n); err != nil {
		t.Fatal(err)
	}
	snap, err := g.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	return snap, registry, n.Name
}

// twoInput is microbatch b's input: values in [1, 2), so that no sum of
// the fixture is zero and adding a zero of either sign leaves it unchanged.
func twoInput(b, n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = 1 + float32(i%97)/128 + float32(b)/1024
	}
	return x
}

// twoOracle computes plan kind on the host for microbatch b, rounding to
// float32 at every add as the kernels do.
func twoOracle(kind string, b int) []float32 {
	first, last := 0, twoMemSteps+twoCompSteps
	in := twoInput(b, twoMemElems)[:twoCompElems]
	switch kind {
	case twoMem:
		last = twoMemSteps
	case twoComp:
		first = twoMemSteps
		in = twoInput(b, twoCompElems)
	}
	out := make([]float32, twoCompElems)
	for i, v := range in {
		for k := first; k < last; k++ {
			v += twoConstant(k)
		}
		out[i] = v
	}
	return out
}

// A twoArm is one arm of the experiment. Pools holds the units of each
// stage's pool in stage order; a unit is 4 driver groups of 2 SMs.
type twoArm struct {
	Name  string  `json:"name"`
	Kind  string  `json:"kind"` // char, temporal, aa, spatial, swapped
	Plan  string  `json:"plan"`
	B     int     `json:"b"`
	Pools [][]int `json:"pools"`
}

func twoUnitRange(lo, hi int) []int {
	var u []int
	for i := lo; i < hi; i++ {
		u = append(u, i)
	}
	return u
}

// twoArms returns the arms: characterization arms, and unless charOnly
// the main arms. Its order is the order of the untimed runs; the temporal
// arms precede every other arm of the full plan.
func twoArms(charOnly bool) []twoArm {
	var arms []twoArm
	for _, plan := range []string{twoMem, twoComp} {
		for k := 1; k <= twoUnits; k++ {
			arms = append(arms, twoArm{Name: fmt.Sprintf("char/%s/%d", plan, 8*k), Kind: "char", Plan: plan, B: twoChar, Pools: [][]int{twoUnitRange(0, k)}})
		}
		for _, k := range []int{1, 3} {
			arms = append(arms, twoArm{Name: fmt.Sprintf("char/%s/last%d", plan, 8*k), Kind: "char", Plan: plan, B: twoChar, Pools: [][]int{twoUnitRange(twoUnits-k, twoUnits)}})
		}
	}
	if charOnly {
		return arms
	}
	all := [][]int{twoUnitRange(0, twoUnits)}
	for _, b := range []int{2, 4} {
		arms = append(arms, twoArm{Name: fmt.Sprintf("temporal/%d", b), Kind: "temporal", Plan: twoFull, B: b, Pools: all})
	}
	for _, b := range []int{2, 4} {
		arms = append(arms, twoArm{Name: fmt.Sprintf("aa/%d", b), Kind: "aa", Plan: twoFull, B: b, Pools: all})
		for _, k := range []int{1, 2, 3} {
			small, large := twoUnitRange(0, k), twoUnitRange(k, twoUnits)
			arms = append(arms, twoArm{Name: fmt.Sprintf("spatial/m%d+c%d/%d", 8*k, 48-8*k, b), Kind: "spatial", Plan: twoFull, B: b, Pools: [][]int{small, large}})
		}
		for _, k := range []int{1, 2} {
			small, large := twoUnitRange(0, k), twoUnitRange(k, twoUnits)
			arms = append(arms, twoArm{Name: fmt.Sprintf("swapped/c%d+m%d/%d", 8*k, 48-8*k, b), Kind: "swapped", Plan: twoFull, B: b, Pools: [][]int{large, small}})
		}
	}
	return arms
}

// twoOrder returns the order in which process p runs the arms: forward and
// then backward in even processes, backward and then forward in odd ones.
func twoOrder(arms []twoArm, p int) []twoArm {
	fwd, rev := slices.Clone(arms), slices.Clone(arms)
	slices.Reverse(rev)
	if p%2 == 1 {
		fwd, rev = rev, fwd
	}
	return append(fwd, rev...)
}

// twoFacts is what a child read from the device.
type twoFacts struct {
	Device       string  `json:"device"`
	Compute      string  `json:"compute"`
	SMs          int     `json:"sms"`
	L2Bytes      int     `json:"l2_bytes"`
	CUDADriver   int     `json:"cuda_driver"`
	KernelDriver string  `json:"kernel_driver"`
	NVRTC        string  `json:"nvrtc"`
	Target       string  `json:"target"`
	Groups       [][]int `json:"groups"` // SMs of each driver group, as cudagreen.GroupSMs measured them
}

// twoSample is one run of one arm.
type twoSample struct {
	Arm       string  `json:"arm"`
	Process   int     `json:"process"`
	Rep       int     `json:"rep"`
	Try       int     `json:"try"`
	DeviceNS  int64   `json:"device_ns"`  // first block start to last block end, %globaltimer
	HostNS    int64   `json:"host_ns"`    // submit to the end of Wait, host monotonic clock
	OverlapNS int64   `json:"overlap_ns"` // intersection of the stages' windows
	StageSMs  [][]int `json:"stage_sms"`  // SMs each stage's blocks ran on
	Discard   string  `json:"discard,omitempty"`
}

type twoJob struct {
	Process int      `json:"process"`
	Out     string   `json:"out"`
	FMAs    int      `json:"fmas"`
	Loads   int      `json:"loads"`
	Arms    []twoArm `json:"arms"`
}

type twoChildOut struct {
	Facts   twoFacts    `json:"facts"`
	Samples []twoSample `json:"samples"`
}

func twoEnvInt(t *testing.T, name string, def int) int {
	s := os.Getenv(name)
	if s == "" {
		return def
	}
	n, err := strconv.Atoi(s)
	if err != nil || n <= 0 {
		t.Fatalf("%s=%q: want a positive count", name, s)
	}
	return n
}

// twoOtherCompute returns how many compute processes the driver lists, or
// -1 if nvidia-smi cannot say. The parent holds no context when it asks.
func twoOtherCompute() int {
	out, err := exec.Command("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader").Output()
	if err != nil {
		return -1
	}
	n := 0
	for _, line := range strings.Split(string(out), "\n") {
		if strings.TrimSpace(line) != "" {
			n++
		}
	}
	return n
}

// TestTwoStage runs the preregistered two-stage experiment: every arm of
// twoArms in each of TWOSTAGE_PROCESSES fresh child processes, and
// reduces their samples into a record by the preregistered rules.
func TestTwoStage(t *testing.T) {
	dir := os.Getenv(twoOutEnv)
	if dir == "" || os.Getenv(twoChildEnv) != "" {
		t.Skipf("set %s to a new directory to run the two-stage experiment on device", twoOutEnv)
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("two-stage experiment requires an inherited gpu lock: %v", err)
	}
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	processes := twoEnvInt(t, twoProcessesEnv, 12)
	fmas := twoEnvInt(t, twoFMAsEnv, 8192)
	loads := twoEnvInt(t, twoLoadsEnv, 8)
	if fmas%256 != 0 || loads > 16 {
		t.Fatalf("FMAs %d must be a multiple of 256 and loads %d at most 16", fmas, loads)
	}
	charOnly := os.Getenv(twoArmsEnv) == "char"
	arms := twoArms(charOnly)
	date := time.Now().UTC().Truncate(time.Second)
	others := twoOtherCompute()
	samplesPath := filepath.Join(dir, "samples.jsonl")
	log, err := os.Create(samplesPath)
	if err != nil {
		t.Fatal(err)
	}
	enc := json.NewEncoder(log)
	var all []twoSample
	var facts twoFacts
	start := time.Now()
	for p := range processes {
		out := filepath.Join(dir, fmt.Sprintf("child%d.json", p))
		if clog, err := twoRunChild(t, dir, twoJob{Process: p, Out: out, FMAs: fmas, Loads: loads, Arms: arms}); err != nil {
			t.Fatalf("process %d: %v\n%s", p, err, clog)
		} else if p == 0 {
			t.Logf("process 0:\n%s", clog)
		}
		data, err := os.ReadFile(out)
		if err != nil {
			t.Fatalf("process %d wrote no samples: %v", p, err)
		}
		os.Remove(out)
		var co twoChildOut
		if err := json.Unmarshal(data, &co); err != nil {
			t.Fatal(err)
		}
		if p == 0 {
			facts = co.Facts
		} else if fmt.Sprint(co.Facts) != fmt.Sprint(facts) {
			t.Fatalf("process %d read other facts: %+v, process 0 %+v", p, co.Facts, facts)
		}
		for _, x := range co.Samples {
			if err := enc.Encode(x); err != nil {
				t.Fatal(err)
			}
		}
		all = append(all, co.Samples...)
		t.Logf("process %d: %d samples, %v", p, len(co.Samples), time.Since(start).Round(time.Second))
	}
	if err := log.Close(); err != nil {
		t.Fatal(err)
	}
	others = max(others, twoOtherCompute())
	raw, err := os.ReadFile(samplesPath)
	if err != nil {
		t.Fatal(err)
	}
	r := twoReduce(arms, all)
	r.Version = 1
	r.Scope = "one device; synthetic steps; see preregistered"
	r.Device = twoDevice{Name: facts.Device, ComputeCapability: facts.Compute, SMs: facts.SMs, L2Bytes: facts.L2Bytes}
	r.Conditions = twoConditions{CUDADriver: facts.CUDADriver, KernelDriver: facts.KernelDriver, NVRTC: facts.NVRTC,
		Kernels:  "PTX " + facts.Target + " loaded by the CUDA driver (cudaplan); NVRTC is not used",
		Platform: runtime.GOOS + "/" + runtime.GOARCH, Processes: processes, Reps: twoReps, OtherComputeProcesses: others}
	r.Workload = twoWorkload{MemorySteps: twoMemSteps, MemoryStepBytes: int64(16 * loads * twoMemElems), MemoryElements: twoMemElems,
		Loads: loads, SliceElements: twoCompElems, ComputeSteps: twoCompSteps, ComputeElements: twoCompElems, ComputeFMAs: fmas,
		Pools: fmt.Sprintf("cudagreen.OpenGroups over the driver's %d groups (granularity of cudagreen.DeviceSplit); unit u is groups [4u, 4u+4); "+
			"every pool is whole units; stage_sms in rows lists the SMs each stage's blocks ran on, by %%smid", len(facts.Groups))}
	r.Preregistered = fmt.Sprintf("%x", sha256.Sum256(twoPrereg))
	r.PreregisteredAt = twoPreregAt
	r.Calibration = os.Getenv(twoCalibEnv)
	r.Provenance = twoProvenance{Commit: os.Getenv(twoCommitEnv), Date: date, Raw: "samples.jsonl", RawSHA256: fmt.Sprintf("%x", sha256.Sum256(raw))}
	t.Logf("%d samples, %d discarded; other compute processes: %d\n%s", len(all), twoDiscards(all), others, r.table())
	data, err := json.MarshalIndent(r, "", "\t")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "record.json"), append(data, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
}

func twoDiscards(all []twoSample) int {
	n := 0
	for _, x := range all {
		if x.Discard != "" {
			n++
		}
	}
	return n
}

// twoRunChild runs TestTwoStageChild on j in a new process and returns its
// output.
func twoRunChild(t *testing.T, dir string, j twoJob) (string, error) {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(j)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "job.json")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	defer os.Remove(path)
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, exe, "-test.run=^TestTwoStageChild$", "-test.v")
	cmd.Env = append(os.Environ(), twoChildEnv+"="+path)
	b, err := cmd.CombinedOutput()
	if err == nil && !strings.Contains(string(b), "--- PASS") {
		err = fmt.Errorf("child did not pass")
	}
	return string(b), err
}

// twoPool is the green contexts of one arm's stages.
type twoPool struct {
	parts   *cudagreen.Partitions
	streams []*cuda.Stream
	allowed [][]int // SMs of each stage's groups
}

// twoRig holds what every run of a child needs.
type twoRig struct {
	t       *testing.T
	dev     *cuda.Device
	job     twoJob
	plans   map[string]*cudaplan.ExecutablePlan
	binds   map[string][]*cudaplan.Bindings // by plan, per microbatch
	outs    map[string][]cuda.Slice[float32]
	want    map[string][][]float32
	side    [][]cuda.Slice[float32] // per microbatch, s0..s3
	pools   map[string]*twoPool
	nan     []float32
	samples []twoSample
}

var twoModuleVersion = regexp.MustCompile(`\b\d+\.\d+(\.\d+)+\b`)

// TestTwoStageChild is one process of TestTwoStage.
func TestTwoStageChild(t *testing.T) {
	path := os.Getenv(twoChildEnv)
	if path == "" {
		t.Skip("runs only as a child of TestTwoStage")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var j twoJob
	if err := json.Unmarshal(data, &j); err != nil {
		t.Fatal(err)
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("two-stage child requires an inherited gpu lock: %v", err)
	}
	target := os.Getenv("CUDAPLAN_NATIVE_TARGET")
	if target != "sm_100a" && target != "sm_121a" {
		t.Fatal("set CUDAPLAN_NATIVE_TARGET to sm_100a or sm_121a")
	}
	ordinal, err := strconv.Atoi(os.Getenv("CUDAPLAN_NATIVE_DEVICE"))
	if err != nil || ordinal < 0 {
		t.Fatal("set CUDAPLAN_NATIVE_DEVICE to an explicit ordinal")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	dev, err := cuda.NewDevice(ordinal)
	if err != nil {
		t.Fatal(err)
	}
	var cleanups []func() error
	defer func() {
		for i := len(cleanups) - 1; i >= 0; i-- {
			if err := cleanups[i](); err != nil {
				t.Errorf("cleanup: %v", err)
			}
		}
		if err := dev.Close(); err != nil {
			t.Error(err)
		}
	}()
	r := &twoRig{t: t, dev: dev, job: j, plans: make(map[string]*cudaplan.ExecutablePlan), binds: make(map[string][]*cudaplan.Bindings),
		outs: make(map[string][]cuda.Slice[float32]), want: make(map[string][][]float32), pools: make(map[string]*twoPool)}
	f := twoFacts{Target: target}
	if f.Device, err = dev.Name(); err != nil {
		t.Fatal(err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	f.Compute = fmt.Sprintf("%d.%d", major, minor)
	if f.SMs, err = dev.MultiprocessorCount(); err != nil {
		t.Fatal(err)
	}
	if f.L2Bytes, err = dev.Attribute(driver.DevAttrL2CacheSize); err != nil {
		t.Fatal(err)
	}
	if f.CUDADriver, err = driver.DriverGetVersion(); err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile("/proc/driver/nvidia/version"); err == nil {
		line, _, _ := strings.Cut(string(b), "\n")
		f.KernelDriver = twoModuleVersion.FindString(line)
	}
	if a, b, err := nvrtc.Version(); err == nil {
		f.NVRTC = fmt.Sprintf("%d.%d", a, b)
	} else {
		f.NVRTC = "unavailable: " + err.Error()
	}
	if err := cudagreen.Supported(); err != nil {
		t.Fatal(err)
	}
	raw := dev.Raw()
	_, g, err := cudagreen.DeviceGranularity(raw)
	if err != nil {
		t.Fatal(err)
	}
	if g, err = cudagreen.DeviceSplit(raw, g); err != nil {
		t.Fatal(err)
	}
	// cudagreen's probes leave a destroyed green context current, and
	// cuda.Device.WithContext restores whatever was current, so unbind the
	// thread after each cudagreen call that may do so.
	unbind := func() {
		t.Helper()
		if err := driver.Context(0).SetCurrent(); err != nil {
			t.Fatal(err)
		}
	}
	groups, err := cudagreen.GroupSMs(raw, g)
	unbind()
	if err != nil {
		t.Fatal(err)
	}
	if len(groups) != 4*twoUnits {
		t.Fatalf("device split into %d groups; the experiment is designed for %d groups of 2 SMs", len(groups), 4*twoUnits)
	}
	f.Groups = groups

	outName := make(map[string]string)
	for _, kind := range []string{twoFull, twoMem, twoComp} {
		snap, registry, name := twoFixture(t, target, kind, j.FMAs, j.Loads)
		outName[kind] = name
		p, err := cudaplan.Compile(snap, cudaplan.WithDevice(dev), cudaplan.WithKernelRegistry(registry))
		if p != nil {
			cleanups = append(cleanups, p.Close)
		}
		if err != nil {
			t.Fatal(err)
		}
		r.plans[kind] = p
	}
	if n := len(r.plans[twoFull].Steps()); n != twoFullSteps {
		t.Fatalf("full plan has %d steps, want %d", n, twoFullSteps)
	}
	alloc := func(n int) cuda.Slice[float32] {
		s, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Fatal(err)
		}
		cleanups = append(cleanups, s.Close)
		return s
	}
	stream := make([]float32, 4*j.Loads*twoMemElems)
	rng := rand.New(rand.NewPCG(1, 2))
	for i := range stream {
		stream[i] = float32(rng.Uint32()>>8)/(1<<23) - 1
	}
	r.nan = make([]float32, twoCompElems)
	for i := range r.nan {
		r.nan[i] = math.Float32frombits(math.MaxUint32)
	}
	maxB := 0
	for _, a := range j.Arms {
		maxB = max(maxB, a.B)
	}
	for b := range maxB {
		x, y := alloc(twoMemElems), alloc(twoCompElems)
		if err := x.CopyFromHost(twoInput(b, twoMemElems)); err != nil {
			t.Fatal(err)
		}
		if err := y.CopyFromHost(twoInput(b, twoCompElems)); err != nil {
			t.Fatal(err)
		}
		var side []cuda.Slice[float32]
		for range twoMemSteps {
			s := alloc(twoHeader + len(stream))
			if err := s.Slice(twoHeader, twoHeader+len(stream)).CopyFromHost(stream); err != nil {
				t.Fatal(err)
			}
			side = append(side, s)
		}
		for range twoCompSteps {
			side = append(side, alloc(twoHeader+twoCompElems))
		}
		r.side = append(r.side, side)
		for _, kind := range []string{twoFull, twoMem, twoComp} {
			bind := cudaplan.NewBindings()
			in, inName := x, "x"
			if kind == twoComp {
				in, inName = y, "y"
			}
			if err := cudaplan.SetInputSlice(bind, inName, in, dev); err != nil {
				t.Fatal(err)
			}
			for _, name := range twoStamped[kind] {
				k := int(name[1] - '0')
				if err := cudaplan.SetInputSlice(bind, name, side[k], dev); err != nil {
					t.Fatal(err)
				}
			}
			out := alloc(twoCompElems)
			if err := cudaplan.SetOutputSlice(bind, outName[kind], out, dev); err != nil {
				t.Fatal(err)
			}
			r.binds[kind] = append(r.binds[kind], bind)
			r.outs[kind] = append(r.outs[kind], out)
			r.want[kind] = append(r.want[kind], twoOracle(kind, b))
		}
	}
	for _, a := range j.Arms {
		key := fmt.Sprint(a.Pools)
		if r.pools[key] != nil {
			continue
		}
		var sets [][]int
		pool := new(twoPool)
		for _, units := range a.Pools {
			var set []int
			var allowed []int
			for _, u := range units {
				for gi := 4 * u; gi < 4*u+4; gi++ {
					set = append(set, gi)
					allowed = append(allowed, groups[gi]...)
				}
			}
			sets = append(sets, set)
			pool.allowed = append(pool.allowed, allowed)
		}
		pool.parts, err = cudagreen.OpenGroups(raw, g, sets)
		unbind()
		if err != nil {
			t.Fatalf("pools %v: %v", a.Pools, err)
		}
		parts := pool.parts
		cleanups = append(cleanups, func() error { err := parts.Close(); unbind(); return err })
		for s := range sets {
			gs, err := dev.NewGreenStream(parts.GreenCtx(s))
			if err != nil {
				t.Fatal(err)
			}
			cleanups = append(cleanups, gs.Close)
			pool.streams = append(pool.streams, gs)
		}
		r.pools[key] = pool
	}

	// One untimed run of each arm, in list order: the first run of the
	// full plan is temporal, whose output, checked against the host oracle,
	// becomes the reference of every later run of the full plan.
	for _, a := range j.Arms {
		if x := r.run(a); x.Discard != "" {
			t.Logf("untimed %s: %s", a.Name, x.Discard)
		}
		if a.Kind == "temporal" && a.B == maxB {
			for b := range maxB {
				got := make([]float32, twoCompElems)
				if err := r.outs[twoFull][b].CopyToHost(got); err != nil {
					t.Fatal(err)
				}
				r.want[twoFull][b] = got
			}
		}
	}
	order := twoOrder(j.Arms, j.Process)
	for i, a := range order {
		for try := range twoTries {
			x := r.run(a)
			x.Process, x.Rep, x.Try = j.Process, i/len(j.Arms), try
			r.samples = append(r.samples, x)
			if x.Discard == "" {
				break
			}
		}
	}
	out, err := json.Marshal(twoChildOut{Facts: f, Samples: r.samples})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(j.Out, out, 0o644); err != nil {
		t.Fatal(err)
	}
}

// run runs arm a once and returns its sample. A run whose stamps show a
// block missing or a block outside its stage's pool is discarded; an
// output that differs in any bit from the reference fails the test.
func (r *twoRig) run(a twoArm) twoSample {
	t := r.t
	t.Helper()
	x := twoSample{Arm: a.Name}
	pool := r.pools[fmt.Sprint(a.Pools)]
	p := r.plans[a.Plan]
	steps := len(p.Steps())
	var stages []cudaplan.Stage
	if len(a.Pools) == 1 {
		stages = []cudaplan.Stage{{Steps: steps, Stream: pool.streams[0]}}
	} else {
		stages = []cudaplan.Stage{{Steps: twoMemSteps + 1, Stream: pool.streams[0]}, {Steps: twoCompSteps, Stream: pool.streams[1]}}
	}
	stamped := twoStamped[a.Plan]
	reset := make([]float32, 8)
	reset[0], reset[1] = math.Float32frombits(math.MaxUint32), math.Float32frombits(math.MaxUint32)
	for b := range a.B {
		for _, name := range stamped {
			if err := r.side[b][int(name[1]-'0')].Slice(0, 8).CopyFromHost(reset); err != nil {
				t.Fatal(err)
			}
		}
		if err := r.outs[a.Plan][b].CopyFromHost(r.nan); err != nil {
			t.Fatal(err)
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	start := time.Now()
	c, err := p.ExecutePipeline(stages, r.binds[a.Plan][:a.B])
	if c != nil {
		if werr := c.Wait(ctx); werr != nil && err == nil {
			err = werr
		}
	}
	x.HostNS = time.Since(start).Nanoseconds()
	if err != nil {
		t.Fatalf("%s: %v", a.Name, err)
	}
	type window struct{ start, end uint64 }
	stageWin := make([]window, len(stages))
	for s := range stageWin {
		stageWin[s].start = math.MaxUint64
	}
	used := make([]map[int]bool, len(stages))
	for s := range used {
		used[s] = make(map[int]bool)
	}
	for b := range a.B {
		for _, name := range stamped {
			k := int(name[1] - '0')
			w := make([]float32, 8)
			if err := r.side[b][k].Slice(0, 8).CopyToHost(w); err != nil {
				t.Fatal(err)
			}
			u := func(i int) uint64 { return uint64(math.Float32bits(w[i])) | uint64(math.Float32bits(w[i+1]))<<32 }
			st, end, mask, count := u(0), u(2), u(4), u(6)
			want := uint64(twoBlocksMem)
			if k >= twoMemSteps {
				want = twoBlocksComp
			}
			if count != want && x.Discard == "" {
				x.Discard = fmt.Sprintf("step s%d of microbatch %d stamped %d blocks, want %d", k, b, count, want)
			}
			s := 0
			if len(stages) > 1 && k >= twoMemSteps {
				s = 1
			}
			for sm := range 64 {
				if mask&(1<<sm) == 0 {
					continue
				}
				used[s][sm] = true
				if !slices.Contains(pool.allowed[s], sm) && x.Discard == "" {
					x.Discard = fmt.Sprintf("step s%d of microbatch %d ran on SM %d outside stage %d's pool", k, b, sm, s)
				}
			}
			stageWin[s].start = min(stageWin[s].start, st)
			stageWin[s].end = max(stageWin[s].end, end)
		}
	}
	first, last := uint64(math.MaxUint64), uint64(0)
	for s, w := range stageWin {
		first, last = min(first, w.start), max(last, w.end)
		var sms []int
		for sm := range used[s] {
			sms = append(sms, sm)
		}
		slices.Sort(sms)
		x.StageSMs = append(x.StageSMs, sms)
	}
	if last <= first {
		t.Fatalf("%s: device window [%d, %d] is empty", a.Name, first, last)
	}
	x.DeviceNS = int64(last - first)
	if len(stageWin) == 2 {
		if lo, hi := max(stageWin[0].start, stageWin[1].start), min(stageWin[0].end, stageWin[1].end); hi > lo {
			x.OverlapNS = int64(hi - lo)
		}
	}
	for b := range a.B {
		got := make([]float32, twoCompElems)
		if err := r.outs[a.Plan][b].CopyToHost(got); err != nil {
			t.Fatal(err)
		}
		want := r.want[a.Plan][b]
		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("%s: microbatch %d element %d = %v, reference %v", a.Name, b, i, got[i], want[i])
			}
		}
	}
	if x.Discard != "" {
		x.DeviceNS = 0
	}
	return x
}
