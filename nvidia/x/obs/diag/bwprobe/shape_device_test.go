package bwprobe_test

import (
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	compile_nvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/diag/bwprobe"
)

// shapeEnv names a new directory for the shape run's facts, samples,
// host state, SASS listings and shape.json; TestShape also reads
// processesEnv, windowEnv, longEnv, unitsEnv and commitEnv.
const shapeEnv = "BWPROBE_SHAPE_OUT"

// shapePrereg is the preregistration of the shape run.
//
//go:embed testdata/shape-prereg.txt
var shapePrereg []byte

// shapePrior is the mix record the shape run's anchors are compared with.
//
//go:embed testdata/gb10-mix.json
var shapePrior []byte

// twoStagePTX is the memory step the narrow shape matches: twoMemPTX of
// cudaplan's twostage_native_test.go for side input s0 and 8 loads, as
// that code emits it.
//
//go:embed testdata/twostage-mem.ptx
var twoStagePTX []byte

const (
	shapePreregAt = "nvidia/x/cudaprobe/bwprobe/testdata/shape-prereg.txt"
	twoStageFrom  = "cudaplan twostage_native_test.go twoMemPTX(target, 0, 8) at 716d01ea6 on work/subgpu-twostage (the revision of gb10-twostage.json), target sm_121a"
	twoStageGrid  = 1 << 21 / bwprobe.NarrowThreads // the step's 2^21 threads in blocks of 256
	shapeGroup    = 2                               // wide and narrow blocks side by side in each region
)

// ShapeFacts is what the shape run's first child reads from the driver:
// the two-stage step's occupancy, and the shape and mix kernels' own.
type ShapeFacts struct {
	TwoStage bwprobe.TwoStageStep
	Kernels  map[string][3]int // by kernel name: registers, local bytes, occupancy at its threads
}

// TestShape runs the arms of [bwprobe.ShapePlan] on a CUDA device, each
// process a child as in TestDevice, and reduces them into a shape record
// judged by [bwprobe.JudgeShape] against testdata/gb10-mix.json.
func TestShape(t *testing.T) {
	dir := os.Getenv(shapeEnv)
	if dir == "" || os.Getenv(childEnv) != "" {
		t.Skipf("set %s to a new directory to run the shape arms on a CUDA device", shapeEnv)
	}
	prior, err := bwprobe.DecodeMix(shapePrior)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	before := hostState(t, dir, "host-before.txt")
	processes := envInt(t, processesEnv, 12)
	window := uint64(envInt(t, windowEnv, 20)) * 1_000_000
	long := uint64(envInt(t, longEnv, 400)) * 1_000_000
	date := time.Now().UTC().Truncate(time.Second)
	factsPath := filepath.Join(dir, "facts.json")
	if log, err := child(t, dir, job{Mode: "facts", Dir: dir, Out: factsPath}); err != nil {
		t.Fatalf("facts: %v\n%s", err, log)
	} else if strings.Contains(log, "--- SKIP") {
		os.RemoveAll(dir)
		t.Skipf("no device:\n%s", log)
	}
	var f Facts
	readJSON(t, factsPath, &f)
	shapePath := filepath.Join(dir, "shape-facts.json")
	if log, err := child(t, dir, job{Mode: "shapefacts", Dir: dir, Out: shapePath, Facts: f}); err != nil {
		t.Fatalf("shape facts: %v\n%s", err, log)
	} else {
		t.Logf("shape facts:\n%s", log)
	}
	var sf ShapeFacts
	readJSON(t, shapePath, &sf)
	ts := sf.TwoStage
	ts.PTXSHA256, ts.Source, ts.GridBlocks = fmt.Sprintf("%x", sha256.Sum256(twoStagePTX)), twoStageFrom, twoStageGrid

	unit := f.Granule * ((f.Groups + envInt(t, unitsEnv, 6) - 1) / envInt(t, unitsEnv, 6))
	units := f.Granule * f.Groups / unit
	b := ts.BlocksPerSM
	// Cached slices: on the narrow shape's 2 units, a quarter of the L2.
	cachedCols := uint64(f.L2Bytes/4) / uint64(2*unit*b*bwprobe.StreamLoads*bwprobe.StreamColBytes)
	z := bwprobe.ShapeSizes{StrideBytes: streamStride, Group: shapeGroup, NarrowBlocks: b, CachedCols: cachedCols,
		ShortNS: window, LongNS: long, OnceNS: onceNS}
	arms, err := bwprobe.ShapePlan(unit, units, z)
	if err != nil {
		t.Fatal(err)
	}
	var extent uint64
	for _, a := range arms {
		extent = max(extent, bwprobe.ShapeExtent(a))
	}
	t.Logf("%s, %d SMs, L2 %d bytes, CUDA driver %d, NVRTC %s; units of %d SMs: %d; two-stage step %+v; sizes %+v; %d arms over %d bytes",
		f.Device, f.SMs, f.L2Bytes, f.CUDADriver, f.NVRTC, unit, units, ts, z, len(arms), extent)

	samplesPath := filepath.Join(dir, "samples.jsonl")
	log, err := bwprobe.Create(samplesPath)
	if err != nil {
		t.Fatal(err)
	}
	var all []bwprobe.Sample
	out := filepath.Join(dir, "child.jsonl")
	start := time.Now()
	for p := range processes {
		if clog, err := child(t, dir, job{Mode: "shape", Dir: dir, Out: out, Process: p, WindowNS: window, Facts: f, Arms: arms}); err != nil {
			t.Fatalf("process %d: %v\n%s", p, err, clog)
		} else if p == 0 {
			t.Logf("process 0:\n%s", clog)
		}
		fh, err := os.Open(out)
		if err != nil {
			t.Fatalf("process %d wrote no samples: %v", p, err)
		}
		got, err := bwprobe.ReadSamples(fh)
		fh.Close()
		os.Remove(out)
		if err != nil {
			t.Fatal(err)
		}
		for _, x := range got {
			if err := log.Write(x); err != nil {
				t.Fatal(err)
			}
		}
		all = append(all, got...)
		t.Logf("process %d: %d samples, %v", p, len(got), time.Since(start).Round(time.Second))
	}
	if err := log.Close(); err != nil {
		t.Fatal(err)
	}
	after := hostState(t, dir, "host-after.txt")
	raw, err := os.ReadFile(samplesPath)
	if err != nil {
		t.Fatal(err)
	}
	digest := func(name string) string {
		b, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		return fmt.Sprintf("%x", sha256.Sum256(b))
	}
	loads := loopLoads(t, dir)
	others := -1
	if before >= 0 && after >= 0 {
		others = max(before, after)
	}

	spec := func(shape, kernel string, threads, blocks int, group, cols uint64, cached uint64, method string) bwprobe.ShapeSpec {
		k := sf.Kernels[kernel]
		return bwprobe.ShapeSpec{Shape: shape, Kernel: kernel, Threads: threads, BlocksPerSM: blocks,
			Registers: k[0], LocalBytes: k[1], Occupancy: k[2], LoopLoads: loads[kernel],
			Group: int64(group), SliceBytes: int64(bwprobe.StreamLoads * cols * bwprobe.StreamColBytes),
			CachedSliceBytes: int64(bwprobe.StreamLoads * cached * bwprobe.StreamColBytes), StrideBytes: streamStride,
			RateUnit: bwprobe.ReadBytesPerSecond, Method: method}
	}
	cols := uint64(streamStride / (shapeGroup * bwprobe.StreamColBytes))
	access := fmt.Sprintf("each lane loads %d words of 16 bytes (ld.global.v4, default cache operator) %d bytes apart, the 32 lanes of a warp 512 contiguous bytes at each; "+
		"the block's warps read adjacent columns of 512 bytes of each region each round and advance together behind a barrier, so a block returns to an address only after reading its whole slice", bwprobe.StreamLoads, streamStride)
	s := bwprobe.Shape{
		Version: bwprobe.ShapeVersion, Scope: bwprobe.Scope,
		Device: bwprobe.Device{Name: f.Device, ComputeCapability: f.Compute, SMs: f.SMs, L2Bytes: f.L2Bytes},
		Conditions: bwprobe.Conditions{CUDADriver: f.CUDADriver, KernelDriver: f.KernelDriver, NVRTC: f.NVRTC,
			Platform: runtime.GOOS + "/" + runtime.GOARCH, Processes: processes, Reps: 2,
			LeadNS: leadNS, WindowNS: int64(window), OtherComputeProcesses: others},
		Green: bwprobe.Green{Granule: f.Granule, Groups: f.Groups, Unit: unit, IgnoreCoscheduling: f.IgnoreCoscheduling,
			Pools: fmt.Sprintf("the device's SMs are split once into all %d groups of %d SMs that cuDevSmResourceSplitByCount returns (flag ignore SM coscheduling); "+
				"unit u is groups [u*%d, (u+1)*%d) in the driver's order; an arm on k units takes the first k, as the two-stage characterization arms do; "+
				"sms_seen records which SMs each launch ran on and blocks_per_sm how many blocks ran on each", f.Groups, f.Granule, unit/f.Granule, unit/f.Granule)},
		Preregistered:   fmt.Sprintf("%x", sha256.Sum256(shapePrereg)),
		PreregisteredAt: shapePreregAt,
		Method: fmt.Sprintf("every launch is a grid of blocks_per_sm blocks per SM of its green context, all resident at once, running until a deadline %d ns after the first block starts plus the window (once arms stop after one pass over each slice); "+
			"a run counts only if every block started before the window opened, stayed on one SM, counted work, and the blocks ran exactly blocks_per_sm to each SM of the pool and on no other; "+
			"every arm runs twice in each fresh process in mirrored order (forward then backward in even processes, the reverse in odd ones), after one untimed run of each arm; a run is discarded and retried up to %d times; "+
			"at each SM count the mix, wide and narrow arms are adjacent in the order; a ratio is taken within each process; "+
			"the buffer holds pseudo-random words written on the device by bw_owned_fill; NVRTC compiles mix.cu and shape.cu (with %s=%d) once per run",
			leadNS, maxTries, bwprobe.ShapeBlocksMacro, b),
		TwoStage: ts,
		Shapes: []bwprobe.ShapeSpec{
			spec(bwprobe.ShapeMix, bwprobe.StreamKernel, bwprobe.WideThreads, 1, 1, streamStride/bwprobe.StreamColBytes, 0,
				"bw_stream of mix.cu, the gb10-mix.json stream: one block of 1024 threads per SM; block b owns 8 regions of the full stride at b*8*stride; "+access),
			spec(bwprobe.ShapeWide, bwprobe.ShapeWideKernel, bwprobe.WideThreads, 1, shapeGroup, cols, cachedCols,
				fmt.Sprintf("bw_shape_wide: one block of 1024 threads per SM; blocks 2i and 2i+1 share 8 regions at i*8*stride, each %d columns of each; cached arms put every block side by side in %d columns; ", cols, cachedCols)+access),
			spec(bwprobe.ShapeNarrow, bwprobe.ShapeNarrowKernel, bwprobe.NarrowThreads, b, shapeGroup, cols, cachedCols,
				fmt.Sprintf("bw_shape_narrow, the same body as bw_shape_wide under __launch_bounds__(256, %d): %d blocks of 256 threads per SM; the slices as bw_shape_wide's; ", b, b)+access),
		},
		Matched: []string{
			"threads per block: 256, the two-stage memory step's",
			fmt.Sprintf("blocks resident per SM: %d, what cuOccupancyMaxActiveBlocksPerMultiprocessor reports for the two-stage step's PTX at 256 threads on this device (two_stage_step), and every counted run held exactly that many on each SM", b),
			"per lane: 8 independent 16-byte loads with the default cache operator, 32 MiB apart; per warp: 512 contiguous bytes at each load; per block: the 8 warps read 4 KiB contiguous at each of the 8 addresses",
			"pools: green contexts of the first k units of 4 driver groups (8 SMs), k = 1 to 6, as the two-stage characterization arms char/mem/<k>",
		},
		NotMatched: []string{
			fmt.Sprintf("fixed work against a deadline: a two-stage step is %d blocks that each read once and exit, so blocks retire and launch in waves of k*%d and the step ends with a partial wave; here k*%d blocks stay resident and loop until the deadline", twoStageGrid, b, b),
			"which addresses resident blocks read: in the two-stage step the resident blocks are neighbours in the grid and read neighbouring 4 KiB tiles of each 32 MiB region; here each block owns a 128 MiB slice and blocks 2i, 2i+1 share regions 256 MiB from the next pair",
			"traffic beside the side input: the two-stage step also reads and writes 4 bytes per thread of its chain and stamps a header with atomics; here only the stream is read",
			"alignment: the two-stage side input starts 256 bytes past a 512-byte boundary; here every column is 512-byte aligned",
			"compiler: the two-stage step is PTX the driver compiles at load; here NVRTC compiles CUDA C++ with the same loads",
			"the barrier: the shape kernels wait at a barrier each round so a block's warps advance together, which the two-stage step does not",
		},
		PriorSHA256: fmt.Sprintf("%x", sha256.Sum256(shapePrior)),
		Host: bwprobe.HostState{Before: "host-before.txt", After: "host-after.txt",
			BeforeSHA256: digest("host-before.txt"), AfterSHA256: digest("host-after.txt"), OtherCompute: others != 0},
		NotMeasured: []string{
			"DRAM bytes by a device counter: this device exposes none",
			"L2 bytes served to the once arms from earlier runs, bounded by the L2 size",
			"the two-stage step's own access order, waves and chain traffic (not_matched); the two-stage memory stage itself is not rerun here",
			"any shape beside another launch",
			"any other device",
		},
		Deviations: []string{},
		Provenance: bwprobe.Provenance{Commit: os.Getenv(commitEnv), Date: date, Raw: "samples.jsonl",
			RawSHA256: fmt.Sprintf("%x", sha256.Sum256(raw)), SourceSHA256: bwprobe.ShapeSourceSHA256(), CubinSHA256: digest("shape.cubin")},
		MixSourceSHA256:  bwprobe.MixSourceSHA256(),
		MixCubinSHA256:   digest("mix.cubin"),
		FillSourceSHA256: bwprobe.OwnedSourceSHA256(),
	}
	s.Rows, s.AA, s.Ratios, s.Order = bwprobe.ReduceShape(all)
	s.Verdicts = bwprobe.JudgeShape(s, prior)
	t.Logf("%d samples in all, %d discarded; other compute processes: %d", len(all), countDiscards(all), others)
	var tb strings.Builder
	for _, row := range s.Rows {
		fmt.Fprintf(&tb, "%-24s %.2f [%.2f, %.2f] blocks %v (n %d, %d discarded)\n", row.Arm, row.Rate.Median/1e9, row.Rate.Min/1e9, row.Rate.Max/1e9, row.BlocksPerSM, row.N, row.Discards)
	}
	for _, a := range s.AA {
		fmt.Fprintf(&tb, "A/A %s over %s: %.4f [%.4f, %.4f], n %d\n", a.Arm, a.Of, a.Ratio.Median, a.Ratio.Min, a.Ratio.Max, a.N)
	}
	for _, r := range s.Ratios {
		fmt.Fprintf(&tb, "ratio %-12s %2d SMs: %.4f [%.4f, %.4f], n %d\n", r.Of, r.SMs, r.Ratio.Median, r.Ratio.Min, r.Ratio.Max, r.N)
	}
	for _, o := range s.Order {
		fmt.Fprintf(&tb, "order %-12s even %.4f [%.4f, %.4f], odd %.4f [%.4f, %.4f], n %d\n", o.Of, o.Even.Median, o.Even.Min, o.Even.Max, o.Odd.Median, o.Odd.Min, o.Odd.Max, o.N)
	}
	for _, v := range s.Verdicts {
		fmt.Fprintf(&tb, "%-16s %-26s %10.4f %s\n", v.Rule, v.Arm, v.Value, v.Verdict)
	}
	t.Logf("bytes read per ns, median [min, max] over processes:\n%s", tb.String())
	enc, err := s.Encode()
	if err != nil {
		data, _ := json.MarshalIndent(s, "", "\t")
		os.WriteFile(filepath.Join(dir, "shape.invalid.json"), data, 0o644)
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "shape.json"), enc, 0o644); err != nil {
		t.Fatal(err)
	}
}

func readJSON(t *testing.T, path string, v any) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, v); err != nil {
		t.Fatalf("%s: %v", path, err)
	}
}

// hostState writes what nvidia-smi lists of the device's compute
// processes (pid, name, memory) and its utilization to name in dir, and
// returns how many compute processes it listed, or -1 if it could not
// say. The parent holds no context when it asks.
func hostState(t *testing.T, dir, name string) int {
	t.Helper()
	var b strings.Builder
	fmt.Fprintf(&b, "date %s\n", time.Now().UTC().Format(time.RFC3339))
	n := -1
	for _, q := range [][]string{
		{"--query-compute-apps=pid,process_name,used_memory", "--format=csv"},
		{"--query-gpu=name,driver_version,utilization.gpu,utilization.memory,memory.used,temperature.gpu,clocks.sm,clocks.mem,power.draw", "--format=csv"},
	} {
		out, err := exec.Command("nvidia-smi", q...).CombinedOutput()
		fmt.Fprintf(&b, "$ nvidia-smi %s\n%s", strings.Join(q, " "), out)
		if err != nil {
			fmt.Fprintf(&b, "error: %v\n", err)
			continue
		}
		if strings.HasPrefix(q[0], "--query-compute-apps") {
			n = 0
			for i, line := range strings.Split(string(out), "\n") {
				if i > 0 && strings.TrimSpace(line) != "" {
					n++
				}
			}
		}
	}
	if err := os.WriteFile(filepath.Join(dir, name), []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("host state %s (%d compute processes):\n%s", name, n, b.String())
	return n
}

// loopLoads disassembles the run's mix.cubin and shape.cubin with
// cuobjdump into mix.sass and shape.sass and returns, for each stream
// kernel, the global loads in its innermost loop that holds one, or -1
// if the listing could not be read.
func loopLoads(t *testing.T, dir string) map[string]int {
	tool := "cuobjdump"
	if h := os.Getenv("CUDA_HOME"); h != "" {
		tool = filepath.Join(h, "bin", tool)
	}
	out := map[string]int{bwprobe.StreamKernel: -1, bwprobe.ShapeWideKernel: -1, bwprobe.ShapeNarrowKernel: -1}
	for cubin, fns := range map[string][]string{"mix": {bwprobe.StreamKernel}, "shape": {bwprobe.ShapeWideKernel, bwprobe.ShapeNarrowKernel}} {
		sass, err := exec.Command(tool, "-sass", filepath.Join(dir, cubin+".cubin")).CombinedOutput()
		if err != nil {
			t.Logf("%s -sass %s.cubin: %v", filepath.Base(tool), cubin, err)
			continue
		}
		if err := os.WriteFile(filepath.Join(dir, cubin+".sass"), sass, 0o644); err != nil {
			t.Fatal(err)
		}
		for _, fn := range fns {
			if l, ok := innermostLoop(sass, fn, "LDG"); ok {
				out[fn] = l.count
			}
		}
	}
	t.Logf("global loads in the innermost loop: %v", out)
	return out
}

// shapeFacts compiles mix.cu and shape.cu into the job's directory, the
// latter with the two-stage step's occupancy as the narrow shape's blocks
// per SM, and returns what the driver reports for the two-stage step and
// for each stream kernel.
func shapeFacts(t *testing.T, dev *cuda.Device, j job) ShapeFacts {
	var sf ShapeFacts
	sf.Kernels = make(map[string][3]int)
	attr := func(fn driver.Function, a driver.FunctionAttribute) int {
		v, err := fn.Attribute(a)
		if err != nil {
			t.Fatalf("attribute %v: %v", a, err)
		}
		return int(v)
	}
	occupancy := func(fn driver.Function, threads int) int {
		n, err := fn.MaxActiveBlocksPerMultiprocessor(int32(threads), 0)
		if err != nil {
			t.Fatalf("occupancy: %v", err)
		}
		return int(n)
	}
	err := dev.WithContext(func() error {
		mod, err := driver.ModuleLoadData(twoStagePTX)
		if err != nil {
			return fmt.Errorf("load two-stage PTX: %w", err)
		}
		defer mod.Close()
		fn, err := mod.Function("apply")
		if err != nil {
			return err
		}
		ts := &sf.TwoStage
		ts.Threads = bwprobe.NarrowThreads
		ts.Registers, ts.LocalBytes = attr(fn, driver.FuncAttributeNumRegs), attr(fn, driver.FuncAttributeLocalSizeBytes)
		ts.BlocksPerSM = occupancy(fn, ts.Threads)
		for p, a := range map[*int]driver.DeviceAttribute{
			&ts.MaxThreadsPerSM: driver.DevAttrMaxThreadsPerMultiprocessor,
			&ts.MaxBlocksPerSM:  driver.DevAttrMaxBlocksPerMultiprocessor,
			&ts.RegistersPerSM:  driver.DevAttrMaxRegistersPerMultiprocessor,
		} {
			if *p, err = dev.Attribute(a); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("two-stage step: %+v", sf.TwoStage)
	for _, m := range []struct {
		name, src string
		opts      []compile_nvrtc.Option
		fns       map[string]int // threads
	}{
		{"mix", bwprobe.MixSource(), nil, map[string]int{bwprobe.StreamKernel: bwprobe.WideThreads}},
		{"shape", bwprobe.ShapeSource(), []compile_nvrtc.Option{compile_nvrtc.WithDefines(bwprobe.ShapeBlocksMacro + "=" + strconv.Itoa(sf.TwoStage.BlocksPerSM))},
			map[string]int{bwprobe.ShapeWideKernel: bwprobe.WideThreads, bwprobe.ShapeNarrowKernel: bwprobe.NarrowThreads}},
	} {
		opts := append([]compile_nvrtc.Option{compile_nvrtc.WithDeviceArch(dev), compile_nvrtc.WithNoCache(), compile_nvrtc.WithNoLineInfo()}, m.opts...)
		c, err := compile_nvrtc.Compile(m.src, opts...)
		if err != nil {
			t.Fatalf("compile %s.cu: %v", m.name, err)
		}
		path := filepath.Join(j.Dir, m.name+".cubin")
		if err := os.WriteFile(path, c.CUBIN(), 0o644); err != nil {
			t.Fatal(err)
		}
		err = dev.WithContext(func() error {
			mod, err := driver.ModuleLoadData(c.CUBIN())
			if err != nil {
				return err
			}
			defer mod.Close()
			for name, threads := range m.fns {
				fn, err := mod.Function(name)
				if err != nil {
					return err
				}
				sf.Kernels[name] = [3]int{attr(fn, driver.FuncAttributeNumRegs), attr(fn, driver.FuncAttributeLocalSizeBytes), occupancy(fn, threads)}
			}
			return nil
		})
		if err != nil {
			t.Fatalf("%s.cubin: %v", m.name, err)
		}
	}
	t.Logf("kernels (registers, local bytes, occupancy): %v", sf.Kernels)
	return sf
}

// shapeRig holds what every shape run of a child needs.
type shapeRig struct {
	*mixRig
	wideFn, narrowFn driver.Function
	mixSHA, shapeSHA string
}

func runShape(t *testing.T, dev *cuda.Device, j job) {
	f := j.Facts
	most := 1
	var extent uint64
	for _, a := range j.Arms {
		most = max(most, a.BlocksPerSM)
		extent = max(extent, bwprobe.ShapeExtent(a))
	}
	r := &shapeRig{mixRig: &mixRig{ownedRig: &ownedRig{rig: &rig{t: t, dev: dev, job: j, sms: f.SMs, zero: make([]uint64, f.SMs*most*bwprobe.OutWords)},
		pools: make(map[string]*pool)}}}
	fill := r.ownedModule()
	r.mixModule()
	r.mixSHA = r.sha
	r.shapeModule()
	r.stream = alloc[uint32](r.rig, int(extent/4))
	r.sink = alloc[uint32](r.rig, 1)
	err := dev.WithContext(func() error {
		p, n, seed := r.stream.Ptr(), uint64(r.stream.Len()), uint32(3)
		args := []unsafe.Pointer{unsafe.Pointer(&p), unsafe.Pointer(&n), unsafe.Pointer(&seed)}
		if err := fill.LaunchKernel(driver.Dim3{X: uint32(8 * f.SMs), Y: 1, Z: 1}, driver.Dim3{X: 256, Y: 1, Z: 1}, 0, 0, args); err != nil {
			return fmt.Errorf("fill: %w", err)
		}
		return driver.CtxSynchronize()
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("buffer: stream %d bytes", extent)
	r.out = []cuda.Slice[uint64]{alloc[uint64](r.rig, len(r.zero))}
	r.ctl = alloc[uint64](r.rig, 1)
	groups := splitGroups(r.rig)
	per := j.Arms[0].Parts[0].SMs / j.Arms[0].Parts[0].Units / f.Granule
	for _, a := range j.Arms {
		u := poolUnits(a)[0]
		if key := fmt.Sprint(u); r.pools[key] == nil {
			r.pools[key] = openPool(r.rig, groups, per, u, a.Parts[0].SMs)
		}
	}
	if r.log, err = bwprobe.Create(j.Out); err != nil {
		t.Fatal(err)
	}
	defer r.log.Close()
	for _, a := range j.Arms {
		r.shape(a)
	}
	for i, a := range bwprobe.Order(j.Arms, j.Process) {
		for try := range maxTries {
			x := r.shape(a)
			x.Process, x.Rep, x.Order, x.Try = j.Process, i/len(j.Arms), i, try
			if err := r.log.Write(x); err != nil {
				t.Fatal(err)
			}
			if x.Discard == "" {
				break
			}
		}
	}
}

// shapeModule loads bw_shape_wide and bw_shape_narrow from the CUBIN the
// shape facts child left in the job's directory.
func (r *shapeRig) shapeModule() {
	cubin, err := os.ReadFile(filepath.Join(r.job.Dir, "shape.cubin"))
	if err != nil {
		r.t.Fatal(err)
	}
	r.shapeSHA = fmt.Sprintf("%x", sha256.Sum256(cubin))
	var mod driver.Module
	err = r.dev.WithContext(func() error {
		var err error
		if mod, err = driver.ModuleLoadData(cubin); err != nil {
			return err
		}
		if r.wideFn, err = mod.Function(bwprobe.ShapeWideKernel); err != nil {
			return err
		}
		r.narrowFn, err = mod.Function(bwprobe.ShapeNarrowKernel)
		return err
	})
	if err != nil {
		r.t.Fatal(err)
	}
	r.t.Cleanup(func() { r.dev.WithContext(mod.Close) })
}

// shape runs shape arm a once and returns its sample.
func (r *shapeRig) shape(a bwprobe.Arm) bwprobe.Sample {
	r.t.Helper()
	f := r.job.Facts
	p := a.Parts[0]
	window := a.WindowNS
	x := bwprobe.Sample{Probe: "bw", Arm: a.Name, Kind: a.Kind, WindowNS: window,
		Driver: fmt.Sprintf("cuda %d; kernel module %s", f.CUDADriver, f.KernelDriver), Toolkit: "nvrtc " + f.NVRTC}
	pl := r.pools[fmt.Sprint(poolUnits(a)[0])]
	blocks := p.SMs * a.BlocksPerSM
	var words []uint64
	err := r.dev.WithContext(func() error {
		if err := r.ctl.CopyFromHost([]uint64{0}); err != nil {
			return err
		}
		if err := r.out[0].CopyFromHost(r.zero); err != nil {
			return err
		}
		src, stride, cols, passes := r.stream.Ptr(), a.StrideBytes, a.SliceChunks, a.Passes
		ctl, lead, out, sink := r.ctl.Ptr(), uint64(leadNS), r.out[0].Ptr(), r.sink.Ptr()
		group, gstride := bwprobe.ShapeGeometry(a)
		fn, threads := r.streamFn, bwprobe.WideThreads
		args := []unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&gstride), unsafe.Pointer(&stride), unsafe.Pointer(&cols),
			unsafe.Pointer(&passes), unsafe.Pointer(&ctl), unsafe.Pointer(&lead), unsafe.Pointer(&window), unsafe.Pointer(&out), unsafe.Pointer(&sink)}
		x.CubinSHA256 = r.mixSHA
		if p.Work != bwprobe.ShapeMix {
			fn, x.CubinSHA256 = r.wideFn, r.shapeSHA
			if p.Work == bwprobe.ShapeNarrow {
				fn, threads = r.narrowFn, bwprobe.NarrowThreads
			}
			args = append([]unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&group)}, args[1:]...)
		}
		if err := fn.LaunchKernel(driver.Dim3{X: uint32(blocks), Y: 1, Z: 1}, driver.Dim3{X: uint32(threads), Y: 1, Z: 1}, 0, pl.stream, args); err != nil {
			return fmt.Errorf("launch %s: %w", a.Name, err)
		}
		if err := pl.stream.Synchronize(); err != nil {
			return err
		}
		got := make([]uint64, len(r.zero))
		if err := r.out[0].CopyToHost(got); err != nil {
			return err
		}
		words = got[:blocks*bwprobe.OutWords]
		return nil
	})
	if err != nil {
		r.t.Fatal(err)
	}
	l, why := bwprobe.Decode(words, window)
	per, unit := bwprobe.PerUnit(bwprobe.WorkStream)
	count := make(map[int]int)
	for b := 0; b < len(words); b += bwprobe.OutWords {
		count[int(words[b])-1]++
	}
	var perSM []int
	for _, sm := range l.SMs {
		perSM = append(perSM, count[sm])
	}
	x.Parts = []bwprobe.Measured{{Part: p, Rate: l.Rate(per), Unit: unit, SMsSeen: l.SMs, Chunks: l.Units, SpanNS: l.Span(), BlocksPerSM: perSM}}
	if why == "" && len(l.SMs) != p.SMs {
		why = bwprobe.DiscardPlacement
	}
	for i, sm := range l.SMs {
		if why == "" && (!slices.Contains(pl.allowed, sm) || perSM[i] != a.BlocksPerSM) {
			why = bwprobe.DiscardPlacement
		}
	}
	if x.Discard = why; why != "" {
		x.Parts[0].Rate = 0
	}
	return x
}
