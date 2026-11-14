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
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprobe/bwprobe"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// wmixEnv names a new directory for the write-mix run's facts, samples,
// census, host state, SASS listings and wmix.json; TestWMix also reads
// processesEnv, windowEnv, longEnv, unitsEnv and commitEnv.
const wmixEnv = "BWPROBE_WMIX_OUT"

// wmixPrereg is the preregistration of the write-mix run.
//
//go:embed testdata/wmix-prereg.txt
var wmixPrereg []byte

// wmixPrior is the mix record the write-mix run's anchors are compared
// with.
//
//go:embed testdata/gb10-mix.json
var wmixPrior []byte

const (
	wmixPreregAt   = "nvidia/x/cudaprobe/bwprobe/testdata/wmix-prereg.txt"
	wmixCachedCols = 128 // columns of each region of a block's cached slice: 512 KiB in all
)

// wmixStores are the mixes besides 0 and 16 stores of 32 operations:
// 3.125%, 9.375% and 25% of the bytes moved written.
var wmixStores = []int{1, 3, 8}

// TestWMix runs the arms of [bwprobe.WMixPlan] on a CUDA device, each
// process a child as in TestDevice, and reduces them into a write-mix
// record judged by [bwprobe.JudgeWMix] against testdata/gb10-mix.json.
func TestWMix(t *testing.T) {
	dir := os.Getenv(wmixEnv)
	if dir == "" || os.Getenv(childEnv) != "" {
		t.Skipf("set %s to a new directory to run the write-mix arms on a CUDA device", wmixEnv)
	}
	prior, err := bwprobe.DecodeMix(wmixPrior)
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
	kpath := filepath.Join(dir, "wmix-facts.json")
	if log, err := child(t, dir, job{Mode: "wmixfacts", Dir: dir, Out: kpath, Facts: f}); err != nil {
		t.Fatalf("write-mix facts: %v\n%s", err, log)
	}
	var kernels map[string][3]int
	readJSON(t, kpath, &kernels)

	unit := f.Granule * ((f.Groups + envInt(t, unitsEnv, 6) - 1) / envInt(t, unitsEnv, 6))
	units := f.Granule * f.Groups / unit
	slice := uint64(sliceL2s*f.L2Bytes) / bwprobe.ChunkBytes
	slice -= slice % (bwprobe.Threads / 32)
	z := bwprobe.WMixSizes{StrideBytes: streamStride, Cols: streamStride / bwprobe.StreamColBytes, CachedCols: wmixCachedCols,
		OwnedSlice: slice, Stores: wmixStores, Warps: bwprobe.Threads / 32, ShortNS: window, LongNS: long, OnceNS: onceNS}
	arms, err := bwprobe.WMixPlan(unit, units, z)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s, %d SMs, L2 %d bytes, CUDA driver %d, NVRTC %s; units of %d SMs: %d; kernels %v; sizes %+v; %d arms",
		f.Device, f.SMs, f.L2Bytes, f.CUDADriver, f.NVRTC, unit, units, kernels, z, len(arms))

	samplesPath := filepath.Join(dir, "samples.jsonl")
	log, err := bwprobe.Create(samplesPath)
	if err != nil {
		t.Fatal(err)
	}
	var all []bwprobe.Sample
	census := make(map[string]*bwprobe.WMixCensus)
	var censusOrder []string
	out := filepath.Join(dir, "child.jsonl")
	start := time.Now()
	for p := range processes {
		if clog, err := child(t, dir, job{Mode: "wmix", Dir: dir, Out: out, Process: p, WindowNS: window, Facts: f, Arms: arms}); err != nil {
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
		var cs []bwprobe.WMixCensus
		readJSON(t, out+".census", &cs)
		os.Remove(out + ".census")
		for _, c := range cs {
			x := census[c.Work]
			if x == nil {
				x = &bwprobe.WMixCensus{Work: c.Work, Blocks: c.Blocks, Expected: c.Expected, Min: c.Min, Max: c.Max}
				census[c.Work] = x
				censusOrder = append(censusOrder, c.Work)
			}
			x.Min, x.Max, x.N = min(x.Min, c.Min), max(x.Max, c.Max), x.N+1
		}
		t.Logf("process %d: %d samples, census %v, %v", p, len(got), cs, time.Since(start).Round(time.Second))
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
	ops := loopOps(t, dir)
	others := -1
	if before >= 0 && after >= 0 {
		others = max(before, after)
	}

	pass := int64(bwprobe.StreamLoads * streamStride)
	spec := func(work, kernel string, stores int, slice int64, unit, method string) bwprobe.WMixSpec {
		k, o := kernels[kernel], ops[kernel]
		s := bwprobe.WMixSpec{Work: work, Kernel: kernel, Stores: stores, RateUnit: unit, SliceBytes: slice, Method: method,
			Registers: k[0], LocalBytes: k[1], Occupancy: k[2], LoopLoads: o[0], LoopStores: o[1]}
		if stores >= 0 {
			s.Mask = bwprobe.WMixMask(stores)
		}
		return s
	}
	access := fmt.Sprintf("one block of %d threads per SM; block b owns 8 regions of %d bytes at b*8*%d; each round warp w of the block takes column (i+w) mod %d of each region, "+
		"its 32 lanes 512 contiguous bytes there, 16 a lane; the block's warps advance together behind a barrier, so a block returns to an address only after touching its whole slice",
		bwprobe.Threads, streamStride, streamStride, streamStride/bwprobe.StreamColBytes)
	works := []bwprobe.WMixSpec{
		spec(bwprobe.WorkStream, bwprobe.StreamKernel, -1, pass, bwprobe.ReadBytesPerSecond,
			"bw_stream of mix.cu, the 0% arm of gb10-mix.json: 8 loads per lane per round (ld.global.v4, default cache operator); "+access),
		spec(bwprobe.WorkOwned, bwprobe.OwnedKernel, -1, int64(2*slice*bwprobe.ChunkBytes), bwprobe.BytesPerSecond,
			fmt.Sprintf("bw_owned of owned.cu, the 50%% arm of gb10-mix.json: a copy in 4 KiB warp chunks, 8 ld.global.cg.v4 then 8 st.global.cg.v4 per lane, block b over chunks [b*%d, (b+1)*%d) of src and of dst; the rate counts bytes read plus written", slice, slice)),
	}
	for _, kind := range []string{bwprobe.WMixApart, bwprobe.WMixInPlace} {
		for _, s := range append(append([]int{0}, wmixStores...), bwprobe.WMixCycle/2) {
			if kind == bwprobe.WMixInPlace && s == 0 {
				continue
			}
			where := "to a buffer of its own (dst) at the address the load would have read in src, as bw_owned writes a buffer apart from the one it reads"
			if kind == bwprobe.WMixInPlace {
				where = "into the read buffer itself (src = dst), at the addresses the loads of this mask never read, so written and read 512-byte columns are neighbours in one buffer"
			}
			works = append(works, spec(bwprobe.WMixWork(kind, s), bwprobe.WMixKernel, s, pass, bwprobe.BytesPerSecond,
				fmt.Sprintf("bw_wmix with mask %#08x: of the 32 operations of 4 rounds, %d are 16-byte stores (st.global.cg.v4, no load of the line first) and %d loads (ld.global.v4, default cache operator); each store writes ", bwprobe.WMixMask(s), s, bwprobe.WMixCycle-s)+
					where+"; every chunk moves 4096 bytes, so a pass moves the same bytes at every mix; "+access))
		}
	}
	m := bwprobe.WMix{
		Version: bwprobe.WMixVersion, Scope: bwprobe.Scope,
		Device: bwprobe.Device{Name: f.Device, ComputeCapability: f.Compute, SMs: f.SMs, L2Bytes: f.L2Bytes},
		Conditions: bwprobe.Conditions{CUDADriver: f.CUDADriver, KernelDriver: f.KernelDriver, NVRTC: f.NVRTC,
			Platform: runtime.GOOS + "/" + runtime.GOARCH, Processes: processes, Reps: 2,
			LeadNS: leadNS, WindowNS: int64(window), OtherComputeProcesses: others},
		Green: bwprobe.Green{Granule: f.Granule, Groups: f.Groups, Unit: unit, IgnoreCoscheduling: f.IgnoreCoscheduling,
			Pools: fmt.Sprintf("the device's SMs are split once into all %d groups of %d SMs that cuDevSmResourceSplitByCount returns (flag ignore SM coscheduling); "+
				"unit u is groups [u*%d, (u+1)*%d) in the driver's order; an arm on k units takes the first k; sms_seen records which SMs each launch ran on", f.Groups, f.Granule, unit/f.Granule, unit/f.Granule)},
		Preregistered:   fmt.Sprintf("%x", sha256.Sum256(wmixPrereg)),
		PreregisteredAt: wmixPreregAt,
		Method: fmt.Sprintf("every launch is a grid of one block of %d threads per SM of its green context, running until a deadline %d ns after the first block starts plus the window (once arms stop after one pass over each slice); "+
			"a run counts only if every block started before the window opened, stayed on one SM, counted work, and the blocks ran one to each SM of the pool and on no other; "+
			"every arm runs twice in each fresh process in mirrored order (forward then backward in even processes, the reverse in odd ones), after one untimed run of each arm; a run is discarded and retried up to %d times; "+
			"at each SM count the alone arms of the short window are adjacent in the order; a value is the median over processes of each process's mean, and a ratio is taken within each process; "+
			"bw_wmix tallies the bytes it loaded and stored in its counted chunks per block; after the timed runs each process zeroes dst, runs one pass of every mix with stores on one unit, and counts the words of dst that are no longer zero (census); "+
			"every buffer holds pseudo-random words written on the device by bw_owned_fill; NVRTC compiles mix.cu, owned.cu and wmix.cu once per run",
			bwprobe.Threads, leadNS, maxTries),
		Works:       works,
		PriorSHA256: fmt.Sprintf("%x", sha256.Sum256(wmixPrior)),
		Host: bwprobe.HostState{Before: "host-before.txt", After: "host-after.txt",
			BeforeSHA256: digest("host-before.txt"), AfterSHA256: digest("host-after.txt"), OtherCompute: others != 0},
		NotMeasured: []string{
			"DRAM bytes by a device counter, so whether a store's line is read from DRAM before it is written: this device exposes no counter",
			"L2 bytes served to the once arms from earlier runs, bounded by the L2 size",
			"write fractions other than 0, 1/32, 3/32, 8/32 and 16/32 of the operations",
			"any mix beside another launch",
			"any other device",
		},
		Deviations: []string{},
		Provenance: bwprobe.Provenance{Commit: os.Getenv(commitEnv), Date: date, Raw: "samples.jsonl",
			RawSHA256: fmt.Sprintf("%x", sha256.Sum256(raw)), SourceSHA256: bwprobe.WMixSourceSHA256(), CubinSHA256: digest("wmix.cubin")},
		MixSourceSHA256:   bwprobe.MixSourceSHA256(),
		MixCubinSHA256:    digest("mix.cubin"),
		OwnedSourceSHA256: bwprobe.OwnedSourceSHA256(),
		OwnedCubinSHA256:  digest("owned.cubin"),
	}
	for _, w := range censusOrder {
		m.Census = append(m.Census, *census[w])
	}
	m.Rows, m.AA, m.Ratios = bwprobe.ReduceWMix(all)
	m.Verdicts = bwprobe.JudgeWMix(m, prior)
	for _, v := range m.Verdicts {
		if v.Rule == "A" && v.Verdict != "holds" {
			m.Deviations = append(m.Deviations, fmt.Sprintf("anchor %s is %.4f of gb10-mix.json, outside 1 +/- %v: the reference basis gives no verdict", v.Arm, v.Value, bwprobe.WMixAnchorBand))
		}
	}
	t.Logf("%d samples in all, %d discarded; other compute processes: %d", len(all), countDiscards(all), others)
	var tb strings.Builder
	for _, row := range m.Rows {
		fmt.Fprintf(&tb, "%-24s %.2f [%.2f, %.2f] f %.5f (n %d, %d discarded)\n", row.Arm, row.Rate.Median/1e9, row.Rate.Min/1e9, row.Rate.Max/1e9, row.WriteFraction, row.N, row.Discards)
	}
	for _, a := range m.AA {
		fmt.Fprintf(&tb, "A/A %s over %s: %.4f [%.4f, %.4f], n %d\n", a.Arm, a.Of, a.Ratio.Median, a.Ratio.Min, a.Ratio.Max, a.N)
	}
	for _, c := range m.Census {
		fmt.Fprintf(&tb, "census %-4s %d blocks: %d to %d bytes, expected %d, n %d\n", c.Work, c.Blocks, c.Min, c.Max, c.Expected, c.N)
	}
	for _, r := range m.Ratios {
		fmt.Fprintf(&tb, "ratio %-10s %-9s %2d SMs f %.5f: %.4f [%.4f, %.4f], n %d\n", r.Of, r.Basis, r.SMs, r.F, r.Ratio.Median, r.Ratio.Min, r.Ratio.Max, r.N)
	}
	for _, v := range m.Verdicts {
		fmt.Fprintf(&tb, "%-16s %-26s %14.6g %s\n", v.Rule, v.Arm, v.Value, v.Verdict)
	}
	t.Logf("bytes moved per ns, median [min, max] over processes:\n%s", tb.String())
	enc, err := m.Encode()
	if err != nil {
		data, _ := json.MarshalIndent(m, "", "\t")
		os.WriteFile(filepath.Join(dir, "wmix.invalid.json"), data, 0o644)
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "wmix.json"), enc, 0o644); err != nil {
		t.Fatal(err)
	}
}

// wmixSASSEnv names a new directory for TestWMixSASS's CUBINs and SASS.
const wmixSASSEnv = "BWPROBE_WMIX_SASS"

// TestWMixSASS compiles the write-mix run's kernels as TestWMix does and
// logs what the driver and cuobjdump say of them, timing nothing.
func TestWMixSASS(t *testing.T) {
	dir := os.Getenv(wmixSASSEnv)
	if dir == "" || os.Getenv(childEnv) != "" {
		t.Skipf("set %s to a new directory to compile the write-mix kernels on a CUDA device", wmixSASSEnv)
	}
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if log, err := child(t, dir, job{Mode: "wmixfacts", Dir: dir, Out: filepath.Join(dir, "wmix-facts.json")}); err != nil {
		t.Fatalf("write-mix facts: %v\n%s", err, log)
	} else {
		t.Logf("write-mix facts:\n%s", log)
	}
	loopOps(t, dir)
}

// loopOps disassembles the run's CUBINs with cuobjdump into .sass files
// and returns, for bw_stream, bw_owned and bw_wmix, the global loads and
// stores in the innermost loop that holds a load, or -1 for each if the
// listing could not be read.
func loopOps(t *testing.T, dir string) map[string][2]int {
	tool := "cuobjdump"
	if h := os.Getenv("CUDA_HOME"); h != "" {
		tool = filepath.Join(h, "bin", tool)
	}
	out := make(map[string][2]int)
	for cubin, fn := range map[string]string{"mix": bwprobe.StreamKernel, "owned": bwprobe.OwnedKernel, "wmix": bwprobe.WMixKernel} {
		out[fn] = [2]int{-1, -1}
		sass, err := exec.Command(tool, "-sass", filepath.Join(dir, cubin+".cubin")).CombinedOutput()
		if err != nil {
			t.Logf("%s -sass %s.cubin: %v", filepath.Base(tool), cubin, err)
			continue
		}
		if err := os.WriteFile(filepath.Join(dir, cubin+".sass"), sass, 0o644); err != nil {
			t.Fatal(err)
		}
		l, ok := innermostLoop(sass, fn, "LDG")
		if !ok {
			continue
		}
		s, _ := innermostLoop(sass, fn, "STG")
		if s.n != l.n {
			s.count = 0 // the stores are outside the loop that loads
		}
		out[fn] = [2]int{l.count, s.count}
	}
	t.Logf("global loads and stores in the innermost loop: %v", out)
	return out
}

// wmixFacts compiles mix.cu, owned.cu and wmix.cu into the job's directory
// and returns, for each kernel the run times, its registers, local bytes
// and occupancy at [bwprobe.Threads] threads.
func wmixFacts(t *testing.T, dev *cuda.Device, j job) map[string][3]int {
	out := make(map[string][3]int)
	attr := func(fn driver.Function, a driver.FunctionAttribute) int {
		v, err := fn.Attribute(a)
		if err != nil {
			t.Fatalf("attribute %v: %v", a, err)
		}
		return int(v)
	}
	for _, m := range []struct{ name, src, fn string }{
		{"mix", bwprobe.MixSource(), bwprobe.StreamKernel},
		{"owned", bwprobe.OwnedSource(), bwprobe.OwnedKernel},
		{"wmix", bwprobe.WMixSource(), bwprobe.WMixKernel},
	} {
		c, err := nvrtcx.Compile(m.src, nvrtcx.WithDeviceArch(dev), nvrtcx.WithNoCache(), nvrtcx.WithNoLineInfo())
		if err != nil {
			t.Fatalf("compile %s.cu: %v", m.name, err)
		}
		if err := os.WriteFile(filepath.Join(j.Dir, m.name+".cubin"), c.CUBIN(), 0o644); err != nil {
			t.Fatal(err)
		}
		err = dev.WithContext(func() error {
			mod, err := driver.ModuleLoadData(c.CUBIN())
			if err != nil {
				return err
			}
			defer mod.Close()
			fn, err := mod.Function(m.fn)
			if err != nil {
				return err
			}
			n, err := fn.MaxActiveBlocksPerMultiprocessor(bwprobe.Threads, 0)
			if err != nil {
				return fmt.Errorf("occupancy: %w", err)
			}
			out[m.fn] = [3]int{attr(fn, driver.FuncAttributeNumRegs), attr(fn, driver.FuncAttributeLocalSizeBytes), int(n)}
			return nil
		})
		if err != nil {
			t.Fatalf("%s.cubin: %v", m.name, err)
		}
	}
	t.Logf("kernels (registers, local bytes, occupancy): %v", out)
	return out
}

// wmixRig holds what every write-mix run of a child needs.
type wmixRig struct {
	*mixRig
	wmixFn, nonzeroFn driver.Function
	wdst              cudamem.Slice[uint32] // the stores of every mix; the read buffer too in place
	tally, count      cudamem.Slice[uint64]
	mixSHA, ownedSHA  string
	wmixSHA           string
}

func runWMix(t *testing.T, dev *cuda.Device, j job) {
	f := j.Facts
	r := &wmixRig{mixRig: &mixRig{ownedRig: &ownedRig{rig: &rig{t: t, dev: dev, job: j, sms: f.SMs, zero: make([]uint64, f.SMs*bwprobe.OutWords)},
		pools: make(map[string]*pool)}}}
	fill := r.ownedModule()
	r.ownedSHA = r.sha
	r.mixModule()
	r.mixSHA = r.sha
	r.wmixModule()
	var slice, streamBytes uint64
	for _, a := range j.Arms {
		if a.StrideBytes == 0 {
			slice = max(slice, a.SliceChunks)
			continue
		}
		blocks := uint64(a.Parts[0].SMs)
		streamBytes = max(streamBytes, (blocks-1)*bwprobe.StreamBlockBytes(a.SliceChunks, a.StrideBytes)+
			(bwprobe.StreamLoads-1)*a.StrideBytes+a.SliceChunks*bwprobe.StreamColBytes)
	}
	words := int(uint64(f.SMs) * slice * bwprobe.ChunkBytes / 4)
	r.src, r.dst = alloc[uint32](r.rig, words), alloc[uint32](r.rig, words)
	r.stream = alloc[uint32](r.rig, int(streamBytes/4))
	r.wdst = alloc[uint32](r.rig, int(streamBytes/4))
	r.sink = alloc[uint32](r.rig, 1)
	r.tally = alloc[uint64](r.rig, 2*f.SMs)
	r.count = alloc[uint64](r.rig, 1)
	err := dev.WithContext(func() error {
		for i, s := range []cudamem.Slice[uint32]{r.src, r.dst, r.stream, r.wdst} {
			p, n, seed := s.Ptr(), uint64(s.Len()), uint32(i+1)
			args := []unsafe.Pointer{unsafe.Pointer(&p), unsafe.Pointer(&n), unsafe.Pointer(&seed)}
			if err := fill.LaunchKernel(driver.Dim3{X: uint32(8 * f.SMs), Y: 1, Z: 1}, driver.Dim3{X: 256, Y: 1, Z: 1}, 0, 0, args); err != nil {
				return fmt.Errorf("fill: %w", err)
			}
		}
		return driver.CtxSynchronize()
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("buffers: src and dst %d bytes each, stream and write-mix dst %d bytes each", 4*words, streamBytes)
	r.out = []cudamem.Slice[uint64]{alloc[uint64](r.rig, len(r.zero)), alloc[uint64](r.rig, len(r.zero))}
	r.ctl = alloc[uint64](r.rig, 1)
	groups := splitGroups(r.rig)
	per := j.Arms[0].Parts[0].SMs / j.Arms[0].Parts[0].Units / f.Granule
	var first bwprobe.Arm // an arm on one unit, whose pool the census uses
	for _, a := range j.Arms {
		u := poolUnits(a)[0]
		if key := fmt.Sprint(u); r.pools[key] == nil {
			r.pools[key] = openPool(r.rig, groups, per, u, a.Parts[0].SMs)
		}
		if a.Parts[0].Units == 1 && first.Name == "" {
			first = a
		}
	}
	if r.log, err = bwprobe.Create(j.Out); err != nil {
		t.Fatal(err)
	}
	defer r.log.Close()
	for _, a := range j.Arms {
		r.run(a)
	}
	for i, a := range bwprobe.Order(j.Arms, j.Process) {
		for try := range maxTries {
			x := r.run(a)
			x.Process, x.Rep, x.Order, x.Try = j.Process, i/len(j.Arms), i, try
			if err := r.log.Write(x); err != nil {
				t.Fatal(err)
			}
			if x.Discard == "" {
				break
			}
		}
	}
	data, err := json.Marshal(r.census(first))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(j.Out+".census", data, 0o644); err != nil {
		t.Fatal(err)
	}
}

// wmixModule loads bw_wmix and bw_nonzero from the CUBIN the facts child
// left in the job's directory.
func (r *wmixRig) wmixModule() {
	cubin, err := os.ReadFile(filepath.Join(r.job.Dir, "wmix.cubin"))
	if err != nil {
		r.t.Fatal(err)
	}
	r.wmixSHA = fmt.Sprintf("%x", sha256.Sum256(cubin))
	var mod driver.Module
	err = r.dev.WithContext(func() error {
		var err error
		if mod, err = driver.ModuleLoadData(cubin); err != nil {
			return err
		}
		if r.wmixFn, err = mod.Function(bwprobe.WMixKernel); err != nil {
			return err
		}
		r.nonzeroFn, err = mod.Function(bwprobe.NonzeroKernel)
		return err
	})
	if err != nil {
		r.t.Fatal(err)
	}
	r.t.Cleanup(func() { r.dev.WithContext(mod.Close) })
}

// run runs arm a once and returns its sample.
func (r *wmixRig) run(a bwprobe.Arm) bwprobe.Sample {
	r.t.Helper()
	switch a.Parts[0].Work {
	case bwprobe.WorkStream:
		x := r.mix(a)
		x.CubinSHA256 = r.mixSHA
		return x
	case bwprobe.WorkOwned:
		x := r.mix(a)
		x.CubinSHA256 = r.ownedSHA
		return x
	}
	return r.wmix(a)
}

// launch runs bw_wmix for arm a on pool pl and returns its out words and
// the read and written bytes its blocks tallied.
func (r *wmixRig) launch(a bwprobe.Arm, pl *pool) ([]uint64, uint64, uint64) {
	p := a.Parts[0]
	kind, s, ok := bwprobe.ParseWMixWork(p.Work)
	if !ok {
		r.t.Fatalf("arm %s: work %q", a.Name, p.Work)
	}
	window := a.WindowNS
	blocks := p.SMs
	var words, tally []uint64
	err := r.dev.WithContext(func() error {
		if err := r.ctl.CopyFromHost([]uint64{0}); err != nil {
			return err
		}
		if err := r.out[0].CopyFromHost(r.zero); err != nil {
			return err
		}
		src, dst := r.stream.Ptr(), r.wdst.Ptr()
		if kind == bwprobe.WMixInPlace {
			src = dst
		}
		stride, cols, mask, passes := a.StrideBytes, a.SliceChunks, bwprobe.WMixMask(s), a.Passes
		bstride := bwprobe.StreamBlockBytes(cols, stride)
		ctl, lead, out, tp, sink := r.ctl.Ptr(), uint64(leadNS), r.out[0].Ptr(), r.tally.Ptr(), r.sink.Ptr()
		args := []unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&bstride), unsafe.Pointer(&stride), unsafe.Pointer(&cols),
			unsafe.Pointer(&mask), unsafe.Pointer(&passes), unsafe.Pointer(&ctl), unsafe.Pointer(&lead), unsafe.Pointer(&window),
			unsafe.Pointer(&out), unsafe.Pointer(&tp), unsafe.Pointer(&sink)}
		if err := r.wmixFn.LaunchKernel(driver.Dim3{X: uint32(blocks), Y: 1, Z: 1}, driver.Dim3{X: bwprobe.Threads, Y: 1, Z: 1}, 0, pl.stream, args); err != nil {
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
		tally = make([]uint64, 2*r.sms)
		return r.tally.CopyToHost(tally)
	})
	if err != nil {
		r.t.Fatal(err)
	}
	var read, written uint64
	for b := range blocks {
		read += tally[2*b]
		written += tally[2*b+1]
	}
	return words, read, written
}

// wmix runs write-mix arm a once and returns its sample.
func (r *wmixRig) wmix(a bwprobe.Arm) bwprobe.Sample {
	r.t.Helper()
	f := r.job.Facts
	p := a.Parts[0]
	x := bwprobe.Sample{Probe: "bw", Arm: a.Name, Kind: a.Kind, WindowNS: a.WindowNS, CubinSHA256: r.wmixSHA,
		Driver: fmt.Sprintf("cuda %d; kernel module %s", f.CUDADriver, f.KernelDriver), Toolkit: "nvrtc " + f.NVRTC}
	pl := r.pools[fmt.Sprint(poolUnits(a)[0])]
	words, read, written := r.launch(a, pl)
	l, why := bwprobe.Decode(words, a.WindowNS)
	if read+written != l.Units*bwprobe.ChunkBytes {
		r.t.Fatalf("%s: tallied %d read and %d written over %d chunks", a.Name, read, written, l.Units)
	}
	x.Parts = []bwprobe.Measured{{Part: p, Rate: l.Rate(bwprobe.ChunkBytes), Unit: bwprobe.BytesPerSecond, SMsSeen: l.SMs, Chunks: l.Units, SpanNS: l.Span(),
		ReadBytes: read, WrittenBytes: written}}
	if why == "" && len(l.SMs) != p.SMs {
		why = bwprobe.DiscardPlacement
	}
	for _, sm := range l.SMs {
		if why == "" && !slices.Contains(pl.allowed, sm) {
			why = bwprobe.DiscardPlacement
		}
	}
	if x.Discard = why; why != "" {
		x.Parts[0].Rate = 0
	}
	return x
}

// census zeroes the write-mix dst, runs one pass of every mix with stores
// on the pool of arm on, and counts the bytes of dst that are no longer
// zero.
func (r *wmixRig) census(on bwprobe.Arm) []bwprobe.WMixCensus {
	r.t.Helper()
	var out []bwprobe.WMixCensus
	seen := make(map[string]bool)
	pl := r.pools[fmt.Sprint(poolUnits(on)[0])]
	for _, a := range r.job.Arms {
		w := a.Parts[0].Work
		_, s, ok := bwprobe.ParseWMixWork(w)
		if !ok || s == 0 || seen[w] || a.StrideBytes == 0 {
			continue
		}
		seen[w] = true
		c := a
		c.Name, c.Parts, c.Passes, c.WindowNS = "census/"+w, []bwprobe.Part{on.Parts[0]}, 1, onceNS
		c.Parts[0].Work = w
		blocks := uint64(on.Parts[0].SMs)
		pass := uint64(bwprobe.StreamLoads) * c.StrideBytes
		extent := blocks * bwprobe.StreamBlockBytes(c.SliceChunks, c.StrideBytes)
		err := r.dev.WithContext(func() error { return r.wdst.Ptr().MemsetD32(0, uint(extent/4)) })
		if err != nil {
			r.t.Fatal(err)
		}
		words, _, written := r.launch(c, pl)
		if l, why := bwprobe.Decode(words, c.WindowNS); why != "" && why != bwprobe.DiscardWork {
			r.t.Logf("census %s: %s (%d chunks)", w, why, l.Units)
		}
		var n []uint64
		err = r.dev.WithContext(func() error {
			if err := r.count.CopyFromHost([]uint64{0}); err != nil {
				return err
			}
			p, nw, cp := r.wdst.Ptr(), extent/4, r.count.Ptr()
			args := []unsafe.Pointer{unsafe.Pointer(&p), unsafe.Pointer(&nw), unsafe.Pointer(&cp)}
			if err := r.nonzeroFn.LaunchKernel(driver.Dim3{X: uint32(8 * r.sms), Y: 1, Z: 1}, driver.Dim3{X: 256, Y: 1, Z: 1}, 0, 0, args); err != nil {
				return fmt.Errorf("count: %w", err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			n = make([]uint64, 1)
			return r.count.CopyToHost(n)
		})
		if err != nil {
			r.t.Fatal(err)
		}
		want := blocks * pass * uint64(s) / bwprobe.WMixCycle
		r.t.Logf("census %s: %d bytes no longer zero, %d expected; counted chunks tallied %d written", w, 4*n[0], want, written)
		out = append(out, bwprobe.WMixCensus{Work: w, Blocks: int(blocks), Expected: want, Min: 4 * n[0], Max: 4 * n[0], N: 1})
	}
	return out
}
