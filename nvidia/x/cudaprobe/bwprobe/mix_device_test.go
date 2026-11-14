package bwprobe_test

import (
	"bufio"
	"bytes"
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
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprobe/bwprobe"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// mixEnv names a new directory for facts.json, samples.jsonl, mix.sass
// and mix.json; TestMix also reads processesEnv, windowEnv, longEnv,
// unitsEnv and commitEnv.
const mixEnv = "BWPROBE_MIX_OUT"

// mixPrereg is the preregistration of the mix run.
//
//go:embed testdata/mix-prereg.txt
var mixPrereg []byte

// mixPrior is the owned record the mix run's anchors are compared with.
//
//go:embed testdata/gb10-owned.json
var mixPrior []byte

const (
	mixPreregAt = "nvidia/x/cudaprobe/bwprobe/testdata/mix-prereg.txt"
	// streamStride is the stride of cudaplan's two-stage memory steps:
	// 16 bytes times their 2^21 threads.
	streamStride = 16 << 21
	cachedCols   = 64 // columns of each region of a block's cached stream slice: 256 KiB in all
)

// TestMix runs the arms of [bwprobe.MixPlan] on a CUDA device, each
// process a child as in TestDevice, and reduces them into a mix record
// judged by [bwprobe.JudgeMix] against testdata/gb10-owned.json.
func TestMix(t *testing.T) {
	dir := os.Getenv(mixEnv)
	if dir == "" || os.Getenv(childEnv) != "" {
		t.Skipf("set %s to a new directory to run the mix arms on a CUDA device", mixEnv)
	}
	prior, err := bwprobe.DecodeOwned(mixPrior)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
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
	data, err := os.ReadFile(factsPath)
	if err != nil {
		t.Fatal(err)
	}
	var f Facts
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatal(err)
	}
	unit := f.Granule * ((f.Groups + envInt(t, unitsEnv, 6) - 1) / envInt(t, unitsEnv, 6))
	units := f.Granule * f.Groups / unit
	slice := uint64(sliceL2s*f.L2Bytes) / bwprobe.ChunkBytes
	slice -= slice % (bwprobe.Threads / 32)
	z := bwprobe.MixSizes{OwnedSlice: slice, StreamCols: streamStride / bwprobe.StreamColBytes, CachedCols: cachedCols,
		StrideBytes: streamStride, ShortNS: window, LongNS: long, OnceNS: onceNS}
	t.Logf("%s, %d SMs, L2 %d bytes, CUDA driver %d, NVRTC %s; units of %d SMs: %d; sizes %+v",
		f.Device, f.SMs, f.L2Bytes, f.CUDADriver, f.NVRTC, unit, units, z)
	arms, err := bwprobe.MixPlan(unit, units, z)
	if err != nil {
		t.Fatal(err)
	}
	others := otherCompute()
	samplesPath := filepath.Join(dir, "samples.jsonl")
	log, err := bwprobe.Create(samplesPath)
	if err != nil {
		t.Fatal(err)
	}
	var all []bwprobe.Sample
	out := filepath.Join(dir, "child.jsonl")
	start := time.Now()
	for p := range processes {
		if clog, err := child(t, dir, job{Mode: "mix", Dir: dir, Out: out, Process: p, WindowNS: window, Facts: f, Arms: arms}); err != nil {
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
	others = max(others, otherCompute())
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
	loopMem, loopCheck := depLoopCheck(t, dir)

	stream := bwprobe.StreamLoads * streamStride
	m := bwprobe.Mix{
		Version: bwprobe.MixVersion, Scope: bwprobe.Scope,
		Device: bwprobe.Device{Name: f.Device, ComputeCapability: f.Compute, SMs: f.SMs, L2Bytes: f.L2Bytes},
		Conditions: bwprobe.Conditions{CUDADriver: f.CUDADriver, KernelDriver: f.KernelDriver, NVRTC: f.NVRTC,
			Platform: runtime.GOOS + "/" + runtime.GOARCH, Processes: processes, Reps: 2,
			LeadNS: leadNS, WindowNS: int64(window), OtherComputeProcesses: others},
		Green: bwprobe.Green{Granule: f.Granule, Groups: f.Groups, Unit: unit, IgnoreCoscheduling: f.IgnoreCoscheduling,
			Pools: fmt.Sprintf("the device's SMs are split once into all %d groups of %d SMs that cuDevSmResourceSplitByCount returns (flag ignore SM coscheduling); "+
				"unit u is groups [u*%d, (u+1)*%d) in the driver's order; an alone launch takes the first k units, and a pair's first launch the first k and its second the rest; "+
				"sms_seen records which SMs each launch ran on", f.Groups, f.Granule, unit/f.Granule, unit/f.Granule)},
		Preregistered:   fmt.Sprintf("%x", sha256.Sum256(mixPrereg)),
		PreregisteredAt: mixPreregAt,
		Method: fmt.Sprintf("one block of %d threads per SM of the launch's green context; alone, cached and pair arms run until a deadline %d ns after the first block starts plus the window, and once arms stop after one pass over each slice; "+
			"every arm runs twice in each fresh process in mirrored order, after one untimed run of each arm; a run is discarded and retried up to %d times as in the first record; "+
			"each A/A arm is an alone arm again under another name, over that alone arm; a pair side's ratio to alone is over the alone arm of the same work and SMs in the same process; "+
			"buffers hold pseudo-random words written on the device", bwprobe.Threads, leadNS, maxTries),
		Works: []bwprobe.MixWork{
			{Work: bwprobe.WorkStream, Kernel: bwprobe.StreamKernel, RateUnit: bwprobe.ReadBytesPerSecond,
				Method: fmt.Sprintf("read only: each lane loads %d words of 16 bytes (ld.global.v4, default cache operator) %d bytes apart, the 32 lanes of a warp 512 contiguous bytes at each, as a thread of cudaplan's two-stage memory steps (twoMemPTX) does; "+
					"block b owns %d regions of %d bytes at b*%d plus j*%d and reads a column of 512 bytes of each region per warp per round, its warps advancing together behind a barrier, so it returns to an address only after reading its whole slice; "+
					"cached arms own %d columns of each region, the blocks side by side", bwprobe.StreamLoads, streamStride, bwprobe.StreamLoads, streamStride, stream, streamStride, cachedCols),
				SliceBytes: int64(stream), CachedSliceBytes: bwprobe.StreamLoads * cachedCols * bwprobe.StreamColBytes, StrideBytes: streamStride},
			{Work: bwprobe.WorkOwned, Kernel: bwprobe.OwnedKernel, RateUnit: bwprobe.BytesPerSecond,
				Method:     fmt.Sprintf("bw_owned as in gb10-owned.json: each block copies a slice of %d chunks of 4096 bytes of src to dst that no other launch touches; slice_bytes is read plus written", slice),
				SliceBytes: 2 * int64(slice) * bwprobe.ChunkBytes},
			{Work: bwprobe.WorkDep, Kernel: bwprobe.DepKernel, RateUnit: bwprobe.FMAPerSecond,
				Method: "one chain per lane of dependent fp32 multiply-adds x = x*0.5 + 1 (fma.rn.f32), 16 to a loop step, as cudaplan's two-stage compute steps (twoCompPTX) run; 64 steps to a chunk; no memory in the loop (dep_loop_check)"},
		},
		DepLoopMemory: loopMem,
		DepLoopCheck:  loopCheck,
		PriorSHA256:   fmt.Sprintf("%x", sha256.Sum256(mixPrior)),
		Supersedes:    []string{},
		NotMeasured: []string{
			"DRAM bytes by a device counter: this device exposes none",
			"L2 bytes served to the once arms from earlier runs, bounded by the L2 size",
			"bw_stream beside any other launch; bw_owned beside bw_stream",
			"256-thread blocks several to an SM, as the two-stage steps launch; every launch here is one block of 1024 threads per SM",
			"any other device",
		},
		Deviations: []string{},
		Provenance: bwprobe.Provenance{Commit: os.Getenv(commitEnv), Date: date, Raw: "samples.jsonl",
			RawSHA256: fmt.Sprintf("%x", sha256.Sum256(raw)), SourceSHA256: bwprobe.MixSourceSHA256(), CubinSHA256: digest("mix.cubin")},
		OwnedSourceSHA256: bwprobe.OwnedSourceSHA256(),
		OwnedCubinSHA256:  digest("owned.cubin"),
	}
	m.Rows, m.AA = bwprobe.ReduceMix(all)
	m.Verdicts = bwprobe.JudgeMix(m, prior)
	a1 := 0
	for _, v := range m.Verdicts {
		if v.Rule == "A1" && v.Verdict == "holds" {
			a1++
		}
	}
	if a1 == 2 {
		m.Supersedes = []string{"alone/green/dram/32", "alone/green/dram/40"}
	}
	t.Logf("%d samples in all, %d discarded; other compute processes: %d", len(all), countDiscards(all), others)
	var b strings.Builder
	for _, row := range m.Rows {
		fmt.Fprintf(&b, "%-26s", row.Arm)
		for _, p := range row.Parts {
			fmt.Fprintf(&b, " %s%d %.1f [%.1f, %.1f]", p.Work, p.SMs, p.Rate.Median/1e9, p.Rate.Min/1e9, p.Rate.Max/1e9)
			if row.Overlap != nil {
				fmt.Fprintf(&b, " of alone %.3f [%.3f, %.3f]", p.OfAlone.Median, p.OfAlone.Min, p.OfAlone.Max)
			}
		}
		if row.Overlap != nil {
			fmt.Fprintf(&b, "; overlap %.3f", row.Overlap.Median)
		}
		fmt.Fprintf(&b, " (n %d, %d discarded)\n", row.N, row.Discards)
	}
	for _, a := range m.AA {
		fmt.Fprintf(&b, "A/A %s over %s: %.4f [%.4f, %.4f], n %d\n", a.Arm, a.Of, a.Ratio.Median, a.Ratio.Min, a.Ratio.Max, a.N)
	}
	for _, v := range m.Verdicts {
		fmt.Fprintf(&b, "%-10s %-26s %10.4f %s\n", v.Rule, v.Arm, v.Value, v.Verdict)
	}
	fmt.Fprintf(&b, "dep loop: %s\n", loopCheck)
	t.Logf("per ns (bytes or multiply-adds), median [min, max] over processes:\n%s", b.String())
	enc, err := m.Encode()
	if err != nil {
		data, _ := json.MarshalIndent(m, "", "\t")
		os.WriteFile(filepath.Join(dir, "mix.invalid.json"), data, 0o644)
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "mix.json"), enc, 0o644); err != nil {
		t.Fatal(err)
	}
}

// depLoopCheck disassembles the run's mix.cubin with cuobjdump into
// mix.sass and counts the memory instructions in the innermost loop of
// bw_dep that holds an FFMA. As a control that the count can be nonzero,
// it counts the same in the innermost loop of bw_stream that holds a
// load. It returns -1 if either cannot be read.
func depLoopCheck(t *testing.T, dir string) (int, string) {
	tool := "cuobjdump"
	if h := os.Getenv("CUDA_HOME"); h != "" {
		tool = filepath.Join(h, "bin", tool)
	}
	sass, err := exec.Command(tool, "-sass", filepath.Join(dir, "mix.cubin")).CombinedOutput()
	if err != nil {
		return -1, fmt.Sprintf("not checked: %s -sass: %v", filepath.Base(tool), err)
	}
	if err := os.WriteFile(filepath.Join(dir, "mix.sass"), sass, 0o644); err != nil {
		t.Fatal(err)
	}
	dep, ok := innermostLoop(sass, bwprobe.DepKernel, "FFMA")
	if !ok {
		return -1, "not checked: no loop of bw_dep holds an FFMA"
	}
	ctl, ok := innermostLoop(sass, bwprobe.StreamKernel, "LDG")
	if !ok {
		return -1, "not checked: no loop of bw_stream holds an LDG (the control)"
	}
	return dep.memory, fmt.Sprintf("cuobjdump -sass of the run's mix.cubin (mix.sass sha256 %x): the innermost backward branch of bw_dep around an FFMA spans %d instructions, %d of them FFMA and %d memory instructions "+
		"(opcodes LD*, ST*, ATOM*, RED*, SU*, TEX*, TLD*, CCTL*); the same count over the innermost loop of bw_stream around an LDG, the control, is %d of %d instructions",
		sha256.Sum256(sass), dep.n, dep.count, dep.memory, ctl.memory, ctl.n)
}

type sassLoop struct{ n, count, memory int }

// innermostLoop returns, for the function fn of a cuobjdump -sass
// listing, the shortest span from a backward branch's target to the
// branch that holds an instruction whose opcode begins with op: its
// instructions, those of op, and its memory instructions.
func innermostLoop(sass []byte, fn, op string) (sassLoop, bool) {
	type inst struct {
		addr   uint64
		opcode string
		target uint64 // a branch's target
		branch bool
	}
	var insts []inst
	in := false
	sc := bufio.NewScanner(bytes.NewReader(sass))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if strings.HasPrefix(line, "Function : ") {
			in = strings.TrimPrefix(line, "Function : ") == fn
			continue
		}
		if !in || !strings.HasPrefix(line, "/*") {
			continue
		}
		end := strings.Index(line, "*/")
		addr, err := strconv.ParseUint(line[2:end], 16, 64)
		if err != nil {
			continue
		}
		f := strings.Fields(strings.TrimSuffix(strings.SplitN(line[end+2:], ";", 2)[0], " "))
		if len(f) > 0 && strings.HasPrefix(f[0], "@") {
			f = f[1:]
		}
		if len(f) == 0 {
			continue
		}
		x := inst{addr: addr, opcode: f[0]}
		if strings.HasPrefix(x.opcode, "BRA") && len(f) > 1 {
			if v, err := strconv.ParseUint(strings.TrimPrefix(f[len(f)-1], "0x"), 16, 64); err == nil {
				x.target, x.branch = v, true
			}
		}
		insts = append(insts, x)
	}
	memory := []string{"LD", "ST", "ATOM", "RED", "SU", "TEX", "TLD", "CCTL"}
	var best sassLoop
	found := false
	for i, b := range insts {
		if !b.branch || b.target >= b.addr {
			continue
		}
		var l sassLoop
		for _, x := range insts[:i+1] {
			if x.addr < b.target {
				continue
			}
			l.n++
			if strings.HasPrefix(x.opcode, op) {
				l.count++
			}
			if slices.ContainsFunc(memory, func(p string) bool { return strings.HasPrefix(x.opcode, p) }) {
				l.memory++
			}
		}
		if l.count > 0 && (!found || l.n < best.n) {
			best, found = l, true
		}
	}
	return best, found
}

// mixRig holds what every mix run of a child needs.
type mixRig struct {
	*ownedRig
	streamFn, depFn driver.Function
	stream          cudamem.Slice[uint32]
	sink            cudamem.Slice[uint32]
}

func runMix(t *testing.T, dev *cuda.Device, j job) {
	f := j.Facts
	r := &mixRig{ownedRig: &ownedRig{rig: &rig{t: t, dev: dev, job: j, sms: f.SMs, zero: make([]uint64, f.SMs*bwprobe.OutWords)},
		pools: make(map[string]*pool)}}
	fill := r.ownedModule()
	r.mixModule()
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
	r.sink = alloc[uint32](r.rig, 1)
	err := dev.WithContext(func() error {
		for i, s := range []cudamem.Slice[uint32]{r.src, r.dst, r.stream} {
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
	t.Logf("buffers: src and dst %d bytes each, stream %d bytes", 4*words, streamBytes)
	r.out = []cudamem.Slice[uint64]{alloc[uint64](r.rig, len(r.zero)), alloc[uint64](r.rig, len(r.zero))}
	r.ctl = alloc[uint64](r.rig, 1)
	groups := splitGroups(r.rig)
	per := j.Arms[0].Parts[0].SMs / j.Arms[0].Parts[0].Units / f.Granule
	for _, a := range j.Arms {
		for i, u := range poolUnits(a) {
			if key := fmt.Sprint(u); r.pools[key] == nil {
				r.pools[key] = openPool(r.rig, groups, per, u, a.Parts[i].SMs)
			}
		}
	}
	if r.log, err = bwprobe.Create(j.Out); err != nil {
		t.Fatal(err)
	}
	defer r.log.Close()
	for _, a := range j.Arms {
		r.mix(a)
	}
	for i, a := range bwprobe.Order(j.Arms, j.Process) {
		for try := range maxTries {
			x := r.mix(a)
			x.Process, x.Rep, x.Try = j.Process, i/len(j.Arms), try
			if err := r.log.Write(x); err != nil {
				t.Fatal(err)
			}
			if x.Discard == "" {
				break
			}
		}
	}
}

// mixModule loads bw_stream and bw_dep, compiling them if no earlier
// process left their CUBIN in the job's directory, and sets the rig's
// CUBIN digest to theirs.
func (r *mixRig) mixModule() {
	path := filepath.Join(r.job.Dir, "mix.cubin")
	cubin, err := os.ReadFile(path)
	if err != nil {
		c, err := nvrtcx.Compile(bwprobe.MixSource(), nvrtcx.WithDeviceArch(r.dev), nvrtcx.WithNoCache(), nvrtcx.WithNoLineInfo())
		if err != nil {
			r.t.Fatal(err)
		}
		cubin = c.CUBIN()
		if err := os.WriteFile(path+".tmp", cubin, 0o644); err != nil {
			r.t.Fatal(err)
		}
		if err := os.Rename(path+".tmp", path); err != nil {
			r.t.Fatal(err)
		}
	}
	r.sha = fmt.Sprintf("%x", sha256.Sum256(cubin))
	var mod driver.Module
	err = r.dev.WithContext(func() error {
		var err error
		if mod, err = driver.ModuleLoadData(cubin); err != nil {
			return err
		}
		if r.streamFn, err = mod.Function(bwprobe.StreamKernel); err != nil {
			return err
		}
		r.depFn, err = mod.Function(bwprobe.DepKernel)
		return err
	})
	if err != nil {
		r.t.Fatal(err)
	}
	r.t.Cleanup(func() { r.dev.WithContext(mod.Close) })
}

// mix runs mix arm a once and returns its sample.
func (r *mixRig) mix(a bwprobe.Arm) bwprobe.Sample {
	r.t.Helper()
	f := r.job.Facts
	window := a.WindowNS
	x := bwprobe.Sample{Probe: "bw", Arm: a.Name, Kind: a.Kind, WindowNS: window, CubinSHA256: r.sha,
		Driver: fmt.Sprintf("cuda %d; kernel module %s", f.CUDADriver, f.KernelDriver), Toolkit: "nvrtc " + f.NVRTC}
	pools := make([]*pool, len(a.Parts))
	for i, u := range poolUnits(a) {
		pools[i] = r.pools[fmt.Sprint(u)]
	}
	words := make([][]uint64, len(a.Parts))
	err := r.dev.WithContext(func() error {
		if err := r.ctl.CopyFromHost([]uint64{0}); err != nil {
			return err
		}
		for i := range a.Parts {
			if err := r.out[i].CopyFromHost(r.zero); err != nil {
				return err
			}
		}
		ctl, lead, sink := r.ctl.Ptr(), uint64(leadNS), r.sink.Ptr()
		slice, passes := a.SliceChunks, a.Passes
		blocks := uint64(0) // blocks of the earlier parts, whose owned slices come first
		for i, p := range a.Parts {
			out := r.out[i].Ptr()
			var fn driver.Function
			var args []unsafe.Pointer
			switch p.Work {
			case bwprobe.WorkOwned:
				off := driver.DevicePtr(blocks * slice * bwprobe.ChunkBytes)
				src, dst := r.src.Ptr()+off, r.dst.Ptr()+off
				fn, args = r.ownedFn, []unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&slice), unsafe.Pointer(&passes),
					unsafe.Pointer(&ctl), unsafe.Pointer(&lead), unsafe.Pointer(&window), unsafe.Pointer(&out)}
			case bwprobe.WorkStream:
				src, stride := r.stream.Ptr(), a.StrideBytes
				bstride := bwprobe.StreamBlockBytes(slice, stride)
				fn, args = r.streamFn, []unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&bstride), unsafe.Pointer(&stride), unsafe.Pointer(&slice),
					unsafe.Pointer(&passes), unsafe.Pointer(&ctl), unsafe.Pointer(&lead), unsafe.Pointer(&window), unsafe.Pointer(&out), unsafe.Pointer(&sink)}
			case bwprobe.WorkDep:
				fn, args = r.depFn, []unsafe.Pointer{unsafe.Pointer(&ctl), unsafe.Pointer(&lead), unsafe.Pointer(&window), unsafe.Pointer(&out), unsafe.Pointer(&sink)}
			default:
				return fmt.Errorf("arm %s: work %q", a.Name, p.Work)
			}
			if err := fn.LaunchKernel(driver.Dim3{X: uint32(p.SMs), Y: 1, Z: 1}, driver.Dim3{X: bwprobe.Threads, Y: 1, Z: 1}, 0, pools[i].stream, args); err != nil {
				return fmt.Errorf("launch %s part %d: %w", a.Name, i, err)
			}
			blocks += uint64(p.SMs)
		}
		for i := range a.Parts {
			if err := pools[i].stream.Synchronize(); err != nil {
				return err
			}
		}
		for i, p := range a.Parts {
			got := make([]uint64, len(r.zero))
			if err := r.out[i].CopyToHost(got); err != nil {
				return err
			}
			words[i] = got[:p.SMs*bwprobe.OutWords]
		}
		return nil
	})
	if err != nil {
		r.t.Fatal(err)
	}
	var dec []bwprobe.Launch
	for i, p := range a.Parts {
		l, why := bwprobe.Decode(words[i], window)
		per, unit := bwprobe.PerUnit(p.Work)
		x.Parts = append(x.Parts, bwprobe.Measured{Part: p, Rate: l.Rate(per), Unit: unit, SMsSeen: l.SMs, Chunks: l.Units, SpanNS: l.Span()})
		if why == "" && len(l.SMs) != p.SMs {
			why = bwprobe.DiscardPlacement
		}
		for _, sm := range l.SMs {
			if why == "" && !slices.Contains(pools[i].allowed, sm) {
				why = bwprobe.DiscardPlacement
			}
		}
		if x.Discard == "" {
			x.Discard = why
		}
		dec = append(dec, l)
	}
	for i := 1; x.Discard == "" && i < len(dec); i++ {
		switch {
		case dec[i].Deadline != dec[0].Deadline:
			x.Discard = bwprobe.DiscardDeadline
		case !bwprobe.Disjoint(dec[i], dec[0]):
			x.Discard = bwprobe.DiscardPlacement
		}
	}
	if x.Discard != "" {
		for i := range x.Parts {
			x.Parts[i].Rate = 0
		}
		return x
	}
	x.Overlap = bwprobe.Overlap(window, dec...)
	return x
}

func TestInnermostLoop(t *testing.T) {
	sass := []byte(`
	code for sm_121a
		Function : bw_stream
	.headerflags	@"EF_CUDA_SM121"
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   LDG.E.128 R4, desc[UR4][R2.64] ;
        /*0020*/                   LOP3.LUT R9, R4, R5, R6, 0x96, !PT ;
        /*0030*/              @P0 BRA 0x10 ;
        /*0040*/                   EXIT ;
		Function : bw_dep
        /*0000*/                   S2UR UR4, SR_GLOBALTIMERLO ;
        /*0010*/                   STS [R0], R2 ;
        /*0020*/                   FFMA R3, R3, 0.5, 1 ;
        /*0030*/                   FFMA R3, R3, 0.5, 1 ;
        /*0040*/                   IADD3 R4, R4, 0x1, RZ ;
        /*0050*/              @P1 BRA 0x20 ;
        /*0060*/                   STG.E desc[UR4][R6.64], R3 ;
        /*0070*/              @P2 BRA 0x0 ;
        /*0080*/                   EXIT ;
`)
	tests := []struct {
		fn, op string
		want   sassLoop
	}{
		{"bw_dep", "FFMA", sassLoop{n: 4, count: 2, memory: 0}},
		{"bw_dep", "STG", sassLoop{n: 8, count: 1, memory: 2}},
		{"bw_stream", "LDG", sassLoop{n: 3, count: 1, memory: 1}},
	}
	for _, tt := range tests {
		got, ok := innermostLoop(sass, tt.fn, tt.op)
		if !ok || got != tt.want {
			t.Errorf("innermostLoop(%s, %s) = %+v, %v; want %+v", tt.fn, tt.op, got, ok, tt.want)
		}
	}
	if _, ok := innermostLoop(sass, "bw_dep", "HMMA"); ok {
		t.Error("found a loop around an opcode the function lacks")
	}
}
