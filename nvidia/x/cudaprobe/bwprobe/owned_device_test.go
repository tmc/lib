package bwprobe_test

import (
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"fmt"
	"os"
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

// ownedEnv names a new directory for facts.json, samples.jsonl and
// owned.json; TestOwned also reads processesEnv, windowEnv, longEnv,
// unitsEnv and commitEnv.
const ownedEnv = "BWPROBE_OWNED_OUT"

// ownedPrereg is the preregistration of the owned run.
//
//go:embed testdata/owned-prereg.txt
var ownedPrereg []byte

const (
	ownedPreregAt = "nvidia/x/cudaprobe/bwprobe/testdata/owned-prereg.txt"
	sliceL2s      = 4   // each block owns this many L2 sizes of src, and again of dst
	cachedChunks  = 32  // chunks of each block's slice in cached arms
	onceNS        = 2e9 // window of the once arms, longer than any single pass
)

// TestOwned runs the arms of [bwprobe.OwnedPlan] on a CUDA device, each
// process a child as in TestDevice, and reduces them into an owned record.
func TestOwned(t *testing.T) {
	dir := os.Getenv(ownedEnv)
	if dir == "" || os.Getenv(childEnv) != "" {
		t.Skipf("set %s to a new directory to run the owned arms on a CUDA device", ownedEnv)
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
	t.Logf("%s, %d SMs, L2 %d bytes, CUDA driver %d, NVRTC %s; units of %d SMs: %d; slice %d chunks a block",
		f.Device, f.SMs, f.L2Bytes, f.CUDADriver, f.NVRTC, unit, units, slice)
	arms, err := bwprobe.OwnedPlan(unit, units, slice, cachedChunks, window, long, onceNS)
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
		if clog, err := child(t, dir, job{Mode: "owned", Dir: dir, Out: out, Process: p, WindowNS: window, Facts: f, Arms: arms}); err != nil {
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

	o := bwprobe.Owned{
		Version: bwprobe.OwnedVersion, Scope: bwprobe.Scope,
		Device: bwprobe.Device{Name: f.Device, ComputeCapability: f.Compute, SMs: f.SMs, L2Bytes: f.L2Bytes},
		Conditions: bwprobe.Conditions{CUDADriver: f.CUDADriver, KernelDriver: f.KernelDriver, NVRTC: f.NVRTC,
			Platform: runtime.GOOS + "/" + runtime.GOARCH, Processes: processes, Reps: 2,
			LeadNS: leadNS, WindowNS: int64(window), OtherComputeProcesses: others},
		Green: bwprobe.Green{Granule: f.Granule, Groups: f.Groups, Unit: unit, IgnoreCoscheduling: f.IgnoreCoscheduling,
			Pools: fmt.Sprintf("the device's SMs are split once into all %d groups of %d SMs that cuDevSmResourceSplitByCount returns (flag ignore SM coscheduling); "+
				"unit u is groups [u*%d, (u+1)*%d) in the driver's order; an alone launch takes the first k units, and a pair the first k and the rest; "+
				"sms_seen records which SMs each launch ran on", f.Groups, f.Granule, unit/f.Granule, unit/f.Granule)},
		Preregistered:   fmt.Sprintf("%x", sha256.Sum256(ownedPrereg)),
		PreregisteredAt: ownedPreregAt,
		Method: fmt.Sprintf("bw_owned: each block of %d threads owns a slice of %d chunks of %d bytes of src and of dst that no other block touches, and its warps copy it round by round behind a barrier, "+
			"so a block revisits a chunk only after copying its whole slice; the launches of a pair use disjoint slices of the same buffers; buffers hold pseudo-random words written on the device; "+
			"alone and pair arms run until a deadline %d ns after the first block starts plus the window; once arms copy each slice once and stop, so every counted chunk is a new address; "+
			"cached arms use slices of %d chunks that together fit in L2; every arm runs twice in each fresh process in mirrored order, after one untimed run of each arm; "+
			"a run is discarded and retried up to %d times as in the first record; the A/A control is the aa arm over the alone arm of the same SMs and window",
			bwprobe.Threads, slice, bwprobe.ChunkBytes, leadNS, cachedChunks, maxTries),
		SliceBytes:       int64(slice) * bwprobe.ChunkBytes,
		CachedSliceBytes: cachedChunks * bwprobe.ChunkBytes,
		Supersedes:       []string{},
		NotMeasured: []string{
			"DRAM bytes by a device counter: this device exposes none",
			"L2 bytes served to the once arms from earlier runs, bounded by the L2 size",
			"any other device",
		},
		Deviations: []string{},
		Provenance: bwprobe.Provenance{Commit: os.Getenv(commitEnv), Date: date, Raw: "samples.jsonl",
			RawSHA256: fmt.Sprintf("%x", sha256.Sum256(raw)), SourceSHA256: bwprobe.OwnedSourceSHA256()},
	}
	for _, x := range all {
		if x.CubinSHA256 != "" {
			o.Provenance.CubinSHA256 = x.CubinSHA256
			break
		}
	}
	o.Rows, o.AA = bwprobe.ReduceOwned(all)
	t.Logf("%d samples in all, %d discarded; other compute processes: %d", len(all), countDiscards(all), others)
	var b strings.Builder
	for _, row := range o.Rows {
		fmt.Fprintf(&b, "%-24s", row.Arm)
		for _, p := range row.Parts {
			fmt.Fprintf(&b, " %2d SMs %.1f [%.1f, %.1f]", p.SMs, p.Rate.Median/1e9, p.Rate.Min/1e9, p.Rate.Max/1e9)
		}
		if row.Sum != nil {
			fmt.Fprintf(&b, "; sum %.1f [%.1f, %.1f]; overlap %.3f", row.Sum.Median/1e9, row.Sum.Min/1e9, row.Sum.Max/1e9, row.Overlap.Median)
		}
		fmt.Fprintf(&b, " (n %d, %d discarded)\n", row.N, row.Discards)
	}
	fmt.Fprintf(&b, "A/A %s over %s: %.4f [%.4f, %.4f], n %d\n", o.AA.Arm, o.AA.Of, o.AA.Ratio.Median, o.AA.Ratio.Min, o.AA.Ratio.Max, o.AA.N)
	t.Logf("bytes/ns, median [min, max] over processes:\n%s", b.String())
	enc, err := o.Encode()
	if err != nil {
		data, _ := json.MarshalIndent(o, "", "\t")
		os.WriteFile(filepath.Join(dir, "owned.invalid.json"), data, 0o644)
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "owned.json"), enc, 0o644); err != nil {
		t.Fatal(err)
	}
}

// ownedRig holds what every owned run of a child needs.
type ownedRig struct {
	*rig
	ownedFn  driver.Function
	src, dst cudamem.Slice[uint32]
	pools    map[string]*pool // by fmt.Sprint of the units
}

// poolUnits returns the units of each part of arm a: the first part takes
// the first units, and each next part the units after.
func poolUnits(a bwprobe.Arm) [][]int {
	var out [][]int
	next := 0
	for _, p := range a.Parts {
		var u []int
		for range p.Units {
			u = append(u, next)
			next++
		}
		out = append(out, u)
	}
	return out
}

func runOwned(t *testing.T, dev *cuda.Device, j job) {
	f := j.Facts
	r := &ownedRig{rig: &rig{t: t, dev: dev, job: j, sms: f.SMs, zero: make([]uint64, f.SMs*bwprobe.OutWords)},
		pools: make(map[string]*pool)}
	fill := r.ownedModule()
	var slice uint64
	for _, a := range j.Arms {
		slice = max(slice, a.SliceChunks)
	}
	words := int(uint64(f.SMs) * slice * bwprobe.ChunkBytes / 4)
	r.src, r.dst = alloc[uint32](r.rig, words), alloc[uint32](r.rig, words)
	err := dev.WithContext(func() error {
		for i, s := range []cudamem.Slice[uint32]{r.src, r.dst} {
			p, n, seed := s.Ptr(), uint64(words), uint32(i+1)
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
	r.out = []cudamem.Slice[uint64]{alloc[uint64](r.rig, len(r.zero)), alloc[uint64](r.rig, len(r.zero))}
	r.ctl = alloc[uint64](r.rig, 1)
	groups := splitGroups(r.rig)
	per := r.job.Arms[0].Parts[0].SMs / r.job.Arms[0].Parts[0].Units / f.Granule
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
		r.owned(a)
	}
	for i, a := range bwprobe.Order(j.Arms, j.Process) {
		for try := range maxTries {
			x := r.owned(a)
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

// ownedModule loads bw_owned, compiling it if no earlier process left its
// CUBIN in the job's directory, and returns the fill kernel.
func (r *ownedRig) ownedModule() driver.Function {
	path := filepath.Join(r.job.Dir, "owned.cubin")
	cubin, err := os.ReadFile(path)
	if err != nil {
		c, err := nvrtcx.Compile(bwprobe.OwnedSource(), nvrtcx.WithDeviceArch(r.dev), nvrtcx.WithNoCache(), nvrtcx.WithNoLineInfo())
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
	var fill driver.Function
	err = r.dev.WithContext(func() error {
		var err error
		if mod, err = driver.ModuleLoadData(cubin); err != nil {
			return err
		}
		if r.ownedFn, err = mod.Function(bwprobe.OwnedKernel); err != nil {
			return err
		}
		fill, err = mod.Function(bwprobe.OwnedFillKernel)
		return err
	})
	if err != nil {
		r.t.Fatal(err)
	}
	r.t.Cleanup(func() { r.dev.WithContext(mod.Close) })
	return fill
}

// owned runs owned arm a once and returns its sample.
func (r *ownedRig) owned(a bwprobe.Arm) bwprobe.Sample {
	r.t.Helper()
	f := r.job.Facts
	window := a.WindowNS
	x := bwprobe.Sample{Probe: "bw", Arm: a.Name, Kind: a.Kind, WindowNS: window, CubinSHA256: r.sha,
		Driver: fmt.Sprintf("cuda %d; kernel module %s", f.CUDADriver, f.KernelDriver), Toolkit: "nvrtc " + f.NVRTC}
	units := poolUnits(a)
	pools := make([]*pool, len(a.Parts))
	for i, u := range units {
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
		ctl, lead := r.ctl.Ptr(), uint64(leadNS)
		slice, passes := a.SliceChunks, a.Passes
		blocks := uint64(0) // blocks of the earlier parts, whose slices come first
		for i, p := range a.Parts {
			off := driver.DevicePtr(blocks * slice * bwprobe.ChunkBytes)
			src, dst, out := r.src.Ptr()+off, r.dst.Ptr()+off, r.out[i].Ptr()
			args := []unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&slice), unsafe.Pointer(&passes),
				unsafe.Pointer(&ctl), unsafe.Pointer(&lead), unsafe.Pointer(&window), unsafe.Pointer(&out)}
			if err := r.ownedFn.LaunchKernel(driver.Dim3{X: uint32(p.SMs), Y: 1, Z: 1}, driver.Dim3{X: bwprobe.Threads, Y: 1, Z: 1}, 0, pools[i].stream, args); err != nil {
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
