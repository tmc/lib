package bwprobe_test

import (
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"fmt"
	"math/rand/v2"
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
	"github.com/tmc/lib/nvidia/x/cudagreen"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprobe/bwprobe"
)

// Environment of the check test, beside processesEnv, windowEnv, unitsEnv
// and commitEnv.
const (
	checkEnv = "BWPROBE_CHECK_OUT" // new directory for facts.json, samples.jsonl, check.json
	longEnv  = "BWPROBE_LONG_MS"   // window of the timer arms, default 400
)

// prereg is the preregistration, embedded so that the test binary carries
// it to the device host.
//
//go:embed testdata/check-prereg.txt
var prereg []byte

const (
	preregAt = "nvidia/x/cudaprobe/bwprobe/testdata/check-prereg.txt"
	aaArm    = "place/constant/0,1"
	aaOf     = "fill/constant/0,1"
)

// TestCheck runs the check arms of [bwprobe.CheckPlan] on a CUDA device,
// each process a child as in TestDevice, and reduces them into a check
// record.
func TestCheck(t *testing.T) {
	dir := os.Getenv(checkEnv)
	if dir == "" || os.Getenv(childEnv) != "" {
		t.Skipf("set %s to a new directory to run the check arms on a CUDA device", checkEnv)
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
	t.Logf("%s, %d SMs, CUDA driver %d, NVRTC %s; %d groups of %d; units of %d SMs: %d",
		f.Device, f.SMs, f.CUDADriver, f.NVRTC, f.Groups, f.Granule, unit, units)
	arms, err := bwprobe.CheckPlan(unit, units, long)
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
		if clog, err := child(t, dir, job{Mode: "check", Dir: dir, Out: out, Process: p, WindowNS: window, Facts: f, Arms: arms}); err != nil {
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

	c := bwprobe.Check{
		Version: bwprobe.CheckVersion, Scope: bwprobe.Scope,
		Device: bwprobe.Device{Name: f.Device, ComputeCapability: f.Compute, SMs: f.SMs, L2Bytes: f.L2Bytes},
		Conditions: bwprobe.Conditions{CUDADriver: f.CUDADriver, KernelDriver: f.KernelDriver, NVRTC: f.NVRTC,
			Platform: runtime.GOOS + "/" + runtime.GOARCH, Processes: processes, Reps: 2,
			LeadNS: leadNS, WindowNS: int64(window), OtherComputeProcesses: others},
		Green: bwprobe.Green{Granule: f.Granule, Groups: f.Groups, Unit: unit, IgnoreCoscheduling: f.IgnoreCoscheduling,
			Pools: fmt.Sprintf("the device's SMs are split once into all %d groups of %d SMs that cuDevSmResourceSplitByCount returns (flag ignore SM coscheduling); "+
				"unit u is groups [u*%d, (u+1)*%d) in the driver's order, and a pool's green context combines the groups of its units; "+
				"sms_seen records which SMs each launch ran on", f.Groups, f.Granule, unit/f.Granule, unit/f.Granule)},
		Preregistered:   fmt.Sprintf("%x", sha256.Sum256(prereg)),
		PreregisteredAt: preregAt,
		Method: fmt.Sprintf("every arm is the DRAM copy alone in one green context, run twice in each fresh process in mirrored order; "+
			"one block of %d threads per SM of the pool; the window opens %d ns after the first block starts and lasts %d ns, or the arm's own window; "+
			"constant buffers hold the word 1 (cuMemsetD32), as in the first record; random buffers hold words of a PCG generator with fixed seeds, "+
			"written from the host before any timing, so that the CUBIN is the first record's; "+
			"host time is the wall clock from just before the launch to the return of the stream's synchronize; device time is %%globaltimer from the first block's start to the last block's end; "+
			"the timer ratio is device time over host time, a process's mean, its median over processes; "+
			"a run is discarded and retried up to %d times as in the first record; the A/A control is %s over %s, the same configuration",
			bwprobe.Threads, leadNS, window, maxTries, aaArm, aaOf),
		Supersedes: []string{},
		NotMeasured: []string{
			"data patterns other than one constant word and uniform random words",
			"random fill written on the device",
			"pools that combine groups in an order other than the driver's",
			"any other device",
		},
		Deviations: []string{},
		Provenance: bwprobe.Provenance{Commit: os.Getenv(commitEnv), Date: date, Raw: "samples.jsonl",
			RawSHA256: fmt.Sprintf("%x", sha256.Sum256(raw)), SourceSHA256: bwprobe.SourceSHA256()},
	}
	for _, x := range all {
		if x.CubinSHA256 != "" {
			c.Provenance.CubinSHA256 = x.CubinSHA256
			break
		}
	}
	c.Rows, c.AA = bwprobe.ReduceCheck(all, aaArm, aaOf)
	t.Logf("%d samples in all, %d discarded; other compute processes: %d", len(all), countDiscards(all), others)
	var b strings.Builder
	for _, row := range c.Rows {
		fmt.Fprintf(&b, "%-28s %2d SMs: %.1f [%.1f, %.1f] bytes/ns (n %d, %d discarded)", row.Arm, row.SMs,
			row.Rate.Median/1e9, row.Rate.Min/1e9, row.Rate.Max/1e9, row.N, row.Discards)
		if r := row.TimerRatio; r != nil {
			fmt.Fprintf(&b, "; device/host %.5f [%.5f, %.5f]", r.Median, r.Min, r.Max)
		}
		fmt.Fprintf(&b, "; SMs %v\n", row.SMsSeen)
	}
	fmt.Fprintf(&b, "A/A %s over %s: %.4f [%.4f, %.4f], n %d\n", c.AA.Arm, c.AA.Of, c.AA.Ratio.Median, c.AA.Ratio.Min, c.AA.Ratio.Max, c.AA.N)
	t.Logf("median [min, max] over processes:\n%s", b.String())
	enc, err := c.Encode()
	if err != nil {
		data, _ := json.MarshalIndent(c, "", "\t")
		os.WriteFile(filepath.Join(dir, "check.invalid.json"), data, 0o644)
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "check.json"), enc, 0o644); err != nil {
		t.Fatal(err)
	}
}

// A pool is the green context of one check pool.
type pool struct {
	ctx     driver.GreenCtx
	stream  driver.Stream
	allowed []int // SMs the partition probe saw
}

// checkRig holds what every check run of a child needs.
type checkRig struct {
	*rig
	random [2]cudamem.Slice[uint32]
	pools  map[string]*pool // by fmt.Sprint of the units
}

func runCheck(t *testing.T, dev *cuda.Device, j job) {
	f := j.Facts
	r := &checkRig{rig: &rig{t: t, dev: dev, job: j, sms: f.SMs, zero: make([]uint64, f.SMs*bwprobe.OutWords)},
		pools: make(map[string]*pool)}
	r.module()
	r.dram = make([][2]cudamem.Slice[uint32], 1)
	for k := range 2 {
		r.dram[0][k] = filled(r.rig, dramBytes(f)/4)
		r.random[k] = alloc[uint32](r.rig, int(dramBytes(f)/4))
		rng := rand.New(rand.NewPCG(uint64(k)+1, 0x62770c4ec4))
		words := make([]uint32, dramBytes(f)/4)
		for i := range words {
			words[i] = rng.Uint32()
		}
		if err := dev.WithContext(func() error { return r.random[k].CopyFromHost(words) }); err != nil {
			t.Fatal(err)
		}
	}
	r.out = []cudamem.Slice[uint64]{alloc[uint64](r.rig, len(r.zero))}
	r.ctl = alloc[uint64](r.rig, 1)
	r.openPools()
	var err error
	if r.log, err = bwprobe.Create(j.Out); err != nil {
		t.Fatal(err)
	}
	defer r.log.Close()

	// One untimed run of each pool warms the kernel, the buffers and the
	// green contexts.
	warm := make(map[string]bool)
	for _, a := range j.Arms {
		if k := fmt.Sprint(a.Pool, a.Fill); !warm[k] {
			warm[k] = true
			r.check(a)
		}
	}
	for i, a := range bwprobe.Order(j.Arms, j.Process) {
		for try := range maxTries {
			x := r.check(a)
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

// openPools opens a green context for each pool the arms name.
func (r *checkRig) openPools() {
	groups := splitGroups(r.rig)
	per := r.job.Arms[0].Parts[0].SMs / len(r.job.Arms[0].Pool) / r.job.Facts.Granule // groups per unit
	for _, a := range r.job.Arms {
		if key := fmt.Sprint(a.Pool); r.pools[key] == nil {
			r.pools[key] = openPool(r.rig, groups, per, a.Pool, a.Parts[0].SMs)
		}
	}
}

// splitGroups splits the device's SMs once into all the groups the facts
// name, with the facts' flags, and checks their sizes.
func splitGroups(r *rig) []driver.DevResource {
	f := r.job.Facts
	var groups []driver.DevResource
	err := r.dev.WithContext(func() error {
		root, err := r.dev.Raw().DevResource(driver.DevResourceTypeSm)
		if err != nil {
			return fmt.Errorf("device sm resource: %w", err)
		}
		flags := driver.DevsmresourcesplitbycountFlags(0)
		if f.IgnoreCoscheduling {
			flags = driver.DevSmResourceSplitIgnoreSmCoscheduling
		}
		n := uint32(f.Groups)
		groups = make([]driver.DevResource, n)
		if err := driver.DevSmResourceSplitByCount(&groups[0], &n, &root, nil, flags, uint32(f.Granule)); err != nil {
			return fmt.Errorf("split into groups of %d: %w", f.Granule, err)
		}
		if int(n) != f.Groups {
			return fmt.Errorf("split made %d groups, facts say %d", n, f.Groups)
		}
		for i, g := range groups {
			if c := int(g.Sm().SmCount); c != f.Granule {
				return fmt.Errorf("group %d holds %d SMs, want %d", i, c, f.Granule)
			}
		}
		return nil
	})
	if err != nil {
		r.t.Fatal(err)
	}
	return groups
}

// openPool opens a green context of sms SMs from the groups of the given
// units, per groups to a unit, and keeps the SMs the partition probe
// saw it run on.
func openPool(r *rig, groups []driver.DevResource, per int, units []int, sms int) *pool {
	var res []driver.DevResource
	for _, u := range units {
		res = append(res, groups[u*per:(u+1)*per]...)
	}
	p := new(pool)
	err := r.dev.WithContext(func() error {
		desc, err := driver.DevResourceGenerateDesc(&res[0], uint32(len(res)))
		if err != nil {
			return fmt.Errorf("descriptor of %d groups: %w", len(res), err)
		}
		if p.ctx, err = driver.NewGreenCtx(desc, r.dev.Raw(), driver.GreenCtxDefaultStream); err != nil {
			return fmt.Errorf("green context: %w", err)
		}
		got, err := p.ctx.DevResource(driver.DevResourceTypeSm)
		if err != nil {
			return err
		}
		if c := int(got.Sm().SmCount); c != sms {
			return fmt.Errorf("green context holds %d SMs, want %d", c, sms)
		}
		if p.stream, err = p.ctx.StreamCreate(driver.StreamNonBlocking, 0); err != nil {
			return fmt.Errorf("stream: %w", err)
		}
		ctx, err := driver.CtxFromGreenCtx(p.ctx)
		if err != nil {
			return err
		}
		probe, err := cudagreen.NewSMProbe(ctx, 4*r.job.Facts.SMs)
		if err != nil {
			return err
		}
		defer probe.Close()
		if err := probe.Launch(p.stream); err != nil {
			return err
		}
		smids, err := probe.Read()
		if err != nil {
			return err
		}
		s, err := cudagreen.CheckSMSpread(smids, sms)
		if err != nil {
			return err
		}
		for _, sm := range s.SMs {
			p.allowed = append(p.allowed, int(sm))
		}
		return nil
	})
	if err != nil {
		r.t.Fatalf("pool %v: %v", units, err)
	}
	r.t.Cleanup(func() {
		r.dev.WithContext(func() error {
			p.stream.Close()
			return p.ctx.Close()
		})
	})
	r.t.Logf("pool %v: SMs %v", units, p.allowed)
	return p
}

// check runs check arm a once and returns its sample.
func (r *checkRig) check(a bwprobe.Arm) bwprobe.Sample {
	r.t.Helper()
	f := r.job.Facts
	window := r.job.WindowNS
	if a.WindowNS != 0 {
		window = a.WindowNS
	}
	x := bwprobe.Sample{Probe: "bw", Arm: a.Name, Kind: a.Kind, WindowNS: window, Fill: a.Fill, Pool: a.Pool, CubinSHA256: r.sha,
		Driver: fmt.Sprintf("cuda %d; kernel module %s", f.CUDADriver, f.KernelDriver), Toolkit: "nvrtc " + f.NVRTC}
	bufs := r.dram[0]
	switch a.Fill {
	case bwprobe.FillConstant:
	case bwprobe.FillRandom:
		bufs = r.random
	default:
		r.t.Fatalf("%s: unknown fill %q", a.Name, a.Fill)
	}
	p := r.pools[fmt.Sprint(a.Pool)]
	part := a.Parts[0]
	words := make([]uint64, part.SMs*bwprobe.OutWords)
	err := r.dev.WithContext(func() error {
		if err := r.ctl.CopyFromHost([]uint64{0}); err != nil {
			return err
		}
		if err := r.out[0].CopyFromHost(r.zero); err != nil {
			return err
		}
		src, dst, chunks := bufs[0].Ptr(), bufs[1].Ptr(), uint64(dramBytes(f)/bwprobe.ChunkBytes)
		ctl, lead, out := r.ctl.Ptr(), uint64(leadNS), r.out[0].Ptr()
		args := []unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&chunks),
			unsafe.Pointer(&ctl), unsafe.Pointer(&lead), unsafe.Pointer(&window), unsafe.Pointer(&out)}
		start := time.Now()
		if err := r.copyFn.LaunchKernel(driver.Dim3{X: uint32(part.SMs), Y: 1, Z: 1}, driver.Dim3{X: bwprobe.Threads, Y: 1, Z: 1}, 0, p.stream, args); err != nil {
			return fmt.Errorf("launch %s: %w", a.Name, err)
		}
		if err := p.stream.Synchronize(); err != nil {
			return err
		}
		x.HostNS = time.Since(start).Nanoseconds()
		got := make([]uint64, len(r.zero))
		if err := r.out[0].CopyToHost(got); err != nil {
			return err
		}
		copy(words, got)
		return nil
	})
	if err != nil {
		r.t.Fatal(err)
	}
	l, why := bwprobe.Decode(words, window)
	per, unit := bwprobe.PerUnit(part.Work)
	x.Parts = []bwprobe.Measured{{Part: part, Rate: l.Rate(per), Unit: unit, SMsSeen: l.SMs, Chunks: l.Units, SpanNS: l.Span()}}
	if why == "" && len(l.SMs) != part.SMs {
		why = bwprobe.DiscardPlacement
	}
	for _, sm := range l.SMs {
		if why == "" && !slices.Contains(p.allowed, sm) {
			why = bwprobe.DiscardPlacement
		}
	}
	x.Discard = why
	if why != "" {
		x.Parts[0].Rate = 0
		return x
	}
	x.DeviceNS = l.Last - l.First
	x.Overlap = bwprobe.Overlap(window, l)
	return x
}
