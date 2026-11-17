package rank

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

// CountSpills returns the local-memory store (STL) and load (LDL)
// instructions in function fn of dis.
func CountSpills(dis *sass.Disassembly, fn string) (stl, ldl int, err error) {
	f := dis.Function(fn)
	if f == nil {
		return 0, 0, fmt.Errorf("count spills: no function %q in disassembly", fn)
	}
	for _, in := range f.Instructions {
		switch sass.BaseOpcode(in.Opcode) {
		case "STL":
			stl++
		case "LDL":
			ldl++
		}
	}
	return stl, ldl, nil
}

// NVRTCBuilder compiles candidates with NVRTC to a cubin for Target and
// counts spills in the entry function's SASS with nvdisasm. The source is
// [KnobPreamble] for the candidate followed by Source(c), which must define
// an extern "C" kernel named Entry.
type NVRTCBuilder struct {
	Twin         HardwareTwin
	Target       string // physical target such as "sm_121a"; default Twin.Target
	Entry        string
	Source       func(c ScheduleCandidate) (string, error)
	Disassembler sass.Disassembler
}

// Build compiles c and disassembles the result.
func (b NVRTCBuilder) Build(ctx context.Context, c ScheduleCandidate) (TuneVariant, error) {
	if b.Source == nil || b.Entry == "" {
		return TuneVariant{}, errors.New("nvrtc build: Source and Entry are required")
	}
	pre, err := KnobPreamble(b.Twin, c)
	if err != nil {
		return TuneVariant{}, err
	}
	body, err := b.Source(c)
	if err != nil {
		return TuneVariant{}, fmt.Errorf("nvrtc build %s: source: %w", c.Name, err)
	}
	target := b.Target
	if target == "" {
		target = b.Twin.Target
	}
	src := pre + body
	cm, err := nvrtc.CompileContext(ctx, src,
		nvrtc.WithName(c.Name+".cu"),
		nvrtc.WithPhysicalArchTarget(target),
		nvrtc.WithNoCache())
	if err != nil {
		return TuneVariant{}, fmt.Errorf("nvrtc build %s: %w", c.Name, err)
	}
	cubin := cm.CUBIN()
	if len(cubin) == 0 {
		return TuneVariant{}, fmt.Errorf("nvrtc build %s: no cubin for %s", c.Name, target)
	}
	out, err := b.Disassembler.Disassemble(ctx, cubin, sass.Options{})
	if err != nil {
		return TuneVariant{}, fmt.Errorf("nvrtc build %s: disassemble: %w", c.Name, err)
	}
	dis, err := sass.Parse(bytes.NewReader(out.Stdout))
	if err != nil {
		return TuneVariant{}, fmt.Errorf("nvrtc build %s: parse sass: %w", c.Name, err)
	}
	stl, ldl, err := CountSpills(dis, b.Entry)
	if err != nil {
		return TuneVariant{}, fmt.Errorf("nvrtc build %s: %w", c.Name, err)
	}
	return TuneVariant{
		Candidate:   c,
		Source:      hotswap.Source{Code: src, Filename: c.Name + ".cu", Entry: b.Entry},
		PTX:         cm.PTX(),
		Cubin:       cubin,
		SpillStores: stl,
		SpillLoads:  ldl,
	}, nil
}

// CUPTICollector loads a variant's cubin on Device, samples iters launches
// under CUPTI PC sampling, and then times iters launches with CUDA events.
// Run launches the kernel once on the device's primary context, which is
// current when it is called.
//
// It samples before it times because of two things a GB10 did on
// 2026-11-12 under CUPTI 13.5. A module whose first launch on a context
// came with sampling off, after sampling had once been enabled there, was
// never attributed: its sessions counted every sample non-user and
// returned no PC record. Timing first, as this collector used to, left
// seven of eight candidates with an empty histogram; launching every
// module once before the first session did not help. And the launches
// that follow a session ran slow, up to twice as long for about ten
// launches, so the collector discards iters launches between sampling and
// timing. Do not call Execute on a preloaded variant before it is sampled.
//
// Collection follows [cuptipcsampling]: Linux only, an admitted CUPTI
// version, exclusive use of PC sampling, and profiling permitted for the
// user. Callers must call [driver.ProfilerStop] before the process exits.
//
// CUPTICollector is a [Preloader]: a preloaded variant's module stays
// loaded and is reused by SampleKernel and Execute; any other variant is
// loaded for the call and unloaded after it. Load every variant to be
// sampled before the first SampleKernel on the device's context; see
// [Daemon.Step].
type CUPTICollector struct {
	Device *cuda.Device
	Run    func(fn driver.Function, c ScheduleCandidate) error
	Period uint32    // PC sampling period exponent, 5 to 31; default 12
	Ranges []PCRange // default PC attribution ranges for SampleKernelAttributed

	mu     sync.Mutex
	loaded map[string]loadedModule // by candidate name
}

type loadedModule struct {
	cubin []byte
	mod   driver.Module
}

// Preload implements [Preloader]. It loads every variant's cubin on Device
// and returns a function that unloads them.
func (col *CUPTICollector) Preload(ctx context.Context, vs []TuneVariant) (release func() error, err error) {
	if col.Device == nil {
		return nil, errors.New("cupti collector: Device is required")
	}
	var mods []driver.Module
	var names []string
	unload := func() error {
		col.mu.Lock()
		for _, name := range names {
			delete(col.loaded, name)
		}
		col.mu.Unlock()
		return col.Device.WithContext(func() error {
			var errs []error
			for _, m := range mods {
				errs = append(errs, m.Close())
			}
			return errors.Join(errs...)
		})
	}
	err = col.Device.WithContext(func() error {
		for _, v := range vs {
			m, err := driver.ModuleLoadData(v.Cubin)
			if err != nil {
				return fmt.Errorf("preload %s: %w", v.Candidate.Name, err)
			}
			mods = append(mods, m)
		}
		return nil
	})
	if err != nil {
		return nil, errors.Join(err, unload())
	}
	col.mu.Lock()
	defer col.mu.Unlock()
	if col.loaded == nil {
		col.loaded = make(map[string]loadedModule)
	}
	for i, v := range vs {
		col.loaded[v.Candidate.Name] = loadedModule{cubin: v.Cubin, mod: mods[i]}
		names = append(names, v.Candidate.Name)
	}
	return unload, nil
}

// Execute loads v and launches it once, synchronously.
func (col *CUPTICollector) Execute(ctx context.Context, v TuneVariant) error {
	return col.withFunction(v, func(fn driver.Function) error {
		if err := col.Run(fn, v.Candidate); err != nil {
			return err
		}
		return driver.CtxSynchronize()
	})
}

func (col *CUPTICollector) withFunction(v TuneVariant, f func(driver.Function) error) error {
	if col.Device == nil || col.Run == nil {
		return errors.New("cupti collector: Device and Run are required")
	}
	col.mu.Lock()
	pre, ok := col.loaded[v.Candidate.Name]
	col.mu.Unlock()
	return col.Device.WithContext(func() (err error) {
		mod := pre.mod
		if !ok || !bytes.Equal(pre.cubin, v.Cubin) {
			mod, err = driver.ModuleLoadData(v.Cubin)
			if err != nil {
				return fmt.Errorf("load %s: %w", v.Candidate.Name, err)
			}
			defer func() { err = errors.Join(err, mod.Close()) }()
		}
		fn, err := mod.Function(v.Source.Entry)
		if err != nil {
			return fmt.Errorf("function %s: %w", v.Source.Entry, err)
		}
		return f(fn)
	})
}

// SampleKernel implements [LiveCollector].
func (col *CUPTICollector) SampleKernel(ctx context.Context, v TuneVariant, iters int) (ProfileObservation, StallHistogram, error) {
	obs, hist, _, err := col.sample(ctx, v, iters)
	return obs, hist, err
}

// SampleKernelAttributed times and samples v over iters launches like
// [CUPTICollector.SampleKernel] and attributes the collected per-PC stall
// histograms across ranges (falling back to col.Ranges when ranges is empty)
// using [AttributionMap].
func (col *CUPTICollector) SampleKernelAttributed(ctx context.Context, v TuneVariant, iters int, ranges []PCRange) (ProfileObservation, StallHistogram, map[string]StallHistogram, error) {
	if len(ranges) == 0 {
		ranges = col.Ranges
	}
	if _, err := AttributionMap(ranges, nil); err != nil {
		return ProfileObservation{}, StallHistogram{}, nil, fmt.Errorf("cupti collector %s: %w", v.Candidate.Name, err)
	}
	obs, hist, pcs, err := col.sample(ctx, v, iters)
	if err != nil {
		return ProfileObservation{}, StallHistogram{}, nil, err
	}
	regions, err := AttributionMap(ranges, pcs)
	if err != nil {
		return ProfileObservation{}, StallHistogram{}, nil, fmt.Errorf("cupti collector %s: %w", v.Candidate.Name, err)
	}
	return obs, hist, regions, nil
}

// sample runs iters launches of v under PC sampling, iters more that it
// discards, and then times iters. The order is what the GB10 required on
// 2026-11-12; see [CUPTICollector].
func (col *CUPTICollector) sample(ctx context.Context, v TuneVariant, iters int) (obs ProfileObservation, hist StallHistogram, pcs map[uint64]StallHistogram, err error) {
	err = col.withFunction(v, func(fn driver.Function) error {
		regs, err := fn.Attribute(driver.FuncAttributeNumRegs)
		if err != nil {
			return err
		}
		obs.Metrics.RegisterCount = int(regs)
		if hist, pcs, obs.Sampling, err = col.samplePCs(ctx, fn, v, iters); err != nil {
			return err
		}
		for range max(iters, 1) {
			if err := col.Run(fn, v.Candidate); err != nil {
				return err
			}
		}
		obs.MedianUS, obs.SamplesUS, err = col.time(fn, v.Candidate, iters)
		return err
	})
	if err != nil {
		return ProfileObservation{}, StallHistogram{}, nil, fmt.Errorf("cupti collector %s: %w", v.Candidate.Name, err)
	}
	return obs, hist, pcs, nil
}

func (col *CUPTICollector) time(fn driver.Function, c ScheduleCandidate, iters int) (us float64, each []float64, err error) {
	start, err := driver.NewEvent(driver.EventDefault)
	if err != nil {
		return 0, nil, err
	}
	defer func() { err = errors.Join(err, start.Close()) }()
	end, err := driver.NewEvent(driver.EventDefault)
	if err != nil {
		return 0, nil, err
	}
	defer func() { err = errors.Join(err, end.Close()) }()
	ts := make([]float64, 0, iters)
	for range max(iters, 1) {
		if err := start.Record(0); err != nil {
			return 0, nil, err
		}
		if err := col.Run(fn, c); err != nil {
			return 0, nil, err
		}
		if err := end.Record(0); err != nil {
			return 0, nil, err
		}
		if err := end.Synchronize(); err != nil {
			return 0, nil, err
		}
		ms, err := start.ElapsedTime(end)
		if err != nil {
			return 0, nil, err
		}
		ts = append(ts, float64(ms)*1000)
	}
	each = slices.Clone(ts)
	slices.Sort(ts)
	return ts[len(ts)/2], each, nil
}

// samplePCs runs iters launches under PC sampling and returns both the summed
// kernel-total histogram and the per-PC offset histograms for the entry function.
func (col *CUPTICollector) samplePCs(ctx context.Context, fn driver.Function, v TuneVariant, iters int) (h StallHistogram, pcs map[uint64]StallHistogram, n SamplingCounts, err error) {
	cuCtx, err := driver.CtxGetCurrent()
	if err != nil {
		return h, nil, n, err
	}
	disable, err := cuptix.Enable(cuCtx)
	if err != nil {
		if disable != nil {
			err = errors.Join(err, disable())
		}
		return h, nil, n, fmt.Errorf("enable pc sampling: %w", err)
	}
	inv, err := cuptix.StallReasons(cuCtx, 1<<10)
	if err = errors.Join(err, disable()); err != nil {
		return h, nil, n, fmt.Errorf("stall reasons: %w", err)
	}
	period := col.Period
	if period == 0 {
		period = 12
	}
	cfg := cuptix.PCSamplingConfig{
		Period: period, WorkerSleepMS: 10,
		MaxReasons:   len(inv.Reasons),
		ScratchBytes: 8 << 20, HardwareBytes: 8 << 20, MaxNativeBytes: 64 << 20,
		PCsPerBuffer: 512, MaxOutputBytes: 8 << 20, MaxReads: 256,
		MaxNames: 2*512 + 64, MaxNameBytes: 256, MaxTotalNameBytes: (2*512 + 64) * 256,
	}
	for _, r := range inv.Reasons {
		cfg.ReasonIDs = append(cfg.ReasonIDs, r.Index)
	}
	session, err := cuptix.StartPCSampling(cuCtx, cfg)
	if err != nil {
		if session != nil {
			err = errors.Join(err, session.Close())
		}
		return h, nil, n, fmt.Errorf("start pc sampling: %w", err)
	}
	closed := false
	defer func() {
		if !closed {
			err = errors.Join(err, session.Close())
		}
	}()
	for range max(iters, 1) {
		if err := ctx.Err(); err != nil {
			return h, nil, n, err
		}
		if err := col.Run(fn, v.Candidate); err != nil {
			return h, nil, n, err
		}
	}
	if err := driver.CtxSynchronize(); err != nil {
		return h, nil, n, err
	}
	if err := session.Stop(); err != nil {
		return h, nil, n, fmt.Errorf("stop pc sampling: %w", err)
	}
	pcs = make(map[uint64]StallHistogram)
	add := func(b cuptix.Batch) {
		n.Total += b.TotalSamples
		n.NonUser += b.NonUserSamples
		n.Dropped += b.DroppedSamples
		n.Records += len(b.PCs)
		for _, pc := range b.PCs {
			switch pc.Name {
			case v.Source.Entry:
				n.Entry++
			case "":
				n.Unnamed++
			default:
				n.Other++
			}
		}
		for pc, x := range HistogramsFromBatch(b, inv, v.Source.Entry) {
			h = h.Add(x)
			pcs[pc] = pcs[pc].Add(x)
		}
	}
	deadline := time.Now().Add(10 * time.Second)
	for {
		b, err := session.Read()
		if err != nil {
			return h, nil, n, fmt.Errorf("read pc samples: %w", err)
		}
		add(b)
		if b.RemainingPCs == 0 || time.Now().After(deadline) {
			break
		}
	}
	// The final buffer is available only after Close disables sampling.
	closed = true
	if err := session.Close(); err != nil {
		return h, nil, n, fmt.Errorf("close pc sampling: %w", err)
	}
	if b, ok := session.Final(); ok {
		add(b)
	}
	return h, pcs, n, nil
}
