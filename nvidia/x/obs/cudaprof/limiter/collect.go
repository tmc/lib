package limiter

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

// Metrics are the range profiler metrics Collect asks for by default:
// every metric Diagnose reads. A device that lacks one leaves it out.
var Metrics = []string{
	"gpu__time_duration.sum",
	"dram__bytes.sum",
	"dram__throughput.avg.pct_of_peak_sustained_elapsed",
	l2MissMetric,
	"lts__t_sectors.sum",
	"lts__t_sectors.avg.pct_of_peak_sustained_elapsed",
	"lts__throughput.avg.pct_of_peak_sustained_elapsed",
	"lts__t_sector_hit_rate.pct",
	"l1tex__throughput.avg.pct_of_peak_sustained_active",
	"sm__throughput.avg.pct_of_peak_sustained_elapsed",
	"smsp__issue_active.avg.pct_of_peak_sustained_active",
	"sm__inst_executed.sum",
	"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
	"sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
	"sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active",
	"sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
	occupancyMetric,
	theoreticalMetric,
	smActiveMetric,
	smElapsedMetric,
	loadEffMetric,
	threadsPerInst,
}

// A Kernel is one launch Collect can repeat.
type Kernel struct {
	// Name is the kernel's entry symbol, as PC sampling reports it. Samples
	// of other functions are not counted. Empty counts every sample.
	Name string

	// Launch is the launch geometry, carried into the Input.
	Launch Launch

	// Run enqueues exactly one kernel launch in the current context.
	Run func() error

	// Stream is the stream Run launches on, which Collect times with
	// events recorded on it. Zero is the default stream.
	Stream driver.Stream

	// Prepare, if set, restores the kernel's inputs before each counter
	// replay pass, for a kernel that is not idempotent.
	Prepare func() error
}

// Options tune Collect. The zero value is usable.
type Options struct {
	// Metrics overrides the metrics to collect; nil means Metrics.
	Metrics []string

	// Timed is the number of unprofiled launches timed; default 20.
	Timed int

	// Sampled is the number of launches run under PC sampling; default
	// 10. A negative value skips PC sampling, and leaves the kernel one
	// that no later collection in the process can sample.
	Sampled int

	// Period is the PC sampling period exponent: one sample per 2^Period
	// cycles per SM. Zero picks one from the kernel's measured duration
	// that takes about 2000 samples per launch, between 5 and 20.
	Period uint32

	// KeepPCs keeps the per-instruction samples in Input.PCs.
	KeepPCs bool
}

// Collect measures kernel k on dev and returns the Input Diagnose reads.
// It is [CollectAll] for one kernel.
func Collect(dev *cuda.Device, k Kernel, opt Options) (*Input, error) {
	ins, err := CollectAll(dev, []Kernel{k}, opt)
	if err != nil {
		return nil, err
	}
	return ins[0], nil
}

// CollectAll measures every kernel of ks on dev and returns their Inputs
// in the order of ks. It runs each kernel once under PC sampling, times
// each unprofiled, samples each in a session of its own at its own period,
// and collects each kernel's range counters, over as many replay passes as
// the metrics need; the profilers never overlap. Each Input's Cost reports
// what its steps took. A metric the device does not support is skipped
// and listed in Cost.Skipped.
//
// Only the first step's place is required. That the counters come last is
// a convention: collecting them before the sampling sessions attributes
// the same kernels.
//
// The first launch CollectAll makes of a kernel is a sampled one because
// CUPTI attributes no PC sample to a kernel it first saw run unsampled;
// see the package documentation. If the caller already ran a kernel that
// way, CollectAll returns an error wrapping [ErrUnattributed].
//
// CollectAll needs exclusive use of the device's profilers.
func CollectAll(dev *cuda.Device, ks []Kernel, opt Options) ([]*Input, error) {
	if len(ks) == 0 {
		return nil, errors.New("collect: no kernels")
	}
	if opt.Timed <= 0 {
		opt.Timed = 20
	}
	if opt.Sampled == 0 {
		opt.Sampled = 10
	}
	metrics := opt.Metrics
	if metrics == nil {
		metrics = Metrics
	}
	ins := make([]*Input, len(ks))
	for i, k := range ks {
		if k.Run == nil {
			return nil, fmt.Errorf("collect: kernel %d: nil Run", i)
		}
		in := &Input{Kernel: k.Name, Launch: k.Launch, Metrics: map[string]float64{}, Cost: &Cost{}}
		if in.Kernel == "" {
			in.Kernel = "kernel"
		}
		if err := describe(dev, in); err != nil {
			return nil, fmt.Errorf("collect %s: %w", in.Kernel, err)
		}
		ins[i] = in
	}
	// Every kernel runs sampled before it runs any other way here: the
	// timing below and the range profiler would otherwise be the first to
	// run it with CUPTI attached, and its samples would be lost.
	if opt.Sampled > 0 {
		start := time.Now()
		if err := dev.WithContext(func() error { return introduce(ks) }); err != nil {
			return nil, fmt.Errorf("collect %s: pc sampling: first launches: %w", kernels(ins), err)
		}
		each := float64(time.Since(start).Nanoseconds()) / float64(len(ks))
		for _, in := range ins {
			in.Cost.SamplingWallNs = each
		}
	}
	for i, k := range ks {
		in := ins[i]
		err := dev.WithContext(func() error {
			for range 3 {
				if err := k.Run(); err != nil {
					return err
				}
			}
			ns, err := timeLaunches(k.Run, k.Stream, opt.Timed)
			in.Cost.KernelNs = median(ns)
			return err
		})
		if err != nil {
			return nil, fmt.Errorf("collect %s: time: %w", in.Kernel, err)
		}
	}
	if opt.Sampled > 0 {
		for i, k := range ks {
			p := opt.period(ins[i].Cost.KernelNs, ins[i].Launch.SMs)
			if err := dev.WithContext(func() error { return sample(k, opt, p, ins[i]) }); err != nil {
				return nil, fmt.Errorf("collect %s: pc sampling: %w", ins[i].Kernel, err)
			}
		}
	}
	for i, k := range ks {
		if err := collectCounters(dev, k, metrics, ins[i]); err != nil {
			return nil, fmt.Errorf("collect %s: counters: %w", ins[i].Kernel, err)
		}
	}
	return ins, nil
}

// kernels returns the kernel names of ins, for an error about all of them.
func kernels(ins []*Input) string {
	names := make([]string, len(ins))
	for i, in := range ins {
		names[i] = in.Kernel
	}
	return strings.Join(names, ", ")
}

// period returns the period exponent to sample a launch of ns nanoseconds
// on sms SMs at: o.Period if it is set, otherwise the one that takes about
// 2000 samples in the launch at a 2.5 GHz clock.
func (o Options) period(ns float64, sms int) uint32 {
	if o.Period != 0 {
		return o.Period
	}
	const target, ghz = 2000, 2.5
	cycles := ns * ghz * float64(max(sms, 1))
	p := math.Round(math.Log2(cycles / target))
	return uint32(max(5, min(20, p)))
}

func describe(dev *cuda.Device, in *Input) error {
	name, err := dev.Name()
	if err != nil {
		return err
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return err
	}
	sms, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		return err
	}
	in.Device = name
	in.Arch = fmt.Sprintf("sm_%d%d", major, minor)
	if in.Launch.SMs == 0 {
		in.Launch.SMs = sms
	}
	return nil
}

// timeLaunches times n launches of run on stream with CUDA events, one at a
// time.
func timeLaunches(run func() error, stream driver.Stream, n int) (ns []float64, err error) {
	start, err := driver.NewEvent(driver.EventDefault)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, start.Close()) }()
	end, err := driver.NewEvent(driver.EventDefault)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, end.Close()) }()
	for range n {
		if err := start.Record(stream); err != nil {
			return nil, err
		}
		if err := run(); err != nil {
			return nil, err
		}
		if err := end.Record(stream); err != nil {
			return nil, err
		}
		if err := end.Synchronize(); err != nil {
			return nil, err
		}
		ms, err := start.ElapsedTime(end)
		if err != nil {
			return nil, err
		}
		ns = append(ns, float64(ms)*1e6)
	}
	return ns, nil
}

func median(x []float64) float64 {
	if len(x) == 0 {
		return 0
	}
	s := slices.Clone(x)
	slices.Sort(s)
	if len(s)%2 == 1 {
		return s[len(s)/2]
	}
	return (s[len(s)/2-1] + s[len(s)/2]) / 2
}

const counterBytes = 16 << 20

func collectCounters(dev *cuda.Device, k Kernel, metrics []string, in *Input) (err error) {
	var chip string
	var avail []byte
	err = dev.WithContext(func() error {
		var err error
		if chip, err = cuptix.DeviceChipName(uint32(dev.Ordinal())); err != nil {
			return err
		}
		avail, err = cuptix.RangeCounterAvailability(dev, counterBytes)
		return err
	})
	if err != nil {
		return err
	}
	supported := make([]string, 0, len(metrics))
	for _, m := range metrics {
		p, err := cuptix.NewPlan(chip, avail, []string{m}, counterBytes)
		if p != nil {
			err = errors.Join(err, p.Close())
		}
		if err != nil {
			in.Cost.Skipped = append(in.Cost.Skipped, m)
			continue
		}
		supported = append(supported, m)
	}
	if len(supported) == 0 {
		return fmt.Errorf("no supported metrics on %s", chip)
	}
	plan, err := cuptix.NewPlan(chip, avail, supported, counterBytes)
	if err != nil {
		if plan != nil {
			err = errors.Join(err, plan.Close())
		}
		return err
	}
	defer func() { err = errors.Join(err, plan.Close()) }()
	start := time.Now()
	c, err := plan.CaptureReplay(dev,
		cuptix.Limits{MaxRanges: 1, MaxRangeTreeNodes: 1, MaxCounterBytes: counterBytes, MaxPasses: 64},
		cuptix.CaptureOptions{Mode: cuptix.RangeKernels},
		cuptix.Replay{
			Prepare: func(uint) error {
				if k.Prepare != nil {
					return k.Prepare()
				}
				return nil
			},
			Synchronize: driver.CtxSynchronize,
			Run:         func(uint, *cuptix.RangeScope) error { return k.Run() },
		})
	in.Cost.CountersWallNs = float64(time.Since(start).Nanoseconds())
	if err != nil {
		if c != nil {
			err = errors.Join(err, c.Close())
		}
		return err
	}
	in.Cost.Passes = int(c.Quality.PassesStarted)
	vals, err := plan.Evaluate(c.Image, 0)
	if err = errors.Join(err, c.Close()); err != nil {
		return err
	}
	if len(vals) != len(supported) {
		return fmt.Errorf("evaluated %d values for %d metrics", len(vals), len(supported))
	}
	for i, m := range supported {
		in.Metrics[m] = vals[i]
	}
	return nil
}

type pcKey struct {
	function string
	offset   uint64
}

// A sampler is one PC sampling session on the current context.
type sampler struct {
	session *cuptix.PCSamplingSession
	inv     cuptix.ReasonInventory
}

// startSampler starts PC sampling at period on the current context.
func startSampler(period uint32) (*sampler, error) {
	ctx, err := driver.CtxGetCurrent()
	if err != nil {
		return nil, err
	}
	disable, err := cuptix.Enable(ctx)
	if err != nil {
		if disable != nil {
			err = errors.Join(err, disable())
		}
		return nil, fmt.Errorf("enable: %w", err)
	}
	inv, err := cuptix.StallReasons(ctx, 1<<10)
	if err = errors.Join(err, disable()); err != nil {
		return nil, fmt.Errorf("stall reasons: %w", err)
	}
	const pcs = 512
	cfg := cuptix.PCSamplingConfig{
		Period: period, WorkerSleepMS: 10,
		MaxReasons:   len(inv.Reasons),
		ScratchBytes: 16 << 20, HardwareBytes: 32 << 20, MaxNativeBytes: 64 << 20,
		PCsPerBuffer: pcs, MaxOutputBytes: 8 << 20, MaxReads: 4096,
		MaxNames: 2*pcs + 64, MaxNameBytes: 512, MaxTotalNameBytes: (2*pcs + 64) * 512,
	}
	for _, r := range inv.Reasons {
		cfg.ReasonIDs = append(cfg.ReasonIDs, r.Index)
	}
	session, err := cuptix.StartPCSampling(ctx, cfg)
	if err != nil {
		if session != nil {
			err = errors.Join(err, session.Close())
		}
		return nil, fmt.Errorf("start: %w", err)
	}
	return &sampler{session: session, inv: inv}, nil
}

// introPeriod is the sampling period exponent of the session introduce
// runs: the longest period chooses, since the session keeps no sample.
const introPeriod = 20

// introduce runs each kernel of ks once in one sampling session and
// discards the samples, so that CUPTI has seen each run sampled.
func introduce(ks []Kernel) (err error) {
	s, err := startSampler(introPeriod)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, s.Close()) }()
	for _, k := range ks {
		if _, err := timeLaunches(k.Run, k.Stream, 1); err != nil {
			return err
		}
		if _, err := s.drain(); err != nil {
			return err
		}
	}
	return driver.CtxSynchronize()
}

// drain reads the session's pending batches.
func (s *sampler) drain() ([]cuptix.Batch, error) {
	var bs []cuptix.Batch
	deadline := time.Now().Add(10 * time.Second)
	for {
		b, err := s.session.Read()
		if err != nil {
			return bs, fmt.Errorf("read: %w", err)
		}
		bs = append(bs, b)
		if b.RemainingPCs == 0 || time.Now().After(deadline) {
			return bs, nil
		}
	}
}

// Close ends the session. A session that counted samples and holds no PC
// is an error wrapping [ErrUnattributed].
func (s *sampler) Close() error {
	if s.session == nil {
		return nil
	}
	session := s.session
	s.session = nil
	err := session.Close()
	if errors.Is(err, cuptix.ErrNoUserPCs) {
		err = fmt.Errorf("%w: %w", ErrUnattributed, err)
	}
	return err
}

// sample runs k under PC sampling at period in a session of its own and
// adds its stall counts to in. It must run with the device's context
// current.
func sample(k Kernel, opt Options, period uint32, in *Input) (err error) {
	start := time.Now()
	in.Cost.Period = period
	s, err := startSampler(period)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, s.Close()) }()
	in.Stalls = map[string]uint64{}
	byPC := map[pcKey]map[string]uint64{}
	var samples, attributed uint64
	add := func(bs ...cuptix.Batch) {
		for _, b := range bs {
			samples += b.TotalSamples
			in.Cost.DroppedSamples += b.DroppedSamples
			for _, pc := range b.PCs {
				if k.Name != "" && pc.Name != k.Name {
					continue
				}
				for _, r := range pc.Reasons {
					if r.Samples == 0 {
						continue
					}
					name := s.inv.Lookup(r.Index)
					if name == "" {
						name = fmt.Sprintf("reason_%d", r.Index)
					}
					name = strings.TrimSpace(name)
					in.Stalls[name] += uint64(r.Samples)
					attributed += uint64(r.Samples)
					if opt.KeepPCs {
						key := pcKey{pc.Name, pc.Offset}
						if byPC[key] == nil {
							byPC[key] = map[string]uint64{}
						}
						byPC[key][name] += uint64(r.Samples)
					}
				}
			}
		}
	}
	// Drain after every launch, so a long kernel does not overflow the
	// hardware buffer across launches.
	var ns []float64
	for range opt.Sampled {
		t, err := timeLaunches(k.Run, k.Stream, 1)
		if err != nil {
			return err
		}
		ns = append(ns, t...)
		bs, err := s.drain()
		add(bs...)
		if err != nil {
			return err
		}
	}
	if err := driver.CtxSynchronize(); err != nil {
		return err
	}
	if err := s.session.Stop(); err != nil {
		return fmt.Errorf("stop: %w", err)
	}
	bs, err := s.drain()
	add(bs...)
	if err != nil {
		return err
	}
	session := s.session
	if err := s.Close(); err != nil {
		return fmt.Errorf("close: %w", err)
	}
	if b, ok := session.Final(); ok {
		add(b)
	}
	in.Cost.Samples = samples
	in.Cost.SamplingWallNs += float64(time.Since(start).Nanoseconds())
	for key, stalls := range byPC {
		in.PCs = append(in.PCs, PCSample{Function: key.function, Offset: key.offset, Stalls: stalls})
	}
	slices.SortFunc(in.PCs, func(a, b PCSample) int {
		return cmp.Or(strings.Compare(a.Function, b.Function), cmp.Compare(a.Offset, b.Offset))
	})
	in.Cost.SampledLaunches = opt.Sampled
	in.Cost.SampledKernelNs = median(ns)
	return unattributed(in.Kernel, samples, attributed)
}

// ErrUnattributed reports PC sampling that took samples while a kernel ran
// and attributed none of them to it: the Input would say nothing about the
// kernel. The package documentation says when CUPTI does that.
var ErrUnattributed = errors.New("limiter: no PC sample attributed to the kernel")

// unattributed returns an error wrapping [ErrUnattributed] if samples were
// taken and none attributed to kernel. No samples at all is not an error:
// the kernel may be shorter than a sampling period.
func unattributed(kernel string, samples, attributed uint64) error {
	if samples == 0 || attributed > 0 {
		return nil
	}
	return fmt.Errorf("%w: %s has none of %d samples; either its Name is not the entry symbol CUPTI reports, or it ran unsampled after CUPTI attached", ErrUnattributed, kernel, samples)
}
