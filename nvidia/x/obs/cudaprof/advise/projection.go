package advise

import (
	"errors"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const EvidenceModeled EvidenceLevel = "modeled"

// A Projection models a capture's step on another device.
//
// The model scales compute kernels of at least [ShortKernelNanos] by the
// ratio of the devices' memory bandwidths. It carries over shorter kernels,
// exposed transfers and communication, and measured device idle. Launch
// latency, bandwidth utilization, and scheduling can change on the target.
type Projection struct {
	Target        string `json:"target"`  // PTX target, such as "sm_103a"
	Product       string `json:"product"` // the target product, such as "GB300"
	SourceProduct string `json:"source_product"`

	// SourceDeviceProvenance is empty when SourceProduct came from the
	// capture's own device records, and "explicit -device override" when
	// supplied by caller override.
	SourceDeviceProvenance string `json:"source_device_provenance,omitempty"`

	SourceGBps float64 `json:"source_gbps"`
	TargetGBps float64 `json:"target_gbps"`

	// BandwidthSource says where the two bandwidths came from; datasheet
	// figures are cudadevicetable Unverified values.
	BandwidthSource string `json:"bandwidth_source"`

	Launches     int   `json:"launches"`
	SpanNanos    int64 `json:"span_nanos"`
	ComputeNanos int64 `json:"compute_nanos"`
	CommNanos    int64 `json:"comm_nanos"`
	IdleNanos    int64 `json:"idle_nanos"`
	// TransferNanos is the union of copies and fills outside compute. A
	// transfer overlapping communication is charged to transfers first.
	TransferNanos int64 `json:"transfer_nanos,omitempty"`

	// ShortKernels counts the compute kernels shorter than
	// [ShortKernelNanos], ShortNanos their device time, and SingleCTA how
	// many of them ran a single thread block.
	ShortKernels int   `json:"short_kernels"`
	ShortNanos   int64 `json:"short_nanos"`
	SingleCTA    int   `json:"single_cta"`

	// FloorNanos is the time of the compute kernels that scale, scaled to
	// the target, and ProjectedNanos the step the model projects: floor +
	// short kernels + exposed transfers and communication + idle.
	FloorNanos     int64 `json:"floor_nanos"`
	ProjectedNanos int64 `json:"projected_nanos"`

	// MeanGapNanos is the idle per launch, and MeanKernelNanos the mean
	// compute kernel on the target.
	MeanGapNanos    int64 `json:"mean_gap_nanos"`
	MeanKernelNanos int64 `json:"mean_kernel_nanos"`

	// Remedy is "none", "pdl" or "persistent"; see [Report.ProjectTo].
	Remedy string `json:"remedy"`
}

// ShortKernelNanos is the duration below which [Report.ProjectTo] treats a
// kernel as latency-bound: it keeps its duration on a faster device. It is
// the threshold cmd/nsysgaps uses.
const ShortKernelNanos = 10_000

// ProjectOptions configures optional inputs to [Report.ProjectToWithOptions].
type ProjectOptions struct {
	// DeviceOverride supplies an explicit source device product name (such as
	// "NVIDIA GB300 Max-Q" or "gb300") as a fallback/override when the capture
	// records none or when the caller explicitly overrides it.
	DeviceOverride string
}

// ProjectTo models cap's step on target, a PTX target or product name that
// cudadevicetable.LookupProfile accepts, records the [Projection] in
// r.Target and adds a finding stating it.
//
// The finding uses the mean projected kernel duration and the mean device
// idle per launch interval to suggest a follow-up experiment. Programmatic
// dependent launch needs an eligible edge and a matched hardware capture.
//
// When the short kernels are a material share of the projected step, a
// second finding says so: PDL hides a short kernel's launch latency, not its
// run time, so only fusing it into a neighbor removes that time.
func (r *Report) ProjectTo(cap *obsprofcore.Capture, target string) error {
	return r.ProjectToWithOptions(cap, target, ProjectOptions{DeviceOverride: r.DeviceOverride})
}

// ProjectToWithOptions is like [Report.ProjectTo] with optional explicit
// source device override. Capture device records are always consulted first
// when opts.DeviceOverride is empty; when set, the override is validated and
// recorded with "explicit -device override" provenance.
func (r *Report) ProjectToWithOptions(cap *obsprofcore.Capture, target string, opts ProjectOptions) error {
	tp, err := devicetable.LookupProfile(target)
	if err != nil {
		return fmt.Errorf("project: %w", err)
	}
	// Always read the capture's own device records first.
	sp, ok := sourceProfile(cap)
	overrideName := strings.TrimSpace(opts.DeviceOverride)
	var fromOverride bool
	if overrideName != "" {
		ov, err := resolveDeviceOverride(overrideName)
		if err != nil {
			return fmt.Errorf("project: %w", err)
		}
		sp = ov
		ok = true
		fromOverride = true
	}
	if !ok {
		return errors.New("project: the capture names no device with a known memory bandwidth; record the device in capture-provenance.json or pass -device <product>")
	}
	if sp.MemoryGBps.Value <= 0 {
		if fromOverride {
			return fmt.Errorf("project: no memory bandwidth for -device %q (%s)", overrideName, sp.Product)
		}
		return fmt.Errorf("project: no memory bandwidth for capture device %q", sp.Product)
	}
	if tp.MemoryGBps.Value <= 0 {
		if note := tp.MemoryGBps.Note; note != "" {
			return fmt.Errorf("project: no memory bandwidth for target %q: %s", target, note)
		}
		return fmt.Errorf("project: no memory bandwidth for target %q", target)
	}
	streams, _ := timeline.Events(cap)
	var compute, long, short, comm, transfers []interval
	var kernelCount int64
	bwSource := fmt.Sprintf("%s %s (%s); %s %s (%s)",
		sp.Product, sp.MemoryGBps.Source, sp.MemoryGBps.Note, tp.Product, tp.MemoryGBps.Source, tp.MemoryGBps.Note)
	var sourceProvenance string
	if fromOverride {
		sourceProvenance = deviceOverrideProvenance
		bwSource = fmt.Sprintf("%s %s (%s; %s); %s %s (%s)",
			sp.Product, sp.MemoryGBps.Source, sp.MemoryGBps.Note, deviceOverrideProvenance, tp.Product, tp.MemoryGBps.Source, tp.MemoryGBps.Note)
	}
	p := &Projection{
		Target:                 tp.Target,
		Product:                tp.Product,
		SourceProduct:          sp.Product,
		SourceDeviceProvenance: sourceProvenance,
		SourceGBps:             float64(sp.MemoryGBps.Value),
		TargetGBps:             float64(tp.MemoryGBps.Value),
		BandwidthSource:        bwSource,
	}
	for _, evs := range streams {
		for _, ev := range evs {
			if ev.End <= ev.Start {
				continue
			}
			iv := interval{ev.Start, ev.End}
			switch strings.ToLower(ev.Subtype) {
			case "kernel":
				kernelCount++
				if commKind(ev) != "" {
					comm = append(comm, iv)
					continue
				}
				p.Launches++
				compute = append(compute, iv)
				if ev.End-ev.Start >= ShortKernelNanos {
					long = append(long, iv)
					continue
				}
				short = append(short, iv)
				p.ShortKernels++
				if ev.Grid == [3]int{1, 1, 1} {
					p.SingleCTA++
				}
			case "memcpy", "memset":
				if commKind(ev) != "" {
					comm = append(comm, iv)
				} else {
					transfers = append(transfers, iv)
				}
			}
		}
	}
	if kernelCount == 0 {
		return errors.New("project: the capture holds no timed kernels")
	}

	compute = union(compute)
	transfers = union(transfers)
	comm = union(comm)
	p.CommNanos = int64(total(comm))
	for _, iv := range transfers {
		p.TransferNanos += int64(uncovered(iv, compute))
	}
	covered := union(append(compute, transfers...))
	var exposedComm int64
	for _, iv := range comm {
		exposedComm += int64(uncovered(iv, covered))
	}
	busy := union(append(covered, comm...))
	p.SpanNanos = int64(busy[len(busy)-1].end - busy[0].start)
	p.IdleNanos = p.SpanNanos - int64(total(busy))
	p.ShortNanos = int64(total(union(short)))
	longNanos := int64(total(union(long)))
	p.ComputeNanos = longNanos + p.ShortNanos
	p.FloorNanos = int64(float64(longNanos) * p.SourceGBps / p.TargetGBps)
	p.ProjectedNanos = p.FloorNanos + p.ShortNanos + p.TransferNanos + exposedComm + p.IdleNanos
	if kernelCount > 1 {
		p.MeanGapNanos = p.IdleNanos / (kernelCount - 1)
	}
	if p.Launches > 0 {
		p.MeanKernelNanos = (p.FloorNanos + p.ShortNanos) / int64(p.Launches)
	}
	switch {
	case p.Launches < 2 || p.IdleNanos == 0 || p.ProjectedNanos == 0 || float64(p.IdleNanos)/float64(p.ProjectedNanos) < 0.05:
		p.Remedy = "none"
	case p.MeanKernelNanos >= p.MeanGapNanos:
		p.Remedy = "pdl"
	default:
		p.Remedy = "persistent"
	}
	r.Target = p

	share := func(n int64) float64 {
		if p.ProjectedNanos == 0 {
			return 0
		}
		return float64(n) / float64(p.ProjectedNanos) * 100
	}
	idleShare := share(p.IdleNanos)
	sourceLabel := p.SourceProduct
	if fromOverride {
		sourceLabel += " (" + deviceOverrideProvenance + ")"
	}
	finding := fmt.Sprintf("Projected onto %s (%s): compute %.3f ms on %s scales to a %.3f ms bandwidth floor at %.0f/%.0f GB/s; with this capture's %.3f ms of device idle (%d compute launches, %.2f us of idle per launch interval)",
		p.Product, p.Target, float64(longNanos)/1e6, sourceLabel, float64(p.FloorNanos)/1e6, p.TargetGBps, p.SourceGBps,
		float64(p.IdleNanos)/1e6, p.Launches, float64(p.MeanGapNanos)/1e3)
	if p.ShortNanos > 0 {
		finding += fmt.Sprintf(", %.3f ms of kernels under %d us carried over unscaled", float64(p.ShortNanos)/1e6, ShortKernelNanos/1000)
	}
	if p.TransferNanos > 0 {
		finding += fmt.Sprintf(", %.3f ms of exposed device copies and fills carried over unscaled", float64(p.TransferNanos)/1e6)
	}
	if exposedComm > 0 {
		finding += fmt.Sprintf(", and %.3f ms of exposed communication carried over unscaled", float64(exposedComm)/1e6)
	}
	finding += fmt.Sprintf(", the step models at %.3f ms, of which device idle is %.1f%%.", float64(p.ProjectedNanos)/1e6, idleShare)
	var rec string
	severity := SeverityCost
	switch p.Remedy {
	case "none":
		severity = SeverityContext
		if p.Launches < 2 {
			finding += " The model needs multiple compute launches to compare launch remedies."
		} else {
			finding += " Device idle stays a small share of the step on the target."
		}
		rec = "Use the projected work to choose the next measurement on the target."
	case "pdl":
		finding += fmt.Sprintf(" The mean kernel on the target, %.2f us, outlasts the mean idle interval, making launch overlap a candidate for measurement.", float64(p.MeanKernelNanos)/1e3)
		rec = "Test programmatic dependent launch on a verified producer and consumer with a producer trigger and a consumer wait. Measure overlap and step time on the target."
	case "persistent":
		finding += fmt.Sprintf(" The mean kernel on the target, %.2f us, is shorter than the mean idle interval, making launch reduction a candidate for measurement.", float64(p.MeanKernelNanos)/1e3)
		rec = "Check eligible kernel pairs for fusion, then measure how much of the step time launch reduction recovers on the target."
	}
	const caveat = " This is a model: it assumes bandwidth-bound kernels and this device's idle intervals, and needs a capture on the target to confirm."
	r.Items = append(r.Items, Item{
		Rule:                     "target-projection",
		Severity:                 severity,
		Category:                 CategoryArchitectureDispatch,
		EvidenceLevel:            EvidenceModeled,
		magnitude:                fmt.Sprintf("modeled on %s: %.3f ms step, %.1f%% device idle", p.Product, float64(p.ProjectedNanos)/1e6, idleShare),
		Finding:                  finding,
		ActionableRecommendation: rec + caveat,
		NextMeasurement:          "a capture of the same step on " + p.Product,
	})

	if shortShare := share(p.ShortNanos); shortShare >= 5 {
		r.Items = append(r.Items, Item{
			Rule:          "short-kernels",
			Severity:      SeverityCost,
			Category:      CategoryArchitectureDispatch,
			EvidenceLevel: EvidenceModeled,
			magnitude:     fmt.Sprintf("modeled on %s: %.1f%% of the step in kernels under %d us", p.Product, shortShare, ShortKernelNanos/1000),
			Finding: fmt.Sprintf("On %s, %d kernels shorter than %d us (%d of them a single CTA) keep their %.3f ms: they are bound by launch and drain latency, not bandwidth, and make up %.1f%% of the %.3f ms modeled step.",
				p.Product, p.ShortKernels, ShortKernelNanos/1000, p.SingleCTA, float64(p.ShortNanos)/1e6, shortShare, float64(p.ProjectedNanos)/1e6),
			ActionableRecommendation: "Fuse these kernels into their producer or consumer, or spread a single-CTA kernel's work across the grid. Programmatic dependent launch hides a kernel's launch latency, not its run time, so it does not recover this time." + caveat,
			NextMeasurement:          "a capture of the same step on " + p.Product,
		})
	}
	return nil
}

// sourceProfile returns the profile of the device cap ran on.
func sourceProfile(cap *obsprofcore.Capture) (devicetable.Profile, bool) {
	if p, ok := productProfile(captureDeviceName(cap)); ok {
		return p, true
	}
	arch := parseArchFromCapture(cap)
	if p, ok := productProfile(arch); ok {
		return p, true
	}
	return soleProbedProfile(arch)
}
