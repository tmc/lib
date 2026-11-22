package limiter

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

// A Limiter names the resource that bounds a kernel launch.
type Limiter string

const (
	// MemoryBandwidth: device memory moves bytes near its measured ceiling.
	MemoryBandwidth Limiter = "memory-bandwidth"

	// L2: the L2 cache runs near its throughput peak while device memory
	// does not.
	L2 Limiter = "l2"

	// Issue: the warp schedulers issue an instruction on most cycles, so
	// the kernel is bound by how many instructions it executes.
	Issue Limiter = "issue"

	// TensorPipe: the tensor (MMA) pipe is busy on most cycles.
	TensorPipe Limiter = "tensor-pipe"

	// Latency: no unit is near its peak and warps wait on dependencies,
	// memory or arithmetic, with enough warps resident to hide more of it
	// if the code exposed more independent work.
	Latency Limiter = "latency"

	// Occupancy: no unit is near its peak and too few warps are resident
	// to hide latency: the grid is smaller than the device, or registers or
	// shared memory cap the warps per SM.
	Occupancy Limiter = "occupancy"

	// Barrier: no unit is near its peak and warps wait at barriers or
	// memory fences.
	Barrier Limiter = "barrier"

	// Unknown: the input does not hold enough evidence to name a limiter.
	Unknown Limiter = "unknown"
)

// Input is what Diagnose reads for one kernel launch. Every field but
// Kernel and Metrics is optional; what is missing lowers the verdict's
// confidence and is listed in Verdict.Unavailable.
//
// Metrics holds CUPTI range profiler (or Nsight Compute) metric values by
// their native names, such as "gpu__time_duration.sum". Stalls holds PC
// sampling counts by reason, under native names such as
// "smsp__pcsamp_warps_issue_stalled_long_scoreboard" or short ones such as
// "long_scoreboard"; issued samples go under "selected".
type Input struct {
	Kernel string `json:"kernel"`
	Device string `json:"device,omitempty"`
	Arch   string `json:"arch,omitempty"`

	// Residency is where the bytes the kernel reads live. It selects the
	// memory ceiling, which on a GB10 differs by 1.43x between device and
	// host-page-table memory. Empty means unknown: the memory bandwidth
	// fraction is then judged against the device-resident ceiling and the
	// verdict says so.
	Residency obsmodel.Residency `json:"residency,omitempty"`

	// Ceiling overrides the ceiling Diagnose would look up by Device and
	// Arch.
	Ceiling *obsmodel.Ceiling `json:"ceiling,omitempty"`

	Launch  Launch             `json:"launch"`
	Metrics map[string]float64 `json:"metrics"`
	Stalls  map[string]uint64  `json:"stalls,omitempty"`

	// PCs holds the per-instruction samples Stalls sums, when Collect was
	// asked to keep them.
	PCs []PCSample `json:"pcs,omitempty"`

	// Cost is what collecting this input cost, when Collect produced it.
	Cost *Cost `json:"cost,omitempty"`
}

// A PCSample is the PC sampling counts at one SASS instruction.
type PCSample struct {
	Function string            `json:"function"`
	Offset   uint64            `json:"offset"`
	Stalls   map[string]uint64 `json:"stalls"`
}

// Launch is the launch geometry and per-thread resources of a kernel.
// Zero fields are unknown.
type Launch struct {
	Grid               [3]int `json:"grid"`
	Block              [3]int `json:"block"`
	RegistersPerThread int    `json:"registers_per_thread,omitempty"`
	SharedBytes        int    `json:"shared_bytes,omitempty"`
	SMs                int    `json:"sms,omitempty"`
}

// CTAs returns the number of thread blocks in the grid, or 0 if unknown.
func (l Launch) CTAs() int {
	return dim(l.Grid)
}

// Threads returns the threads per block, or 0 if unknown.
func (l Launch) Threads() int {
	return dim(l.Block)
}

func dim(d [3]int) int {
	if d[0] <= 0 {
		return 0
	}
	n := d[0]
	for _, v := range d[1:] {
		if v > 0 {
			n *= v
		}
	}
	return n
}

// Cost is what measuring a kernel cost, so a search loop can budget it.
type Cost struct {
	// KernelNs is the median duration of one unprofiled launch, from
	// CUDA events.
	KernelNs float64 `json:"kernel_ns"`

	// Passes is the number of replays the counter collection needed, and
	// CountersWallNs the host wall time it took.
	Passes         int     `json:"passes"`
	CountersWallNs float64 `json:"counters_wall_ns"`

	// SampledLaunches ran under PC sampling in SamplingWallNs of host wall
	// time. SampledKernelNs is the median duration of one of them, so
	// SampledKernelNs/KernelNs is how much sampling slowed the kernel.
	// Period is the sampling period exponent they ran at.
	SampledLaunches int     `json:"sampled_launches,omitempty"`
	SamplingWallNs  float64 `json:"sampling_wall_ns,omitempty"`
	SampledKernelNs float64 `json:"sampled_kernel_ns,omitempty"`
	Samples         uint64  `json:"samples,omitempty"`
	DroppedSamples  uint64  `json:"dropped_samples,omitempty"`
	Period          uint32  `json:"period,omitempty"`

	// Skipped lists the requested metrics the device does not support.
	Skipped []string `json:"skipped,omitempty"`
}

// Overhead returns the collection's host wall time as a multiple of one
// unprofiled launch, or 0 if either is unknown.
func (c *Cost) Overhead() float64 {
	if c == nil || c.KernelNs <= 0 {
		return 0
	}
	return (c.CountersWallNs + c.SamplingWallNs) / c.KernelNs
}

// A Verdict names what limits one kernel launch, the evidence for it, how
// sure the analysis is, and the changes that could move it.
//
// Field names and Limiter, Evidence and Action IDs are stable; a search
// loop may key on them.
type Verdict struct {
	Kernel  string  `json:"kernel"`
	Limiter Limiter `json:"limiter"`

	// Confidence is in [0, 1]. It is the product of three factors, each in
	// [0, 1]: how much of the evidence the decision reads was present, how
	// far the deciding signal is past its threshold, and how far ahead of
	// the runner-up the limiter is. See Diagnose for each threshold.
	Confidence float64 `json:"confidence"`

	// Scores rates every limiter considered, highest first. Throughput
	// limiters score their fraction of peak; the latency family scores
	// the share of stall samples that points at it, scaled by how far the
	// busiest unit is from its peak. Scores rank within one verdict; they
	// are not probabilities.
	Scores []Score `json:"scores"`

	// Evidence is every signal the decision read, by stable name.
	Evidence []Evidence `json:"evidence"`

	// Actions are the changes that could move the limiter, most promising
	// first.
	Actions []Action `json:"actions"`

	// Unavailable names the signals the input lacked.
	Unavailable []string `json:"unavailable,omitempty"`

	// Notes qualify the verdict, such as a ceiling of unverified
	// provenance or an assumed residency.
	Notes []string `json:"notes,omitempty"`
}

// A Score rates one limiter within a verdict.
type Score struct {
	Limiter Limiter `json:"limiter"`
	Score   float64 `json:"score"`
}

// Basis says where an evidence value's reference point came from.
type Basis string

const (
	// BasisMeasured: the fraction is of a ceiling measured on this part.
	BasisMeasured Basis = "measured"
	// BasisCounterPeak: the hardware counter reports its own percentage of
	// peak, as Nsight Compute's Speed of Light does.
	BasisCounterPeak Basis = "counter-peak"
	// BasisUnverified: the fraction is of a ceiling nobody measured.
	BasisUnverified Basis = "unverified"
	// BasisSampled: the value is a share of PC samples.
	BasisSampled Basis = "sampled"
	// BasisLaunch: the value comes from the launch configuration.
	BasisLaunch Basis = "launch"
)

// Evidence is one signal a verdict read.
type Evidence struct {
	// Name is stable, such as "dram_bandwidth" or "stall.long_scoreboard".
	Name  string  `json:"name"`
	Value float64 `json:"value"`
	Unit  string  `json:"unit"`

	// Fraction is Value as a fraction of its reference: a ceiling, a
	// peak, or all stall samples. It is 0 when there is none.
	Fraction float64 `json:"fraction,omitempty"`
	Ceiling  float64 `json:"ceiling,omitempty"`
	Basis    Basis   `json:"basis,omitempty"`

	// Metrics are the native counters the value was computed from.
	Metrics []string `json:"metrics,omitempty"`
}

// String formats e as its name, value and unit, followed by its fraction
// of the ceiling when there is a ceiling, or its basis alone when not:
//
//	dram_bandwidth = 215.3 GB/s (90% of 239.6 GB/s, measured)
//	issue_active = 92.0 % (counter-peak)
func (e Evidence) String() string {
	v := fmt.Sprintf("%s = %.4g %s", e.Name, e.Value, e.Unit)
	switch {
	case e.Ceiling > 0:
		return fmt.Sprintf("%s (%.0f%% of %.4g %s, %s)", v, 100*e.Fraction, e.Ceiling, e.Unit, e.Basis)
	case e.Basis != "":
		return fmt.Sprintf("%s (%s)", v, e.Basis)
	}
	return v
}

// An Action is a change that could move a limiter.
type Action struct {
	// ID is stable, such as "reduce-bytes".
	ID string `json:"id"`

	// Relieves is the limiter the change targets. A search loop can prune
	// a rewrite that relieves nothing the verdict names.
	Relieves Limiter `json:"relieves"`

	Text string `json:"text"`

	// Watch names the evidence that should move if the change works.
	Watch string `json:"watch,omitempty"`

	// Advise is the cudaprof advise rule that reports the same cause, if
	// one does.
	Advise string `json:"advise,omitempty"`
}
