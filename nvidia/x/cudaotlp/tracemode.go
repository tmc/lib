package cudaotlp

import (
	"fmt"
	"strconv"
	"strings"
	"time"
)

// A TraceMode is a serving trace tier. The tiers are ordered by overhead,
// cheapest first, so a < b means a costs less than b. A serving path
// stamps its tier on its session span as trace.mode and its [TraceSample]
// as trace.sample.
//
// Each mode below states what it measures, whether it changes the device
// code, and its overhead. A figure marked measured has a receipt (L4 is
// driver 580.178.04, CUDA 12.9; GB10 is driver 580.173.02; both serve
// Llama-3.2-1B bf16); a figure marked estimated does not.
//
//	mode               measures                           device code   overhead
//	off                nothing                            unchanged     0
//	telemetry          SM and memory clocks, temperature, unchanged     about 0, measured: an nvidia-smi poll
//	                   power, clocks-event reasons                      at 10 ms moved decode steps -0.06% (c=1)
//	                                                                    and +0.08% (c=16) on L4, inside the A/A range
//	step               per-step host phases and device    unchanged     +0.6 to +1.2% ITL p50 at c=4 to c=64,
//	                   time (a CUDA event pair)                         measured on L4 against one uninstrumented run
//	host               host CUDA API intervals and        unchanged     estimated: 0.1-0.3% a step under graph
//	                   scheduler events, by BPF uprobes                 replay, 3-4% eager
//	kernel-timestamps  per-kernel device time on          unchanged     +2.1 to +2.3% TPOT on L4, +1.05% on GB10,
//	                   unmodified SASS (CUPTI activity)                 measured; kernel durations are unaffected
//	iket-kernel        one IKET range per kernel          probes added  hand-written path unmeasured; e-graph path,
//	                                                                    measured on L4: +2.27% kernel sum, +2.8% host
//	                                                                    wall a step, 14.7x end to end from the drain
//	iket-stage         slowest warp's stages and          probes added  device step +1.41% on L4, +0.4 to +1.4%
//	                   sub-stages                                       on GB10, measured; host drain unmeasured
//	iket-warps         every warp's stages                probes added  device cost as iket-stage, estimated;
//	                                                                    export unmeasured and larger
//
// Every mode except off also turns on telemetry; see [TraceMode.Telemetry].
// The zero TraceMode is TraceModeOff.
type TraceMode int

const (
	TraceModeOff TraceMode = iota
	TraceModeTelemetry
	TraceModeStep
	TraceModeHost
	TraceModeKernelTimestamps
	TraceModeIKETKernel
	TraceModeIKETStage
	TraceModeIKETWarps
)

var traceModeNames = [...]string{
	TraceModeOff:              "off",
	TraceModeTelemetry:        "telemetry",
	TraceModeStep:             "step",
	TraceModeHost:             "host",
	TraceModeKernelTimestamps: "kernel-timestamps",
	TraceModeIKETKernel:       "iket-kernel",
	TraceModeIKETStage:        "iket-stage",
	TraceModeIKETWarps:        "iket-warps",
}

// TraceModes returns every TraceMode, cheapest first.
func TraceModes() []TraceMode {
	modes := make([]TraceMode, len(traceModeNames))
	for i := range modes {
		modes[i] = TraceMode(i)
	}
	return modes
}

// ParseTraceMode returns the TraceMode named s.
func ParseTraceMode(s string) (TraceMode, error) {
	for i, name := range traceModeNames {
		if s == name {
			return TraceMode(i), nil
		}
	}
	return 0, fmt.Errorf("unknown trace mode %q (want %s)", s, strings.Join(traceModeNames[:], ", "))
}

// String returns the name of m, as ParseTraceMode accepts it.
func (m TraceMode) String() string {
	if m < 0 || int(m) >= len(traceModeNames) {
		return fmt.Sprintf("TraceMode(%d)", int(m))
	}
	return traceModeNames[m]
}

// Set sets m to the mode named s. It implements [flag.Value].
func (m *TraceMode) Set(s string) error {
	v, err := ParseTraceMode(s)
	if err != nil {
		return err
	}
	*m = v
	return nil
}

// IKET reports whether m adds IKET probes to the device code.
func (m TraceMode) IKET() bool { return m >= TraceModeIKETKernel }

// Telemetry reports whether m samples GPU state. Every mode but off does,
// because clock and power changes must be ruled out before code changes
// are compared.
func (m TraceMode) Telemetry() bool { return m != TraceModeOff }

// A TraceSampleKind says which steps a [TraceSample] traces.
type TraceSampleKind int

const (
	SampleAll     TraceSampleKind = iota // every step
	SampleEvery                          // every Nth step
	SampleRequest                        // steps of requests that ask to be traced
	SampleTail                           // steps retained because they were slow
)

// A TraceSample selects the steps an IKET mode traces. Its text form is
// "all" (or ""), "every:N", "request" or "tail:<threshold>", where N is a
// positive integer and threshold a positive [time.Duration] such as 50ms.
// The zero TraceSample traces every step.
type TraceSample struct {
	Kind TraceSampleKind
	// N is the sampling interval of SampleEvery.
	N int
	// Threshold is the step duration at or above which SampleTail keeps
	// a step.
	Threshold time.Duration
}

// ParseTraceSample parses the text form of a TraceSample.
func ParseTraceSample(s string) (TraceSample, error) {
	switch {
	case s == "" || s == "all":
		return TraceSample{}, nil
	case s == "request":
		return TraceSample{Kind: SampleRequest}, nil
	case strings.HasPrefix(s, "every:"):
		n, err := strconv.Atoi(strings.TrimPrefix(s, "every:"))
		if err != nil || n < 1 {
			return TraceSample{}, fmt.Errorf("trace sample %q: N must be a positive integer", s)
		}
		return TraceSample{Kind: SampleEvery, N: n}, nil
	case strings.HasPrefix(s, "tail:"):
		d, err := time.ParseDuration(strings.TrimPrefix(s, "tail:"))
		if err != nil || d <= 0 {
			return TraceSample{}, fmt.Errorf("trace sample %q: threshold must be a positive duration", s)
		}
		return TraceSample{Kind: SampleTail, Threshold: d}, nil
	}
	return TraceSample{}, fmt.Errorf("unknown trace sample %q (want all, every:N, request or tail:<threshold>)", s)
}

// String returns the text form of s.
func (s TraceSample) String() string {
	switch s.Kind {
	case SampleAll:
		return "all"
	case SampleEvery:
		return "every:" + strconv.Itoa(s.N)
	case SampleRequest:
		return "request"
	case SampleTail:
		return "tail:" + s.Threshold.String()
	}
	return fmt.Sprintf("TraceSample(%d)", int(s.Kind))
}

// Set sets s from its text form. It implements [flag.Value].
func (s *TraceSample) Set(text string) error {
	v, err := ParseTraceSample(text)
	if err != nil {
		return err
	}
	*s = v
	return nil
}

// Keep reports whether s traces step, the zero-based index of a step
// among all the steps run, for the kinds decided by position: all steps
// for SampleAll and steps 0, N, 2N, ... for SampleEvery. It returns
// false for SampleRequest and SampleTail, whose choice depends on the
// request or the step's duration.
func (s TraceSample) Keep(step int) bool {
	switch s.Kind {
	case SampleAll:
		return true
	case SampleEvery:
		return s.N > 0 && step%s.N == 0
	}
	return false
}

// SampleRate returns the number of steps each traced step stands for,
// the value of the SampleRate attribute: 1 for SampleAll and N for
// SampleEvery. It returns 0 for SampleRequest and SampleTail, which do not
// sample uniformly and so have no rate.
func (s TraceSample) SampleRate() int {
	switch s.Kind {
	case SampleAll:
		return 1
	case SampleEvery:
		return s.N
	}
	return 0
}
