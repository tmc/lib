// Package cudasteprun measures a step, an ordered list of bound kernel
// launches, under the different ways an engine can issue it, and checks that
// running it twice gives the same bytes.
//
// A [Launch] is a configured [cudalaunch.Launcher], its arguments and a class
// label chosen by the caller. A [Plan] holds a [Step] for one [Device];
// [NewDevice] returns the Device for a CUDA stream and [Sim] is a host model
// for tests that have no GPU.
//
// # Modes
//
// [Plan.Measure] runs the step in each [Mode]:
//
//   - [Queued]: launch every step directly and wait once at the end.
//   - [Read]: launch each step and copy its output to the host, as an engine
//     that reads its result every step does.
//   - [Graph]: replay each step as one CUDA graph; [GraphRead] adds the copy.
//   - [Events]: queue a device timestamp after every launch and attribute
//     device time to classes.
//
// Each mode reports a device span, measured between device timestamps, and a
// wall time, measured on the host clock, as medians with quartiles and
// extremes over repeated samples. The first rounds are discarded as warm-up
// and the report says how many.
//
// The modes do not measure one thing four ways; each changes what runs.
// The report keeps the differences in view:
//
//   - The timestamps of Events are extra host calls and stream operations.
//     Its total is compared with Queued's and that difference is reported as
//     the cost of the instrument. Its class times partition one sample's span
//     exactly, with an explicit unattributed remainder, and a launch's time
//     includes the device's wait for the host to submit it.
//   - A graph replay is timed as one envelope. The graph modes report no class
//     times and say why, in place of zeros. For attribution inside a replay,
//     see the CUPTI path below.
//   - Modes run interleaved, forward and then reversed within a round, so a
//     steady drift cancels. A [Comparison] claims that a mode is faster or
//     slower only when the difference exceeds what the base mode shows
//     against itself in control samples of the same schedule and an exact
//     sign test agrees; otherwise it reports no claim and the reason.
//
// # Arguments and graphs
//
// A CUDA graph runs the arguments its nodes were given when it was built:
// scalars and pointers are copied then. A step whose arguments change from
// one step to the next, such as a position counter, therefore replays stale
// values unless each change is applied to the graph. A Plan keeps its own
// copy of the step so that [Plan.SetArgs] is the only way to change an
// argument, and SetArgs changes it for the direct modes and the graph
// together. Arguments that are Go pointers are refused, since their targets
// could change without the Plan knowing.
//
// SetArgs uses [cudagraph.Exec.UpdateKernelNode] and keeps the launch's
// kernel, grid and block. Neither it nor CUDA can tell whether new values are
// the right ones, and the whole-graph [cudagraph.Exec.Update] checks topology
// only: an update naming another kernel or other parameters is accepted.
//
// # Repeatability
//
// [Plan.Repeatable] restores declared buffers to their saved contents, runs
// the step sequence several times, and reports the first launch after which a
// declared output differs between runs or a declared guard buffer, memory
// the step should not write, has changed. A guard is what catches a launch
// that overruns its output identically on every run.
//
// # What is elsewhere
//
// This package composes pieces that exist and adds no second copy of them:
//
//   - one device-timed span around queued work: [cuda.EventTimer] and
//     cudabench;
//   - graph capture, building, instantiation, replay and node updates:
//     cudagraph, which this package uses for its graph modes;
//   - per-kernel attribution from CUPTI activity records, including the nodes
//     of a replayed graph, without a timestamp per launch: cudaprof's
//     StepProfiler and StartGraphNodeTracker. Prefer it where CUPTI is
//     available; Events mode needs only the driver;
//   - timestamp nodes inside a graph: cudagraph's event record nodes and
//     PingPongTimer;
//   - paired ABBA judging of two arms, which the comparisons here use:
//     pairedtiming;
//   - comparing captures of two whole processes: the ab, qualify, iterations
//     and gaps commands of cmd/cudaprof.
//
// # Devices
//
// The CUDA Device has been run on an NVIDIA GB10 (compute capability 12.1) by
// TestPhysicalStep, which logs a report and the repeatability verdicts for a
// step of twelve small kernels. That test establishes that the modes compute
// the same bytes there and that the instrument works; its timings describe
// those twelve kernels on that machine and nothing else. On any other device
// the package is untested: the driver calls it makes are not specific to a
// device, but no result here says what a mode costs or gains there. Measure.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudasteprun
