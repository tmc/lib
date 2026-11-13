package cudaplan

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagraph"
)

// A Stage is a run of consecutive plan steps bound to one stream. The
// stream is usually that of a green context owning a pool of SMs, so that
// the stage's kernels run only there; cudaplan takes the stream and does
// not create or know about the pool.
type Stage struct {
	Steps  int          // number of consecutive plan steps, at least 1
	Stream *cuda.Stream // stream the stage's work is submitted to
}

// ExecutePipeline runs the plan once for each element of microbatches, with
// the plan's steps cut into stages, so that the stages of different
// microbatches overlap. The stages take the plan's steps in order and
// together must cover them exactly.
//
// Stage s of microbatch b starts only after stage s-1 of microbatch b and
// stage s of microbatch b-1 have finished. The first rule is kept by a CUDA
// event recorded on stage s-1's stream and waited on by stage s's; the
// second by the order of stage s's stream. Distinct stages should have
// distinct streams; a shared stream only serializes them.
//
// Each microbatch has its own bindings and its own copy of the plan's
// workspace, which holds its intermediates and kernel scratch. The plan
// allocates the copies, and the events, on first use and keeps them for
// later calls; Close frees them. A pipeline of B microbatches holds B
// times the plan's workspace.
//
// A plan compiled with graph replay replays one CUDA graph per stage and
// microbatch, captured from the stage's kernel launches on the stage's
// stream, so that it runs where the stream's work runs, and launched on
// that stream; the events are recorded and waited on between graph
// launches, on the streams. A graph is rebuilt when the stages, their
// streams or a microbatch's bindings change.
//
// ExecutePipeline declines, with an error wrapping [ErrUnsupportedBackend],
// a plan with a vendor matmul step (its one vendor workspace would be shared
// by concurrent stages) or a finite worker (one launch covers every step).
//
// If submitting any stage fails, nothing after it is submitted: neither
// later stages of that microbatch, which would read inputs it did not
// write, nor later microbatches. ExecutePipeline then returns the error
// and a non-nil Completion that drains the work already submitted; that
// Completion's Wait returns the same error after draining. The returned
// Completion's ExecutedSteps lists each submitted step with its microbatch.
// As for [ExecutablePlan.Execute], one invocation may be active at a time,
// and the device, streams and bindings must outlive the completion.
func (p *ExecutablePlan) ExecutePipeline(stages []Stage, microbatches []*Bindings) (completion *Completion, retErr error) {
	if p == nil {
		return nil, errors.New("cudaplan: nil plan")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return nil, ErrClosed
	}
	if p.inFlight {
		return nil, ErrInvocationInFlight
	}
	if p.staleGraph {
		return nil, ErrStaleBinding
	}
	if p.dev == nil {
		return nil, ErrExecutionUnavailable
	}
	bounds, err := p.checkPipeline(stages, microbatches)
	if err != nil {
		return nil, err
	}

	var releases []func()
	transferred := false
	defer func() {
		if !transferred {
			for _, release := range releases {
				release()
			}
		}
	}()
	for b, bindings := range microbatches {
		r, err := bindings.borrow()
		if err != nil {
			return nil, fmt.Errorf("cudaplan: microbatch %d: %w", b, err)
		}
		releases = append(releases, r...)
	}
	if err := p.ensurePipeline(len(stages), len(microbatches)); err != nil {
		return nil, err
	}
	workspaces := p.microbatchWorkspaces(len(microbatches))
	for _, ws := range workspaces {
		if ws == nil || ws.Buffer().Len() == 0 {
			continue
		}
		release, err := ws.Buffer().Borrow(p.dev)
		if err != nil {
			return nil, fmt.Errorf("cudaplan: borrow workspace: %w", err)
		}
		releases = append(releases, release)
	}
	pointers := make([]map[string]driver.DevicePtr, len(microbatches))
	for b, bindings := range microbatches {
		if pointers[b], err = p.nodePointers(bindings, workspaces[b]); err != nil {
			return nil, fmt.Errorf("cudaplan: microbatch %d: %w", b, err)
		}
	}
	streams := make([]*cuda.Stream, len(stages))
	for s, stage := range stages {
		streams[s] = stage.Stream
	}
	if p.graphReplay {
		if err := p.preparePipelineGraphs(streams, bounds, pointers, workspaces); err != nil {
			return nil, err
		}
	}
	p.inFlight = true
	releases = append(releases, func() {
		p.mu.Lock()
		p.inFlight = false
		p.mu.Unlock()
	})
	var executed []ExecutedStep
	backend := BackendLaunch
	if p.graphReplay {
		backend = BackendGraph
	}
	ops := pipelineOps{
		run: func(stream, s, b int) error {
			if p.pipe.inject != nil {
				if err := p.pipe.inject(s, b); err != nil {
					return err
				}
			}
			lo, hi := bounds[s], bounds[s+1]
			if p.graphReplay {
				if err := p.pipe.execs[s][b].Launch(streams[stream]); err != nil {
					return fmt.Errorf("cudaplan: replay stage %d microbatch %d: %w", s, b, err)
				}
			} else {
				for i := lo; i < hi; i++ {
					if err := p.launchStep(streams[stream], p.steps[i], pointers[b], workspaces[b]); err != nil {
						return fmt.Errorf("cudaplan: stage %d microbatch %d: %w", s, b, err)
					}
					executed = append(executed, ExecutedStep{Index: i, NodeName: p.steps[i].NodeName, Backend: backend, Microbatch: b})
				}
				return nil
			}
			for i := lo; i < hi; i++ {
				executed = append(executed, ExecutedStep{Index: i, NodeName: p.steps[i].NodeName, Backend: backend, Microbatch: b})
			}
			return nil
		},
		record: func(stream, event int) error { return p.pipe.events[event].Record(streams[stream]) },
		wait:   func(stream, event int) error { return streams[stream].WaitEvent(p.pipe.events[event]) },
	}
	drain := func(ctx context.Context) error {
		var errs []error
		for s, stream := range streams {
			if stream == nil || containsStream(streams[:s], stream) {
				continue
			}
			if err := stream.Synchronize(ctx); err != nil {
				errs = append(errs, err)
			}
		}
		return errors.Join(errs...)
	}
	transferred = true
	completion = newHostCompletion(drain, nil, releases...)
	if err := runPipelineSchedule(pipelineSchedule(len(stages), len(microbatches)), ops); err != nil {
		completion.state.outcome = func() error { return err }
		completion.steps = executed
		p.failedInvocation = completion
		return completion, err
	}
	completion.steps = executed
	return completion, nil
}

func containsStream(streams []*cuda.Stream, s *cuda.Stream) bool {
	for _, t := range streams {
		if t == s {
			return true
		}
	}
	return false
}

// checkPipeline validates a pipeline request and returns the stage bounds:
// stage s runs steps [bounds[s], bounds[s+1]).
func (p *ExecutablePlan) checkPipeline(stages []Stage, microbatches []*Bindings) ([]int, error) {
	if p.megaArtifact != nil {
		return nil, fmt.Errorf("%w: a finite worker cannot be cut into stages", ErrUnsupportedBackend)
	}
	for _, step := range p.steps {
		if step.Backend != BackendLaunch && step.Backend != BackendGraph {
			return nil, fmt.Errorf("%w: pipeline step %s selects %s", ErrUnsupportedBackend, step.NodeName, step.Backend)
		}
	}
	if len(stages) == 0 {
		return nil, errors.New("cudaplan: pipeline has no stages")
	}
	bounds := make([]int, 1, len(stages)+1)
	for s, stage := range stages {
		if stage.Steps <= 0 {
			return nil, fmt.Errorf("cudaplan: pipeline stage %d has %d steps", s, stage.Steps)
		}
		if stage.Stream == nil {
			return nil, fmt.Errorf("%w: pipeline stage %d has no stream", ErrExecutionUnavailable, s)
		}
		if stage.Stream.Device() != p.dev {
			return nil, fmt.Errorf("%w: pipeline stage %d", ErrCrossDeviceBuffer, s)
		}
		bounds = append(bounds, bounds[s]+stage.Steps)
	}
	if bounds[len(stages)] != len(p.steps) {
		return nil, fmt.Errorf("cudaplan: pipeline stages cover %d steps, plan has %d", bounds[len(stages)], len(p.steps))
	}
	if len(microbatches) == 0 {
		return nil, errors.New("cudaplan: pipeline has no microbatches")
	}
	for b, bindings := range microbatches {
		if bindings == nil {
			return nil, fmt.Errorf("cudaplan: microbatch %d has nil bindings", b)
		}
	}
	for b, bindings := range microbatches {
		if err := bindings.Validate(p.dev, p.requiredInputs, p.requiredOutputs); err != nil {
			return nil, fmt.Errorf("cudaplan: validate microbatch %d bindings: %w", b, err)
		}
		if err := bindings.validateTypes(p.snap); err != nil {
			return nil, fmt.Errorf("cudaplan: microbatch %d: %w", b, err)
		}
	}
	if err := disjointMicrobatches(microbatches); err != nil {
		return nil, err
	}
	return bounds, nil
}

// disjointMicrobatches reports an error if one microbatch's output overlaps
// any buffer of another: the two may run at the same time.
func disjointMicrobatches(microbatches []*Bindings) error {
	for b, mb := range microbatches {
		for name, out := range mb.outputs {
			start, end := uint64(out.DevicePtr), uint64(out.DevicePtr)+uint64(out.Bytes)
			for c, other := range microbatches {
				if c == b {
					continue
				}
				for _, set := range []map[string]BufferBinding{other.inputs, other.outputs} {
					for otherName, o := range set {
						if rangesOverlap(start, end, uint64(o.DevicePtr), uint64(o.DevicePtr)+uint64(o.Bytes)) {
							return fmt.Errorf("%w: microbatch %d output %s and microbatch %d buffer %s", ErrOverlappingOutputs, b, name, c, otherName)
						}
					}
				}
			}
		}
	}
	return nil
}

// pipelineState is what a plan keeps between pipelined invocations. The
// plan owns every field and frees them in Close.
type pipelineState struct {
	// workspaces[b-1] is microbatch b's workspace; microbatch 0 uses the
	// plan's own.
	workspaces []*WorkspaceManager
	// events[b*(S-1)+s] orders stage s+1 of microbatch b after stage s.
	events []*cuda.Event
	// execs[s][b] replays stage s of microbatch b, captured on streams[s]
	// from bounds and pointers; nil without graph replay.
	execs    [][]*cudagraph.Exec
	streams  []*cuda.Stream
	bounds   []int
	pointers []map[string]driver.DevicePtr
	// inject, set only by tests, fails the submission of a stage.
	inject func(stage, microbatch int) error
}

// ensurePipeline allocates the workspaces and events a pipeline of the
// given shape needs, keeping what earlier calls allocated.
func (p *ExecutablePlan) ensurePipeline(stages, microbatches int) error {
	if size := p.workspace.Buffer().Len(); size > 0 {
		for len(p.pipe.workspaces) < microbatches-1 {
			wm, err := NewWorkspaceManager(p.dev, p.workspace.PeakBudget())
			if err != nil {
				return fmt.Errorf("cudaplan: microbatch workspace: %w", err)
			}
			if err := wm.EnsureSize(size); err != nil {
				return errors.Join(fmt.Errorf("cudaplan: microbatch workspace: %w", err), wm.Close())
			}
			p.pipe.workspaces = append(p.pipe.workspaces, wm)
		}
	}
	for len(p.pipe.events) < (stages-1)*microbatches {
		e, err := p.dev.NewEventWithFlags(driver.EventDisableTiming)
		if e != nil {
			p.pipe.events = append(p.pipe.events, e)
		}
		if err != nil {
			return fmt.Errorf("cudaplan: pipeline event: %w", err)
		}
	}
	return nil
}

// microbatchWorkspaces returns the workspace of each of n microbatches.
func (p *ExecutablePlan) microbatchWorkspaces(n int) []*WorkspaceManager {
	ws := []*WorkspaceManager{p.workspace}
	if p.workspace.Buffer().Len() == 0 {
		for len(ws) < n {
			ws = append(ws, p.workspace)
		}
		return ws
	}
	return append(ws, p.pipe.workspaces[:n-1]...)
}

// preparePipelineGraphs builds one graph executable per stage and
// microbatch, unless the ones built last time have the same bounds and
// pointers.
func (p *ExecutablePlan) preparePipelineGraphs(streams []*cuda.Stream, bounds []int, pointers []map[string]driver.DevicePtr, workspaces []*WorkspaceManager) (err error) {
	if p.pipe.execs != nil && slices.Equal(p.pipe.streams, streams) && slices.Equal(p.pipe.bounds, bounds) && equalPointers(p.pipe.pointers, pointers) {
		return nil
	}
	if err := p.destroyPipelineGraphs((*cudagraph.Exec).Destroy); err != nil {
		return err
	}
	execs := make([][]*cudagraph.Exec, len(bounds)-1)
	defer func() {
		if err != nil {
			p.pipe.execs = execs
			if derr := p.destroyPipelineGraphs((*cudagraph.Exec).Destroy); derr != nil {
				err = errors.Join(err, derr)
				p.closed = true
			}
		}
	}()
	for s := range execs {
		execs[s] = make([]*cudagraph.Exec, len(pointers))
		for b := range pointers {
			execs[s][b], err = p.buildStageGraph(streams[s], p.steps[bounds[s]:bounds[s+1]], pointers[b], workspaces[b])
			if err != nil {
				return fmt.Errorf("cudaplan: graph for stage %d microbatch %d: %w", s, b, err)
			}
		}
	}
	p.pipe.execs = execs
	p.pipe.streams = slices.Clone(streams)
	p.pipe.bounds = slices.Clone(bounds)
	p.pipe.pointers = pointers
	return nil
}

// buildStageGraph captures steps, launched as the ordinary path launches
// them, on stream and instantiates the graph. Capture on the stage's
// stream, rather than kernel nodes built from the plan's modules, is what
// keeps the replay within a green context's SMs: a kernel node whose
// function was loaded in the primary context runs on every SM wherever
// its graph is launched.
func (p *ExecutablePlan) buildStageGraph(stream *cuda.Stream, steps []StepPlan, pointers map[string]driver.DevicePtr, ws *WorkspaceManager) (*cudagraph.Exec, error) {
	for _, step := range steps {
		if step.Backend != BackendGraph || step.Artifact == nil {
			return nil, fmt.Errorf("%w: graph step %s", ErrUnsupportedBackend, step.NodeName)
		}
	}
	var launchErr error
	g, err := cudagraph.CaptureWithMode(stream, driver.StreamCaptureModeThreadLocal, func() {
		for _, step := range steps {
			if launchErr = p.launchStep(stream, step, pointers, ws); launchErr != nil {
				return
			}
		}
	})
	err = errors.Join(err, launchErr)
	var exec *cudagraph.Exec
	if err == nil {
		exec, err = g.Instantiate()
	}
	if g != nil {
		if derr := g.Destroy(); derr != nil {
			err = errors.Join(err, fmt.Errorf("cudaplan: destroy stage graph: %w", derr))
		}
	}
	if err != nil && exec != nil {
		err = errors.Join(err, exec.Destroy())
		exec = nil
	}
	return exec, err
}

// destroyPipelineGraphs destroys the stage graph executables, keeping any
// that fail for a later retry.
func (p *ExecutablePlan) destroyPipelineGraphs(destroy func(*cudagraph.Exec) error) error {
	for _, row := range p.pipe.execs {
		for b, exec := range row {
			if exec == nil {
				continue
			}
			if err := destroy(exec); err != nil {
				return fmt.Errorf("cudaplan: destroy stage graph: %w", err)
			}
			row[b] = nil
		}
	}
	p.pipe.execs = nil
	p.pipe.streams = nil
	p.pipe.bounds = nil
	p.pipe.pointers = nil
	return nil
}

// closePipeline frees what ensurePipeline and preparePipelineGraphs
// allocated. A failure keeps the remaining resources for another Close.
func (p *ExecutablePlan) closePipeline(ops planCloseOps) error {
	if err := p.destroyPipelineGraphs(ops.graphExec); err != nil {
		return err
	}
	for len(p.pipe.events) > 0 {
		i := len(p.pipe.events) - 1
		if err := p.pipe.events[i].Close(); err != nil {
			return fmt.Errorf("cudaplan: close pipeline event: %w", err)
		}
		p.pipe.events = p.pipe.events[:i]
	}
	for len(p.pipe.workspaces) > 0 {
		i := len(p.pipe.workspaces) - 1
		if err := ops.workspace(p.pipe.workspaces[i]); err != nil {
			return fmt.Errorf("cudaplan: close microbatch workspace: %w", err)
		}
		p.pipe.workspaces = p.pipe.workspaces[:i]
	}
	return nil
}

func equalPointers(a, b []map[string]driver.DevicePtr) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !maps.Equal(a[i], b[i]) {
			return false
		}
	}
	return true
}

// A pipelineOp is one host submission of a pipeline schedule.
type pipelineOp struct {
	kind   pipelineOpKind
	stream int // index of the stage whose stream receives the op
	stage  int // stage run, for opRun
	mb     int // microbatch run, for opRun
	event  int // event recorded or waited on
}

type pipelineOpKind uint8

const (
	opRun pipelineOpKind = iota
	opRecord
	opWait
)

// pipelineSchedule returns the host submission order for stages stages and
// microbatches microbatches, microbatch-major. Stage s of microbatch b runs
// on stream s, which orders it after stage s of microbatch b-1; for s > 0
// it first waits on the event stage s-1 of microbatch b recorded after it
// ran. A stream wait observes the latest record submitted before it, so
// submission in this order is all the ordering the device needs.
func pipelineSchedule(stages, microbatches int) []pipelineOp {
	var ops []pipelineOp
	for b := range microbatches {
		for s := range stages {
			event := b*(stages-1) + s
			if s > 0 {
				ops = append(ops, pipelineOp{kind: opWait, stream: s, event: event - 1})
			}
			ops = append(ops, pipelineOp{kind: opRun, stream: s, stage: s, mb: b})
			if s < stages-1 {
				ops = append(ops, pipelineOp{kind: opRecord, stream: s, event: event})
			}
		}
	}
	return ops
}

type pipelineOps struct {
	run    func(stream, stage, microbatch int) error
	record func(stream, event int) error
	wait   func(stream, event int) error
}

// runPipelineSchedule submits ops in order and stops at the first failure,
// so that nothing depending on the failed submission, and nothing after it,
// is submitted.
func runPipelineSchedule(sched []pipelineOp, ops pipelineOps) error {
	for _, op := range sched {
		var err error
		switch op.kind {
		case opRun:
			err = ops.run(op.stream, op.stage, op.mb)
		case opRecord:
			err = ops.record(op.stream, op.event)
		case opWait:
			err = ops.wait(op.stream, op.event)
		}
		if err != nil {
			return err
		}
	}
	return nil
}
