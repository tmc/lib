package kernelagent

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
	_ "github.com/tmc/lib/nvidia/x/nn/quant" // Registers quant/scaled_fp8_gemv.
)

const fp8GEMVSpec = "quant/scaled_fp8_gemv"
const fp8GEMVCandidate = "ScaledFP8GEMVBitScale"

var errFP8GEMVCapture = errors.New("kernelagent: FP8 projection stream is capturing")

// FP8GEMVVariant binds a compiled variant to its actual CUDA symbol.
type FP8GEMVVariant struct {
	Symbol string
	GraphKernel
}

// ScaledFP8GEMV owns the incumbent and one candidate for the registered
// row-scaled FP8 projection. Prepare it under gpu-lock, then use Bind to
// build a resident graph from typed projection buffers. The zero value is
// unusable. Do not copy an owner.
type ScaledFP8GEMV struct {
	mu            sync.Mutex
	device        *cuda.Device
	rows, columns uint32
	block         uint32
	variants      [2]FP8GEMVVariant
	modules       [2]*cuda.Module
	bound         *FP8GEMVGraph
	dormant       atomic.Int64
}

// PrepareScaledFP8GEMV compiles the registered ScaledFP8GEMV and one
// fixed arithmetic edit into CUBINs under the inherited device lease. On a
// setup error an owner is returned only when closing a module failed, so the
// caller can retry Close. The owner takes care of module lifetime and leaves
// buffers and stream under the caller's ownership.
func PrepareScaledFP8GEMV(dev *cuda.Device, rows, columns uint32) (binding *ScaledFP8GEMV, retErr error) {
	if dev == nil || !validFP8GEMVShape(rows, columns) {
		return nil, fmt.Errorf("kernelagent: invalid FP8 projection device or shape")
	}
	lease, err := ensureNativeLease(context.Background(), "kernelagent-fp8-projection")
	if err != nil {
		return nil, errors.Join(timing.ErrHardwareLockRequired, err)
	}
	defer func() { retErr = errors.Join(retErr, lease.Close()) }()
	sm, err := dev.SM()
	if err != nil {
		return nil, err
	}
	target := sm.ArchAccelerated().Target()
	symbol, block, incumbent, candidate, err := fp8GEMVSources(target)
	if err != nil {
		return nil, err
	}
	binding = &ScaledFP8GEMV{device: dev, rows: rows, columns: columns, block: block}
	abi := sha256.Sum256([]byte(fmt.Sprintf(
		"%s/%s:f32*[columns]:ro,u8*[rows*columns]:ro,f32*[rows]:ro,f32*[rows]:wo,i32:columns,i32:rows;grid=%d,block=%d,columns=%d,shared=0",
		fp8GEMVSpec, target, rows, block, columns,
	)))
	names := [2]string{symbol, fp8GEMVCandidate}
	for i, source := range [2]string{incumbent, candidate} {
		if err := binding.load(i, names[i], source, target, abi); err != nil {
			if cleanup := binding.Close(); cleanup != nil {
				return binding, errors.Join(err, cleanup)
			}
			return nil, err
		}
	}
	return binding, nil
}

func validFP8GEMVShape(rows, columns uint32) bool {
	return rows > 0 && columns > 0 && uint64(rows)*uint64(columns) <= math.MaxInt32
}

func fp8GEMVSources(target string) (symbol string, block uint32, incumbent, candidate string, err error) {
	sm, parseErr := cuda.ParseSM(target)
	if parseErr != nil || !strings.HasPrefix(target, "sm_") || (sm.Suffix != "" && sm.Suffix != "a" && sm.Suffix != "f") {
		return "", 0, "", "", fmt.Errorf("kernelagent: invalid physical FP8 projection target %q", target)
	}
	spec, ok := kernel.LookupSpec(fp8GEMVSpec)
	if !ok || !spec.SupportsTarget(nil, target) || spec.Geometry == nil || spec.Source == nil {
		return "", 0, "", "", fmt.Errorf("kernelagent: registered FP8 projection unavailable for %s", target)
	}
	symbol, err = spec.EntryName(nil)
	if err != nil {
		return "", 0, "", "", err
	}
	g, err := spec.Geometry(nil)
	if err != nil {
		return "", 0, "", "", err
	}
	// This FP8 reduction uses whole warps and shared storage for at most
	// 32 per-warp partials. Restrict the edit to the verified spec geometry.
	if symbol != "ScaledFP8GEMV" || g.Block != ([3]uint32{128, 1, 1}) {
		return "", 0, "", "", fmt.Errorf("kernelagent: registered FP8 projection ABI changed")
	}
	incumbent, err = spec.Source(nil)
	if err != nil {
		return "", 0, "", "", err
	}
	const exponent = "powf(2.0f, (float)(exp - 7))"
	entry := "void " + symbol + "("
	if strings.Count(incumbent, exponent) != 1 || strings.Count(incumbent, entry) != 1 {
		return "", 0, "", "", fmt.Errorf("kernelagent: registered FP8 projection source changed")
	}
	// For exp 1..15, exp-7 is an exactly representable normal FP32 power
	// of two with biased exponent exp+120. The existing subnormal branch
	// and projection reduction remain byte-identical.
	candidate = strings.Replace(incumbent, exponent, "__uint_as_float((unsigned)(exp + 120) << 23)", 1)
	candidate = strings.Replace(candidate, entry, "void "+fp8GEMVCandidate+"(", 1)
	return symbol, g.Block[0], incumbent, candidate, nil
}

func (g *ScaledFP8GEMV) load(i int, symbol, source, target string, abi [32]byte) error {
	if !nativeLease() {
		return timing.ErrHardwareLockRequired
	}
	compiled, err := nvrtc.Compile(source, nvrtc.WithName(symbol+".cu"), nvrtc.WithPhysicalArchTarget(target),
		nvrtc.WithNoCache(), nvrtc.WithOutput(nvrtc.OutputCUBIN))
	if err != nil {
		return err
	}
	image := compiled.CUBIN()
	mod, err := cuda.LoadModule(g.device, image)
	g.modules[i] = mod
	if err != nil {
		return err
	}
	fn, err := mod.Function(symbol)
	if err != nil {
		return err
	}
	g.variants[i] = FP8GEMVVariant{Symbol: symbol, GraphKernel: GraphKernel{
		Function: fn.Raw(), Module: fmt.Sprintf("sha256:%x", sha256.Sum256(image)), ABI: abi,
	}}
	return nil
}

// Variants returns the incumbent first and the candidate second. The symbols
// are distinct so a native activity record can identify the executing arm.
func (g *ScaledFP8GEMV) Variants() (FP8GEMVVariant, FP8GEMVVariant) {
	return g.variants[0], g.variants[1]
}

// FP8GEMVBuffers holds the exact prepared input vector, row-major FP8
// matrix, row scales and output vector. Bind retains their allocations until
// graph closure. LaunchDormant retains them until stream completion. The
// caller must not change input data until its launch completes.
type FP8GEMVBuffers struct {
	Input          cuda.Slice[float32]
	Weights        cuda.Slice[byte]
	Scales, Output cuda.Slice[float32]
}

func (g *ScaledFP8GEMV) args(b FP8GEMVBuffers) ([]any, error) {
	if uint64(b.Input.Len()) != uint64(g.columns) ||
		uint64(b.Weights.Len()) != uint64(g.rows)*uint64(g.columns) ||
		uint64(b.Scales.Len()) != uint64(g.rows) || uint64(b.Output.Len()) != uint64(g.rows) {
		return nil, fmt.Errorf("kernelagent: FP8 projection buffer extent does not match prepared shape")
	}
	spans := [...]struct{ start, size uint64 }{
		{uint64(b.Input.Ptr()), uint64(b.Input.SizeBytes())},
		{uint64(b.Weights.Ptr()), uint64(b.Weights.SizeBytes())},
		{uint64(b.Scales.Ptr()), uint64(b.Scales.SizeBytes())},
		{uint64(b.Output.Ptr()), uint64(b.Output.SizeBytes())},
	}
	for i, span := range spans {
		if span.start == 0 || span.size == 0 || span.start > math.MaxUint64-span.size {
			return nil, fmt.Errorf("kernelagent: invalid FP8 projection buffer")
		}
		for _, other := range spans[:i] {
			if span.start < other.start+other.size && other.start < span.start+span.size {
				return nil, fmt.Errorf("kernelagent: overlapping FP8 projection buffers")
			}
		}
	}
	return []any{b.Input, b.Weights, b.Scales, b.Output, int32(g.columns), int32(g.rows)}, nil
}

func (g *ScaledFP8GEMV) borrowArgs(b FP8GEMVBuffers) ([]any, func(), error) {
	args, err := g.args(b)
	if err != nil {
		return nil, nil, err
	}
	if g.device == nil || b.Input.Device() != g.device || b.Weights.Device() != g.device ||
		b.Scales.Device() != g.device || b.Output.Device() != g.device {
		return nil, nil, fmt.Errorf("kernelagent: FP8 projection buffer belongs to a different CUDA device")
	}
	var releases []func()
	release := func() {
		for _, done := range releases {
			done()
		}
	}
	for _, borrow := range [...]func(*cuda.Device) (func(), error){b.Input.Borrow, b.Weights.Borrow, b.Scales.Borrow, b.Output.Borrow} {
		done, err := borrow(g.device)
		if err != nil {
			release()
			return nil, nil, err
		}
		releases = append(releases, done)
	}
	return args, release, nil
}

func (g *ScaledFP8GEMV) launcher(v FP8GEMVVariant, stream *cuda.Stream) *cuda.Launcher {
	return cuda.RawKernel(v.Function).Grid(g.rows, 1, 1).Block(g.block, 1, 1).On(stream)
}

func (g *ScaledFP8GEMV) owns(v FP8GEMVVariant) bool {
	return v.Function != 0 && ((v == g.variants[0] && g.modules[0] != nil) ||
		(v == g.variants[1] && g.modules[1] != nil))
}

// LaunchDormant enqueues one variant on typed private buffers. The caller
// measures and drains the stream. The caller must not begin or end capture,
// or perform raw stream operations, concurrently with this call.
func (g *ScaledFP8GEMV) LaunchDormant(v FP8GEMVVariant, stream *cuda.Stream, b FP8GEMVBuffers) error {
	if g == nil {
		return fmt.Errorf("kernelagent: nil FP8 projection owner")
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if stream == nil || stream.Device() != g.device || !g.owns(v) {
		return fmt.Errorf("kernelagent: unowned FP8 projection variant or stream")
	}
	if !nativeLease() {
		return timing.ErrHardwareLockRequired
	}
	args, release, err := g.borrowArgs(b)
	if err != nil {
		return err
	}
	params, err := cuda.PackArgs(args...)
	if err != nil {
		release()
		return err
	}
	attempted := false
	err = withUncapturedFP8Stream(stream, func(raw driver.Stream) error {
		attempted = true
		g.dormant.Add(1)
		return v.Function.LaunchKernel(driver.Dims(g.rows, 1, 1), driver.Dims(g.block, 1, 1), 0, raw, params)
	})
	if !attempted {
		release()
		return err
	}
	// A native error may report an earlier asynchronous launch failure.
	// Let the stream release these borrows only after confirmed completion.
	stream.AddCleanup(func() {
		release()
		g.dormant.Add(-1)
	})
	return err
}

// FP8GEMVGraph is the one resident executable built by a prepared owner.
// Launch and Tune serialize enqueues, and Tune drains earlier launches before
// mutating the node. The zero value is unusable. Do not copy a binding.
type FP8GEMVGraph struct {
	mu             sync.Mutex
	owner          *ScaledFP8GEMV
	stream         *cuda.Stream
	graph          *graph.Graph
	node           *graph.Node
	exec           *graph.Exec
	current        FP8GEMVVariant
	quarantined    bool
	releaseBuffers func()
}

// Bind creates the owner's exact incumbent node and executable. Caller-supplied
// graphs, functions and integer dimensions never enter this boundary. The
// stream must not be captured or used through raw bindings concurrently
// with this graph. On construction error a returned binding owns cleanup.
func (g *ScaledFP8GEMV) Bind(stream *cuda.Stream, b FP8GEMVBuffers) (*FP8GEMVGraph, error) {
	if g == nil {
		return nil, fmt.Errorf("kernelagent: nil FP8 projection owner")
	}
	g.mu.Lock()
	if g.bound != nil || stream == nil || stream.Device() != g.device ||
		!g.owns(g.variants[0]) || !g.owns(g.variants[1]) {
		g.mu.Unlock()
		return nil, fmt.Errorf("kernelagent: invalid FP8 projection graph binding")
	}
	if !nativeLease() {
		g.mu.Unlock()
		return nil, timing.ErrHardwareLockRequired
	}
	if err := checkFP8Stream(stream); err != nil {
		g.mu.Unlock()
		return nil, err
	}
	args, release, err := g.borrowArgs(b)
	if err != nil {
		g.mu.Unlock()
		return nil, err
	}
	r := &FP8GEMVGraph{owner: g, stream: stream, current: g.variants[0], releaseBuffers: release}
	g.bound = r
	g.mu.Unlock()
	r.graph, err = graph.New(g.device)
	if err == nil {
		r.node, err = r.graph.AddLauncher(g.launcher(r.current, stream), args)
	}
	if err == nil {
		r.exec, err = r.graph.Instantiate()
	}
	if err != nil {
		if cleanup := r.Close(); cleanup != nil {
			return r, errors.Join(err, cleanup)
		}
		return nil, err
	}
	return r, nil
}

func (r *FP8GEMVGraph) registered() bool {
	if r == nil || r.owner == nil {
		return false
	}
	r.owner.mu.Lock()
	defer r.owner.mu.Unlock()
	return r.owner.bound == r
}

func (r *FP8GEMVGraph) ready() bool {
	return r.registered() && r.exec != nil && r.node != nil && !r.quarantined
}

// Launch enqueues the currently selected projection on the bound stream.
func (r *FP8GEMVGraph) Launch() error {
	if r == nil {
		return fmt.Errorf("kernelagent: nil FP8 projection graph")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.ready() {
		return fmt.Errorf("kernelagent: FP8 projection graph unavailable")
	}
	if !nativeLease() {
		return timing.ErrHardwareLockRequired
	}
	return r.launchUncaptured()
}

func (r *FP8GEMVGraph) launchUncaptured() error {
	if err := checkFP8Stream(r.stream); err != nil {
		return err
	}
	return r.exec.Launch(r.stream)
}

func (r *FP8GEMVGraph) drainUncaptured(ctx context.Context) error {
	if err := checkFP8Stream(r.stream); err != nil {
		return err
	}
	return r.stream.Synchronize(ctx)
}

func checkFP8Stream(stream *cuda.Stream) error {
	return withUncapturedFP8Stream(stream, func(driver.Stream) error { return nil })
}

func withUncapturedFP8Stream(stream *cuda.Stream, fn func(driver.Stream) error) error {
	dev := stream.Device()
	return stream.WithHandle(func(raw driver.Stream) error {
		return dev.WithContext(func() error {
			status, err := raw.IsCapturing()
			if err != nil {
				return fmt.Errorf("kernelagent: query FP8 projection stream capture: %w", err)
			}
			if err := checkFP8Capture(status); err != nil {
				return err
			}
			return fn(raw)
		})
	})
}

func checkFP8Capture(status driver.StreamCaptureStatus) error {
	if status != driver.StreamCaptureStatusNone {
		return fmt.Errorf("%w: %s", errFP8GEMVCapture, status)
	}
	return nil
}

// Tune evaluates the registered edit on this exact binding. Tune owns the
// GraphTrial quiescence and verification callbacks. The verify function
// observes the canary launches and identifies their loaded symbol and exact
// CUBIN digest. Its launch function is available only during verification.
// Other serving launches are blocked until retention or rollback completes.
func (r *FP8GEMVGraph) Tune(ctx context.Context, trial GraphTrial, verify func(context.Context, func() error) (*logprob.Record, error)) (GraphDecision, error) {
	if r == nil {
		return GraphDecision{}, fmt.Errorf("kernelagent: nil FP8 projection graph")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.ready() || verify == nil {
		return GraphDecision{}, fmt.Errorf("kernelagent: FP8 projection graph unavailable")
	}
	incumbent, candidate := r.owner.Variants()
	if r.current != incumbent || trial.Family != incumbent.Symbol {
		return GraphDecision{}, fmt.Errorf("kernelagent: invalid FP8 projection incumbent")
	}
	trial.Quiesce = func(ctx context.Context, module string) (func(), error) {
		if module != r.current.Module {
			return nil, fmt.Errorf("kernelagent: FP8 projection incumbent changed")
		}
		if !nativeLease() {
			return nil, timing.ErrHardwareLockRequired
		}
		if err := r.drainUncaptured(ctx); err != nil {
			return nil, err
		}
		return func() {}, nil
	}
	reportQuarantine := trial.Quarantine
	trial.Quarantine = func(err error) {
		if !r.quarantined {
			r.quarantined = true
			if reportQuarantine != nil {
				reportQuarantine(err)
			}
		}
	}
	trial.Verify = func(ctx context.Context) (result *logprob.Record, err error) {
		var scope sync.Mutex
		active := true
		launch := func() error {
			scope.Lock()
			defer scope.Unlock()
			if !active || ctx.Err() != nil || !nativeLease() {
				return fmt.Errorf("kernelagent: FP8 projection canary launch unavailable")
			}
			return r.launchUncaptured()
		}
		defer func() {
			scope.Lock()
			active = false
			scope.Unlock()
			if drainErr := drainFP8GEMVCanary(nativeLease, func() error {
				return r.drainUncaptured(context.Background())
			}); drainErr != nil {
				// Completion of the canary's last launch is unproven.
				trial.Quarantine(drainErr)
				result, err = nil, errors.Join(err, drainErr)
			}
		}()
		record, err := verify(ctx, launch)
		if err != nil {
			return nil, err
		}
		return bindFP8GEMVCanary(record, incumbent, candidate)
	}
	out, err := runGraphTrial(ctx, incumbent.GraphKernel, candidate.GraphKernel, trial, nativeLease, func(k GraphKernel) error {
		if r.quarantined {
			return fmt.Errorf("kernelagent: FP8 projection graph quarantined")
		}
		return r.exec.HotSwapNode(r.node, k.Function, driver.Dim3{})
	})
	if out.Retained {
		r.current = candidate
	}
	return out, err
}

func drainFP8GEMVCanary(lease func() bool, drain func() error) error {
	if !lease() {
		return timing.ErrHardwareLockRequired
	}
	return drain()
}

// Close drains and closes the owner-created graph before releasing its binding.
// After a lease loss it leaves binding ownership intact for a guarded retry.
func (r *FP8GEMVGraph) Close() error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.registered() {
		return nil
	}
	if (r.exec != nil || r.graph != nil) && !nativeLease() {
		return timing.ErrHardwareLockRequired
	}
	if r.exec != nil {
		if err := r.drainUncaptured(context.Background()); err != nil {
			return err
		}
		if err := r.exec.Close(); err != nil {
			return err
		}
		r.exec = nil
	}
	if r.graph != nil {
		if err := r.graph.Close(); err != nil {
			return err
		}
		r.graph = nil
	}
	if r.releaseBuffers != nil {
		r.releaseBuffers()
		r.releaseBuffers = nil
	}
	r.owner.mu.Lock()
	r.owner.bound = nil
	r.owner.mu.Unlock()
	return nil
}

func bindFP8GEMVCanary(record *logprob.Record, incumbent, candidate FP8GEMVVariant) (*logprob.Record, error) {
	if record == nil {
		return nil, fmt.Errorf("kernelagent: missing FP8 projection canary")
	}
	bound := *record
	bound.Kernels = make(logprob.Kernels, len(record.Kernels))
	for phase, kernels := range record.Kernels {
		witnesses := make([]logprob.Kernel, 0, len(kernels))
		for _, k := range kernels {
			switch k.Name {
			case incumbent.Symbol:
				return nil, fmt.Errorf("kernelagent: FP8 canary executed the incumbent")
			case candidate.Symbol:
				if k.ModuleSHA256 != candidate.Module {
					return nil, fmt.Errorf("kernelagent: FP8 canary executed an unidentified module")
				}
				k.Name = incumbent.Symbol
			}
			witnesses = append(witnesses, k)
		}
		bound.Kernels[phase] = witnesses
	}
	return &bound, nil
}

// Close releases both variant modules after the bound graph is closed and
// every dormant launch is drained.
func (g *ScaledFP8GEMV) Close() error {
	if g == nil {
		return nil
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.bound != nil {
		return fmt.Errorf("kernelagent: FP8 graph remains bound")
	}
	if g.dormant.Load() != 0 {
		return fmt.Errorf("kernelagent: FP8 dormant launches remain pending")
	}
	if (g.modules[0] != nil || g.modules[1] != nil) && !nativeLease() {
		return timing.ErrHardwareLockRequired
	}
	var err error
	for i, module := range g.modules {
		if module != nil {
			if closeErr := module.Close(); closeErr != nil {
				err = errors.Join(err, closeErr)
			} else {
				g.modules[i] = nil
			}
		}
	}
	return err
}
