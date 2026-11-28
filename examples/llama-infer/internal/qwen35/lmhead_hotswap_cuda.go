//go:build linux && !tpu

package qwen35

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudagraph "github.com/tmc/lib/nvidia/x/cuda/graph"
)

// LMHeadHotSwap isolates Qwen's BF16 LM-head projection as an explicitly owned
// CUDA Graph node with a Go-side retained parameter array so Exec.HotSwapNode
// can safely patch it after formal PTX verification, detached canary testing,
// and stream drain, with full rollback to the incumbent kernel.
type LMHeadHotSwap struct {
	// Lock order: canaryMu before mu. canaryMu serializes detached canary runs
	// and prevents Close from freeing canary resources while Swap is active.
	canaryMu sync.Mutex
	mu       sync.Mutex
	engine   *Engine
	dev      *cuda.Device
	stream   *cuda.Stream

	rows int
	cols int

	wPtr    driver.DevicePtr
	dNormed cuda.Slice[float32]
	dLogits cuda.Slice[float32]

	// Explicitly owned single-node graph with Go-side retained launchArgs.
	graph *cudagraph.Graph
	node  *cudagraph.Node
	exec  *cudagraph.Exec
	grid  driver.Dim3
	block driver.Dim3

	// Detached canary stream and fully isolated input/output buffers.
	canaryStream  *cuda.Stream
	dCanaryInput  cuda.Slice[float32]
	dCanaryRef    cuda.Slice[float32]
	dCanaryLogits cuda.Slice[float32]

	// Function and module ownership across swaps and rollbacks.
	incumbentFn driver.Function
	activeFn    driver.Function
	activeMod   *cuda.Module
	generation  uint64
	closed      bool
}

// NewLMHeadHotSwap constructs an explicitly owned LM-head graph node bound to
// e's BF16 LM-head weights and B=1 decode activation/logit buffers.
func NewLMHeadHotSwap(e *Engine) (*LMHeadHotSwap, error) {
	if e == nil {
		return nil, errors.New("qwen35: nil engine")
	}
	w := &e.weights.LMHead
	if w.Format != QuantBF16 {
		return nil, fmt.Errorf("qwen35: LM-head hotswap requires BF16 weights, got format %v", w.Format)
	}
	if e.k.gemvBF16B1 == nil {
		return nil, errors.New("qwen35: nil gemvBF16B1 kernel")
	}
	h, err := NewLMHeadHotSwapStandalone(
		e.dev, e.stream, e.k.gemvBF16B1,
		w.Data.Ptr(), e.dNormed, e.dLogits,
		w.Rows, w.Cols,
	)
	if err != nil {
		return nil, err
	}
	h.engine = e
	return h, nil
}

// NewLMHeadHotSwapStandalone constructs an explicitly owned LM-head graph node
// and detached canary harness for the given device, stream, incumbent kernel,
// and BF16 weight/activation/logit buffers.
func NewLMHeadHotSwapStandalone(
	dev *cuda.Device,
	stream *cuda.Stream,
	incumbent *cuda.Kernel,
	wPtr driver.DevicePtr,
	dNormed, dLogits cuda.Slice[float32],
	rows, cols int,
) (h *LMHeadHotSwap, err error) {
	if dev == nil || stream == nil || incumbent == nil {
		return nil, errors.New("qwen35: nil device, stream, or incumbent kernel")
	}
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("qwen35: invalid LM-head shape %dx%d", rows, cols)
	}

	grid := driver.Dim3{X: uint32((rows + 3) / 4), Y: 1, Z: 1}
	block := driver.Dim3{X: 128, Y: 1, Z: 1}
	args := []any{
		wPtr,
		dNormed.Ptr(),
		dLogits.Ptr(),
		int32(rows),
		int32(cols),
	}

	g, err := cudagraph.New(dev)
	if err != nil {
		return nil, fmt.Errorf("qwen35: create LM-head graph: %w", err)
	}
	defer func() {
		if err != nil {
			_ = g.Close()
		}
	}()

	launcher := incumbent.Grid(grid.X, grid.Y, grid.Z).Block(block.X, block.Y, block.Z)
	node, err := g.AddLauncher(launcher, args)
	if err != nil {
		return nil, fmt.Errorf("qwen35: add LM-head graph node: %w", err)
	}
	exec, err := g.Instantiate()
	if err != nil {
		return nil, fmt.Errorf("qwen35: instantiate LM-head graph: %w", err)
	}
	defer func() {
		if err != nil {
			_ = exec.Close()
		}
	}()

	canaryStream, err := dev.NewStream()
	if err != nil {
		return nil, fmt.Errorf("qwen35: create canary stream: %w", err)
	}
	defer func() {
		if err != nil {
			_ = canaryStream.Close()
		}
	}()

	dCanaryInput, err := cuda.Alloc[float32](dev, cols)
	if err != nil {
		return nil, fmt.Errorf("qwen35: alloc canary input activations: %w", err)
	}
	defer func() {
		if err != nil {
			_ = dCanaryInput.Close()
		}
	}()

	dCanaryRef, err := cuda.Alloc[float32](dev, rows)
	if err != nil {
		return nil, fmt.Errorf("qwen35: alloc canary ref logits: %w", err)
	}
	defer func() {
		if err != nil {
			_ = dCanaryRef.Close()
		}
	}()

	dCanaryLogits, err := cuda.Alloc[float32](dev, rows)
	if err != nil {
		return nil, fmt.Errorf("qwen35: alloc canary candidate logits: %w", err)
	}

	incFn := incumbent.Raw()
	return &LMHeadHotSwap{
		dev:           dev,
		stream:        stream,
		rows:          rows,
		cols:          cols,
		wPtr:          wPtr,
		dNormed:       dNormed,
		dLogits:       dLogits,
		graph:         g,
		node:          node,
		exec:          exec,
		grid:          grid,
		block:         block,
		canaryStream:  canaryStream,
		dCanaryInput:  dCanaryInput,
		dCanaryRef:    dCanaryRef,
		dCanaryLogits: dCanaryLogits,
		incumbentFn:   incFn,
		activeFn:      incFn,
	}, nil
}

// Generation returns the current swap generation (0 is the initial incumbent).
func (h *LMHeadHotSwap) Generation() uint64 {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.generation
}

// Launch replays the explicitly owned LM-head graph executable on the serving stream.
func (h *LMHeadHotSwap) Launch() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return errors.New("qwen35: LM-head hotswap is closed")
	}
	return h.exec.Launch(h.stream)
}

// Swap compiles cand via NVRTC, verifies its PTX with ptxsync.CheckReduction
// and layout.CheckSync, runs a detached canary comparison + timing check on
// isolated buffers, drains the serving stream, and patches the live graph node
// in place via Exec.HotSwapNode.
func (h *LMHeadHotSwap) Swap(ctx context.Context, cand LMHeadCandidate) (LMHeadSwapResult, error) {
	if cand.KernelName == "" || cand.CUDASource == "" {
		return LMHeadSwapResult{}, errors.New("qwen35: empty candidate kernel name or source")
	}
	blockX := cand.BlockDim
	if blockX == 0 {
		blockX = h.block.X
	}
	if blockX != h.block.X {
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: candidate block %d differs from graph node block %d", blockX, h.block.X)
	}

	code, err := nvrtc.Compile(
		cand.CUDASource,
		nvrtc.WithName(cand.KernelName+".cu"),
		nvrtc.WithDeviceArch(h.dev),
	)
	if err != nil {
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: compile candidate %s: %w", cand.Name, err)
	}

	proof, err := VerifyLMHeadPTX([]byte(code.PTX()), cand.KernelName, h.rows, h.cols, int(h.grid.X), int(blockX))
	if err != nil {
		return LMHeadSwapResult{}, err
	}

	kind := nvrtc.OutputPTX
	if len(code.CUBIN()) != 0 {
		kind = nvrtc.OutputCUBIN
	}
	candMod, _, err := code.LoadOwnedOutput(h.dev, kind)
	if err != nil {
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: load candidate module %s: %w", cand.Name, err)
	}
	committed := false
	defer func() {
		if !committed {
			_ = candMod.Close()
		}
	}()

	candKern, err := candMod.Function(cand.KernelName)
	if err != nil {
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: lookup candidate kernel %s: %w", cand.KernelName, err)
	}
	candFn := candKern.Raw()

	// Hold canaryMu across the entire canary phase so Close cannot free canary
	// buffers/stream while Swap is using them and concurrent Swaps serialize.
	h.canaryMu.Lock()
	defer h.canaryMu.Unlock()

	// Snapshot live dNormed into the isolated dCanaryInput buffer while holding
	// h.mu and after draining h.stream so the serving stream cannot overwrite
	// activations mid-snapshot.
	h.mu.Lock()
	if h.closed {
		h.mu.Unlock()
		return LMHeadSwapResult{}, errors.New("qwen35: LM-head hotswap is closed")
	}
	if err := h.stream.Synchronize(ctx); err != nil {
		h.mu.Unlock()
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: sync serving stream for canary snapshot: %w", err)
	}
	if err := h.dCanaryInput.CopyDeviceToDeviceAsync(h.dNormed, h.canaryStream); err != nil {
		h.mu.Unlock()
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: snapshot canary input: %w", err)
	}
	if err := h.canaryStream.Synchronize(ctx); err != nil {
		h.mu.Unlock()
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: sync canary snapshot: %w", err)
	}
	h.mu.Unlock()

	// Verify the snapshotted activations are finite and non-degenerate so a
	// zero-writing candidate cannot pass on all-zero inputs.
	inputHost := make([]float32, h.cols)
	if err := h.dCanaryInput.CopyToHostAsync(inputHost, h.canaryStream); err != nil {
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: copy canary input: %w", err)
	}
	if err := h.canaryStream.Synchronize(ctx); err != nil {
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: sync canary input copy: %w", err)
	}
	if err := ValidateLMHeadCanaryInput(inputHost); err != nil {
		return LMHeadSwapResult{}, err
	}

	// Run detached canary on isolated canaryStream and isolated input/output
	// buffers without touching live dNormed or dLogits.
	warmup := cand.CanaryWarmup
	if warmup <= 0 {
		warmup = 2
	}
	iters := cand.CanaryIters
	if iters <= 0 {
		iters = 5
	}
	incDur, err := h.runCanaryKernel(ctx, h.incumbentFn, h.dCanaryRef, warmup, iters)
	if err != nil {
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: canary incumbent: %w", err)
	}
	candDur, err := h.runCanaryKernel(ctx, candFn, h.dCanaryLogits, warmup, iters)
	if err != nil {
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: canary candidate: %w", err)
	}

	refHost := make([]float32, h.rows)
	gotHost := make([]float32, h.rows)
	if err := h.dCanaryRef.CopyToHostAsync(refHost, h.canaryStream); err != nil {
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: copy canary ref: %w", err)
	}
	if err := h.dCanaryLogits.CopyToHostAsync(gotHost, h.canaryStream); err != nil {
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: copy canary candidate: %w", err)
	}
	if err := h.canaryStream.Synchronize(ctx); err != nil {
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: sync canary stream: %w", err)
	}

	maxDiff, refArgmax, gotArgmax, err := ValidateLMHeadCanary(refHost, gotHost, cand.MaxAbsTol)
	if err != nil {
		return LMHeadSwapResult{}, err
	}
	if cand.RequireSpeedup && candDur >= incDur {
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: candidate %s slower than incumbent (%v >= %v)", cand.Name, candDur, incDur)
	}

	// Drain serving stream and atomically patch the owned graph node.
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return LMHeadSwapResult{}, errors.New("qwen35: LM-head hotswap is closed")
	}
	if err := h.stream.Synchronize(ctx); err != nil {
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: drain serving stream before swap: %w", err)
	}
	if err := h.exec.HotSwapNode(h.node, candFn, h.grid); err != nil {
		return LMHeadSwapResult{}, fmt.Errorf("qwen35: HotSwapNode %s: %w", cand.Name, err)
	}

	oldMod := h.activeMod
	h.activeFn = candFn
	h.activeMod = candMod
	h.generation++
	committed = true

	if oldMod != nil {
		_ = oldMod.Close()
	}

	return LMHeadSwapResult{
		Generation:        h.generation,
		CandidateName:     cand.Name,
		Proof:             proof,
		CanaryMaxAbsDiff:  maxDiff,
		CanaryRefArgmax:   refArgmax,
		CanaryGotArgmax:   gotArgmax,
		IncumbentDuration: incDur,
		CandidateDuration: candDur,
	}, nil
}

// Rollback drains the serving stream, patches the live LM-head graph node back
// to the incumbent function via Exec.HotSwapNode, and unloads the superseded
// candidate module.
func (h *LMHeadHotSwap) Rollback(ctx context.Context) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return errors.New("qwen35: LM-head hotswap is closed")
	}
	if err := h.stream.Synchronize(ctx); err != nil {
		return fmt.Errorf("qwen35: drain serving stream before rollback: %w", err)
	}
	if err := h.exec.HotSwapNode(h.node, h.incumbentFn, h.grid); err != nil {
		return fmt.Errorf("qwen35: HotSwapNode rollback: %w", err)
	}
	if err := h.stream.Synchronize(ctx); err != nil {
		return fmt.Errorf("qwen35: drain serving stream after rollback: %w", err)
	}
	oldMod := h.activeMod
	h.activeFn = h.incumbentFn
	h.activeMod = nil
	h.generation++
	if oldMod != nil {
		return oldMod.Close()
	}
	return nil
}

func (h *LMHeadHotSwap) runCanaryKernel(ctx context.Context, fn driver.Function, out cuda.Slice[float32], warmup, iters int) (time.Duration, error) {
	launcher := cuda.RawKernel(fn).
		Grid(h.grid.X, h.grid.Y, h.grid.Z).
		Block(h.block.X, h.block.Y, h.block.Z).
		On(h.canaryStream)
	args := []any{
		h.wPtr,
		h.dCanaryInput.Ptr(),
		out.Ptr(),
		int32(h.rows),
		int32(h.cols),
	}
	for i := 0; i < warmup; i++ {
		if err := launcher.Launch(args...); err != nil {
			return 0, err
		}
	}
	start, err := h.dev.NewEvent()
	if err != nil {
		return 0, err
	}
	defer start.Close()
	stop, err := h.dev.NewEvent()
	if err != nil {
		return 0, err
	}
	defer stop.Close()
	if err := start.Record(h.canaryStream); err != nil {
		return 0, err
	}
	for i := 0; i < iters; i++ {
		if err := launcher.Launch(args...); err != nil {
			return 0, err
		}
	}
	if err := stop.Record(h.canaryStream); err != nil {
		return 0, err
	}
	if err := stop.Synchronize(ctx); err != nil {
		return 0, err
	}
	elapsed, err := stop.ElapsedSince(start)
	if err != nil {
		return 0, err
	}
	return elapsed / time.Duration(iters), nil
}

// Close drains pending work and releases all owned graph, canary, and candidate
// module resources.
func (h *LMHeadHotSwap) Close() error {
	h.canaryMu.Lock()
	defer h.canaryMu.Unlock()
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return nil
	}
	h.closed = true
	var errs []error
	if h.stream != nil {
		errs = append(errs, h.stream.Synchronize(context.Background()))
	}
	if h.canaryStream != nil {
		errs = append(errs, h.canaryStream.Synchronize(context.Background()))
	}
	if h.exec != nil {
		errs = append(errs, h.exec.Close())
	}
	if h.graph != nil {
		errs = append(errs, h.graph.Close())
	}
	if h.activeMod != nil {
		errs = append(errs, h.activeMod.Close())
		h.activeMod = nil
	}
	errs = append(errs, h.dCanaryInput.Close(), h.dCanaryLogits.Close(), h.dCanaryRef.Close())
	if h.canaryStream != nil {
		errs = append(errs, h.canaryStream.Close())
	}
	return errors.Join(errs...)
}
