package cublasltx

import (
	"context"
	"errors"
	"fmt"
	"math"
	"runtime"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// MatmulPlan holds a reusable cuBLASLt matrix multiplication descriptor,
// operand layouts, and selected algorithm for D = alpha*op(A)*op(B) + beta*C.
//
// A MatmulPlan does not own its Handle, MatmulDesc, or MatrixLayouts; the
// caller remains responsible for closing them.
type MatmulPlan struct {
	handle           cublaslt.Handle
	desc             cublaslt.MatmulDesc
	a, b, c, d       cublaslt.MatrixLayout
	alpha, beta      cublaslt.Scalar
	workspaceSize    uint64
	reductionMask    uint32
	hasReductionMask bool
	algo             cublaslt.MatmulAlgo
	workspace        uint
	hasAlgo          bool
	candidates       []cublaslt.MatmulHeuristicResult
}

// NewMatmulPlan creates a MatmulPlan for D = alpha*op(A)*op(B) + beta*C.
// By default alpha is 1 and beta is 0 (float32 scalars).
func NewMatmulPlan(h cublaslt.Handle, desc cublaslt.MatmulDesc, a, b, c, d cublaslt.MatrixLayout) (*MatmulPlan, error) {
	if h == 0 {
		return nil, errors.New("cublasltx: nil handle")
	}
	if desc == 0 {
		return nil, errors.New("cublasltx: nil matmul descriptor")
	}
	if a == 0 || b == 0 || c == 0 || d == 0 {
		return nil, errors.New("cublasltx: nil matrix layout")
	}
	return &MatmulPlan{
		handle: h,
		desc:   desc,
		a:      a,
		b:      b,
		c:      c,
		d:      d,
		alpha:  cublaslt.Float32Scalar(1),
		beta:   cublaslt.Float32Scalar(0),
	}, nil
}

// SetScalars sets the alpha and beta host scalars used by Run and Tune.
func (p *MatmulPlan) SetScalars(alpha, beta cublaslt.Scalar) {
	if p == nil {
		return
	}
	p.alpha = alpha
	p.beta = beta
}

// SetWorkspaceSize sets the default maximum workspace size in bytes used when
// HeuristicCandidates or Tune is called.
func (p *MatmulPlan) SetWorkspaceSize(bytes uint64) {
	if p == nil {
		return
	}
	p.workspaceSize = bytes
}

// SetReductionSchemeMask restricts the reduction schemes considered by
// HeuristicCandidates.
func (p *MatmulPlan) SetReductionSchemeMask(mask cublaslt.ReductionScheme) {
	if p == nil {
		return
	}
	p.reductionMask = uint32(mask)
	p.hasReductionMask = true
}

// Algo returns the currently selected algorithm and its required workspace size
// in bytes.
func (p *MatmulPlan) Algo() (cublaslt.MatmulAlgo, uint) {
	if p == nil {
		return cublaslt.MatmulAlgo{}, 0
	}
	return p.algo, p.workspace
}

// SelectAlgo sets the active algorithm and workspace size in bytes for
// subsequent Run calls.
func (p *MatmulPlan) SelectAlgo(algo cublaslt.MatmulAlgo, workspace uint) {
	if p == nil {
		return
	}
	p.algo = algo
	p.workspace = workspace
	p.hasAlgo = true
}

// Candidates returns a copy of the usable heuristic candidates from the most
// recent HeuristicCandidates or Tune call.
func (p *MatmulPlan) Candidates() []cublaslt.MatmulHeuristicResult {
	if p == nil || len(p.candidates) == 0 {
		return nil
	}
	out := make([]cublaslt.MatmulHeuristicResult, len(p.candidates))
	copy(out, p.candidates)
	return out
}

// HeuristicCandidates queries up to maxAlgos candidate algorithms from cuBLASLt
// that fit within workspaceSize bytes and have status Success.
//
// HeuristicCandidates does not make a CUDA context current; the caller must,
// as for any call on Handle.
func (p *MatmulPlan) HeuristicCandidates(maxAlgos int, workspaceSize uint64) ([]cublaslt.MatmulHeuristicResult, error) {
	if p == nil || p.handle == 0 {
		return nil, errors.New("cublasltx: nil matmul plan")
	}
	if maxAlgos <= 0 || maxAlgos > math.MaxInt32 {
		return nil, fmt.Errorf("cublasltx: candidate count %d out of range", maxAlgos)
	}
	pref, err := cublaslt.NewMatmulPreference()
	if err != nil {
		return nil, fmt.Errorf("cublasltx: create preference: %w", err)
	}
	defer pref.Close()

	var pin runtime.Pinner
	defer pin.Unpin()
	ws := workspaceSize
	pin.Pin(&ws)
	if err := pref.SetAttribute(cublaslt.MatmulPrefMaxWorkspaceBytes, unsafe.Pointer(&ws), uint(unsafe.Sizeof(ws))); err != nil {
		return nil, fmt.Errorf("cublasltx: set max workspace bytes: %w", err)
	}
	if p.hasReductionMask {
		mask := p.reductionMask
		pin.Pin(&mask)
		if err := pref.SetAttribute(cublaslt.MatmulPrefReductionSchemeMask, unsafe.Pointer(&mask), uint(unsafe.Sizeof(mask))); err != nil {
			return nil, fmt.Errorf("cublasltx: set reduction scheme mask: %w", err)
		}
	}

	raw, err := Heuristic(p.handle, p.desc, p.a, p.b, p.c, p.d, pref, maxAlgos)
	if err != nil {
		return nil, err
	}
	usable := filterHeuristicCandidates(raw, workspaceSize)
	p.workspaceSize = workspaceSize
	p.candidates = usable
	if !p.hasAlgo && len(usable) > 0 {
		p.algo = usable[0].Algo
		p.workspace = usable[0].WorkspaceSize
		p.hasAlgo = true
	}
	out := make([]cublaslt.MatmulHeuristicResult, len(usable))
	copy(out, usable)
	return out, nil
}

func filterHeuristicCandidates(raw []cublaslt.MatmulHeuristicResult, workspaceSize uint64) []cublaslt.MatmulHeuristicResult {
	var out []cublaslt.MatmulHeuristicResult
	for _, r := range raw {
		if r.State == cublaslt.Success && uint64(r.WorkspaceSize) <= workspaceSize {
			out = append(out, r)
		}
	}
	return out
}

// Tune empirically benchmarks up to maxAlgos heuristic candidates on stream
// using warmup untimed launches followed by reps CUDA-event-timed launches per
// candidate. Tune selects the fastest candidate in p and returns its per-launch
// duration.
//
// Tune does not make a CUDA context current; the caller must hold the device
// context for stream.
func (p *MatmulPlan) Tune(stream *cuda.Stream, a, b, c, d, workspace driver.DevicePtr, maxAlgos, warmup, reps int) (time.Duration, error) {
	if p == nil || p.handle == 0 {
		return 0, errors.New("cublasltx: nil matmul plan")
	}
	if stream == nil || stream.Device() == nil {
		return 0, errors.New("cublasltx: nil stream")
	}
	if a == 0 || b == 0 || c == 0 || d == 0 {
		return 0, errors.New("cublasltx: nil device pointer")
	}
	if workspace != 0 && workspace%256 != 0 {
		return 0, fmt.Errorf("cublasltx: workspace pointer 0x%x not 256-byte aligned", workspace)
	}
	if maxAlgos <= 0 || maxAlgos > math.MaxInt32 {
		return 0, fmt.Errorf("cublasltx: candidate count %d out of range", maxAlgos)
	}
	if warmup < 0 {
		return 0, fmt.Errorf("cublasltx: negative warmup count %d", warmup)
	}
	if reps <= 0 {
		return 0, fmt.Errorf("cublasltx: non-positive repetition count %d", reps)
	}

	wsLimit := p.workspaceSize
	if workspace == 0 {
		wsLimit = 0
	}
	cands := p.candidates
	if len(cands) < maxAlgos {
		var err error
		cands, err = p.HeuristicCandidates(maxAlgos, wsLimit)
		if err != nil {
			return 0, err
		}
	} else {
		cands = filterHeuristicCandidates(cands[:maxAlgos], wsLimit)
	}
	if len(cands) == 0 {
		return 0, errors.New("cublasltx: no candidate algorithms")
	}

	dev := stream.Device()
	start, err := dev.NewEvent()
	if err != nil {
		return 0, fmt.Errorf("cublasltx: create start event: %w", err)
	}
	defer start.Close()
	end, err := dev.NewEvent()
	if err != nil {
		return 0, fmt.Errorf("cublasltx: create end event: %w", err)
	}
	defer end.Close()

	rawStream := stream.Raw()
	bestIdx, bestDur, err := tuneCandidates(
		cands,
		warmup,
		reps,
		func(cand cublaslt.MatmulHeuristicResult) error {
			algo := cand.Algo
			ws := workspace
			if cand.WorkspaceSize == 0 {
				ws = 0
			}
			return p.handle.Matmul(p.desc, p.alpha, a, p.a, b, p.b, p.beta, c, p.c, d, p.d, &algo, ws, cand.WorkspaceSize, rawStream)
		},
		func(runReps func() error) (time.Duration, error) {
			if err := start.Record(stream); err != nil {
				return 0, fmt.Errorf("record start event: %w", err)
			}
			if err := runReps(); err != nil {
				return 0, err
			}
			if err := end.Record(stream); err != nil {
				return 0, fmt.Errorf("record end event: %w", err)
			}
			if err := stream.Synchronize(context.Background()); err != nil {
				return 0, fmt.Errorf("synchronize stream: %w", err)
			}
			return end.ElapsedSince(start)
		},
	)
	if err != nil {
		return 0, fmt.Errorf("cublasltx: tune matmul: %w", err)
	}
	p.SelectAlgo(cands[bestIdx].Algo, cands[bestIdx].WorkspaceSize)
	return bestDur, nil
}

func tuneCandidates(
	cands []cublaslt.MatmulHeuristicResult,
	warmup, reps int,
	launch func(cublaslt.MatmulHeuristicResult) error,
	measure func(runReps func() error) (time.Duration, error),
) (int, time.Duration, error) {
	if len(cands) == 0 {
		return 0, 0, errors.New("no candidate algorithms")
	}
	if warmup < 0 {
		return 0, 0, fmt.Errorf("negative warmup count %d", warmup)
	}
	if reps <= 0 {
		return 0, 0, fmt.Errorf("non-positive repetition count %d", reps)
	}

	bestIdx := -1
	var bestDur time.Duration
	var lastErr error
	for i, cand := range cands {
		failed := false
		for range warmup {
			if err := launch(cand); err != nil {
				lastErr = err
				failed = true
				break
			}
		}
		if failed {
			continue
		}
		total, err := measure(func() error {
			for range reps {
				if err := launch(cand); err != nil {
					return err
				}
			}
			return nil
		})
		if err != nil {
			lastErr = err
			continue
		}
		perLaunch := total / time.Duration(reps)
		if bestIdx < 0 || perLaunch < bestDur {
			bestIdx = i
			bestDur = perLaunch
		}
	}
	if bestIdx < 0 {
		if lastErr != nil {
			return 0, 0, lastErr
		}
		return 0, 0, errors.New("no usable candidate algorithm")
	}
	return bestIdx, bestDur, nil
}

// Run executes the planned matrix multiplication on stream using the currently
// selected algorithm.
func (p *MatmulPlan) Run(stream *cuda.Stream, a, b, c, d, workspace driver.DevicePtr) error {
	if p == nil || p.handle == 0 {
		return errors.New("cublasltx: nil matmul plan")
	}
	if a == 0 || b == 0 || c == 0 || d == 0 {
		return errors.New("cublasltx: nil device pointer")
	}
	if workspace != 0 && workspace%256 != 0 {
		return fmt.Errorf("cublasltx: workspace pointer 0x%x not 256-byte aligned", workspace)
	}
	var algoPtr *cublaslt.MatmulAlgo
	var wsSize uint
	wsPtr := workspace
	if p.hasAlgo {
		algoPtr = &p.algo
		wsSize = p.workspace
		if wsSize == 0 {
			wsPtr = 0
		} else if wsPtr == 0 {
			return fmt.Errorf("cublasltx: algorithm requires %d bytes of workspace", wsSize)
		}
	}
	err := withStream(stream, func(raw driver.Stream) error {
		return p.handle.Matmul(p.desc, p.alpha, a, p.a, b, p.b, p.beta, c, p.c, d, p.d, algoPtr, wsPtr, wsSize, raw)
	})
	if err != nil {
		return fmt.Errorf("cublasltx: matmul: %w", err)
	}
	return nil
}
