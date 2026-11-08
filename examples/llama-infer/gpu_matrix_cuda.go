//go:build !darwin && !tpu

package main

import (
	"errors"
	"fmt"
	"unsafe"

	"github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

const cudaMatrixWorkspaceBytes = 32 << 20

// cudaMatrixProjection owns immutable cuBLASLt plans for one [B,K] by [N,K]
// row-major projection at every supported batch width.
type cudaMatrixProjection struct {
	handle    cublaslt.Handle
	plans     []cudaMatrixPlan
	extra     [][]cudaMatrixPlan
	workspace cudamem.Slice[byte]
}

type cudaMatrixPlan struct {
	desc      cublaslt.MatmulDesc
	input     cublaslt.MatrixLayout
	weight    cublaslt.MatrixLayout
	output    cublaslt.MatrixLayout
	algorithm cublaslt.MatmulAlgo
	workspace uint
}

func newCUDAMatrixProjection(dev *cuda.Device, arena *cudamem.Arena, input, output, capacity int) (*cudaMatrixProjection, error) {
	if dev == nil || arena == nil || input <= 0 || output <= 0 || capacity <= 0 {
		return nil, errors.New("cuda matrix projection: invalid configuration")
	}
	projection := &cudaMatrixProjection{
		plans:     make([]cudaMatrixPlan, capacity+1),
		workspace: cudamem.AllocIn[byte](arena, "batch-matrix-workspace", cudaMatrixWorkspaceBytes),
	}
	if err := arena.Err(); err != nil {
		return nil, fmt.Errorf("cuda matrix projection: allocate workspace: %w", err)
	}
	if err := dev.WithContext(func() error {
		var err error
		projection.handle, err = cublaslt.Create()
		if err != nil {
			return fmt.Errorf("create cuBLASLt handle: %w", err)
		}
		for batch := 1; batch <= capacity; batch++ {
			if err := projection.initPlan(batch, input, output); err != nil {
				return err
			}
		}
		return nil
	}); err != nil {
		_ = projection.close()
		return nil, fmt.Errorf("cuda matrix projection: %w", err)
	}
	return projection, nil
}

func (p *cudaMatrixProjection) initPlan(batch, input, output int) error {
	return p.initPlanIn(p.plans, batch, input, output)
}

func (p *cudaMatrixProjection) addPlanSet(input, output, capacity int) ([]cudaMatrixPlan, error) {
	if p == nil || input <= 0 || output <= 0 || capacity <= 0 {
		return nil, errors.New("cuda matrix projection: invalid plan set")
	}
	plans := make([]cudaMatrixPlan, capacity+1)
	p.extra = append(p.extra, plans)
	for batch := 1; batch <= capacity; batch++ {
		if err := p.initPlanIn(plans, batch, input, output); err != nil {
			return nil, err
		}
	}
	return plans, nil
}

func (p *cudaMatrixProjection) initPlanIn(plans []cudaMatrixPlan, batch, input, output int) error {
	plan := &plans[batch]
	var err error
	plan.desc, err = cublaslt.NewMatmulDesc(cublaslt.Compute32F, cublaslt.R32F)
	if err != nil {
		return fmt.Errorf("batch %d descriptor: %w", batch, err)
	}
	transWeight := cublaslt.CublasOpT
	if err := plan.desc.SetAttribute(cublaslt.MatmulDescTransb, unsafe.Pointer(&transWeight), uint(unsafe.Sizeof(transWeight))); err != nil {
		return fmt.Errorf("batch %d transpose weight: %w", batch, err)
	}
	plan.input, err = newCUDARowMajorLayout(uint64(batch), uint64(input), int64(input))
	if err != nil {
		return fmt.Errorf("batch %d input layout: %w", batch, err)
	}
	plan.weight, err = newCUDARowMajorLayout(uint64(output), uint64(input), int64(input))
	if err != nil {
		return fmt.Errorf("batch %d weight layout: %w", batch, err)
	}
	plan.output, err = newCUDARowMajorLayout(uint64(batch), uint64(output), int64(output))
	if err != nil {
		return fmt.Errorf("batch %d output layout: %w", batch, err)
	}
	preference, err := cublaslt.NewMatmulPreference()
	if err != nil {
		return fmt.Errorf("batch %d preference: %w", batch, err)
	}
	defer preference.Close()
	workspace := uint64(cudaMatrixWorkspaceBytes)
	if err := preference.SetAttribute(cublaslt.MatmulPrefMaxWorkspaceBytes, unsafe.Pointer(&workspace), uint(unsafe.Sizeof(workspace))); err != nil {
		return fmt.Errorf("batch %d workspace preference: %w", batch, err)
	}
	var results [1]cublaslt.MatmulHeuristicResult
	count, err := p.handle.MatmulAlgoGetHeuristic(plan.desc, plan.input, plan.weight, plan.output, plan.output, preference, results[:])
	if err != nil {
		return fmt.Errorf("batch %d select algorithm: %w", batch, err)
	}
	result := results[0]
	if count != 1 || result.State != cublaslt.Success || result.WorkspaceSize > cudaMatrixWorkspaceBytes {
		return fmt.Errorf("batch %d select algorithm: no usable result", batch)
	}
	plan.algorithm = result.Algo
	plan.workspace = result.WorkspaceSize
	return nil
}

func newCUDARowMajorLayout(rows, columns uint64, leadingDimension int64) (cublaslt.MatrixLayout, error) {
	layout, err := cublaslt.NewMatrixLayout(cublaslt.R32F, rows, columns, leadingDimension)
	if err != nil {
		return 0, err
	}
	order := cublaslt.OrderRow
	if err := layout.SetAttribute(cublaslt.MatrixLayoutOrder, unsafe.Pointer(&order), uint(unsafe.Sizeof(order))); err != nil {
		_ = layout.Close()
		return 0, err
	}
	return layout, nil
}

func (p *cudaMatrixProjection) run(stream *cuda.Stream, input cudamem.Slice[float32], weight WeightSlice, output cudamem.Slice[float32], batch int) error {
	return p.runPlanSet(p.plans, stream, input, weight, output, batch)
}

func (p *cudaMatrixProjection) runPlanSet(plans []cudaMatrixPlan, stream *cuda.Stream, input cudamem.Slice[float32], weight WeightSlice, output cudamem.Slice[float32], batch int) error {
	if p == nil || stream == nil || batch <= 0 || batch >= len(plans) {
		return errors.New("cuda matrix projection: invalid launch")
	}
	// The plans describe float32 matrices. A half-precision weight holds
	// half the bytes the plan reads, and the overrun is a sticky
	// CUDA_ERROR_ILLEGAL_ADDRESS that poisons the context.
	if weight.DType() != WeightF32 {
		return fmt.Errorf("cuda matrix projection: %s weights unsupported; plans are float32", weight.DType())
	}
	plan := &plans[batch]
	alpha, beta := cublaslt.Float32Scalar(1), cublaslt.Float32Scalar(0)
	err := p.handle.Matmul(plan.desc,
		alpha, input.Ptr(), plan.input,
		weight.Ptr(), plan.weight,
		beta, output.Ptr(), plan.output,
		output.Ptr(), plan.output, &plan.algorithm,
		p.workspace.Ptr(), plan.workspace, stream.Raw())
	if err != nil {
		return fmt.Errorf("cuda matrix projection: batch %d: %w", batch, err)
	}
	return nil
}

func (p *cudaMatrixProjection) close() error {
	if p == nil {
		return nil
	}
	var err error
	sets := append([][]cudaMatrixPlan{p.plans}, p.extra...)
	for _, plans := range sets {
		for i := range plans {
			plan := &plans[i]
			if plan.output != 0 {
				err = errors.Join(err, plan.output.Close())
			}
			if plan.weight != 0 {
				err = errors.Join(err, plan.weight.Close())
			}
			if plan.input != 0 {
				err = errors.Join(err, plan.input.Close())
			}
			if plan.desc != 0 {
				err = errors.Join(err, plan.desc.Close())
			}
		}
	}
	if p.handle != 0 {
		err = errors.Join(err, p.handle.Close())
	}
	p.handle = 0
	return err
}
