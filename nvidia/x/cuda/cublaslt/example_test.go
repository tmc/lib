package cublaslt_test

import (
	"context"
	"fmt"
	"log"

	rawcublaslt "github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cublaslt"
)

func ExampleMatMulConfig() {
	cfg := cublaslt.MatMulConfig{
		ComputeType: rawcublaslt.Compute32F,
		ScaleType:   rawcublaslt.R32F,
		AType:       rawcublaslt.R16F,
		BType:       rawcublaslt.R16F,
		DType:       rawcublaslt.R16F,
		TransA:      true,
		Alpha:       1.0,
		Beta:        0.0,
	}

	fmt.Println("ComputeType:", cfg.ComputeType)
	fmt.Println("TransA:", cfg.TransA)
	fmt.Println("Alpha:", cfg.Alpha)

	// Output:
	// ComputeType: 68
	// TransA: true
	// Alpha: 1
}

func ExampleWithWorkspaceBytes() {
	opt := cublaslt.WithWorkspaceBytes(0)
	fmt.Println("configured option:", opt != nil)

	// Output:
	// configured option: true
}

func ExampleMatMulConfig_workspace() {
	cfg := cublaslt.MatMulConfig{
		ComputeType:   rawcublaslt.Compute32F,
		ScaleType:     rawcublaslt.R32F,
		AType:         rawcublaslt.R32F,
		BType:         rawcublaslt.R32F,
		DType:         rawcublaslt.R32F,
		WorkspaceSize: 1024 * 1024,
	}

	fmt.Println("WorkspaceSize:", cfg.WorkspaceSize)

	// Output:
	// WorkspaceSize: 1048576
}

func ExampleAlgoConfig() {
	// A rule preferring a CUTLASS 128x128x64 kernel.
	want := cublaslt.AlgoConfig{ID: 21, Tile: rawcublaslt.MatmulTile128x128, Stages: rawcublaslt.MatmulStages64x3}
	fmt.Println(want.ID, want.Tile, want.Stages)

	// Output:
	// 21 MatmulTile128x128 MatmulStages64x3
}

func ExamplePick() {
	var (
		h    rawcublaslt.Handle
		desc rawcublaslt.MatmulDesc
		a, b rawcublaslt.MatrixLayout
		d    rawcublaslt.MatrixLayout
		pref rawcublaslt.MatmulPreference
	)
	cands, err := cublaslt.Heuristic(h, desc, a, b, d, d, pref, 8)
	if err != nil {
		log.Fatal(err)
	}
	i, err := cublaslt.Pick(cands, func(c cublaslt.AlgoConfig) bool {
		return c.ID == 21 && c.Tile == rawcublaslt.MatmulTile128x128
	})
	if err != nil {
		log.Fatal(err)
	}
	algo := cands[i].Algo
	_ = algo // pass &algo to h.Matmul
}

func ExampleNewMatmulPlan() {
	plan, err := cublaslt.NewMatmulPlan(1, 2, 3, 4, 5, 5)
	if err != nil {
		log.Fatal(err)
	}
	plan.SetWorkspaceSize(32 << 20)
	plan.SetReductionSchemeMask(rawcublaslt.ReductionSchemeNone)
	_, ws := plan.Algo()
	fmt.Println("initial workspace:", ws)

	// Output:
	// initial workspace: 0
}

// Example multiplies two small column-major float32 matrices on the device. It
// reports the error and returns when no CUDA device is present.
func Example() {
	if err := cuda.Init(); err != nil {
		fmt.Println("CUDA unavailable:", err)
		return
	}
	devs, err := cuda.Devices()
	if err != nil || len(devs) == 0 {
		fmt.Println("no CUDA devices")
		return
	}
	dev := devs[0]

	eng, err := cublaslt.NewEngine(dev)
	if err != nil {
		fmt.Println("engine:", err)
		return
	}
	defer eng.Close()

	const m, k, n = 2, 2, 2
	a, err := cuda.Alloc[float32](dev, m*k)
	if err != nil {
		fmt.Println("alloc:", err)
		return
	}
	defer a.Close()
	b, err := cuda.Alloc[float32](dev, k*n)
	if err != nil {
		fmt.Println("alloc:", err)
		return
	}
	defer b.Close()
	d, err := cuda.Alloc[float32](dev, m*n)
	if err != nil {
		fmt.Println("alloc:", err)
		return
	}
	defer d.Close()

	if err := a.CopyFromHost([]float32{1, 2, 3, 4}); err != nil {
		fmt.Println("copy:", err)
		return
	}
	if err := b.CopyFromHost([]float32{1, 0, 0, 1}); err != nil {
		fmt.Println("copy:", err)
		return
	}

	s := dev.DefaultStream()
	if err := eng.MatMul(s, a, m, k, b, n, d); err != nil {
		fmt.Println("matmul:", err)
		return
	}
	if err := s.Synchronize(context.Background()); err != nil {
		fmt.Println("sync:", err)
		return
	}
	out := make([]float32, m*n)
	if err := d.CopyToHost(out); err != nil {
		fmt.Println("copy:", err)
		return
	}
	fmt.Println(out)
}
