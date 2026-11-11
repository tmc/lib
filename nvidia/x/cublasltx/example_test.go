package cublasltx_test

import (
	"context"
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/x/cublasltx"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

func ExampleMatMulConfig() {
	cfg := cublasltx.MatMulConfig{
		ComputeType: cublaslt.Compute32F,
		ScaleType:   cublaslt.R32F,
		AType:       cublaslt.R16F,
		BType:       cublaslt.R16F,
		DType:       cublaslt.R16F,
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
	opt := cublasltx.WithWorkspaceBytes(0)
	fmt.Println("configured option:", opt != nil)

	// Output:
	// configured option: true
}

func ExampleMatMulConfig_workspace() {
	cfg := cublasltx.MatMulConfig{
		ComputeType:   cublaslt.Compute32F,
		ScaleType:     cublaslt.R32F,
		AType:         cublaslt.R32F,
		BType:         cublaslt.R32F,
		DType:         cublaslt.R32F,
		WorkspaceSize: 1024 * 1024,
	}

	fmt.Println("WorkspaceSize:", cfg.WorkspaceSize)

	// Output:
	// WorkspaceSize: 1048576
}

func ExampleAlgoConfig() {
	// A rule preferring a CUTLASS 128x128x64 kernel.
	want := cublasltx.AlgoConfig{ID: 21, Tile: cublaslt.MatmulTile128x128, Stages: cublaslt.MatmulStages64x3}
	fmt.Println(want.ID, want.Tile, want.Stages)

	// Output:
	// 21 MatmulTile128x128 MatmulStages64x3
}

func ExamplePick() {
	var (
		h    cublaslt.Handle
		desc cublaslt.MatmulDesc
		a, b cublaslt.MatrixLayout
		d    cublaslt.MatrixLayout
		pref cublaslt.MatmulPreference
	)
	cands, err := cublasltx.Heuristic(h, desc, a, b, d, d, pref, 8)
	if err != nil {
		log.Fatal(err)
	}
	i, err := cublasltx.Pick(cands, func(c cublasltx.AlgoConfig) bool {
		return c.ID == 21 && c.Tile == cublaslt.MatmulTile128x128
	})
	if err != nil {
		log.Fatal(err)
	}
	algo := cands[i].Algo
	_ = algo // pass &algo to h.Matmul
}

func ExampleNewMatmulPlan() {
	plan, err := cublasltx.NewMatmulPlan(1, 2, 3, 4, 5, 5)
	if err != nil {
		log.Fatal(err)
	}
	plan.SetWorkspaceSize(32 << 20)
	plan.SetReductionSchemeMask(cublaslt.ReductionSchemeNone)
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

	eng, err := cublasltx.NewEngine(dev)
	if err != nil {
		fmt.Println("engine:", err)
		return
	}
	defer eng.Close()

	const m, k, n = 2, 2, 2
	a, err := cudamem.Alloc[float32](dev, m*k)
	if err != nil {
		fmt.Println("alloc:", err)
		return
	}
	defer a.Free()
	b, err := cudamem.Alloc[float32](dev, k*n)
	if err != nil {
		fmt.Println("alloc:", err)
		return
	}
	defer b.Free()
	d, err := cudamem.Alloc[float32](dev, m*n)
	if err != nil {
		fmt.Println("alloc:", err)
		return
	}
	defer d.Free()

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
