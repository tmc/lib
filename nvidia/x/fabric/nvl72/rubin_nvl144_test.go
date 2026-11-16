package nvl72

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

func TestRubinNVL144AllReduceResidualRMSNorm(t *testing.T) {
	// 1. Verify a 144-rank configuration and Reference across 144 ranks.
	const (
		ranks144 = 144
		rows     = 2
		cols     = 64
	)
	k144 := RubinNVL144AllReduceResidualRMSNorm{
		NumRanks:  ranks144,
		HiddenDim: cols,
		Eps:       1e-5,
		Threads:   64,
	}
	cudaSrc, err := k144.CUDA()
	if err != nil {
		t.Fatalf("k144.CUDA: %v", err)
	}
	for _, want := range []string{
		"NUM_RANKS = 144",
		"sm_107f",
		"eg_rubin_multimem_ld_reduce_relaxed_sys_add_f32",
		"eg_rubin_multimem_st_relaxed_sys_f32",
	} {
		if !strings.Contains(cudaSrc, want) {
			t.Fatalf("CUDA() missing %q", want)
		}
	}
	fileSrc, err := k144.CUDAFile()
	if err != nil {
		t.Fatalf("k144.CUDAFile: %v", err)
	}
	for _, want := range []string{
		"multimem.ld_reduce.relaxed.sys.global.add.f32",
		"multimem.st.relaxed.sys.global.f32",
	} {
		if !strings.Contains(fileSrc, want) {
			t.Fatalf("CUDAFile() missing %q", want)
		}
	}

	totalElems := rows * cols
	partials144 := make([][]float32, ranks144)
	for r := 0; r < ranks144; r++ {
		partials144[r] = make([]float32, totalElems)
		for i := 0; i < totalElems; i++ {
			partials144[r][i] = float32(((r+i)%5)-2) * 0.125
		}
	}
	residual := make([]float32, totalElems)
	for i := range residual {
		residual[i] = float32((i%7)-3) * 0.25
	}
	weight := make([]float32, cols)
	for c := range weight {
		weight[c] = 1.0 + float32((c%5)-2)*0.125
	}
	sum144, norm144, err := k144.Reference(partials144, residual, weight)
	if err != nil {
		t.Fatalf("k144.Reference: %v", err)
	}
	if len(sum144) != totalElems || len(norm144) != totalElems {
		t.Fatalf("Reference output lengths = (%d, %d), want %d", len(sum144), len(norm144), totalElems)
	}

	// 2. Execute across 8 simulated ranks on host via cudahostemu.RunMultiRank.
	const emuRanks = 8
	k8 := RubinNVL144AllReduceResidualRMSNorm{
		Name:      "rubin_nvl144_ar_rmsnorm_emu8",
		Target:    "sm_107f",
		NumRanks:  emuRanks,
		HiddenDim: cols,
		Eps:       1e-5,
		Threads:   64,
	}
	src8, err := k8.CUDAFile()
	if err != nil {
		t.Fatalf("k8.CUDAFile: %v", err)
	}

	partials8 := make([][]float32, emuRanks)
	symPartialsFlat := make([]float32, emuRanks*totalElems)
	for r := 0; r < emuRanks; r++ {
		partials8[r] = make([]float32, totalElems)
		for i := 0; i < totalElems; i++ {
			// Exact dyadic rationals for bit-accurate float32 reduction across ranks.
			v := float32(((r+1)*(i+1))%7-3) * 0.25
			partials8[r][i] = v
			symPartialsFlat[r*totalElems+i] = v
		}
	}
	wantSum, wantNorm, err := k8.Reference(partials8, residual, weight)
	if err != nil {
		t.Fatalf("k8.Reference: %v", err)
	}

	symInBytes := f32Bytes(symPartialsFlat)
	resBytes := f32Bytes(residual)
	wBytes := f32Bytes(weight)
	sumOutBytes := hostemu.Poison(emuRanks * totalElems * 4)
	normOutBytes := hostemu.Poison(emuRanks * totalElems * 4)

	grid, block := k8.Grid(rows)
	err = hostemu.RunMultiRank(context.Background(), src8, emuRanks, hostemu.Launch{
		Kernel: k8.Name,
		Grid:   hostemu.Dim3{X: grid[0], Y: grid[1], Z: grid[2]},
		Block:  hostemu.Dim3{X: block[0], Y: block[1], Z: block[2]},
	},
		hostemu.IntArg(rows),
		hostemu.BufferArg("sym_partials", "float", symInBytes),
		hostemu.BufferArg("residual", "float", resBytes),
		hostemu.BufferArg("weight", "float", wBytes),
		hostemu.BufferArg("sum_out", "float", sumOutBytes),
		hostemu.BufferArg("norm_out", "float", normOutBytes),
	)
	if errors.Is(err, hostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("RunMultiRank: %v", err)
	}

	gotSum := bytesF32(sumOutBytes)
	gotNorm := bytesF32(normOutBytes)
	for r := 0; r < emuRanks; r++ {
		for i := 0; i < totalElems; i++ {
			gSum := gotSum[r*totalElems+i]
			wSum := wantSum[i]
			if math.Float32bits(gSum) != math.Float32bits(wSum) {
				t.Fatalf("rank %d sum_out[%d] = %v (%#08x), want %v (%#08x)",
					r, i, gSum, math.Float32bits(gSum), wSum, math.Float32bits(wSum))
			}
			gNorm := gotNorm[r*totalElems+i]
			wNorm := wantNorm[i]
			if math.Abs(float64(gNorm-wNorm)) > 1e-6 {
				t.Fatalf("rank %d norm_out[%d] = %v, want %v", r, i, gNorm, wNorm)
			}
		}
	}
}
