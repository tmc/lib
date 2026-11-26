//go:build linux && !tpu

package main

import (
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	stepplan "github.com/tmc/lib/nvidia/x/ir/plan"
)

func syntheticInt32Slice(t *testing.T, n int) cuda.Slice[int32] {
	t.Helper()
	type sliceLayout struct {
		ptr      driver.DevicePtr
		len      int
		cap      int
		elemSize uintptr
		alloc    uintptr
	}
	var s cuda.Slice[int32]
	if unsafe.Sizeof(s) != unsafe.Sizeof(sliceLayout{}) {
		t.Fatalf("cudamem.Slice[int32] size=%d, want %d", unsafe.Sizeof(s), unsafe.Sizeof(sliceLayout{}))
	}
	*(*sliceLayout)(unsafe.Pointer(&s)) = sliceLayout{
		len:      n,
		cap:      n,
		elemSize: unsafe.Sizeof(int32(0)),
	}
	if s.Cap() != n {
		t.Fatalf("syntheticInt32Slice Cap()=%d, want %d", s.Cap(), n)
	}
	return s
}

func TestStepPlanBindServeCUDALinux(t *testing.T) {
	dimsBF16 := stepplan.DefaultLlama1BModelDims()
	dimsFP8 := dimsBF16
	dimsFP8.DType = "fp8"

	shapes := []serveShape{
		{rows: 1, outputs: 1, singles: 1, tiles: false},
		{rows: 4, outputs: 4, singles: 4, tiles: false},
		{rows: 16, outputs: 16, singles: 16, tiles: false},
		{rows: 64, outputs: 64, singles: 64, tiles: false},
		{rows: 416, outputs: 1, singles: 0, tiles: true},
		{rows: 512, outputs: 2, singles: 1, tiles: true},
		{rows: 2048, outputs: 1, singles: 0, tiles: true},
		{rows: 4096, outputs: 1, singles: 0, tiles: true},
	}

	for _, dims := range []stepplan.ModelDims{dimsBF16, dimsFP8} {
		const maxRows = 4096
		step := &serveStep{
			serveShared: serveShared{
				cfg: ModelConfig{
					HiddenSize:        dims.Hidden,
					IntermediateSize:  dims.Intermediate,
					NumHiddenLayers:   dims.Layers,
					NumAttentionHeads: dims.Heads,
					NumKeyValueHeads:  dims.KVHeads,
					VocabSize:         dims.Vocab,
					MaxSeqLen:         4096,
				},
				maxRows:    maxRows,
				layerRange: serveLayerRange{0, dims.Layers},
				layers:     make([]serveLayer, dims.Layers),
			},
			fp8: dims.DType == "fp8",
			io:  syntheticInt32Slice(t, ioOut*maxRows+maxRows),
		}
		for _, sh := range shapes {
			bk := stepplan.BucketKey{
				DecodeRows: sh.singles,
				PromptRows: max(0, sh.rows-sh.singles),
				PaddedRows: sh.rows,
				OutputRows: sh.outputs,
				SingleRows: sh.singles,
				Tiles:      sh.tiles,
			}
			lowered := stepplan.LowerServeOps(dims, bk)
			realOps := step.ops(sh)
			if len(lowered) != len(realOps) {
				t.Fatalf("dtype=%s sh=%+v: len(LowerServeOps)=%d, len(step.ops)=%d", dims.DType, sh, len(lowered), len(realOps))
			}
			for i := range lowered {
				if lowered[i].Stage != realOps[i].name {
					t.Fatalf("dtype=%s sh=%+v op[%d]: stage=%q, want step.ops name=%q", dims.DType, sh, i, lowered[i].Stage, realOps[i].name)
				}
				switch lowered[i].Stage {
				case "norm", "final-norm":
					// normThreads is local to newServeStepWithSettings (checked via AST in
					// TestStepPlanExpressivenessServeCUDA), so verify against the formula
					// step.cfg.HiddenSize/8 here.
					wantBlock := [3]uint32{uint32(step.cfg.HiddenSize / 8), 1, 1}
					if lowered[i].Block != wantBlock {
						t.Fatalf("dtype=%s sh=%+v op[%d] (%s): Block=%v, want %v", dims.DType, sh, i, lowered[i].Stage, lowered[i].Block, wantBlock)
					}
				case "attention":
					// Verify attention Grid[2] and Block[0] against step.attentionSplits
					// and serveAttentionThreads.
					wantSplits := uint32(step.attentionSplits(sh.rows))
					wantGrid := [3]uint32{uint32(step.cfg.NumKeyValueHeads), uint32(sh.singles), wantSplits}
					wantBlock := [3]uint32{serveAttentionThreads, 1, 1}
					if lowered[i].Grid != wantGrid || lowered[i].Block != wantBlock {
						t.Fatalf("dtype=%s sh=%+v op[%d] (attention): Grid=%v Block=%v, want Grid=%v Block=%v",
							dims.DType, sh, i, lowered[i].Grid, lowered[i].Block, wantGrid, wantBlock)
					}
				}
			}
		}
	}
}
