package main

import (
	_ "embed"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

//go:embed serve_step_f32.cu
var serveStepF32CUDA string

// serveStepF32Kernels are the float32-compute step's kernels.
type serveStepF32Kernels struct {
	RMSNorm   *cuda.Kernel `cuda:"ServeRMSNormF32"`
	RoPEStore *cuda.Kernel `cuda:"ServeRoPEStoreF32"`
	Attention *cuda.Kernel `cuda:"ServeAttentionF32"`
	SwiGLU    *cuda.Kernel `cuda:"ServeSwiGLUF32"`
	MatmulW16 *cuda.Kernel `cuda:"ServeMatmulW16"`
	GemmW16   *cuda.Kernel `cuda:"ServeGemmW16"`
}

// serveMatmulWarps is the warps per block ServeMatmulW16 launches with,
// one output column each, and serveMatmulRows its rows per block, the
// MATMUL_ROWS of serve_step.cu.
const (
	serveMatmulWarps = 8
	serveMatmulRows  = 8
)

// serveGemmBM and serveGemmBN are the rows and columns of y one
// ServeGemmW16 block computes, and serveGemmThreads its block size: the
// GEMM_BM, GEMM_BN and GEMM_THREADS of serve_step_f32.cu.
const (
	serveGemmBM      = 64
	serveGemmBN      = 64
	serveGemmThreads = 256
)

// matmulF32 launches y[r] (+)= x[r] · wᵀ for rows rows of k-value float32
// x and n-by-k bfloat16 weights w. Up to serveMatmulRows rows it uses
// ServeMatmulW16, which reads the weights once; past that it uses
// ServeGemmW16, which reads them once per serveGemmBM rows rather than
// once per serveMatmulRows.
func (s *CheckpointServeStep) matmulF32(x driver.DevicePtr, w driver.DevicePtr, y driver.DevicePtr, rows, n, k int, accumulate bool) error {
	if k%8 != 0 {
		return fmt.Errorf("matmul f32: k %d is not a multiple of 8", k)
	}
	acc := int32(0)
	if accumulate {
		acc = 1
	}
	if rows > serveMatmulRows {
		return cuda.OwnedKernel(s.kf.GemmW16).On(s.stream).
			Grid(uint32((n+serveGemmBN-1)/serveGemmBN), uint32((rows+serveGemmBM-1)/serveGemmBM), 1).Block(serveGemmThreads, 1, 1).
			Launch(x, w, y, int32(rows), int32(n), int32(k), acc)
	}
	grid := uint32((n + serveMatmulWarps - 1) / serveMatmulWarps)
	tiles := uint32((rows + serveMatmulRows - 1) / serveMatmulRows)
	return cuda.OwnedKernel(s.kf.MatmulW16).On(s.stream).Grid(grid, tiles, 1).Block(serveMatmulWarps*32, 1, 1).
		Launch(x, w, y, int32(rows), int32(n), int32(k), acc)
}

// launchGraphBodyF32 is launchGraphBody for the float32-compute step.
func (s *CheckpointServeStep) launchGraphBodyF32(m, mo int) error {
	topo := s.topo
	R := s.stepMaxRows()
	tokens, slots, pos := s.io.Slice(0, R), s.io.Slice(R, 2*R), s.io.Slice(2*R, 3*R)
	outIdx, outTokens := s.io.Slice(3*R, 4*R), s.io.Slice(4*R, 5*R)
	k := func(fn *cuda.Kernel) *cuda.Launcher { return cuda.OwnedKernel(fn).On(s.stream) }
	h, inter, hd := topo.HiddenSize, topo.IntermediateSize, topo.HeadDim
	qH, kvH := topo.NumAttentionHeads, topo.NumKeyValueHeads
	qDim := qH * hd
	qkvDim := qDim + 2*kvH*hd
	layers, maxSeq := int32(topo.NumLayers), int32(s.maxSeqLen)
	eps := float32(topo.NormEps)
	if eps <= 0 {
		eps = 1e-5
	}
	scale := float32(1 / math.Sqrt(float64(hd)))
	var noRows cuda.Slice[int32]
	attnThreads := uint32(s.attentionThreads())
	attnTile := int32(s.attentionTile(int(attnThreads)))
	attnShared := s.attentionSharedForThreads(int(attnThreads))

	if err := k(s.k.Embed).Grid(uint32(m), 1, 1).Block(256, 1, 1).Launch(s.embed, tokens, s.x, int32(h)); err != nil {
		return err
	}
	for i, l := range s.layers {
		if err := k(s.kf.RMSNorm).Grid(uint32(m), 1, 1).Block(256, 1, 1).Launch(s.x, noRows, l.inNorm, s.normXF32, int32(h), eps); err != nil {
			return err
		}
		if err := s.matmulF32(s.normXF32.Ptr(), l.qkv, s.qkv.Ptr(), m, qkvDim, h, false); err != nil {
			return err
		}
		if err := k(s.kf.RoPEStore).Grid(uint32(m), 1, 1).Block(256, 1, 1).
			Launch(s.qkv, s.invFreq, slots, pos, s.kCacheF32, s.vCacheF32, int32(qH), int32(kvH), int32(hd), maxSeq, int32(i), layers); err != nil {
			return err
		}
		if err := k(s.kf.Attention).Grid(uint32(kvH), uint32(m), 1).Block(attnThreads, 1, 1).SharedMem(attnShared).
			Launch(s.qkv, s.kCacheF32, s.vCacheF32, slots, pos, s.attnF32, int32(qH), int32(kvH), int32(hd), maxSeq, attnTile, int32(i), layers, scale); err != nil {
			return err
		}
		if err := s.matmulF32(s.attnF32.Ptr(), l.o, s.x.Ptr(), m, h, qDim, true); err != nil {
			return err
		}
		if err := k(s.kf.RMSNorm).Grid(uint32(m), 1, 1).Block(256, 1, 1).Launch(s.x, noRows, l.postNorm, s.normXF32, int32(h), eps); err != nil {
			return err
		}
		if err := s.matmulF32(s.normXF32.Ptr(), l.gateUp, s.gu.Ptr(), m, 2*inter, h, false); err != nil {
			return err
		}
		if err := k(s.kf.SwiGLU).Grid(uint32((inter+255)/256), uint32(m), 1).Block(256, 1, 1).Launch(s.gu, s.actF32, int32(inter)); err != nil {
			return err
		}
		if err := s.matmulF32(s.actF32.Ptr(), l.down, s.x.Ptr(), m, h, inter, true); err != nil {
			return err
		}
	}
	if mo == 0 {
		return nil
	}
	if err := k(s.kf.RMSNorm).Grid(uint32(mo), 1, 1).Block(256, 1, 1).Launch(s.x, outIdx, s.norm, s.normXF32, int32(h), eps); err != nil {
		return err
	}
	if err := s.matmulF32(s.normXF32.Ptr(), s.lmHead, s.logits.Ptr(), mo, topo.VocabSize, h, false); err != nil {
		return err
	}
	return k(s.k.Argmax).Grid(uint32(mo), 1, 1).Block(1024, 1, 1).Launch(s.logits, outTokens, int32(topo.VocabSize))
}
