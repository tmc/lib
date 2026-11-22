//go:build !darwin && !tpu

package main

import (
	_ "embed"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

//go:embed serve_nvfp4_kv.cu
var serveNVFP4KVKernelsCUDA string

// serveNVFP4KVKernels names the entry points of serve_nvfp4_kv.cu.
type serveNVFP4KVKernels struct {
	RoPEStore            *cuda.Kernel `cuda:"ServeNVFP4RoPEStore"`
	CommitV              *cuda.Kernel `cuda:"ServeNVFP4CommitV"`
	DecodeAttention4_64  *cuda.Kernel `cuda:"ServeNVFP4DecodeAttention4_64"`
	DecodeAttention8_64  *cuda.Kernel `cuda:"ServeNVFP4DecodeAttention8_64"`
	DecodeAttention4_128 *cuda.Kernel `cuda:"ServeNVFP4DecodeAttention4_128"`
	DecodeAttention8_128 *cuda.Kernel `cuda:"ServeNVFP4DecodeAttention8_128"`
	PrefillAttention64   *cuda.Kernel `cuda:"ServeNVFP4PrefillAttention64"`
}

func loadServeNVFP4KVKernels(dev *cuda.Device) (*cuda.Module, error) {
	compiled, err := nvrtc.Compile(
		serveNVFP4KVKernelsCUDA,
		nvrtc.WithName("serve_nvfp4_kv.cu"),
		nvrtc.WithDeviceArch(dev),
	)
	if err != nil {
		return nil, fmt.Errorf("compile serve_nvfp4_kv.cu: %w", err)
	}
	return loadCUDAProgram(dev, compiled)
}

func (k *serveNVFP4KVKernels) decodeAttentionFor(group, headDim int) (*cuda.Kernel, error) {
	switch {
	case group <= 4 && headDim == 64:
		return k.DecodeAttention4_64, nil
	case group <= 8 && headDim == 64:
		return k.DecodeAttention8_64, nil
	case group <= 4 && headDim == 128:
		return k.DecodeAttention4_128, nil
	case group <= 8 && headDim == 128:
		return k.DecodeAttention8_128, nil
	default:
		return nil, fmt.Errorf("nvfp4 kv: unsupported decode attention shape group=%d head_dim=%d", group, headDim)
	}
}

func (s *serveStep) nvfp4MutantForLayer(layer int) int32 {
	if s.nvfp4MutantMask == 0 {
		return 0
	}
	if s.nvfp4MutantLayerMask != 0 && (s.nvfp4MutantLayerMask&(1<<uint(layer))) == 0 {
		return 0
	}
	return s.nvfp4MutantMask
}

func (s *serveStep) launchNVFP4RoPEAndCommitV(
	k func(*cuda.Kernel) *cuda.Launcher,
	m int, slots, pos cuda.Slice[int32], xScale, wScale driver.DevicePtr,
	qH, kvH, hd, layer int, layers int32,
) error {
	mut := s.nvfp4MutantForLayer(layer)
	if err := k(s.nvfp4K.RoPEStore).Grid(uint32(m), 1, 1).Block(256, 1, 1).
		Launch(s.qkv, s.invFreq, slots, pos, xScale, wScale, s.nvfp4Pages, s.nvfp4Sink,
			int32(qH), int32(kvH), int32(hd), int32(s.nvfp4MaxPages), int32(layer), layers, s.nvfp4SinkTokens, mut); err != nil {
		return err
	}
	return k(s.nvfp4K.CommitV).Grid(uint32(s.slots), uint32(kvH), 1).Block(64, 1, 1).
		Launch(s.qkv, slots, pos, s.nvfp4SlotMaxPos, s.nvfp4Pages, s.nvfp4Recent,
			int32(m), int32(qH), int32(kvH), int32(hd), int32(s.nvfp4MaxPages), int32(layer), layers, s.nvfp4RecentTokens, mut)
}

func (s *serveStep) launchNVFP4DecodeAttention(
	k func(*cuda.Kernel) *cuda.Launcher,
	kvH, ms, splits int, single, slots, pos cuda.Slice[int32],
	qH, layer int, layers int32, scale float32,
) error {
	mut := s.nvfp4MutantForLayer(layer)
	return k(s.nvfp4Attention).Grid(uint32(kvH), uint32(ms), uint32(splits)).Block(serveAttentionThreads, 1, 1).
		Launch(s.qkv, s.nvfp4Pages, s.nvfp4Recent, s.nvfp4Sink, single, slots, pos, s.nvfp4SlotMaxPos, s.attn, s.partial,
			int32(qH), int32(kvH), int32(s.nvfp4MaxPages), int32(layer), layers, scale, s.nvfp4SinkTokens, s.nvfp4RecentTokens, mut)
}

func (s *serveStep) launchNVFP4PrefillAttention(
	k func(*cuda.Kernel) *cuda.Launcher,
	kvH, m int, slots, pos, tiles, ntiles cuda.Slice[int32],
	qH, layer int, layers int32, scale float32,
) error {
	mut := s.nvfp4MutantForLayer(layer)
	return k(s.nvfp4K.PrefillAttention64).Grid(uint32(kvH), uint32(m/2), 1).Block(128, 1, 1).
		Launch(s.qkv, s.nvfp4Pages, s.nvfp4Recent, s.nvfp4Sink, slots, pos, s.nvfp4SlotMaxPos, tiles, ntiles, s.attn,
			int32(qH), int32(kvH), int32(s.nvfp4MaxPages), int32(layer), layers, scale, s.nvfp4SinkTokens, s.nvfp4RecentTokens, mut)
}
