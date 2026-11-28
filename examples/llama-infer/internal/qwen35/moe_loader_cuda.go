//go:build !darwin && !tpu

package qwen35

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

type gpuExpertProjection struct {
	data   cuda.Slice[byte]
	scales cuda.Slice[byte]
	global cuda.Slice[float32]
}

func (w *gpuExpertProjection) close() {
	_ = w.data.Close()
	_ = w.scales.Close()
	_ = w.global.Close()
}

type gpuMoEWeights struct {
	router, sharedGate GPUWeight
	gate, up, down     gpuExpertProjection
}

func (w *gpuMoEWeights) close() {
	if w == nil {
		return
	}
	w.router.Close()
	w.sharedGate.Close()
	w.gate.close()
	w.up.close()
	w.down.close()
}

// Selected tensor bytes plus a conservative margin for CUDA scratch, caches,
// and metadata must fit physical memory even when the expert bank uses CUDA
// managed allocations. CUDA allocations still enforce the device's limits.
func hostAvailableBytes() (int64, error) {
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0, fmt.Errorf("qwen35: query available host memory: %w", err)
	}
	for line := range strings.Lines(string(data)) {
		f := strings.Fields(line)
		if len(f) != 3 || f[0] != "MemAvailable:" || f[2] != "kB" {
			continue
		}
		available, err := strconv.ParseInt(f[1], 10, 64)
		if err != nil || available <= 0 || available > math.MaxInt64/1024 {
			return 0, fmt.Errorf("qwen35: invalid MemAvailable %q", f[1])
		}
		return available * 1024, nil
	}
	return 0, fmt.Errorf("qwen35: MemAvailable missing from /proc/meminfo")
}

func checkMoEHostMemory(idx *SafetensorsIndex, prefix string) error {
	var selected int64
	for name, tensor := range idx.Tensors {
		if name != "lm_head.weight" && !strings.HasPrefix(name, prefix) {
			continue
		}
		if strings.HasSuffix(name, ".input_scale") {
			continue
		}
		length := tensor.Entry.ByteLen()
		if length < 0 || length > math.MaxInt64-selected {
			return fmt.Errorf("qwen35: invalid size for %q", name)
		}
		selected += length
	}
	available, err := hostAvailableBytes()
	if err != nil {
		return err
	}
	const reserve = 8 << 30
	if available-reserve < selected {
		return fmt.Errorf("qwen35: %d available host bytes below %d selected tensor bytes plus %d reserve", available, selected, reserve)
	}
	return nil
}

func copyTensorBytes(f *os.File, loc LocatedTensor, dst cuda.Slice[byte], scratch []byte) error {
	if int64(dst.Len()) != loc.Entry.ByteLen() {
		return fmt.Errorf("qwen35: tensor %q payload does not match allocation", loc.Name)
	}
	offset := loc.DataOffset + loc.Entry.DataOffsets[0]
	for start := 0; start < dst.Len(); {
		end := start + min(dst.Len()-start, len(scratch))
		buf := scratch[:end-start]
		if _, err := f.ReadAt(buf, offset+int64(start)); err != nil {
			return err
		}
		if err := dst.Slice(start, end).CopyFromHost(buf); err != nil {
			return err
		}
		start = end
	}
	return nil
}

func allocExpertSlice(dev *cuda.Device, n int) (cuda.Slice[byte], error) {
	// Prefer ordinary device allocations when ample host/unified memory remains;
	// on GB10 unified memory they sustain ~1.6x higher streaming bandwidth than
	// managed allocations while keeping a 12 GiB reserve for scratch/KV.
	// Use MemAvailable rather than cuMemGetInfo so reclaimable safetensors page
	// cache does not prematurely force managed fallback.
	const deviceReserve = 12 << 30
	if avail, err := hostAvailableBytes(); err == nil && avail >= int64(n)+deviceReserve {
		if sl, err := cuda.Alloc[byte](dev, n); err == nil {
			return sl, nil
		}
	}
	return cuda.AllocManaged[byte](dev, n)
}

func planMoEWeights(dev *cuda.Device, cfg *Config, idx *SafetensorsIndex, mlp string, w *gpuMoEWeights,
	linear func(string, *GPUWeight) error, add func(string, func(*os.File, []byte) error) error,
	total *int64) error {
	if err := linear(mlp+"gate", &w.router); err != nil {
		return err
	}
	if err := linear(mlp+"shared_expert_gate", &w.sharedGate); err != nil {
		return err
	}
	for _, proj := range []struct {
		name       string
		rows, cols int
		dst        *gpuExpertProjection
	}{
		{"gate_proj", cfg.ExpertIntermediateSize, cfg.HiddenSize, &w.gate},
		{"up_proj", cfg.ExpertIntermediateSize, cfg.HiddenSize, &w.up},
		{"down_proj", cfg.HiddenSize, cfg.ExpertIntermediateSize, &w.down},
	} {
		type tensorPart struct {
			suffix string
			dtype  string
			rows   int
			cols   int
			bytes  int
			dst    *cuda.Slice[byte]
		}
		parts := []tensorPart{
			{".weight", "U8", proj.rows, proj.cols / 2, proj.rows * (proj.cols / 2), &proj.dst.data},
			{".weight_scale", "F8_E4M3", proj.rows, proj.cols / 16, proj.rows * (proj.cols / 16), &proj.dst.scales},
		}
		if cfg.isQwen3Next() {
			scaleRows, scaleCols := proj.rows/128, proj.cols/128
			parts = []tensorPart{
				{".weight", "F8_E4M3", proj.rows, proj.cols, proj.rows * proj.cols, &proj.dst.data},
				{".weight_scale_inv", "BF16", scaleRows, scaleCols, scaleRows * scaleCols * 2, &proj.dst.scales},
			}
		}
		for expert := range cfg.NumExperts {
			base := fmt.Sprintf("%sexperts.%d.%s", mlp, expert, proj.name)
			for _, part := range parts {
				name := base + part.suffix
				loc, ok := idx.Tensors[name]
				if !ok || !hasShape(loc.Entry, part.dtype, part.rows, part.cols) || loc.Entry.ByteLen() != int64(part.bytes) {
					return fmt.Errorf("qwen35: missing or incompatible expert tensor %s", name)
				}
				if err := add(name, func(f *os.File, scratch []byte) error {
					if part.dst.Len() == 0 {
						sl, err := allocExpertSlice(dev, cfg.NumExperts*part.bytes)
						if err != nil {
							return err
						}
						*part.dst = sl
						*total += int64(sl.SizeBytes())
					}
					start := expert * part.bytes
					return copyTensorBytes(f, loc, part.dst.Slice(start, start+part.bytes), scratch)
				}); err != nil {
					return err
				}
			}
			if cfg.isQwen3Next() {
				continue
			}
			name := base + ".weight_scale_2"
			loc, ok := idx.Tensors[name]
			if !ok || loc.Entry.DType != "F32" || loc.Entry.ByteLen() != 4 {
				return fmt.Errorf("qwen35: missing or incompatible NVFP4 scalar %s", name)
			}
			if err := add(name, func(f *os.File, _ []byte) error {
				if proj.dst.global.Len() == 0 {
					sl, err := cuda.Alloc[float32](dev, cfg.NumExperts)
					if err != nil {
						return err
					}
					proj.dst.global = sl
					*total += int64(sl.SizeBytes())
				}
				var bits [4]byte
				if _, err := f.ReadAt(bits[:], loc.DataOffset+loc.Entry.DataOffsets[0]); err != nil {
					return err
				}
				value := math.Float32frombits(binary.LittleEndian.Uint32(bits[:]))
				if value <= 0 || math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
					return fmt.Errorf("qwen35: invalid scale %v in %s", value, name)
				}
				return proj.dst.global.Slice(expert, expert+1).CopyFromHost([]float32{value})
			}); err != nil {
				return err
			}
		}
	}
	return nil
}

func checkMoEDevice(dev *cuda.Device) error {
	managed, err := dev.Attribute(driver.DevAttrConcurrentManagedAccess)
	if err != nil {
		return fmt.Errorf("qwen35: query concurrent managed memory: %w", err)
	}
	if managed == 0 {
		return fmt.Errorf("qwen35: MoE device requires CUDA concurrent managed memory access")
	}
	return nil
}
