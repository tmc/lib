//go:build linux

package main

import (
	_ "embed"
	"fmt"
	"os"

	"github.com/tmc/lib/examples/ds4-min/dsv4"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// dsparkDenseQ81Enabled reports whether DS4_EXPERIMENT_DSPARK_DENSE_Q81 enables
// Q8_1 activation quantization for a DSpark support projection.
// Accepted values:
//   - "1" or "all": both full-matrix and ranged support projections
//   - "full": only full-matrix support projections (encodeDense)
//   - "range": only ranged support projections (encodeDenseRange sub-slices)
func dsparkDenseQ81Enabled(ranged bool) bool {
	switch os.Getenv("DS4_EXPERIMENT_DSPARK_DENSE_Q81") {
	case "1", "all":
		return true
	case "full":
		return !ranged
	case "range":
		return ranged
	default:
		return false
	}
}

// encodeDSparkDenseQ81 projects a resident Q8_0 support weight (full or ranged
// row slice) using Q8_1 activation quantization in r.state.q80Input and the
// 8-warp __dp4a kernel ds4_q8_0_matvec_q8_1.
func encodeDSparkDenseQ81(r *cudaRuntime, tensor cudaModelTensor, input, output cuda.Slice[float32]) error {
	if r == nil || r.cudaFoundation == nil {
		return fmt.Errorf("cuda dspark dense q81: missing runtime")
	}
	if tensor.typeID != 8 || len(tensor.dimensions) != 2 || tensor.device == 0 {
		return fmt.Errorf("cuda dspark dense q81 %q: invalid Q8_0 tensor", tensor.name)
	}
	cols := input.Len()
	if cols <= 0 || cols%32 != 0 || uint64(cols) != tensor.dimensions[0] || uint64(output.Len()) != tensor.dimensions[1] {
		return fmt.Errorf("cuda dspark dense q81 %q: invalid shape %dx%d", tensor.name, cols, output.Len())
	}
	qBytes := cols / 32 * 36
	if r.state.q80Input.Len() < qBytes {
		return fmt.Errorf("cuda dspark dense q81 %q: activation scratch %d bytes, want %d", tensor.name, r.state.q80Input.Len(), qBytes)
	}
	q := r.state.q80Input.Slice(0, qBytes)
	if err := r.encodeQuantQ81(input, q, cols); err != nil {
		return err
	}
	return r.encodeQ80MatvecQ81(tensor, q, output)
}

//go:embed cuda_dspark_dense.cu
var cudaDSparkDenseSource string

//go:embed cuda_dspark_attention.cu
var cudaDSparkAttentionSource string

//go:embed cuda_dspark_input.cu
var cudaDSparkInputSource string

//go:embed cuda_dspark_head.cu
var cudaDSparkHeadSource string

func dsparkRequestOpen(r *cudaRuntime) error {
	if r == nil || r.cudaFoundation == nil {
		return dsv4.ErrClosed
	}
	if r.failed != nil {
		return r.failed
	}
	return r.checkOpen()
}

// loadMathLocked publishes a complete module only after every expected
// entrypoint exists. Caller holds w.mu. Loads use CUBIN exclusively.
func (w *cudaDSparkWeights) loadMathLocked() error {
	if w.closed || len(w.moduleCleanup) != 0 {
		return fmt.Errorf("cuda dspark math: closed owner or pending module cleanup")
	}
	if w.module != 0 {
		return nil
	}
	compiled, err := nvrtc.Compile(cudaDSparkDenseSource+"\n"+cudaDSparkAttentionSource+"\n"+cudaDSparkInputSource+"\n"+cudaDSparkHeadSource, nvrtc.WithName("cuda_dspark_math.cu"), nvrtc.WithDeviceArch(w.device))
	if err != nil {
		return err
	}
	module, _, err := compiled.LoadOutputWithLog(w.device, nvrtc.OutputCUBIN)
	var matrix = w.matrix
	module, retained, err := admitDSparkHandle(module, err, func(module driver.Module) error {
		return w.device.WithContext(func() error {
			for _, name := range []string{"ds4_dspark_matvec_f32", "ds4_dspark_attention_noncausal", "ds4_dspark_rope_tail", "ds4_dspark_store_raw", "ds4_dspark_repeat_hc", "ds4_dspark_markov_row", "ds4_dspark_markov_argmax", "ds4_dspark_confidence_input", "ds4_dspark_confidence_prefix", "ds4_dspark_confidence_probe"} {
				fn, err := module.Function(name)
				if err != nil {
					return err
				}
				if name == "ds4_dspark_matvec_f32" {
					matrix = fn
				}
			}
			return nil
		})
	}, func(module driver.Module) (bool, error) {
		released := false
		err := w.device.WithContext(func() error {
			if err := module.Close(); err != nil {
				return err
			}
			released = true
			return nil
		})
		return released, err
	})
	w.moduleCleanup = append(w.moduleCleanup, retained...)
	if err != nil {
		return err
	}
	w.module, w.matrix = module, matrix
	return nil
}

// encodeDense reads only resident admitted support weights. It serializes
// module publication/close, but enqueues on the consuming request's stream.
// F32 uses its own device reduction; F16/Q8_0 use the existing native math.
// None of these paths invokes the CPU support reference.
func (w *cudaDSparkWeights) encodeDense(r *cudaRuntime, name string, input, output cuda.Slice[float32]) error {
	return w.encodeDenseRange(r, name, 0, output.Len(), input, output)
}

// encodeDenseRange selects contiguous output rows without repacking the
// immutable weights. Grouped attention A uses one rank slice per head group.
func (w *cudaDSparkWeights) encodeDenseRange(r *cudaRuntime, name string, first, count int, input, output cuda.Slice[float32]) error {
	if err := dsparkRequestOpen(r); err != nil {
		return err
	}
	if w == nil || r == nil || r.cudaFoundation == nil || r.device == nil {
		return fmt.Errorf("cuda dspark dense: missing owner or request")
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	tensor, ok := w.tensors[name]
	if w.closed || r.device != w.device || !ok || len(tensor.dimensions) != 2 || first < 0 || count < 1 || uint64(first) > tensor.dimensions[1] || uint64(count) > tensor.dimensions[1]-uint64(first) || tensor.bytes%tensor.dimensions[1] != 0 || input.Ptr() == 0 || output.Ptr() == 0 || uint64(input.Len()) != tensor.dimensions[0] || output.Len() != count {
		return fmt.Errorf("cuda dspark dense: closed owner or shape/device mismatch")
	}
	totalRows := tensor.dimensions[1]
	stride := tensor.bytes / totalRows
	tensor.device += driver.DevicePtr(uint64(first) * stride)
	tensor.bytes = uint64(count) * stride
	tensor.dimensions = []uint64{tensor.dimensions[0], uint64(count)}
	switch tensor.typeID {
	case 1:
		return r.cudaFoundation.encodeF16Matvec(tensor, input, output)
	case 8:
		ranged := first != 0 || uint64(count) != totalRows
		if dsparkDenseQ81Enabled(ranged) {
			return encodeDSparkDenseQ81(r, tensor, input, output)
		}
		// The one-barrier reduction was qualified on GB10.
		oneBarrier := w.q80OneBarrier && r.major == 12 && r.minor == 1
		return r.cudaFoundation.encodeQ80MatvecReduction(tensor, input, output, oneBarrier)
	case 0:
	default:
		return fmt.Errorf("cuda dspark dense: unsupported type %d", tensor.typeID)
	}
	if err := w.loadMathLocked(); err != nil {
		return err
	}
	return r.withContext(func() error {
		return cuda.RawKernel(w.matrix).Grid(uint32(tensor.dimensions[1]), 1, 1).Block(256, 1, 1).On(r.stream()).Launch(tensor.device, input, output, uint32(tensor.dimensions[0]))
	})
}
