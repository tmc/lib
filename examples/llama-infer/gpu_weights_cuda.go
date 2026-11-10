//go:build !darwin && !tpu

package main

import (
	"encoding/binary"
	"fmt"
	"reflect"
	"strings"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// A WeightSlice is device storage for one weight tensor.
//
// The stored dtype is a property of the slice rather than of its Go type, so a
// half model and a float32 model differ in how many bytes each weight occupies
// and in which kernel reads it, not in the shape of the code that launches it.
// It satisfies cudalaunch.DevicePtrProvider, so a launch site passes it exactly
// as it passed a cudamem.Slice.
//
// The zero value is an absent weight: Len reports 0 and Ptr reports the null
// device pointer, which is what the kernels test for an optional bias or norm.
type WeightSlice struct {
	dtype WeightDType
	elems int
	f32   cudamem.Slice[float32]
	half  cudamem.Slice[uint16]
}

// Ptr returns the device address of the weight data.
func (w WeightSlice) Ptr() driver.DevicePtr {
	if w.dtype == WeightF32 {
		return w.f32.Ptr()
	}
	return w.half.Ptr()
}

// Len returns the number of weights, not the number of bytes.
//
// Callers use this to decide whether an optional tensor is present, so it must
// not change meaning with the stored dtype.
func (w WeightSlice) Len() int { return w.elems }

// Bytes returns the device memory the weights should occupy.
//
// It is computed from the element count and the stored dtype, not read back
// from the allocator, so it is a restatement of what the slice was asked for.
// A test that wants to show the allocation actually shrank must measure it
// with a cudamem.Tracker instead.
func (w WeightSlice) Bytes() int { return w.elems * w.dtype.Bytes() }

// DType returns the dtype the weights are actually stored in.
func (w WeightSlice) DType() WeightDType { return w.dtype }

// uploadWeights copies host into device memory in mode d.
//
// A checkpoint tensor that is already stored in d's dtype is copied through
// without conversion; only a float32 source is rounded, and only once. host is
// the float32 view, which is what the reference loader produces.
func uploadWeights(arena *cudamem.Arena, d WeightDType, host []float32) (WeightSlice, error) {
	if err := d.check(); err != nil {
		return WeightSlice{}, err
	}
	if len(host) == 0 {
		return WeightSlice{dtype: d}, nil
	}
	if d == WeightF32 {
		s := cudamem.AllocIn[float32](arena, "model-weight", len(host))
		if err := arena.Err(); err != nil {
			return WeightSlice{}, err
		}
		if err := s.CopyFromHost(host); err != nil {
			return WeightSlice{}, err
		}
		return WeightSlice{dtype: d, elems: len(host), f32: s}, nil
	}

	// Half storage: allocate and copy the 16-bit words directly, so the device
	// never holds a float32 copy of the tensor even transiently.
	ws, err := uploadAdjacent(arena, d, packHalf(d, host))
	if err != nil {
		return WeightSlice{}, err
	}
	return ws[0], nil
}

// packHalf rounds host once to the 16-bit words of half dtype d.
func packHalf(d WeightDType, host []float32) []uint16 {
	packed := make([]uint16, len(host))
	for i, v := range host {
		if d == WeightF16 {
			packed[i] = float32ToFloat16(v)
		} else {
			packed[i] = float32ToBfloat16(v)
		}
	}
	return packed
}

// uploadAdjacent uploads parts, each packed in half dtype d, into one
// allocation and returns a view of each, in order. The serving step reads
// adjacent query, key and value views, and gate and up views, as one
// concatenated projection (see adjacentHalf), so it needs no copy of them.
func uploadAdjacent(arena *cudamem.Arena, d WeightDType, parts ...[]uint16) ([]WeightSlice, error) {
	n := 0
	for _, p := range parts {
		n += len(p)
	}
	s := cudamem.AllocIn[uint16](arena, "model-weight", n)
	if err := arena.Err(); err != nil {
		return nil, err
	}
	ws := make([]WeightSlice, len(parts))
	off := 0
	for i, p := range parts {
		v := s.Slice(off, off+len(p))
		if err := v.CopyFromHost(p); err != nil {
			return nil, err
		}
		ws[i] = WeightSlice{dtype: d, elems: len(p), half: v}
		off += len(p)
	}
	return ws, nil
}

// uploadGroup uploads hosts in mode d, adjacently in one allocation when d
// is half precision and every tensor is present (see uploadAdjacent), and
// one allocation each otherwise.
func uploadGroup(arena *cudamem.Arena, d WeightDType, hosts ...[]float32) ([]WeightSlice, error) {
	adjacent := d != WeightF32
	for _, h := range hosts {
		adjacent = adjacent && len(h) > 0
	}
	if !adjacent {
		ws := make([]WeightSlice, len(hosts))
		for i, h := range hosts {
			var err error
			if ws[i], err = uploadWeights(arena, d, h); err != nil {
				return nil, err
			}
		}
		return ws, nil
	}
	parts := make([][]uint16, len(hosts))
	for i, h := range hosts {
		parts[i] = packHalf(d, h)
	}
	return uploadAdjacent(arena, d, parts...)
}

// adjacentHalf returns ws as one slice if they are half-precision views,
// in order and without gaps, of one allocation; see adjacentSpans.
func adjacentHalf(ws ...WeightSlice) (cudamem.Slice[uint16], bool) {
	if len(ws) == 0 || ws[0].dtype == WeightF32 {
		return cudamem.Slice[uint16]{}, false
	}
	spans := make([]weightSpan, len(ws))
	for i, w := range ws {
		if w.dtype != ws[0].dtype || w.half.Len() != w.elems {
			return cudamem.Slice[uint16]{}, false
		}
		spans[i] = weightSpan{ptr: uint64(w.half.Ptr()), elems: w.elems, cap: w.half.Cap()}
	}
	n, ok := adjacentSpans(spans)
	if !ok {
		return cudamem.Slice[uint16]{}, false
	}
	return ws[0].half.Slice(0, n), true
}

// WeightBytes returns the total device memory the model's weights occupy.
//
// It counts weights only. KV cache, scratchpad and any workspace are allocated
// elsewhere and reported separately, because a weight-storage change should not
// be credited with memory it did not save.
func (w *GPUModelWeights) WeightBytes() int {
	if w == nil {
		return 0
	}
	n := w.EmbedTokens.Bytes() + w.Norm.Bytes() + w.fp8w.bytes()
	if w.LMHead.Ptr() != w.EmbedTokens.Ptr() {
		n += w.LMHead.Bytes()
	}
	for i := range w.Layers {
		l := &w.Layers[i]
		for _, s := range []WeightSlice{
			l.InputNorm, l.PostNorm, l.WQ, l.WK, l.WV,
			l.QBias, l.KBias, l.VBias, l.WO, l.WGate, l.WUp, l.WDown,
		} {
			n += s.Bytes()
		}
	}
	return n
}

// DType returns the dtype the model's weights are stored in.
func (w *GPUModelWeights) DType() WeightDType {
	if w == nil {
		return WeightF32
	}
	return w.dtype
}

// bindWeightKernels resolves the Kernels struct against mod for weight dtype d.
//
// Fields tagged weights:"yes" have one entry point per dtype and resolve to the
// suffixed name; the rest read no weights and have a single entry point. A
// missing kernel is an error rather than a fallback to the float32 name, so a
// module that was compiled without half support fails the load instead of
// silently running in float32 while reporting f16.
func bindWeightKernels(mod *cuda.Module, d WeightDType, kernels *Kernels) error {
	if err := d.check(); err != nil {
		return err
	}
	rv := reflect.ValueOf(kernels).Elem()
	rt := rv.Type()
	for i := 0; i < rt.NumField(); i++ {
		f := rt.Field(i)
		name := f.Tag.Get("cuda")
		if name == "" {
			return fmt.Errorf("kernel field %s has no cuda tag", f.Name)
		}
		if f.Tag.Get("weights") == "yes" {
			name += d.Suffix()
		}
		fn, err := mod.Function(name)
		if err != nil {
			return fmt.Errorf("bind kernel %q (field %s, weights %s): %w", name, f.Name, d, err)
		}
		rv.Field(i).Set(reflect.ValueOf(fn))
	}
	return nil
}

// weightKernelNames returns every kernel name the module must export for d.
//
// It is what the host-side kernel source check compares against, so that a
// kernel added to Kernels without a matching device entry point is caught
// without a GPU.
func weightKernelNames(d WeightDType) []string {
	rt := reflect.TypeOf(Kernels{})
	names := make([]string, 0, rt.NumField())
	for i := 0; i < rt.NumField(); i++ {
		f := rt.Field(i)
		name := f.Tag.Get("cuda")
		if f.Tag.Get("weights") == "yes" {
			name += d.Suffix()
		}
		names = append(names, name)
	}
	return names
}

// weightBearingKernelNames returns the entry points that read model weights,
// which are the only ones whose generated code depends on d.
func weightBearingKernelNames(d WeightDType) []string {
	rt := reflect.TypeOf(Kernels{})
	var names []string
	for i := 0; i < rt.NumField(); i++ {
		f := rt.Field(i)
		if f.Tag.Get("weights") != "yes" {
			continue
		}
		names = append(names, f.Tag.Get("cuda")+d.Suffix())
	}
	return names
}

// weightKernelReport describes the selected dtype and the kernels it bound.
//
// A run reports what it actually dispatched rather than what it requested, so
// an f32 execution can never be recorded as an f16 success.
func weightKernelReport(d WeightDType) string {
	return fmt.Sprintf("weights=%s bytes/weight=%d kernels=[%s]",
		d, d.Bytes(), strings.Join(weightKernelNames(d), " "))
}

// CopyToHost reads the weights back as the float32 values the kernels see.
//
// For a half slice that is the widened value, not the original float32 the
// weight was rounded from: the rounded value is what is actually stored, so it
// is what a reader must be shown.
func (w WeightSlice) CopyToHost(dst []float32) error {
	if w.dtype == WeightF32 {
		return w.f32.CopyToHost(dst)
	}
	packed := make([]uint16, w.elems)
	if err := w.half.CopyToHost(packed); err != nil {
		return err
	}
	n := min(len(dst), len(packed))
	for i := 0; i < n; i++ {
		if w.dtype == WeightF16 {
			dst[i] = float16ToFloat32(packed[i])
		} else {
			dst[i] = bfloat16ToFloat32(packed[i])
		}
	}
	return nil
}

// CopyFromHost writes float32 values into the slice, rounding once to the
// stored dtype.
func (w WeightSlice) CopyFromHost(src []float32) error {
	if w.dtype == WeightF32 {
		return w.f32.CopyFromHost(src)
	}
	packed := make([]uint16, len(src))
	for i, v := range src {
		if w.dtype == WeightF16 {
			packed[i] = float32ToFloat16(v)
		} else {
			packed[i] = float32ToBfloat16(v)
		}
	}
	return w.half.CopyFromHost(packed)
}

// uploadRetainedWeights copies a retained tensor into device memory in mode d.
//
// When the tensor's checkpoint dtype already matches d, the source bytes are
// copied through unchanged: nothing is widened, nothing is rounded, and no
// float32 copy of the tensor exists on either side of the transfer. Otherwise
// the tensor is widened once and rounded once, which is the only conversion any
// weight undergoes.
func uploadRetainedWeights(arena *cudamem.Arena, d WeightDType, t *RetainedTensor) (WeightSlice, error) {
	if err := d.check(); err != nil {
		return WeightSlice{}, err
	}
	if t == nil || t.Elems() == 0 {
		return WeightSlice{dtype: d}, nil
	}
	if d == WeightF32 {
		return uploadWeights(arena, d, t.DecodeFloat32())
	}
	ws, err := uploadAdjacent(arena, d, packRetained(d, t))
	if err != nil {
		return WeightSlice{}, err
	}
	return ws[0], nil
}

// packRetained returns t's values as the 16-bit words of half dtype d,
// copying the source bytes through when t is already stored in d.
func packRetained(d WeightDType, t *RetainedTensor) []uint16 {
	packed := make([]uint16, t.Elems())
	switch {
	case t.DType == d.CheckpointDType():
		for i := range packed {
			packed[i] = binary.LittleEndian.Uint16(t.Raw[i*2:])
		}
	case t.DType == "F16" && d == WeightBF16:
		for i := range packed {
			packed[i] = float32ToBfloat16(float16ToFloat32(binary.LittleEndian.Uint16(t.Raw[i*2:])))
		}
	case t.DType == "BF16" && d == WeightF16:
		for i := range packed {
			packed[i] = float32ToFloat16(bfloat16ToFloat32(binary.LittleEndian.Uint16(t.Raw[i*2:])))
		}
	default:
		return packHalf(d, t.DecodeFloat32())
	}
	return packed
}
