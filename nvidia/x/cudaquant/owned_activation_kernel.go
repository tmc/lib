// SPDX-License-Identifier: Apache-2.0

package cudaquant

import (
	"context"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudakernel"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// OwnedActivationSchema returns the 7-parameter kernel ABI schema shared by all
// [OwnedActivation] quantization kernels:
// (input ptr, values_out ptr, scales_out ptr, rows u32, cols u32, row_stride_bytes u32, scale_row_stride u32).
func OwnedActivationSchema() (cudakernel.Schema, error) {
	return cudakernel.NewSchema(
		cudakernel.Param{Name: "input", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "values_out", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "scales_out", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "rows", Type: "u32"},
		cudakernel.Param{Name: "cols", Type: "u32"},
		cudakernel.Param{Name: "row_stride_bytes", Type: "u32"},
		cudakernel.Param{Name: "scale_row_stride", Type: "u32"},
	)
}

// OwnedActivationKernelSource returns the self-contained NVRTC C++17 kernel
// source and entry point symbol for quantizing a row-major float32 activation
// tensor into [OwnedActivation] device buffers for format.
func OwnedActivationKernelSource(format ActivationFormat) (source string, entry string, err error) {
	switch format {
	case ActFormatBF16:
		return ownedActivationBF16Source, "cudaquant_act_bf16", nil
	case ActFormatFP8PerToken:
		return ownedActivationFP8PerTokenSource, "cudaquant_act_fp8_per_token", nil
	case ActFormatMXFP8Block32:
		return ownedActivationMXFP8Block32Source, "cudaquant_act_mxfp8_block32", nil
	default:
		return "", "", fmt.Errorf("cudaquant: unsupported activation format %q", format)
	}
}

// OwnedActivationArtifact compiles the [OwnedActivation] quantization kernel
// for format targeting a supported physical SM architecture ("sm_90", "sm_90a",
// "sm_100a", or "sm_121a").
func OwnedActivationArtifact(target string, format ActivationFormat) (*cudakernel.Artifact, error) {
	return ownedActivationArtifact(target, format, func(src string, opts ...nvrtcx.Option) (normQuantModule, error) {
		return nvrtcx.Compile(src, opts...)
	})
}

// DeviceActivation owns quantized activation buffers resident in GPU memory
// so downstream consumers can chain kernels without intermediate host copies.
type DeviceActivation struct {
	Values      cudamem.Slice[byte]
	FP32Scales  cudamem.Slice[float32]
	UE8M0Scales cudamem.Slice[uint8]
	Layout      ActivationLayout
	released    bool
}

// Released reports whether a is nil or has been released via [DeviceActivation.Release].
func (a *DeviceActivation) Released() bool {
	return a == nil || a.released
}

// Release frees the device buffers owned by a and marks a as released.
// Subsequent calls to Release are no-ops returning nil.
func (a *DeviceActivation) Release() error {
	if a == nil || a.released {
		return nil
	}
	var err error
	if a.UE8M0Scales.Ptr() != 0 {
		err = errors.Join(err, a.UE8M0Scales.Free())
		a.UE8M0Scales = cudamem.Slice[uint8]{}
	}
	if a.FP32Scales.Ptr() != 0 {
		err = errors.Join(err, a.FP32Scales.Free())
		a.FP32Scales = cudamem.Slice[float32]{}
	}
	if a.Values.Ptr() != 0 {
		err = errors.Join(err, a.Values.Free())
		a.Values = cudamem.Slice[byte]{}
	}
	a.released = true
	return err
}

// CopyToHost allocates an [OwnedActivation] and copies Values and the active
// scale slice (FP32Scales or UE8M0Scales) from device to host memory.
func (a *DeviceActivation) CopyToHost() (*OwnedActivation, error) {
	if a == nil {
		return nil, errors.New("cudaquant: nil device activation")
	}
	if a.released {
		return nil, errors.New("cudaquant: device activation has been released")
	}
	if err := a.Layout.Validate(); err != nil {
		return nil, err
	}
	valuesLen := a.Layout.Rows * a.Layout.RowStrideBytes
	if a.Values.Ptr() == 0 || a.Values.Len() != valuesLen {
		return nil, fmt.Errorf("cudaquant: device activation values length %d, want %d", a.Values.Len(), valuesLen)
	}
	out := &OwnedActivation{
		Values: make([]byte, valuesLen),
		Layout: a.Layout,
	}
	if err := a.Values.CopyToHost(out.Values); err != nil {
		return nil, fmt.Errorf("cudaquant: copy values_out to host: %w", err)
	}
	switch a.Layout.Format {
	case ActFormatFP8PerToken:
		scalesLen := a.Layout.Rows * a.Layout.ScaleStride
		if a.FP32Scales.Ptr() == 0 || a.FP32Scales.Len() != scalesLen {
			return nil, fmt.Errorf("cudaquant: device activation fp32 scales length %d, want %d", a.FP32Scales.Len(), scalesLen)
		}
		out.FP32Scales = make([]float32, scalesLen)
		if err := a.FP32Scales.CopyToHost(out.FP32Scales); err != nil {
			return nil, fmt.Errorf("cudaquant: copy fp32 scales_out to host: %w", err)
		}
	case ActFormatMXFP8Block32:
		scalesLen := a.Layout.Rows * a.Layout.ScaleStride
		if a.UE8M0Scales.Ptr() == 0 || a.UE8M0Scales.Len() != scalesLen {
			return nil, fmt.Errorf("cudaquant: device activation ue8m0 scales length %d, want %d", a.UE8M0Scales.Len(), scalesLen)
		}
		out.UE8M0Scales = make([]uint8, scalesLen)
		if err := a.UE8M0Scales.CopyToHost(out.UE8M0Scales); err != nil {
			return nil, fmt.Errorf("cudaquant: copy ue8m0 scales_out to host: %w", err)
		}
	}
	return out, nil
}

// LaunchDeviceActivationQuant compiles and launches [OwnedActivationArtifact] on dev and stream
// reading directly from inDev (length layout.Rows*layout.Cols) and returning a device-resident
// [DeviceActivation] without copying quantized outputs back to the host.
func LaunchDeviceActivationQuant(
	ctx context.Context,
	dev *cuda.Device,
	stream *cuda.Stream,
	target string,
	inDev cudamem.Slice[float32],
	layout ActivationLayout,
) (act *DeviceActivation, retErr error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := layout.Validate(); err != nil {
		return nil, err
	}
	if !validOwnedActivationTarget(target) {
		return nil, fmt.Errorf("cudaquant: invalid owned activation target %q (want sm_90, sm_90a, sm_100a, or sm_121a)", target)
	}
	if dev == nil {
		return nil, errors.New("cudaquant: nil cuda device")
	}
	if stream == nil {
		return nil, errors.New("cudaquant: nil cuda stream")
	}
	if inDev.Ptr() == 0 {
		return nil, errors.New("cudaquant: nil device input buffer")
	}
	if inDev.Len() != layout.Rows*layout.Cols {
		return nil, fmt.Errorf("cudaquant: device activation input length %d does not match rows*cols (%d)", inDev.Len(), layout.Rows*layout.Cols)
	}

	artifact, err := OwnedActivationArtifact(target, layout.Format)
	if err != nil {
		return nil, err
	}
	raw, err := artifact.Load(dev)
	if err != nil {
		return nil, fmt.Errorf("cudaquant: load activation artifact: %w", err)
	}
	module, err := cuda.OwnModule(dev, raw)
	if err != nil {
		_ = dev.WithContext(func() error { return raw.Close() })
		return nil, fmt.Errorf("cudaquant: own activation module: %w", err)
	}

	var valuesDev cudamem.Slice[byte]
	var fp32ScalesDev cudamem.Slice[float32]
	var ue8ScalesDev cudamem.Slice[uint8]
	var launched bool

	defer func() {
		if launched {
			if syncErr := stream.Synchronize(ctx); syncErr != nil {
				retErr = errors.Join(retErr, fmt.Errorf("cudaquant: synchronize stream during cleanup: %w", syncErr))
				return
			}
		}
		if retErr != nil {
			if ue8ScalesDev.Ptr() != 0 {
				retErr = errors.Join(retErr, ue8ScalesDev.Free())
			}
			if fp32ScalesDev.Ptr() != 0 {
				retErr = errors.Join(retErr, fp32ScalesDev.Free())
			}
			if valuesDev.Ptr() != 0 {
				retErr = errors.Join(retErr, valuesDev.Free())
			}
		}
		if module != nil {
			retErr = errors.Join(retErr, module.Close())
		}
	}()

	kernel, err := module.Function(artifact.EntryPoint())
	if err != nil {
		return nil, fmt.Errorf("cudaquant: resolve kernel %q: %w", artifact.EntryPoint(), err)
	}

	valuesLen := layout.Rows * layout.RowStrideBytes
	valuesDev, err = cudamem.Alloc[byte](dev, valuesLen)
	if err != nil {
		return nil, fmt.Errorf("cudaquant: alloc values_out buffer: %w", err)
	}

	var scalesArg any = uintptr(0)
	switch layout.Format {
	case ActFormatFP8PerToken:
		fp32ScalesDev, err = cudamem.Alloc[float32](dev, layout.Rows*layout.ScaleStride)
		if err != nil {
			return nil, fmt.Errorf("cudaquant: alloc fp32 scales_out buffer: %w", err)
		}
		scalesArg = fp32ScalesDev
	case ActFormatMXFP8Block32:
		ue8ScalesDev, err = cudamem.Alloc[uint8](dev, layout.Rows*layout.ScaleStride)
		if err != nil {
			return nil, fmt.Errorf("cudaquant: alloc ue8m0 scales_out buffer: %w", err)
		}
		scalesArg = ue8ScalesDev
	}

	args := []any{
		inDev,
		valuesDev,
		scalesArg,
		uint32(layout.Rows),
		uint32(layout.Cols),
		uint32(layout.RowStrideBytes),
		uint32(layout.ScaleStride),
	}
	launched = true
	if err := cudalaunch.OwnedKernel(kernel).Grid(uint32(layout.Rows), 1, 1).Block(32, 1, 1).On(stream).Launch(args...); err != nil {
		return nil, fmt.Errorf("cudaquant: launch %s: %w", artifact.EntryPoint(), err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, fmt.Errorf("cudaquant: synchronize %s: %w", artifact.EntryPoint(), err)
	}
	launched = false

	return &DeviceActivation{
		Values:      valuesDev,
		FP32Scales:  fp32ScalesDev,
		UE8M0Scales: ue8ScalesDev,
		Layout:      layout,
	}, nil
}

// LaunchOwnedActivationQuant compiles and loads [OwnedActivationArtifact] for
// target and layout.Format on dev, allocates device buffers for input,
// values_out, and scales_out, launches the quantization kernel on stream,
// synchronizes stream, copies the quantized output back into a newly allocated
// [OwnedActivation], and releases the temporary device buffers and module.
func LaunchOwnedActivationQuant(ctx context.Context, dev *cuda.Device, stream *cuda.Stream, target string, input []float32, layout ActivationLayout) (act *OwnedActivation, retErr error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := layout.Validate(); err != nil {
		return nil, err
	}
	if !validOwnedActivationTarget(target) {
		return nil, fmt.Errorf("cudaquant: invalid owned activation target %q (want sm_90, sm_90a, sm_100a, or sm_121a)", target)
	}
	if len(input) != layout.Rows*layout.Cols {
		return nil, fmt.Errorf("cudaquant: activation input length %d does not match rows*cols (%d)", len(input), layout.Rows*layout.Cols)
	}
	for i, v := range input {
		if !finite(v) {
			return nil, fmt.Errorf("cudaquant: non-finite activation input at index %d: %v", i, v)
		}
	}
	if dev == nil {
		return nil, errors.New("cudaquant: nil cuda device")
	}
	if stream == nil {
		return nil, errors.New("cudaquant: nil cuda stream")
	}

	inDev, err := cudamem.Alloc[float32](dev, len(input))
	if err != nil {
		return nil, fmt.Errorf("cudaquant: alloc input buffer: %w", err)
	}
	defer func() {
		if inDev.Ptr() != 0 {
			retErr = errors.Join(retErr, inDev.Free())
		}
	}()
	if err := inDev.CopyFromHost(input); err != nil {
		return nil, fmt.Errorf("cudaquant: copy input to device: %w", err)
	}

	devAct, err := LaunchDeviceActivationQuant(ctx, dev, stream, target, inDev, layout)
	if err != nil {
		return nil, err
	}
	defer func() {
		retErr = errors.Join(retErr, devAct.Release())
	}()

	return devAct.CopyToHost()
}

func validOwnedActivationTarget(target string) bool {
	switch target {
	case "sm_90", "sm_90a", "sm_100a", "sm_121a":
		return true
	default:
		return false
	}
}

func ownedActivationArtifact(target string, format ActivationFormat, compile func(string, ...nvrtcx.Option) (normQuantModule, error)) (*cudakernel.Artifact, error) {
	if !validOwnedActivationTarget(target) {
		return nil, fmt.Errorf("cudaquant: invalid owned activation target %q (want sm_90, sm_90a, sm_100a, or sm_121a)", target)
	}
	source, entry, err := OwnedActivationKernelSource(format)
	if err != nil {
		return nil, err
	}
	schema, err := OwnedActivationSchema()
	if err != nil {
		return nil, err
	}
	opts := []nvrtcx.Option{
		nvrtcx.WithPhysicalArchTarget(target),
		nvrtcx.WithStandard("c++17"),
		nvrtcx.WithOutput(nvrtcx.OutputCUBIN),
	}
	flags, err := nvrtcx.CompileFlags(opts...)
	if err != nil {
		return nil, fmt.Errorf("cudaquant: owned activation compiler options: %w", err)
	}
	cm, err := compile(source, opts...)
	if err != nil {
		return nil, fmt.Errorf("cudaquant: compile %s: %w", entry, err)
	}
	if cm == nil {
		return nil, fmt.Errorf("cudaquant: compile %s returned no module", entry)
	}
	artifact, err := cm.ToArtifact(entry, schema, target)
	if err != nil {
		return nil, fmt.Errorf("cudaquant: %s artifact: %w", entry, err)
	}
	if artifact == nil {
		return nil, fmt.Errorf("cudaquant: %s returned no artifact", entry)
	}
	spec := artifact.Spec()
	spec.CompilerOpts = append([]string(nil), flags...)
	sealed, err := cudakernel.NewArtifactFromSpec(spec)
	if err != nil {
		return nil, fmt.Errorf("cudaquant: %s artifact options: %w", entry, err)
	}
	return sealed, nil
}

const ownedActivationBF16Source = `// Code generated by cudaquant.OwnedActivationKernelSource(ActFormatBF16); DO NOT EDIT.
__device__ __forceinline__ unsigned short cudaquant_f32_to_bf16_rne(float x) {
    union { float f; unsigned int u; } bits;
    bits.f = x;
    if ((bits.u & 0x7fffffffu) > 0x7f800000u) {
        return (unsigned short)((bits.u >> 16) | 0x0040u);
    }
    unsigned int round_bias = 0x7fffu + ((bits.u >> 16) & 1u);
    return (unsigned short)((bits.u + round_bias) >> 16);
}

extern "C" __global__ void cudaquant_act_bf16(
    const float* input,
    unsigned char* values_out,
    float* scales_out,
    unsigned rows,
    unsigned cols,
    unsigned row_stride_bytes,
    unsigned scale_row_stride
) {
    unsigned row = blockIdx.x;
    if (row >= rows) return;

    const float* row_in = input + (size_t)row * cols;
    unsigned char* row_out = values_out + (size_t)row * row_stride_bytes;

    for (unsigned c = threadIdx.x; c < cols; c += blockDim.x) {
        unsigned short bf16 = cudaquant_f32_to_bf16_rne(row_in[c]);
        row_out[c * 2u] = (unsigned char)(bf16 & 0xffu);
        row_out[c * 2u + 1u] = (unsigned char)(bf16 >> 8);
    }
    for (unsigned b = cols * 2u + threadIdx.x; b < row_stride_bytes; b += blockDim.x) {
        row_out[b] = 0;
    }
    if (scales_out != nullptr) {
        for (unsigned s = threadIdx.x; s < scale_row_stride; s += blockDim.x) {
            scales_out[(size_t)row * scale_row_stride + s] = 0.0f;
        }
    }
}
`

const ownedActivationFP8CommonDeviceHelpers = `__device__ __forceinline__ unsigned char cudaquant_f32_to_e4m3_rne(float x) {
    union { float f; unsigned int u; } bits;
    bits.f = x;
    unsigned char sign = (unsigned char)((bits.u >> 24) & 0x80u);
    unsigned int abs_bits = bits.u & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) {
        return sign | 0x7fu;
    }
    if (abs_bits == 0u) {
        return sign;
    }
    bits.u = abs_bits;
    float v = bits.f;
    if (v >= 448.0f) {
        return sign | 0x7eu;
    }
    if (v < (8.0f / 512.0f)) {
        float scaled = v * 512.0f;
        int lo = (int)scaled;
        float frac = scaled - (float)lo;
        if (frac > 0.5f || (frac == 0.5f && (lo & 1) != 0)) {
            lo += 1;
        }
        return sign | (unsigned char)lo;
    }
    int fexp = (int)((abs_bits >> 23) & 0xffu) - 127;
    unsigned int fmant = abs_bits & 0x7fffffu;
    int e4 = fexp + 7;
    unsigned int round_bias = 0x7ffffu + ((fmant >> 20) & 1u);
    unsigned int m3 = (fmant + round_bias) >> 20;
    if (m3 == 8u) {
        m3 = 0u;
        e4 += 1;
    }
    if (e4 > 15 || (e4 == 15 && m3 >= 7u)) {
        return sign | 0x7eu;
    }
    return sign | (unsigned char)((e4 << 3) | (int)m3);
}
`

const ownedActivationFP8PerTokenSource = `// Code generated by cudaquant.OwnedActivationKernelSource(ActFormatFP8PerToken); DO NOT EDIT.
` + ownedActivationFP8CommonDeviceHelpers + `
extern "C" __global__ void cudaquant_act_fp8_per_token(
    const float* input,
    unsigned char* values_out,
    float* scales_out,
    unsigned rows,
    unsigned cols,
    unsigned row_stride_bytes,
    unsigned scale_row_stride
) {
    unsigned row = blockIdx.x;
    if (row >= rows) return;

    const float* row_in = input + (size_t)row * cols;
    unsigned char* row_out = values_out + (size_t)row * row_stride_bytes;

    float amax = 0.0f;
    for (unsigned c = 0; c < cols; ++c) {
        float av = fabsf(row_in[c]);
        if (av > amax) amax = av;
    }
    float scale = __fdiv_rn(amax, 448.0f);
    if (scales_out != nullptr && scale_row_stride > 0u) {
        if (threadIdx.x == 0u) {
            scales_out[(size_t)row * scale_row_stride] = scale;
        }
        for (unsigned s = 1u + threadIdx.x; s < scale_row_stride; s += blockDim.x) {
            scales_out[(size_t)row * scale_row_stride + s] = 0.0f;
        }
    }
    float inv_scale = scale > 0.0f ? __fdiv_rn(1.0f, scale) : 0.0f;
    for (unsigned c = threadIdx.x; c < cols; c += blockDim.x) {
        row_out[c] = cudaquant_f32_to_e4m3_rne(__fmul_rn(row_in[c], inv_scale));
    }
    for (unsigned b = cols + threadIdx.x; b < row_stride_bytes; b += blockDim.x) {
        row_out[b] = 0;
    }
}
`

const ownedActivationMXFP8Block32Source = `// Code generated by cudaquant.OwnedActivationKernelSource(ActFormatMXFP8Block32); DO NOT EDIT.
` + ownedActivationFP8CommonDeviceHelpers + `
__device__ __forceinline__ unsigned char cudaquant_quant_ue8m0(float amax) {
    double a = fabs((double)amax);
    if (a < 1e-12) a = 1e-12;
    float ratio = (float)(a / 448.0);
    union { float f; unsigned int u; } bits;
    bits.f = ratio;
    int exp = (int)(((bits.u - 1u) >> 23) + 1u);
    if (exp < 0) exp = 0;
    if (exp > 254) exp = 254;
    return (unsigned char)exp;
}

__device__ __forceinline__ float cudaquant_dequant_ue8m0(unsigned char exp) {
    union { unsigned int u; float f; } bits;
    bits.u = ((unsigned int)exp) << 23;
    return bits.f;
}

extern "C" __global__ void cudaquant_act_mxfp8_block32(
    const float* input,
    unsigned char* values_out,
    float* scales_out,
    unsigned rows,
    unsigned cols,
    unsigned row_stride_bytes,
    unsigned scale_row_stride
) {
    unsigned row = blockIdx.x;
    if (row >= rows) return;

    const float* row_in = input + (size_t)row * cols;
    unsigned char* row_out = values_out + (size_t)row * row_stride_bytes;
    unsigned char* scale_out = reinterpret_cast<unsigned char*>(scales_out) + (size_t)row * scale_row_stride;
    unsigned blocks_per_row = cols / 32u;

    for (unsigned b = 0; b < blocks_per_row; ++b) {
        unsigned col_base = b * 32u;
        float amax = 0.0f;
        for (unsigned i = 0; i < 32u; ++i) {
            float av = fabsf(row_in[col_base + i]);
            if (av > amax) amax = av;
        }
        unsigned char exp = cudaquant_quant_ue8m0(amax);
        if (scales_out != nullptr && b < scale_row_stride && threadIdx.x == 0u) {
            scale_out[b] = exp;
        }
        float scale = cudaquant_dequant_ue8m0(exp);
        float inv_scale = scale > 0.0f ? __fdiv_rn(1.0f, scale) : 0.0f;
        for (unsigned i = threadIdx.x; i < 32u; i += blockDim.x) {
            row_out[col_base + i] = cudaquant_f32_to_e4m3_rne(__fmul_rn(row_in[col_base + i], inv_scale));
        }
    }
    if (scales_out != nullptr) {
        for (unsigned s = blocks_per_row + threadIdx.x; s < scale_row_stride; s += blockDim.x) {
            scale_out[s] = 0;
        }
    }
    for (unsigned b = cols + threadIdx.x; b < row_stride_bytes; b += blockDim.x) {
        row_out[b] = 0;
    }
}
`
