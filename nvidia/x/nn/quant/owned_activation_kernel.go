// SPDX-License-Identifier: Apache-2.0
package quant

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudakernel "github.com/tmc/lib/nvidia/x/cuda/kernel"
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
//
// The kernel quantizes row blockIdx.x of the input. Launch it with one block
// per row and blockDim.x a positive multiple of 32, and pass a values_out
// buffer that is at least 4-byte aligned.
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
	return ownedActivationArtifact(target, format, func(src string, opts ...nvrtc.Option) (normQuantModule, error) {
		return nvrtc.Compile(src, opts...)
	})
}

// DeviceActivation owns quantized activation buffers resident in GPU memory
// so downstream consumers can chain kernels without intermediate host copies.
type DeviceActivation struct {
	Values      cuda.Slice[byte]
	FP32Scales  cuda.Slice[float32]
	UE8M0Scales cuda.Slice[uint8]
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
		err = errors.Join(err, a.UE8M0Scales.Close())
		a.UE8M0Scales = cuda.Slice[uint8]{}
	}
	if a.FP32Scales.Ptr() != 0 {
		err = errors.Join(err, a.FP32Scales.Close())
		a.FP32Scales = cuda.Slice[float32]{}
	}
	if a.Values.Ptr() != 0 {
		err = errors.Join(err, a.Values.Close())
		a.Values = cuda.Slice[byte]{}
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
	inDev cuda.Slice[float32],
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
		return nil, fmt.Errorf("cudaquant: invalid owned activation target %q (want physical sm_90+ target)", target)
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

	var valuesDev cuda.Slice[byte]
	var fp32ScalesDev cuda.Slice[float32]
	var ue8ScalesDev cuda.Slice[uint8]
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
				retErr = errors.Join(retErr, ue8ScalesDev.Close())
			}
			if fp32ScalesDev.Ptr() != 0 {
				retErr = errors.Join(retErr, fp32ScalesDev.Close())
			}
			if valuesDev.Ptr() != 0 {
				retErr = errors.Join(retErr, valuesDev.Close())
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
	valuesDev, err = cuda.Alloc[byte](dev, valuesLen)
	if err != nil {
		return nil, fmt.Errorf("cudaquant: alloc values_out buffer: %w", err)
	}

	var scalesArg any = uintptr(0)
	switch layout.Format {
	case ActFormatFP8PerToken:
		fp32ScalesDev, err = cuda.Alloc[float32](dev, layout.Rows*layout.ScaleStride)
		if err != nil {
			return nil, fmt.Errorf("cudaquant: alloc fp32 scales_out buffer: %w", err)
		}
		scalesArg = fp32ScalesDev
	case ActFormatMXFP8Block32:
		ue8ScalesDev, err = cuda.Alloc[uint8](dev, layout.Rows*layout.ScaleStride)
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
	if err := cuda.OwnedKernel(kernel).Grid(uint32(layout.Rows), 1, 1).Block(ownedActivationBlockSize(layout.Cols), 1, 1).On(stream).Launch(args...); err != nil {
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
		return nil, fmt.Errorf("cudaquant: invalid owned activation target %q (want physical sm_90+ target)", target)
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

	inDev, err := cuda.Alloc[float32](dev, len(input))
	if err != nil {
		return nil, fmt.Errorf("cudaquant: alloc input buffer: %w", err)
	}
	defer func() {
		if inDev.Ptr() != 0 {
			retErr = errors.Join(retErr, inDev.Close())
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

// ownedActivationBlockSize returns the threads per row: one warp per 512
// columns, from 1 to 8 warps.
func ownedActivationBlockSize(cols int) uint32 {
	return 32 * uint32(min(max(cols/512, 1), 8))
}

func validOwnedActivationTarget(target string) bool {
	if !strings.HasPrefix(target, "sm_") {
		return false
	}
	sm, err := cuda.ParseSM(target)
	return err == nil && sm.Target() == target && sm.AtLeast(9, 0)
}

func ownedActivationArtifact(target string, format ActivationFormat, compile func(string, ...nvrtc.Option) (normQuantModule, error)) (*cudakernel.Artifact, error) {
	if !validOwnedActivationTarget(target) {
		return nil, fmt.Errorf("cudaquant: invalid owned activation target %q (want physical sm_90+ target)", target)
	}
	source, entry, err := OwnedActivationKernelSource(format)
	if err != nil {
		return nil, err
	}
	schema, err := OwnedActivationSchema()
	if err != nil {
		return nil, err
	}
	opts := []nvrtc.Option{
		nvrtc.WithPhysicalArchTarget(target),
		nvrtc.WithStandard("c++17"),
		nvrtc.WithOutput(nvrtc.OutputCUBIN),
	}
	flags, err := nvrtc.CompileFlags(opts...)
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

// Each conversion uses the hardware cvt instruction where the target has
// one and an equivalent scalar routine elsewhere (and under cudahostemu).
// The two agree bit for bit on finite inputs.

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

// cudaquant_f32x2_to_bf16x2_rn packs lo into bits 0-15 and hi into bits 16-31.
__device__ __forceinline__ unsigned int cudaquant_f32x2_to_bf16x2_rn(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned int r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
#else
    return (unsigned int)cudaquant_f32_to_bf16_rne(lo) | ((unsigned int)cudaquant_f32_to_bf16_rne(hi) << 16);
#endif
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

    unsigned pairs = cols >> 1;
    for (unsigned p = threadIdx.x; p < pairs; p += blockDim.x) {
        *reinterpret_cast<unsigned int*>(row_out + p * 4u) =
            cudaquant_f32x2_to_bf16x2_rn(row_in[p * 2u], row_in[p * 2u + 1u]);
    }
    if ((cols & 1u) != 0u && threadIdx.x == 0u) {
        *reinterpret_cast<unsigned short*>(row_out + (cols - 1u) * 2u) =
            (unsigned short)cudaquant_f32x2_to_bf16x2_rn(row_in[cols - 1u], 0.0f);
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

// cudaquant_f32x2_to_e4m3x2_rn packs lo into bits 0-7 and hi into bits 8-15,
// rounding to nearest even and saturating to +-448.
__device__ __forceinline__ unsigned short cudaquant_f32x2_to_e4m3x2_rn(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
#else
    return (unsigned short)((unsigned int)cudaquant_f32_to_e4m3_rne(lo) | ((unsigned int)cudaquant_f32_to_e4m3_rne(hi) << 8));
#endif
}

__device__ __forceinline__ float cudaquant_warp_max(float v, unsigned width) {
    for (unsigned offset = width >> 1; offset > 0u; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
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
    __shared__ float warp_amax[32];
    unsigned row = blockIdx.x;
    if (row >= rows) return;

    const float* row_in = input + (size_t)row * cols;
    unsigned char* row_out = values_out + (size_t)row * row_stride_bytes;

    float amax = 0.0f;
    for (unsigned c = threadIdx.x; c < cols; c += blockDim.x) {
        amax = fmaxf(amax, fabsf(row_in[c]));
    }
    amax = cudaquant_warp_max(amax, 32u);
    unsigned warps = blockDim.x >> 5;
    if (warps > 1u) {
        unsigned lane = threadIdx.x & 31u;
        if (lane == 0u) {
            warp_amax[threadIdx.x >> 5] = amax;
        }
        __syncthreads();
        amax = cudaquant_warp_max(lane < warps ? warp_amax[lane] : 0.0f, 32u);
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
    if (!isfinite(inv_scale)) inv_scale = 0.0f;
    unsigned pairs = cols >> 1;
    for (unsigned p = threadIdx.x; p < pairs; p += blockDim.x) {
        *reinterpret_cast<unsigned short*>(row_out + p * 2u) = cudaquant_f32x2_to_e4m3x2_rn(
            __fmul_rn(row_in[p * 2u], inv_scale), __fmul_rn(row_in[p * 2u + 1u], inv_scale));
    }
    if ((cols & 1u) != 0u && threadIdx.x == 0u) {
        row_out[cols - 1u] = (unsigned char)cudaquant_f32x2_to_e4m3x2_rn(__fmul_rn(row_in[cols - 1u], inv_scale), 0.0f);
    }
    for (unsigned b = cols + threadIdx.x; b < row_stride_bytes; b += blockDim.x) {
        row_out[b] = 0;
    }
}
`

const ownedActivationMXFP8Block32Source = `// Code generated by cudaquant.OwnedActivationKernelSource(ActFormatMXFP8Block32); DO NOT EDIT.
` + ownedActivationFP8CommonDeviceHelpers + `
// cudaquant_quant_ue8m0 returns the E8M0 biased exponent of the smallest
// power of two not below |amax| / 448, the float32 quotient: 0 for a zero
// block and for quotients at or below 2^-127, 254 above 2^127, 255 for NaN.
__device__ __forceinline__ unsigned char cudaquant_quant_ue8m0(float amax) {
    float ratio = __fdiv_rn(fabsf(amax), 448.0f);
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH__ >= 1000))
    unsigned short r;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(r) : "f"(ratio), "f"(ratio));
    return (unsigned char)r;
#else
    unsigned int u = __float_as_uint(ratio);
    if (u > 0x7f800000u) return 255u;
    if (u < 0x00800000u) return u > 0x00400000u ? 1u : 0u;
    unsigned int exp = (u + 0x007fffffu) >> 23;
    return (unsigned char)(exp > 254u ? 254u : exp);
#endif
}

// cudaquant_dequant_ue8m0 returns 2^(exp-127); exponent 0 is the subnormal
// 2^-127.
__device__ __forceinline__ float cudaquant_dequant_ue8m0(unsigned char exp) {
    return __uint_as_float(exp == 0u ? 0x00400000u : ((unsigned int)exp) << 23);
}

// Each half-warp quantizes one 32-element block, two elements per lane.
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
    unsigned lane = threadIdx.x & 31u;
    unsigned pair = lane & 15u;
    unsigned warps = blockDim.x >> 5;

    for (unsigned b0 = (threadIdx.x >> 5) * 2u; b0 < blocks_per_row; b0 += warps * 2u) {
        unsigned b = b0 + (lane >> 4);
        bool active = b < blocks_per_row;
        unsigned col = b * 32u + pair * 2u;
        float lo = active ? row_in[col] : 0.0f;
        float hi = active ? row_in[col + 1u] : 0.0f;
        float amax = cudaquant_warp_max(fmaxf(fabsf(lo), fabsf(hi)), 16u);
        if (!active) continue;
        unsigned char exp = cudaquant_quant_ue8m0(amax);
        if (scales_out != nullptr && b < scale_row_stride && pair == 0u) {
            scale_out[b] = exp;
        }
        float scale = cudaquant_dequant_ue8m0(exp);
        float inv_scale = scale > 0.0f ? __fdiv_rn(1.0f, scale) : 0.0f;
        if (!isfinite(inv_scale)) inv_scale = 0.0f;
        *reinterpret_cast<unsigned short*>(row_out + col) =
            cudaquant_f32x2_to_e4m3x2_rn(__fmul_rn(lo, inv_scale), __fmul_rn(hi, inv_scale));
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
