package attn

import (
	"fmt"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

const (
	// DefaultResidualRMSNormThreads is the default block width for the
	// warp-cooperative residual RMSNorm kernels (8 warps per CTA).
	DefaultResidualRMSNormThreads = 256

	// MaxResidualRMSNormSmemFloats is the maximum hidden dimension cached
	// in default 48 KiB dynamic shared memory without opt-in attributes:
	// (36 header floats + 12000 row floats) * 4 bytes = 48144 <= 49152 bytes.
	MaxResidualRMSNormSmemFloats = 12000

	// residualRMSNormSmemHeaderFloats reserves 32 warp reduction slots,
	// 1 broadcast slot for inv_rms (avoiding WAR reuse of slot 0), and
	// 3 padding floats so the row cache starts at byte offset 144 (16-byte aligned).
	residualRMSNormSmemHeaderFloats = 36
)

// ResidualRMSNormShape describes the tensor dimensions and stabilization
// epsilon for a fused ResidualAdd + RMSNorm operation over [Rows, Hidden].
type ResidualRMSNormShape struct {
	Rows   int
	Hidden int
	Eps    float32
}

// Validate reports an error wrapping [ErrInvalidConfig] if shape dimensions
// are non-positive, overflow int indexing, or Eps is non-positive or non-finite.
func (s ResidualRMSNormShape) Validate() error {
	if s.Rows <= 0 || s.Hidden <= 0 {
		return fmt.Errorf("residual rmsnorm: rows=%d hidden=%d must be positive: %w", s.Rows, s.Hidden, ErrInvalidConfig)
	}
	if s.Rows > math.MaxInt/s.Hidden {
		return fmt.Errorf("residual rmsnorm: rows=%d * hidden=%d overflows int: %w", s.Rows, s.Hidden, ErrInvalidConfig)
	}
	if !(s.Eps > 0) || math.IsNaN(float64(s.Eps)) || math.IsInf(float64(s.Eps), 0) {
		return fmt.Errorf("residual rmsnorm: eps=%v must be finite and positive: %w", s.Eps, ErrInvalidConfig)
	}
	return nil
}

// Elements returns Rows * Hidden after validating the shape.
func (s ResidualRMSNormShape) Elements() (int, error) {
	if err := s.Validate(); err != nil {
		return 0, err
	}
	return s.Rows * s.Hidden, nil
}

// ResidualRMSNormSharedBytes returns the dynamic shared memory size in bytes
// and the number of cached row elements (smem_floats) to pass to
// fused_residual_rmsnorm_f32 or fused_residual_rmsnorm_bf16.
//
// When hidden fits within [MaxResidualRMSNormSmemFloats], the entire row of
// updated residuals r = x + residual is staged in shared memory so pass 2
// never re-reads residual from global memory. Larger hidden dimensions pass
// smemFloats=0 and fall back to reading the updated residual through L2.
func ResidualRMSNormSharedBytes(hidden int) (smemBytes int, smemFloats int) {
	if hidden > 0 && hidden <= MaxResidualRMSNormSmemFloats {
		return (residualRMSNormSmemHeaderFloats + hidden) * 4, hidden
	}
	return residualRMSNormSmemHeaderFloats * 4, 0
}

// ResidualRMSNormHardwareStatus reports native hardware qualification status
// for the residual RMSNorm kernels on arch.
//
// Known CUDA architectures wrap [cuda.ErrHardwarePending] until a native run
// on that target is recorded. Unknown architectures wrap [cuda.ErrUnsupported].
func ResidualRMSNormHardwareStatus(arch string) error {
	norm := strings.ToLower(strings.TrimSpace(arch))
	if norm == "" {
		return fmt.Errorf("residual rmsnorm: empty architecture: %w", cuda.ErrUnsupported)
	}
	if _, ok := devicetable.LookupTarget(norm); ok {
		return fmt.Errorf("residual rmsnorm on %s: native qualification run not yet recorded: %w", norm, cuda.ErrHardwarePending)
	}
	if plain := devicetable.Normalize(norm); plain != "" {
		if _, ok := devicetable.LookupTarget(plain); ok {
			return fmt.Errorf("residual rmsnorm on %s: native qualification run not yet recorded: %w", norm, cuda.ErrHardwarePending)
		}
	}
	return fmt.Errorf("residual rmsnorm: unknown architecture %q: %w", arch, cuda.ErrUnsupported)
}

// Float32ToBF16RNE converts f to IEEE-754 bfloat16 using round-to-nearest-even
// (RNE), matching CUDA's __float2bfloat16_rn and the bit-level packing in
// [FusedResidualRMSNormSource] and [UnfusedRMSNormSource].
func Float32ToBF16RNE(f float32) uint16 {
	u := math.Float32bits(f)
	if (u & 0x7f800000) == 0x7f800000 {
		if (u & 0x007fffff) != 0 {
			return uint16((u >> 16) | 0x0040)
		}
		return uint16(u >> 16)
	}
	bias := uint32(0x7fff) + ((u >> 16) & 1)
	return uint16((u + bias) >> 16)
}

// BF16ToFloat32 widens a bfloat16 bit pattern to float32 by zero-extending
// the low 16 mantissa bits.
func BF16ToFloat32(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

func validateFiniteFloat32(name string, vals []float32) error {
	for i, v := range vals {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("residual rmsnorm: non-finite %s[%d]=%v", name, i, v)
		}
	}
	return nil
}

// ResidualRMSNormRef computes the pure-Go float64 reference oracle for fused
// ResidualAdd + RMSNorm over [shape.Rows, shape.Hidden]:
//
//	r[row, c] = x[row, c] + residual[row, c]
//	invRMS[row] = 1 / sqrt(mean_c(r[row, c]^2) + eps)
//	out[row, c] = r[row, c] * invRMS[row] * weight[c]
//
// Input slices are never mutated. Both out and updatedResidual are returned
// freshly allocated with length Rows*Hidden.
func ResidualRMSNormRef(x, residual, weight []float32, shape ResidualRMSNormShape) (out, updatedResidual []float32, err error) {
	n, err := shape.Elements()
	if err != nil {
		return nil, nil, err
	}
	if len(x) != n {
		return nil, nil, fmt.Errorf("residual rmsnorm: x length %d, want %d", len(x), n)
	}
	if len(residual) != n {
		return nil, nil, fmt.Errorf("residual rmsnorm: residual length %d, want %d", len(residual), n)
	}
	if len(weight) != shape.Hidden {
		return nil, nil, fmt.Errorf("residual rmsnorm: weight length %d, want %d", len(weight), shape.Hidden)
	}
	if err := validateFiniteFloat32("x", x); err != nil {
		return nil, nil, err
	}
	if err := validateFiniteFloat32("residual", residual); err != nil {
		return nil, nil, err
	}
	if err := validateFiniteFloat32("weight", weight); err != nil {
		return nil, nil, err
	}

	out = make([]float32, n)
	updatedResidual = make([]float32, n)
	rowBuf := make([]float64, shape.Hidden)
	eps64 := float64(shape.Eps)
	invHidden := 1.0 / float64(shape.Hidden)

	for r := 0; r < shape.Rows; r++ {
		off := r * shape.Hidden
		var sumSq float64
		for c := 0; c < shape.Hidden; c++ {
			v := float64(x[off+c]) + float64(residual[off+c])
			rowBuf[c] = v
			updatedResidual[off+c] = float32(v)
			sumSq += v * v
		}
		invRMS := 1.0 / math.Sqrt(sumSq*invHidden+eps64)
		for c := 0; c < shape.Hidden; c++ {
			out[off+c] = float32(rowBuf[c] * invRMS * float64(weight[c]))
		}
	}
	return out, updatedResidual, nil
}

// ResidualRMSNormRefBF16 computes the pure-Go float64 reference oracle with
// IEEE round-to-nearest-even (RNE) bfloat16 output packing, matching
// fused_residual_rmsnorm_bf16 and rmsnorm_unfused_f32_to_bf16.
func ResidualRMSNormRefBF16(x, residual, weight []float32, shape ResidualRMSNormShape) (outBF16 []uint16, updatedResidual []float32, err error) {
	outF32, updatedResidual, err := ResidualRMSNormRef(x, residual, weight, shape)
	if err != nil {
		return nil, nil, err
	}
	outBF16 = make([]uint16, len(outF32))
	for i, v := range outF32 {
		outBF16[i] = Float32ToBF16RNE(v)
	}
	return outBF16, updatedResidual, nil
}

// TrafficModel holds the analytical global-memory traffic, FLOP counts,
// arithmetic intensity, and theoretical fusion speedup for ResidualAdd+RMSNorm.
//
// UnfusedBytes is the compulsory 2-kernel DRAM floor: AddResidual reads x and
// residual and writes residual (12*N bytes), then RMSNorm re-reads residual,
// reads weight once, and writes out ((4+outBytes)*N + 4*H bytes).
//
// UnfusedTwoPassBytes models an unfused RMSNorm that does not cache the row
// between its reduction and scaling passes (+4*N bytes).
//
// FusedBytes is the single-pass fused floor: reads x, residual, and weight
// once and writes updated residual and out once ((12+outBytes)*N + 4*H bytes).
type TrafficModel struct {
	Shape                      ResidualRMSNormShape `json:"shape"`
	BF16Out                    bool                 `json:"bf16_out"`
	Elements                   int64                `json:"elements"`
	FLOPs                      int64                `json:"flops"`
	UnfusedAddBytes            int64                `json:"unfused_add_bytes"`
	UnfusedNormBytes           int64                `json:"unfused_norm_bytes"`
	UnfusedBytes               int64                `json:"unfused_bytes"`
	UnfusedTwoPassBytes        int64                `json:"unfused_two_pass_bytes"`
	FusedBytes                 int64                `json:"fused_bytes"`
	BytesSaved                 int64                `json:"bytes_saved"`
	TrafficReductionPct        float64              `json:"traffic_reduction_pct"`
	TwoPassTrafficReductionPct float64              `json:"two_pass_traffic_reduction_pct"`
	UnfusedArithmeticIntensity float64              `json:"unfused_arithmetic_intensity"`
	FusedArithmeticIntensity   float64              `json:"fused_arithmetic_intensity"`
	TheoreticalSpeedup         float64              `json:"theoretical_speedup"`
	TwoPassTheoreticalSpeedup  float64              `json:"two_pass_theoretical_speedup"`
}

// ResidualRMSNormRoofline is the analytical roofline floor derived by combining
// a [TrafficModel] with a hardware ceiling from [obsmodel.LookupCeiling].
type ResidualRMSNormRoofline struct {
	Architecture        string                `json:"architecture"`
	Device              string                `json:"device,omitempty"`
	Residency           obsmodel.Residency    `json:"residency"`
	PeakMemoryGBps      float64               `json:"peak_memory_gbps"`
	MemoryProvenance    obsmodel.Provenance   `json:"memory_provenance"`
	PeakTFLOPS          float64               `json:"peak_tflops"`
	ComputeProvenance   obsmodel.Provenance   `json:"compute_provenance"`
	KneeIntensity       float64               `json:"knee_intensity"`
	UnfusedMinNs        float64               `json:"unfused_min_ns"`
	FusedMinNs          float64               `json:"fused_min_ns"`
	UnfusedLimitingAxis obsmodel.LimitingAxis `json:"unfused_limiting_axis"`
	FusedLimitingAxis   obsmodel.LimitingAxis `json:"fused_limiting_axis"`
}

// ResidualRMSNormTraffic derives the exact compulsory memory traffic, FLOPs,
// arithmetic intensities, and theoretical speedup for shape.
func ResidualRMSNormTraffic(shape ResidualRMSNormShape, bf16Out bool) (TrafficModel, error) {
	if err := shape.Validate(); err != nil {
		return TrafficModel{}, err
	}
	rows := int64(shape.Rows)
	hidden := int64(shape.Hidden)
	n := rows * hidden
	outElemBytes := int64(4)
	if bf16Out {
		outElemBytes = 2
	}

	// Per element: r = x + residual (1), r*r (1), sum += r*r (1),
	// r * invRMS (1), * weight (1) => 5 FLOPs/element.
	// Per row: sum / hidden (1), + eps (1), rsqrt (1) => 3 FLOPs/row.
	flops := 5*n + 3*rows

	unfusedAdd := 12 * n                         // read x (4N) + read res (4N) + write res (4N)
	unfusedNorm := (4+outElemBytes)*n + 4*hidden // read res (4N) + read weight (4H) + write out
	unfusedTotal := unfusedAdd + unfusedNorm     // FP32: 20N + 4H; BF16: 18N + 4H
	unfusedTwoPass := unfusedTotal + 4*n         // FP32: 24N + 4H; BF16: 22N + 4H
	fusedTotal := (12+outElemBytes)*n + 4*hidden // FP32: 16N + 4H; BF16: 14N + 4H
	saved := unfusedTotal - fusedTotal           // 4N

	return TrafficModel{
		Shape:                      shape,
		BF16Out:                    bf16Out,
		Elements:                   n,
		FLOPs:                      flops,
		UnfusedAddBytes:            unfusedAdd,
		UnfusedNormBytes:           unfusedNorm,
		UnfusedBytes:               unfusedTotal,
		UnfusedTwoPassBytes:        unfusedTwoPass,
		FusedBytes:                 fusedTotal,
		BytesSaved:                 saved,
		TrafficReductionPct:        100.0 * float64(saved) / float64(unfusedTotal),
		TwoPassTrafficReductionPct: 100.0 * float64(unfusedTwoPass-fusedTotal) / float64(unfusedTwoPass),
		UnfusedArithmeticIntensity: float64(flops) / float64(unfusedTotal),
		FusedArithmeticIntensity:   float64(flops) / float64(fusedTotal),
		TheoreticalSpeedup:         float64(unfusedTotal) / float64(fusedTotal),
		TwoPassTheoreticalSpeedup:  float64(unfusedTwoPass) / float64(fusedTotal),
	}, nil
}

// Roofline projects the traffic model onto the hardware ceiling for arch (or a
// known product name such as "NVIDIA GB10") at residency using [obsmodel].
func (m TrafficModel) Roofline(arch string, residency obsmodel.Residency) (ResidualRMSNormRoofline, error) {
	if err := m.Shape.Validate(); err != nil {
		return ResidualRMSNormRoofline{}, err
	}
	if m.UnfusedBytes <= 0 || m.FusedBytes <= 0 {
		return ResidualRMSNormRoofline{}, fmt.Errorf("residual rmsnorm: uninitialized traffic model")
	}
	c, err := obsmodel.LookupCeiling(arch, residency)
	if err != nil {
		devCeiling, devErr := obsmodel.LookupDeviceCeiling(arch, residency)
		if devErr != nil {
			return ResidualRMSNormRoofline{}, err
		}
		c = devCeiling
	}
	return m.RooflineWithCeiling(c)
}

// RooflineWithCeiling projects the traffic model onto an explicit validated
// [obsmodel.Ceiling].
func (m TrafficModel) RooflineWithCeiling(c obsmodel.Ceiling) (ResidualRMSNormRoofline, error) {
	if err := m.Shape.Validate(); err != nil {
		return ResidualRMSNormRoofline{}, err
	}
	if m.UnfusedBytes <= 0 || m.FusedBytes <= 0 {
		return ResidualRMSNormRoofline{}, fmt.Errorf("residual rmsnorm: uninitialized traffic model")
	}
	if err := obsmodel.ValidateCeiling(c); err != nil {
		return ResidualRMSNormRoofline{}, err
	}
	model := obsmodel.NewModelWithCeiling(c)
	knee := model.KneeIntensity()

	limitTimeNs := func(bytes int64, intensity float64) (float64, obsmodel.LimitingAxis) {
		memNs := float64(bytes) / c.PeakMemoryGBps // bytes / (GB/s) == ns (decimal)
		computeNs := float64(m.FLOPs) / (c.PeakTFLOPS * 1000.0)
		if intensity < knee {
			return memNs, obsmodel.MemoryLimited
		}
		return computeNs, obsmodel.ComputeLimited
	}
	unfusedNs, unfusedAxis := limitTimeNs(m.UnfusedBytes, m.UnfusedArithmeticIntensity)
	fusedNs, fusedAxis := limitTimeNs(m.FusedBytes, m.FusedArithmeticIntensity)

	return ResidualRMSNormRoofline{
		Architecture:        c.Architecture,
		Device:              c.Device,
		Residency:           c.Residency,
		PeakMemoryGBps:      c.PeakMemoryGBps,
		MemoryProvenance:    c.MemoryProvenance,
		PeakTFLOPS:          c.PeakTFLOPS,
		ComputeProvenance:   c.ComputeProvenance,
		KneeIntensity:       knee,
		UnfusedMinNs:        unfusedNs,
		FusedMinNs:          fusedNs,
		UnfusedLimitingAxis: unfusedAxis,
		FusedLimitingAxis:   fusedAxis,
	}, nil
}

// UnfusedResidualAddSource is the CUDA C++ source for pass 1 of the unfused
// 2-kernel baseline: residual_add_f32 computes residual[i] += x[i] using
// 128-bit float4 vectorization when pointers are 16-byte aligned, plus a
// scalar tail for unaligned lengths or pointers.
const UnfusedResidualAddSource = `
extern "C" __global__ void residual_add_f32(
    const float* __restrict__ x,
    float* __restrict__ residual,
    int total_elems
) {
    if (total_elems <= 0) return;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    const bool aligned4 =
        ((((unsigned long long)x | (unsigned long long)residual) & 15ull) == 0ull);
    const int vec4_count = aligned4 ? (total_elems >> 2) : 0;
    if (aligned4) {
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
        float4* __restrict__ r4 = reinterpret_cast<float4*>(residual);
        for (int i = tid; i < vec4_count; i += stride) {
            float4 xv = x4[i];
            float4 rv = r4[i];
            r4[i] = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
        }
    }
    const int tail_start = vec4_count << 2;
    for (int i = tail_start + tid; i < total_elems; i += stride) {
        residual[i] = x[i] + residual[i];
    }
}
`

// UnfusedRMSNormSource is the CUDA C++ source for pass 2 of the unfused
// 2-kernel baseline. It provides rmsnorm_unfused_f32 (FP32 output) and
// rmsnorm_unfused_f32_to_bf16 (RNE-packed BF16 output). Launch one CTA per row
// with a multiple-of-32 block width (typically 256 threads) and 0 dynamic
// shared memory.
const UnfusedRMSNormSource = `
#ifndef RMSNORM_BF16_HELPERS_DEFINED
#define RMSNORM_BF16_HELPERS_DEFINED
struct alignas(8) rmsnorm_bf16x4 {
    unsigned short x, y, z, w;
};

static __device__ __forceinline__ unsigned short rmsnorm_f32_to_bf16_rn(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return (unsigned short)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    }
    unsigned int bias = 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)((u + bias) >> 16);
}
#endif

extern "C" __global__ void rmsnorm_unfused_f32(
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int rows,
    int hidden,
    float eps
) {
    const int row = blockIdx.x;
    if (row >= rows || hidden <= 0) return;

    __shared__ float warp_red[36];
    const long long row_off = (long long)row * (long long)hidden;
    const float* __restrict__ rr = residual + row_off;
    float* __restrict__ orow = out + row_off;

    const bool aligned4 =
        ((((unsigned long long)rr | (unsigned long long)weight | (unsigned long long)orow) & 15ull) == 0ull);
    const int vec4_count = aligned4 ? (hidden >> 2) : 0;
    const int tail_start = vec4_count << 2;

    float sum_sq = 0.0f;
    if (aligned4) {
        const float4* __restrict__ rr4 = reinterpret_cast<const float4*>(rr);
        for (int i = threadIdx.x; i < vec4_count; i += blockDim.x) {
            float4 rv = rr4[i];
            sum_sq += rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w;
        }
    }
    for (int i = tail_start + threadIdx.x; i < hidden; i += blockDim.x) {
        float v = rr[i];
        sum_sq += v * v;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, offset);
    }
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        warp_red[wid] = sum_sq;
    }
    __syncthreads();

    if (wid == 0) {
        float total_sq = (lane < nwarps) ? warp_red[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total_sq += __shfl_down_sync(0xffffffffu, total_sq, offset);
        }
        if (lane == 0) {
            warp_red[32] = rsqrtf(total_sq / (float)hidden + eps);
        }
    }
    __syncthreads();
    const float inv_rms = warp_red[32];

    if (aligned4) {
        const float4* __restrict__ rr4 = reinterpret_cast<const float4*>(rr);
        const float4* __restrict__ w4 = reinterpret_cast<const float4*>(weight);
        float4* __restrict__ o4 = reinterpret_cast<float4*>(orow);
        for (int i = threadIdx.x; i < vec4_count; i += blockDim.x) {
            float4 rv = rr4[i];
            float4 wv = w4[i];
            o4[i] = make_float4(
                rv.x * inv_rms * wv.x,
                rv.y * inv_rms * wv.y,
                rv.z * inv_rms * wv.z,
                rv.w * inv_rms * wv.w
            );
        }
    }
    for (int i = tail_start + threadIdx.x; i < hidden; i += blockDim.x) {
        orow[i] = rr[i] * inv_rms * weight[i];
    }
}

extern "C" __global__ void rmsnorm_unfused_f32_to_bf16(
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    unsigned short* __restrict__ out,
    int rows,
    int hidden,
    float eps
) {
    const int row = blockIdx.x;
    if (row >= rows || hidden <= 0) return;

    __shared__ float warp_red[36];
    const long long row_off = (long long)row * (long long)hidden;
    const float* __restrict__ rr = residual + row_off;
    unsigned short* __restrict__ orow = out + row_off;

    const bool aligned4 =
        ((((unsigned long long)rr | (unsigned long long)weight) & 15ull) == 0ull);
    const bool out_aligned8 = ((((unsigned long long)orow) & 7ull) == 0ull);
    const int vec4_count = aligned4 ? (hidden >> 2) : 0;
    const int tail_start = vec4_count << 2;

    float sum_sq = 0.0f;
    if (aligned4) {
        const float4* __restrict__ rr4 = reinterpret_cast<const float4*>(rr);
        for (int i = threadIdx.x; i < vec4_count; i += blockDim.x) {
            float4 rv = rr4[i];
            sum_sq += rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w;
        }
    }
    for (int i = tail_start + threadIdx.x; i < hidden; i += blockDim.x) {
        float v = rr[i];
        sum_sq += v * v;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, offset);
    }
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        warp_red[wid] = sum_sq;
    }
    __syncthreads();

    if (wid == 0) {
        float total_sq = (lane < nwarps) ? warp_red[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total_sq += __shfl_down_sync(0xffffffffu, total_sq, offset);
        }
        if (lane == 0) {
            warp_red[32] = rsqrtf(total_sq / (float)hidden + eps);
        }
    }
    __syncthreads();
    const float inv_rms = warp_red[32];

    if (aligned4) {
        const float4* __restrict__ rr4 = reinterpret_cast<const float4*>(rr);
        const float4* __restrict__ w4 = reinterpret_cast<const float4*>(weight);
        rmsnorm_bf16x4* __restrict__ o4 = reinterpret_cast<rmsnorm_bf16x4*>(orow);
        for (int i = threadIdx.x; i < vec4_count; i += blockDim.x) {
            float4 rv = rr4[i];
            float4 wv = w4[i];
            unsigned short b0 = rmsnorm_f32_to_bf16_rn(rv.x * inv_rms * wv.x);
            unsigned short b1 = rmsnorm_f32_to_bf16_rn(rv.y * inv_rms * wv.y);
            unsigned short b2 = rmsnorm_f32_to_bf16_rn(rv.z * inv_rms * wv.z);
            unsigned short b3 = rmsnorm_f32_to_bf16_rn(rv.w * inv_rms * wv.w);
            if (out_aligned8) {
                o4[i] = {b0, b1, b2, b3};
            } else {
                int base = i << 2;
                orow[base + 0] = b0;
                orow[base + 1] = b1;
                orow[base + 2] = b2;
                orow[base + 3] = b3;
            }
        }
    }
    for (int i = tail_start + threadIdx.x; i < hidden; i += blockDim.x) {
        orow[i] = rmsnorm_f32_to_bf16_rn(rr[i] * inv_rms * weight[i]);
    }
}
`

// FusedResidualRMSNormSource is the CUDA C++ source for the single-pass fused
// ResidualAdd + RMSNorm kernels: fused_residual_rmsnorm_f32 (FP32 output) and
// fused_residual_rmsnorm_bf16 (RNE-packed BF16 output).
//
// Each CTA processes one row using a multiple-of-32 block width (typically 256
// threads) and dynamic shared memory sized by [ResidualRMSNormSharedBytes].
// On the aligned fast path, x and residual are loaded with 128-bit float4
// loads, summed once, written back to residual in-place, staged in shared
// memory (eliminating any global re-read of residual), reduced across warps
// with __shfl_down_sync and __syncthreads, and scaled by weight to write out.
// Odd hidden dimensions and unaligned row pointers fall back cleanly to a
// scalar tail loop.
const FusedResidualRMSNormSource = `
#ifndef RMSNORM_BF16_HELPERS_DEFINED
#define RMSNORM_BF16_HELPERS_DEFINED
struct alignas(8) rmsnorm_bf16x4 {
    unsigned short x, y, z, w;
};

static __device__ __forceinline__ unsigned short rmsnorm_f32_to_bf16_rn(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return (unsigned short)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    }
    unsigned int bias = 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)((u + bias) >> 16);
}
#endif

extern "C" __global__ void fused_residual_rmsnorm_f32(
    const float* __restrict__ x,
    float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int rows,
    int hidden,
    float eps,
    int smem_floats
) {
    const int row = blockIdx.x;
    if (row >= rows || hidden <= 0) return;

    extern __shared__ float smem[];
    float* warp_red = smem;
    float* s_row = smem + 36;
    const bool use_smem = (smem_floats >= hidden);

    const long long row_off = (long long)row * (long long)hidden;
    const float* __restrict__ xr = x + row_off;
    float* __restrict__ rr = residual + row_off;
    float* __restrict__ orow = out + row_off;

    const bool aligned4 =
        ((((unsigned long long)xr | (unsigned long long)rr |
           (unsigned long long)weight | (unsigned long long)orow) & 15ull) == 0ull);
    const int vec4_count = aligned4 ? (hidden >> 2) : 0;
    const int tail_start = vec4_count << 2;

    float sum_sq = 0.0f;
    if (aligned4) {
        const float4* __restrict__ xr4 = reinterpret_cast<const float4*>(xr);
        float4* __restrict__ rr4 = reinterpret_cast<float4*>(rr);
        float4* __restrict__ sr4 = reinterpret_cast<float4*>(s_row);
        for (int i = threadIdx.x; i < vec4_count; i += blockDim.x) {
            float4 xv = xr4[i];
            float4 rv = rr4[i];
            float4 r = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
            rr4[i] = r;
            if (use_smem) {
                sr4[i] = r;
            }
            sum_sq += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
    }
    for (int i = tail_start + threadIdx.x; i < hidden; i += blockDim.x) {
        float r = xr[i] + rr[i];
        rr[i] = r;
        if (use_smem) {
            s_row[i] = r;
        }
        sum_sq += r * r;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, offset);
    }
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        warp_red[wid] = sum_sq;
    }
    __syncthreads();

    if (wid == 0) {
        float total_sq = (lane < nwarps) ? warp_red[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total_sq += __shfl_down_sync(0xffffffffu, total_sq, offset);
        }
        if (lane == 0) {
            warp_red[32] = rsqrtf(total_sq / (float)hidden + eps);
        }
    }
    __syncthreads();
    const float inv_rms = warp_red[32];

    if (aligned4) {
        const float4* __restrict__ src4 = use_smem
            ? reinterpret_cast<const float4*>(s_row)
            : reinterpret_cast<const float4*>(rr);
        const float4* __restrict__ w4 = reinterpret_cast<const float4*>(weight);
        float4* __restrict__ o4 = reinterpret_cast<float4*>(orow);
        for (int i = threadIdx.x; i < vec4_count; i += blockDim.x) {
            float4 r = src4[i];
            float4 wv = w4[i];
            o4[i] = make_float4(
                r.x * inv_rms * wv.x,
                r.y * inv_rms * wv.y,
                r.z * inv_rms * wv.z,
                r.w * inv_rms * wv.w
            );
        }
    }
    const float* __restrict__ src = use_smem ? s_row : rr;
    for (int i = tail_start + threadIdx.x; i < hidden; i += blockDim.x) {
        orow[i] = src[i] * inv_rms * weight[i];
    }
}

extern "C" __global__ void fused_residual_rmsnorm_bf16(
    const float* __restrict__ x,
    float* __restrict__ residual,
    const float* __restrict__ weight,
    unsigned short* __restrict__ out,
    int rows,
    int hidden,
    float eps,
    int smem_floats
) {
    const int row = blockIdx.x;
    if (row >= rows || hidden <= 0) return;

    extern __shared__ float smem[];
    float* warp_red = smem;
    float* s_row = smem + 36;
    const bool use_smem = (smem_floats >= hidden);

    const long long row_off = (long long)row * (long long)hidden;
    const float* __restrict__ xr = x + row_off;
    float* __restrict__ rr = residual + row_off;
    unsigned short* __restrict__ orow = out + row_off;

    const bool aligned4 =
        ((((unsigned long long)xr | (unsigned long long)rr | (unsigned long long)weight) & 15ull) == 0ull);
    const bool out_aligned8 = ((((unsigned long long)orow) & 7ull) == 0ull);
    const int vec4_count = aligned4 ? (hidden >> 2) : 0;
    const int tail_start = vec4_count << 2;

    float sum_sq = 0.0f;
    if (aligned4) {
        const float4* __restrict__ xr4 = reinterpret_cast<const float4*>(xr);
        float4* __restrict__ rr4 = reinterpret_cast<float4*>(rr);
        float4* __restrict__ sr4 = reinterpret_cast<float4*>(s_row);
        for (int i = threadIdx.x; i < vec4_count; i += blockDim.x) {
            float4 xv = xr4[i];
            float4 rv = rr4[i];
            float4 r = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
            rr4[i] = r;
            if (use_smem) {
                sr4[i] = r;
            }
            sum_sq += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
    }
    for (int i = tail_start + threadIdx.x; i < hidden; i += blockDim.x) {
        float r = xr[i] + rr[i];
        rr[i] = r;
        if (use_smem) {
            s_row[i] = r;
        }
        sum_sq += r * r;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, offset);
    }
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        warp_red[wid] = sum_sq;
    }
    __syncthreads();

    if (wid == 0) {
        float total_sq = (lane < nwarps) ? warp_red[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total_sq += __shfl_down_sync(0xffffffffu, total_sq, offset);
        }
        if (lane == 0) {
            warp_red[32] = rsqrtf(total_sq / (float)hidden + eps);
        }
    }
    __syncthreads();
    const float inv_rms = warp_red[32];

    if (aligned4) {
        const float4* __restrict__ src4 = use_smem
            ? reinterpret_cast<const float4*>(s_row)
            : reinterpret_cast<const float4*>(rr);
        const float4* __restrict__ w4 = reinterpret_cast<const float4*>(weight);
        rmsnorm_bf16x4* __restrict__ o4 = reinterpret_cast<rmsnorm_bf16x4*>(orow);
        for (int i = threadIdx.x; i < vec4_count; i += blockDim.x) {
            float4 r = src4[i];
            float4 wv = w4[i];
            unsigned short b0 = rmsnorm_f32_to_bf16_rn(r.x * inv_rms * wv.x);
            unsigned short b1 = rmsnorm_f32_to_bf16_rn(r.y * inv_rms * wv.y);
            unsigned short b2 = rmsnorm_f32_to_bf16_rn(r.z * inv_rms * wv.z);
            unsigned short b3 = rmsnorm_f32_to_bf16_rn(r.w * inv_rms * wv.w);
            if (out_aligned8) {
                o4[i] = {b0, b1, b2, b3};
            } else {
                int base = i << 2;
                orow[base + 0] = b0;
                orow[base + 1] = b1;
                orow[base + 2] = b2;
                orow[base + 3] = b3;
            }
        }
    }
    const float* __restrict__ src = use_smem ? s_row : rr;
    for (int i = tail_start + threadIdx.x; i < hidden; i += blockDim.x) {
        orow[i] = rmsnorm_f32_to_bf16_rn(src[i] * inv_rms * weight[i]);
    }
}
`
