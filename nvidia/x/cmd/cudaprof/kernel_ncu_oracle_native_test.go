package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/cuptirange"
	"github.com/tmc/lib/nvidia/x/cuptisass"
	"github.com/tmc/lib/nvidia/x/nsightcompute"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

const (
	ncuOracleGateEnv     = "CUDA_KERNEL_NCU_ORACLE_NATIVE"
	ncuOracleChildEnv    = "CUDA_KERNEL_NCU_ORACLE_CHILD"
	ncuOracleWorkloadEnv = "CUDA_KERNEL_NCU_ORACLE_WORKLOAD"
	ncuOracleOutFileEnv  = "CUDA_KERNEL_NCU_ORACLE_OUT"
	ncuOracleMaxRelErr   = 0.05 // 5% multi-pass replay tolerance
)

// ErrNCUOracleMismatch is returned when a cudaprof kernel metric diverges from
// Nsight Compute (ncu) beyond the multi-pass replay noise tolerance.
var ErrNCUOracleMismatch = errors.New("cudaprof: ncu golden oracle metric mismatch")

// NCUOracleMetricNames lists the 5 core Nsight Compute metrics verified by
// TestNativeKernelReportNCUOracle on every workload.
var NCUOracleMetricNames = []string{
	"gpu__time_duration.sum",
	"dram__bytes.sum",
	"sm__throughput.avg.pct_of_peak_sustained_elapsed",
	"sm__warps_active.avg.pct_of_peak_sustained_active",
	"sm__inst_executed.sum",
}

// ncuOracleMetricsForChip returns the 5 CUPTI Range / ncu metric names to
// collect on chip. Coherent unified-memory SoC chips (such as GB20B on DGX
// Spark GB10) have no dedicated dram__* unit in CUPTI/Nsight Compute; backing
// LPDDR5x memory traffic is measured by 32-byte L2 sector misses
// (lts__t_sectors_srcunit_tex_lookup_miss.sum).
func ncuOracleMetricsForChip(chip string) []string {
	upper := strings.ToUpper(strings.TrimSpace(chip))
	if upper == "GB20B" || upper == "GB10B" || strings.HasPrefix(upper, "GA10B") || strings.Contains(upper, "GB10") || upper == "SM_121" || upper == "SM_121A" {
		return []string{
			"gpu__time_duration.sum",
			"lts__t_sectors_srcunit_tex_lookup_miss.sum",
			"sm__throughput.avg.pct_of_peak_sustained_elapsed",
			"sm__warps_active.avg.pct_of_peak_sustained_active",
			"sm__inst_executed.sum",
		}
	}
	return NCUOracleMetricNames
}

// ncuOracleMetricGroupsForChip partitions the 5 oracle metrics into two counter
// groups so that sm__warps_active.avg.pct_of_peak_sustained_active is collected
// in a single pass (both sm__warps_active and sm__cycles_active in the same
// kernel launch) rather than split across passes by sm__throughput's heavy SM
// counter multiplexing.
func ncuOracleMetricGroupsForChip(chip string) [][]string {
	m := ncuOracleMetricsForChip(chip)
	return [][]string{
		{m[0], m[1], m[3], m[4]}, // duration, dram/l2_miss, occupancy, inst_executed (1 pass)
		{m[2]},                   // sm__throughput.avg.pct_of_peak_sustained_elapsed
	}
}

// NCUOracleMetricComparison records the comparison of a single metric between
// ncu and cudaprof kernel.
type NCUOracleMetricComparison struct {
	Metric       string  `json:"metric"`
	Unit         string  `json:"unit"`
	NCUValue     float64 `json:"ncu_value"`
	CudaprofVal  float64 `json:"cudaprof_value"`
	RelDiff      float64 `json:"rel_diff"`
	RelDiffPct   float64 `json:"rel_diff_pct"`
	TolerancePct float64 `json:"tolerance_pct"`
	WithinOracle bool    `json:"within_oracle"`
}

// NCUOracleComparison records the full 5-metric comparison between ncu and
// cudaprof kernel for one CUDA kernel.
type NCUOracleComparison struct {
	KernelName string                      `json:"kernel_name"`
	DeviceName string                      `json:"device_name"`
	Arch       string                      `json:"arch"`
	Metrics    []NCUOracleMetricComparison `json:"metrics"`
}

// CompareKernelReportWithNCU compares the 5 core metrics of a KernelProfileReport
// against Nsight Compute (ncu) values within maxRelErr (for example 0.05 for 5%).
func CompareKernelReportWithNCU(rep *KernelProfileReport, ncuMetrics map[string]float64, maxRelErr float64) (*NCUOracleComparison, error) {
	if rep == nil {
		return nil, fmt.Errorf("%w: nil kernel profile report", ErrNCUOracleMismatch)
	}
	if maxRelErr <= 0 {
		maxRelErr = ncuOracleMaxRelErr
	}

	type pair struct {
		name string
		unit string
		got  float64
	}
	pairs := []pair{
		{name: "gpu__time_duration.sum", unit: "ns", got: rep.SoL.DurationNs},
		{name: "dram__bytes.sum", unit: "byte", got: rep.MemoryWorkload.HBMTotalBytes},
		{name: "sm__throughput.avg.pct_of_peak_sustained_elapsed", unit: "%", got: rep.SoL.SMThroughputPct},
		{name: "sm__warps_active.avg.pct_of_peak_sustained_active", unit: "%", got: rep.Occupancy.AchievedOccupancyPct},
		{name: "sm__inst_executed.sum", unit: "inst", got: rep.WarpStalls.ExecutedInstructions},
	}

	comp := &NCUOracleComparison{
		KernelName: rep.KernelName,
		DeviceName: rep.DeviceName,
		Arch:       rep.Arch,
		Metrics:    make([]NCUOracleMetricComparison, 0, len(pairs)),
	}

	var firstErr error
	for _, p := range pairs {
		ncuVal, ok := ncuMetrics[p.name]
		if !ok && p.name == "dram__bytes.sum" {
			rVal, okR := ncuMetrics["dram__bytes_read.sum"]
			wVal, okW := ncuMetrics["dram__bytes_write.sum"]
			if okR || okW {
				ncuVal = rVal + wVal
				ok = true
			}
		}
		if !ok || ncuVal <= 0 || math.IsNaN(ncuVal) || math.IsInf(ncuVal, 0) {
			return nil, fmt.Errorf("%w: kernel %s missing or non-positive ncu metric %s=%v",
				ErrNCUOracleMismatch, rep.KernelName, p.name, ncuVal)
		}
		if p.got <= 0 || math.IsNaN(p.got) || math.IsInf(p.got, 0) {
			return nil, fmt.Errorf("%w: kernel %s missing or non-positive cudaprof metric %s=%v",
				ErrNCUOracleMismatch, rep.KernelName, p.name, p.got)
		}
		rel := math.Abs(p.got-ncuVal) / ncuVal
		within := rel <= maxRelErr
		comp.Metrics = append(comp.Metrics, NCUOracleMetricComparison{
			Metric:       p.name,
			Unit:         p.unit,
			NCUValue:     ncuVal,
			CudaprofVal:  p.got,
			RelDiff:      rel,
			RelDiffPct:   rel * 100.0,
			TolerancePct: maxRelErr * 100.0,
			WithinOracle: within,
		})
		if !within && firstErr == nil {
			firstErr = fmt.Errorf("%w: kernel %s metric %s relative diff %.2f%% exceeds %.2f%% (ncu=%.6g, cudaprof=%.6g)",
				ErrNCUOracleMismatch, rep.KernelName, p.name, rel*100.0, maxRelErr*100.0, ncuVal, p.got)
		}
	}
	return comp, firstErr
}

// ParseNCURawOracleMetrics extracts the 5 oracle metrics (and DRAM read/write
// components) in canonical base units from an ncu --csv --page raw export.
func ParseNCURawOracleMetrics(csvData []byte, kernelName string) (map[string]float64, error) {
	tbl, err := nsightcompute.ReadRaw(bytes.NewReader(csvData), nsightcompute.MaxBytes)
	if err != nil {
		return nil, fmt.Errorf("parse ncu raw csv: %w", err)
	}
	if len(tbl.Launches) == 0 {
		return nil, fmt.Errorf("ncu raw csv contains 0 launches")
	}

	var target *nsightcompute.RawLaunch
	for i := range tbl.Launches {
		l := &tbl.Launches[i]
		if l.Kernel == kernelName || strings.Contains(l.Kernel, kernelName) {
			target = l
		}
	}
	if target == nil {
		target = &tbl.Launches[len(tbl.Launches)-1]
	}

	byteScale := map[string]float64{
		"": 1, "byte": 1, "bytes": 1, "B": 1,
		"Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9,
		"KiB": 1024, "MiB": 1024 * 1024, "GiB": 1024 * 1024 * 1024,
	}

	out := make(map[string]float64)
	for _, m := range KernelReportMetricNames {
		v, unit, err := tbl.Value(target, m)
		if err != nil {
			continue
		}
		switch {
		case strings.HasPrefix(m, "gpu__time_duration"):
			if scale, ok := ncuDurationNS[unit]; ok {
				v *= scale
			}
		case strings.Contains(m, "bytes") && !strings.HasSuffix(m, ".pct") && !strings.HasSuffix(m, ".ratio"):
			if scale, ok := byteScale[unit]; ok {
				v *= scale
			}
		}
		out[m] = v
	}
	if out["dram__bytes.sum"] <= 0 {
		rd := out["dram__bytes_read.sum"]
		wr := out["dram__bytes_write.sum"]
		if rd+wr > 0 {
			out["dram__bytes.sum"] = rd + wr
		} else if miss := out["lts__t_sectors_srcunit_tex_lookup_miss.sum"]; miss > 0 {
			out["dram__bytes.sum"] = miss * 32.0
		} else if missRW := out["lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum"] + out["lts__t_sectors_srcunit_tex_op_write_lookup_miss.sum"]; missRW > 0 {
			out["dram__bytes.sum"] = missRW * 32.0
		}
	}
	return out, nil
}

// oracleCUDASource embeds:
// 1. l2_flush_scrub: 64 MiB L2 cache scrub run in Prepare outside profiling passes.
// 2. ncu_oracle_uint4_triad: streaming uint4 triad reference kernel.
// 3. ncu_oracle_bf16_gemm: tiled BF16 GEMM reference kernel.
// 4. ServeRMSNorm and ServeAttention: actual serving kernels from examples/llama-infer/serve.cu.
const oracleCUDASource = `
#define WARP 32
#define FULL 0xffffffffu

typedef unsigned short bf16;

__device__ __forceinline__ float bf(bf16 b) { return __uint_as_float(((unsigned)b) << 16); }

__device__ __forceinline__ bf16 tobf(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (bf16)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (bf16)(u >> 16);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL, v, o));
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, nw = blockDim.x / WARP;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    v = lane < nw ? red[lane] : 0.0f;
    return warp_sum(v);
}

__device__ __forceinline__ float block_max(float v, float* red) {
    int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, nw = blockDim.x / WARP;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    v = lane < nw ? red[lane] : -3.402823466e+38f;
    return warp_max(v);
}

extern "C" __global__ void l2_flush_scrub(uint4* __restrict__ buf, int n, unsigned int seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        uint4 v = buf[i];
        v.x ^= seed;
        buf[i] = v;
    }
}

extern "C" __global__ void init_f32_buffer(float* __restrict__ dst, int n, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        dst[i] = (float)((i & 255) + 1) * scale;
    }
}

extern "C" __global__ void init_bf16_buffer(bf16* __restrict__ dst, int n, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        float v = (float)((i & 127) + 1) * scale;
        dst[i] = tobf(v);
    }
}

extern "C" __global__ void ncu_oracle_uint4_triad(
    const uint4* __restrict__ a,
    const uint4* __restrict__ b,
    uint4* __restrict__ c,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        uint4 va = a[i];
        uint4 vb = b[i];
        uint4 vc;
        vc.x = va.x + vb.x;
        vc.y = va.y + vb.y;
        vc.z = va.z + vb.z;
        vc.w = va.w + vb.w;
        c[i] = vc;
    }
}

// Tiled BF16 GEMM: C[M, N] = A[M, K] * B[K, N].
// Block: (256, 1, 1) -> 16x16 threads, each computing a 2x2 tile of C (32x32 output per CTA).
extern "C" __global__ void ncu_oracle_bf16_gemm(
    const bf16* __restrict__ a,
    const bf16* __restrict__ b,
    float* __restrict__ c,
    int m, int n, int k
) {
    __shared__ float smemA[32][32];
    __shared__ float smemB[32][32];

    int tx = threadIdx.x & 15;
    int ty = threadIdx.x >> 4;
    int rowBase = blockIdx.y * 32 + ty * 2;
    int colBase = blockIdx.x * 32 + tx * 2;

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    for (int t = 0; t < k; t += 32) {
        for (int sub = threadIdx.x; sub < 1024; sub += 256) {
            int r = sub >> 5;
            int col = sub & 31;
            int gr = blockIdx.y * 32 + r;
            int gc = t + col;
            smemA[r][col] = (gr < m && gc < k) ? bf(a[gr * k + gc]) : 0.0f;

            int br = t + r;
            int bc = blockIdx.x * 32 + col;
            smemB[r][col] = (br < k && bc < n) ? bf(b[br * n + bc]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll 8
        for (int p = 0; p < 32; p++) {
            float a0 = smemA[ty * 2 + 0][p];
            float a1 = smemA[ty * 2 + 1][p];
            float b0 = smemB[p][tx * 2 + 0];
            float b1 = smemB[p][tx * 2 + 1];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        __syncthreads();
    }

    if (rowBase + 0 < m && colBase + 0 < n) c[(rowBase + 0) * n + (colBase + 0)] = acc00;
    if (rowBase + 0 < m && colBase + 1 < n) c[(rowBase + 0) * n + (colBase + 1)] = acc01;
    if (rowBase + 1 < m && colBase + 0 < n) c[(rowBase + 1) * n + (colBase + 0)] = acc10;
    if (rowBase + 1 < m && colBase + 1 < n) c[(rowBase + 1) * n + (colBase + 1)] = acc11;
}

// ServeRMSNorm from examples/llama-infer/serve.cu.
extern "C" __global__ void ServeRMSNorm(const float* __restrict__ x, const int* __restrict__ rows,
    const bf16* __restrict__ w, bf16* __restrict__ out, int hidden, float eps) {
    __shared__ float red[WARP];
    int r = blockIdx.x;
    const float* xr = x + (long long)(rows ? rows[r] : r) * hidden;
    bf16* o = out + (long long)r * hidden;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) ss += xr[i] * xr[i];
    float scale = rsqrtf(block_sum(ss, red) / hidden + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) o[i] = tobf(xr[i] * scale * bf(w[i]));
}

// ServeAttention from examples/llama-infer/serve.cu.
extern "C" __global__ void ServeAttention(const float* __restrict__ qkv,
    const bf16* __restrict__ k_cache, const bf16* __restrict__ v_cache,
    const int* __restrict__ slots, const int* __restrict__ pos, bf16* __restrict__ out,
    float* __restrict__ partial,
    int q_heads, int kv_heads, int head_dim, int max_seq, int layer, int layers, float scale) {
    extern __shared__ float scores[];
    __shared__ float red[WARP];
    __shared__ float qs[8 * 128];
    int kh = blockIdx.x, r = blockIdx.y;
    int slot = slots[r];
    if (slot < 0) return;
    int group = q_heads / kv_heads, kv_dim = kv_heads * head_dim;
    int len = pos[r] + 1, splits = gridDim.z, chunk = (len + splits - 1) / splits;
    int lo = blockIdx.z * chunk, n = min(len, lo + chunk) - lo;
    const float* q = qkv + (long long)r * (q_heads + 2 * kv_heads) * head_dim + kh * group * head_dim;
    for (int t = threadIdx.x; t < group * head_dim; t += blockDim.x) qs[t] = q[t] * scale;
    __syncthreads();
    long long base = ((long long)slot * layers + layer) * max_seq * kv_dim + kh * head_dim;
    const bf16* kb = k_cache + base + (long long)lo * kv_dim;
    const bf16* vb = v_cache + base + (long long)lo * kv_dim;

    float local_max = -3.402823466e+38f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) {
        const uint4* k4 = reinterpret_cast<const uint4*>(kb + (long long)p * kv_dim);
        float acc[8];
        #pragma unroll
        for (int g = 0; g < 8; g++) acc[g] = 0.0f;
        for (int c = 0; c < head_dim / 8; c++) {
            uint4 u = k4[c];
            float k[8] = {
                __uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u),
                __uint_as_float(u.z << 16), __uint_as_float(u.z & 0xffff0000u),
                __uint_as_float(u.w << 16), __uint_as_float(u.w & 0xffff0000u),
            };
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                if (g < group) {
                    const float* qg = qs + g * head_dim + c * 8;
                    #pragma unroll
                    for (int j = 0; j < 8; j++) acc[g] += qg[j] * k[j];
                }
            }
        }
        for (int g = 0; g < group; g++) {
            scores[g * max_seq + p] = acc[g];
            local_max = fmaxf(local_max, acc[g]);
        }
    }
    float m = block_max(local_max, red);
    float local_sum[8];
    #pragma unroll
    for (int g = 0; g < 8; g++) local_sum[g] = 0.0f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) {
        for (int g = 0; g < group; g++) {
            float e = __expf(scores[g * max_seq + p] - m);
            scores[g * max_seq + p] = e;
            local_sum[g] += e;
        }
    }
    __shared__ float sums[8];
    for (int g = 0; g < group; g++) {
        float s = block_sum(local_sum[g], red);
        if (threadIdx.x == 0) sums[g] = s;
    }
    __syncthreads();

    int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, nw = blockDim.x / WARP;
    float* part = scores + group * max_seq;
    for (int d = lane * 2; d < head_dim; d += WARP * 2) {
        float a0[8], a1[8];
        #pragma unroll
        for (int g = 0; g < 8; g++) a0[g] = a1[g] = 0.0f;
        for (int p = wid; p < n; p += nw) {
            unsigned u = *reinterpret_cast<const unsigned*>(vb + (long long)p * kv_dim + d);
            float v0 = __uint_as_float(u << 16), v1 = __uint_as_float(u & 0xffff0000u);
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                if (g < group) {
                    float w = scores[g * max_seq + p];
                    a0[g] += w * v0;
                    a1[g] += w * v1;
                }
            }
        }
        for (int g = 0; g < group; g++) {
            part[(wid * group + g) * head_dim + d] = a0[g];
            part[(wid * group + g) * head_dim + d + 1] = a1[g];
        }
    }
    __syncthreads();
    if (splits > 1) {
        float* pp = partial + ((long long)(r * kv_heads + kh) * splits + blockIdx.z) * (group * head_dim + group + 1);
        for (int t = threadIdx.x; t < group * head_dim; t += blockDim.x) {
            float a = 0.0f;
            for (int w = 0; w < nw; w++) a += part[w * group * head_dim + t];
            pp[t] = a;
        }
        if (threadIdx.x < group) pp[group * head_dim + threadIdx.x] = sums[threadIdx.x];
        if (threadIdx.x == 0) pp[group * head_dim + group] = m;
        return;
    }
    bf16* o = out + (long long)r * q_heads * head_dim + kh * group * head_dim;
    for (int t = threadIdx.x; t < group * head_dim; t += blockDim.x) {
        int g = t / head_dim;
        float a = 0.0f;
        for (int w = 0; w < nw; w++) a += part[w * group * head_dim + t];
        o[t] = tobf(a / sums[g]);
    }
}
`

const oracleWarmupLaunches = 8

type oracleWorkloadRunner struct {
	name      string
	precision cudaroofline.Precision
	flops     float64
	scrub     func(seed uint32) error
	launch    func() error
	cleanup   func()
}

func setupOracleWorkload(dev *cuda.Device, mod driver.Module, kernelName string) (*oracleWorkloadRunner, error) {
	var fnScrub, fnInitF32, fnInitBF16, fnTarget driver.Function
	if err := dev.WithContext(func() error {
		var err error
		if fnScrub, err = mod.Function("l2_flush_scrub"); err != nil {
			return err
		}
		if fnInitF32, err = mod.Function("init_f32_buffer"); err != nil {
			return err
		}
		if fnInitBF16, err = mod.Function("init_bf16_buffer"); err != nil {
			return err
		}
		fnTarget, err = mod.Function(kernelName)
		return err
	}); err != nil {
		return nil, err
	}

	// 64 MiB L2 flush buffer (4,194,304 uint4 elements = 67,108,864 bytes > 48 MiB L4 L2 and > 24 MiB GB10 L2).
	const scrubUint4s = 4 * 1024 * 1024
	scrubBuf, err := cudamem.Alloc[uint32](dev, scrubUint4s*4)
	if err != nil {
		return nil, err
	}
	scrub := func(seed uint32) error {
		if err := cudalaunch.Kernel(fnScrub).Grid(1024, 1, 1).Block(256, 1, 1).Launch(scrubBuf, int32(scrubUint4s), seed); err != nil {
			return err
		}
		return driver.CtxSynchronize()
	}

	switch kernelName {
	case "ncu_oracle_uint4_triad":
		const nUint4 = 8 * 1024 * 1024 // 128 MiB per array -> 384 MiB total DRAM traffic
		bufA, err := cudamem.Alloc[uint32](dev, nUint4*4)
		if err != nil {
			_ = scrubBuf.Free()
			return nil, err
		}
		bufB, err := cudamem.Alloc[uint32](dev, nUint4*4)
		if err != nil {
			_ = bufA.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		bufC, err := cudamem.Alloc[uint32](dev, nUint4*4)
		if err != nil {
			_ = bufB.Free()
			_ = bufA.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		if err := dev.WithContext(func() error {
			if err := cudalaunch.Kernel(fnScrub).Grid(1024, 1, 1).Block(256, 1, 1).Launch(bufA, int32(nUint4), uint32(11)); err != nil {
				return err
			}
			if err := cudalaunch.Kernel(fnScrub).Grid(1024, 1, 1).Block(256, 1, 1).Launch(bufB, int32(nUint4), uint32(23)); err != nil {
				return err
			}
			return driver.CtxSynchronize()
		}); err != nil {
			_ = bufC.Free()
			_ = bufB.Free()
			_ = bufA.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		return &oracleWorkloadRunner{
			name:      kernelName,
			precision: cudaroofline.FP32,
			flops:     float64(nUint4 * 4),
			scrub:     scrub,
			launch: func() error {
				return cudalaunch.Kernel(fnTarget).Grid(1024, 1, 1).Block(256, 1, 1).Launch(bufA, bufB, bufC, int32(nUint4))
			},
			cleanup: func() {
				_ = bufC.Free()
				_ = bufB.Free()
				_ = bufA.Free()
				_ = scrubBuf.Free()
			},
		}, nil

	case "ncu_oracle_bf16_gemm":
		const M, N, K = 2048, 2048, 1024
		bufA, err := cudamem.Alloc[uint16](dev, M*K)
		if err != nil {
			_ = scrubBuf.Free()
			return nil, err
		}
		bufB, err := cudamem.Alloc[uint16](dev, K*N)
		if err != nil {
			_ = bufA.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		bufC, err := cudamem.Alloc[float32](dev, M*N)
		if err != nil {
			_ = bufB.Free()
			_ = bufA.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		if err := dev.WithContext(func() error {
			if err := cudalaunch.Kernel(fnInitBF16).Grid(256, 1, 1).Block(256, 1, 1).Launch(bufA, int32(M*K), float32(0.01)); err != nil {
				return err
			}
			if err := cudalaunch.Kernel(fnInitBF16).Grid(256, 1, 1).Block(256, 1, 1).Launch(bufB, int32(K*N), float32(0.01)); err != nil {
				return err
			}
			return driver.CtxSynchronize()
		}); err != nil {
			_ = bufC.Free()
			_ = bufB.Free()
			_ = bufA.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		return &oracleWorkloadRunner{
			name:      kernelName,
			precision: cudaroofline.FP32,
			flops:     2.0 * float64(M) * float64(N) * float64(K),
			scrub:     scrub,
			launch: func() error {
				return cudalaunch.Kernel(fnTarget).Grid(N/32, M/32, 1).Block(256, 1, 1).Launch(bufA, bufB, bufC, int32(M), int32(N), int32(K))
			},
			cleanup: func() {
				_ = bufC.Free()
				_ = bufB.Free()
				_ = bufA.Free()
				_ = scrubBuf.Free()
			},
		}, nil

	case "ServeRMSNorm":
		const rows = 16384
		const hidden = 4096
		bufX, err := cudamem.Alloc[float32](dev, rows*hidden)
		if err != nil {
			_ = scrubBuf.Free()
			return nil, err
		}
		bufW, err := cudamem.Alloc[uint16](dev, hidden)
		if err != nil {
			_ = bufX.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		bufOut, err := cudamem.Alloc[uint16](dev, rows*hidden)
		if err != nil {
			_ = bufW.Free()
			_ = bufX.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		if err := dev.WithContext(func() error {
			if err := cudalaunch.Kernel(fnInitF32).Grid(1024, 1, 1).Block(256, 1, 1).Launch(bufX, int32(rows*hidden), float32(0.01)); err != nil {
				return err
			}
			if err := cudalaunch.Kernel(fnInitBF16).Grid(16, 1, 1).Block(256, 1, 1).Launch(bufW, int32(hidden), float32(0.02)); err != nil {
				return err
			}
			return driver.CtxSynchronize()
		}); err != nil {
			_ = bufOut.Free()
			_ = bufW.Free()
			_ = bufX.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		var nullRows uintptr
		return &oracleWorkloadRunner{
			name:      kernelName,
			precision: cudaroofline.FP32,
			flops:     float64(rows) * float64(hidden) * 5.0,
			scrub:     scrub,
			launch: func() error {
				return cudalaunch.Kernel(fnTarget).Grid(rows, 1, 1).Block(256, 1, 1).Launch(bufX, nullRows, bufW, bufOut, int32(hidden), float32(1e-5))
			},
			cleanup: func() {
				_ = bufOut.Free()
				_ = bufW.Free()
				_ = bufX.Free()
				_ = scrubBuf.Free()
			},
		}, nil

	case "ServeAttention":
		const (
			rows     = 128
			qHeads   = 32
			kvHeads  = 8
			headDim  = 128
			maxSeq   = 1024
			seqPos   = 1023
			layers   = 1
			layer    = 0
			splits   = 1
			blockDim = 256
		)
		group := qHeads / kvHeads
		qkvElems := rows * (qHeads + 2*kvHeads) * headDim
		kvElems := rows * layers * maxSeq * kvHeads * headDim
		outElems := rows * qHeads * headDim
		dynSharedBytes := uint32(group * (maxSeq + headDim*(blockDim/32)) * 4)

		bufQKV, err := cudamem.Alloc[float32](dev, qkvElems)
		if err != nil {
			_ = scrubBuf.Free()
			return nil, err
		}
		bufK, err := cudamem.Alloc[uint16](dev, kvElems)
		if err != nil {
			_ = bufQKV.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		bufV, err := cudamem.Alloc[uint16](dev, kvElems)
		if err != nil {
			_ = bufK.Free()
			_ = bufQKV.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		bufSlots, err := cudamem.Alloc[int32](dev, rows)
		if err != nil {
			_ = bufV.Free()
			_ = bufK.Free()
			_ = bufQKV.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		bufPos, err := cudamem.Alloc[int32](dev, rows)
		if err != nil {
			_ = bufSlots.Free()
			_ = bufV.Free()
			_ = bufK.Free()
			_ = bufQKV.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		bufOut, err := cudamem.Alloc[uint16](dev, outElems)
		if err != nil {
			_ = bufPos.Free()
			_ = bufSlots.Free()
			_ = bufV.Free()
			_ = bufK.Free()
			_ = bufQKV.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		hostSlots := make([]int32, rows)
		hostPos := make([]int32, rows)
		for i := 0; i < rows; i++ {
			hostSlots[i] = int32(i)
			hostPos[i] = int32(seqPos)
		}
		if err := bufSlots.CopyFromHost(hostSlots); err != nil {
			_ = bufOut.Free()
			_ = bufPos.Free()
			_ = bufSlots.Free()
			_ = bufV.Free()
			_ = bufK.Free()
			_ = bufQKV.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		if err := bufPos.CopyFromHost(hostPos); err != nil {
			_ = bufOut.Free()
			_ = bufPos.Free()
			_ = bufSlots.Free()
			_ = bufV.Free()
			_ = bufK.Free()
			_ = bufQKV.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		if err := dev.WithContext(func() error {
			if err := cudalaunch.Kernel(fnInitF32).Grid(256, 1, 1).Block(256, 1, 1).Launch(bufQKV, int32(qkvElems), float32(0.01)); err != nil {
				return err
			}
			if err := cudalaunch.Kernel(fnInitBF16).Grid(1024, 1, 1).Block(256, 1, 1).Launch(bufK, int32(kvElems), float32(0.01)); err != nil {
				return err
			}
			if err := cudalaunch.Kernel(fnInitBF16).Grid(1024, 1, 1).Block(256, 1, 1).Launch(bufV, int32(kvElems), float32(0.01)); err != nil {
				return err
			}
			return driver.CtxSynchronize()
		}); err != nil {
			_ = bufOut.Free()
			_ = bufPos.Free()
			_ = bufSlots.Free()
			_ = bufV.Free()
			_ = bufK.Free()
			_ = bufQKV.Free()
			_ = scrubBuf.Free()
			return nil, err
		}
		var nullPartial uintptr
		scale := float32(1.0 / math.Sqrt(float64(headDim)))
		return &oracleWorkloadRunner{
			name:      kernelName,
			precision: cudaroofline.FP32,
			flops:     float64(rows) * float64(qHeads) * float64(maxSeq) * float64(headDim) * 4.0,
			scrub:     scrub,
			launch: func() error {
				return cudalaunch.Kernel(fnTarget).
					Grid(kvHeads, rows, splits).
					Block(blockDim, 1, 1).
					SharedMem(dynSharedBytes).
					Launch(
						bufQKV, bufK, bufV, bufSlots, bufPos, bufOut, nullPartial,
						int32(qHeads), int32(kvHeads), int32(headDim), int32(maxSeq),
						int32(layer), int32(layers), scale,
					)
			},
			cleanup: func() {
				_ = bufOut.Free()
				_ = bufPos.Free()
				_ = bufSlots.Free()
				_ = bufV.Free()
				_ = bufK.Free()
				_ = bufQKV.Free()
				_ = scrubBuf.Free()
			},
		}, nil

	default:
		_ = scrubBuf.Free()
		return nil, fmt.Errorf("unknown oracle workload %q", kernelName)
	}
}

func runOracleChildProcess(t *testing.T, mode, workload, outFile string) {
	t.Helper()
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer func() {
		if err := dev.Close(); err != nil {
			t.Errorf("dev.Close: %v", err)
		}
	}()

	cm, err := nvrtcx.Compile(oracleCUDASource, nvrtcx.WithDeviceArch(dev), nvrtcx.WithNoCache(), nvrtcx.WithLineInfo())
	if err != nil {
		t.Fatalf("nvrtcx.Compile: %v", err)
	}
	mod, err := cm.Load(dev)
	if err != nil {
		t.Fatalf("cm.Load: %v", err)
	}
	defer func() {
		_ = dev.WithContext(mod.Close)
	}()

	runner, err := setupOracleWorkload(dev, mod, workload)
	if err != nil {
		t.Fatalf("setupOracleWorkload(%s): %v", workload, err)
	}
	defer runner.cleanup()

	// Run warmup launches to bring GPU clocks to steady state.
	if err := dev.WithContext(func() error {
		for i := 0; i < oracleWarmupLaunches; i++ {
			if err := runner.scrub(uint32(i + 1)); err != nil {
				return err
			}
			if err := runner.launch(); err != nil {
				return err
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
		}
		return nil
	}); err != nil {
		t.Fatalf("warmup(%s): %v", workload, err)
	}

	switch mode {
	case "ncu":
		// Launch 1 final L2 scrub + 1 measured launch for ncu (--launch-skip 8 --launch-count 1).
		if err := dev.WithContext(func() error {
			if err := runner.scrub(999); err != nil {
				return err
			}
			if err := runner.launch(); err != nil {
				return err
			}
			return driver.CtxSynchronize()
		}); err != nil {
			t.Fatalf("ncu target launch(%s): %v", workload, err)
		}

	case "cuptirange":
		devName, err := dev.Name()
		if err != nil {
			t.Fatalf("dev.Name: %v", err)
		}
		maj, minCC, err := dev.ComputeCapability()
		if err != nil {
			t.Fatalf("dev.ComputeCapability: %v", err)
		}
		arch := fmt.Sprintf("sm_%d%d", maj, minCC)

		var chip string
		var available []byte
		if err := dev.WithContext(func() error {
			var e error
			if chip, e = cuptisass.DeviceChipName(uint32(dev.Ordinal())); e != nil {
				return e
			}
			available, e = cuptirange.CounterAvailability(dev, 16<<20)
			return e
		}); err != nil {
			t.Fatalf("CounterAvailability(%s): %v", workload, err)
		}

		var metrics []cuptirange.Metric
		for gIdx, grp := range ncuOracleMetricGroupsForChip(chip) {
			plan, err := cuptirange.NewPlan(chip, available, grp, 16<<20)
			if err != nil {
				if plan != nil {
					_ = plan.Close()
				}
				t.Fatalf("cuptirange.NewPlan(%s, group=%d): %v", chip, gIdx, err)
			}
			capRes, err := plan.CaptureReplay(
				dev,
				cuptirange.Limits{
					MaxRanges:         1,
					MaxRangeTreeNodes: 1,
					MaxCounterBytes:   16 << 20,
					MaxPasses:         32,
				},
				cuptirange.CaptureOptions{
					Mode: cuptirange.Kernels,
				},
				cuptirange.Replay{
					Prepare: func(pass uint) error {
						return runner.scrub(uint32(100 + gIdx*16 + int(pass)))
					},
					Synchronize: driver.CtxSynchronize,
					Run: func(_ uint, _ *cuptirange.Scope) error {
						return runner.launch()
					},
				},
			)
			if err != nil {
				if capRes != nil {
					_ = capRes.Close()
				}
				_ = plan.Close()
				t.Fatalf("plan.CaptureReplay(%s, group=%d): %v", workload, gIdx, err)
			}
			vals, evalErr := plan.Evaluate(capRes.Image, 0)
			_ = capRes.Close()
			if closeErr := plan.Close(); closeErr != nil {
				t.Fatalf("plan.Close(%s, group=%d): %v", workload, gIdx, closeErr)
			}
			if evalErr != nil {
				t.Fatalf("plan.Evaluate(%s, group=%d): %v", workload, gIdx, evalErr)
			}
			if len(vals) != len(grp) {
				t.Fatalf("len(vals)=%d, want %d", len(vals), len(grp))
			}
			for i, name := range grp {
				metrics = append(metrics, cuptirange.Metric{Name: name, Value: vals[i]})
			}
		}
		in := KernelReportInput{
			KernelName:   workload,
			DeviceName:   devName,
			Arch:         arch,
			Residency:    cudaroofline.DeviceResident,
			Precision:    runner.precision,
			FLOPs:        runner.flops,
			RangeResults: metrics,
			PTXSource:    cm.PTX(),
		}
		data, err := json.MarshalIndent(in, "", "  ")
		if err != nil {
			t.Fatalf("marshal input: %v", err)
		}
		if err := os.WriteFile(outFile, data, 0600); err != nil {
			t.Fatalf("write %s: %v", outFile, err)
		}

	default:
		t.Fatalf("unknown child mode %q", mode)
	}
}

func TestKernelReportNCUOracleClosedGate(t *testing.T) {
	t.Setenv(ncuOracleGateEnv, "")
	if os.Getenv(ncuOracleGateEnv) == "1" {
		t.Fatal("expected gate to be closed when env is unset")
	}
}

func TestNCUOracleMutationControl(t *testing.T) {
	in := sampleMegakernelInput("ServeRMSNorm", 125000, 22000, 4.0265e8, 34.0)
	rep, err := BuildKernelReport(in)
	if err != nil {
		t.Fatalf("BuildKernelReport failed: %v", err)
	}

	matchingNCU := map[string]float64{
		"gpu__time_duration.sum":                            126500, // +1.2%
		"dram__bytes.sum":                                   4.01e8, // -0.4%
		"sm__throughput.avg.pct_of_peak_sustained_elapsed":  34.5,   // +1.5%
		"sm__warps_active.avg.pct_of_peak_sustained_active": 53.2,   // -1.5%
		"sm__inst_executed.sum":                             129000, // +0.8%
	}
	comp, err := CompareKernelReportWithNCU(rep, matchingNCU, ncuOracleMaxRelErr)
	if err != nil {
		t.Fatalf("CompareKernelReportWithNCU(matching) failed: %v", err)
	}
	if len(comp.Metrics) != 5 {
		t.Fatalf("len(comp.Metrics) = %d, want 5", len(comp.Metrics))
	}

	// Mutation control: scaling each of the 5 metrics by 2x must fail with ErrNCUOracleMismatch.
	for _, metricName := range NCUOracleMetricNames {
		mutated := make(map[string]float64, len(matchingNCU))
		for k, v := range matchingNCU {
			mutated[k] = v
		}
		mutated[metricName] *= 2.0
		if _, err := CompareKernelReportWithNCU(rep, mutated, ncuOracleMaxRelErr); !errors.Is(err, ErrNCUOracleMismatch) {
			t.Fatalf("CompareKernelReportWithNCU(2x mutated %s) error = %v, want %v",
				metricName, err, ErrNCUOracleMismatch)
		}
	}
}

func TestNativeKernelReportNCUOracle(t *testing.T) {
	if childMode := os.Getenv(ncuOracleChildEnv); childMode != "" {
		workload := os.Getenv(ncuOracleWorkloadEnv)
		outFile := os.Getenv(ncuOracleOutFileEnv)
		runOracleChildProcess(t, childMode, workload, outFile)
		return
	}

	if os.Getenv(ncuOracleGateEnv) != "1" {
		t.Skipf("skipping native ncu golden oracle test; set %s=1 to run", ncuOracleGateEnv)
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("%s=1 requires an inherited gpu-lock (GPU_LOCK_HELD): %v", ncuOracleGateEnv, err)
	}

	_, _ = cudatest.RequireNVRTC(t)

	ncuBin, err := exec.LookPath("ncu")
	if err != nil {
		for _, candidate := range []string{
			"/usr/local/cuda/bin/ncu",
			"/opt/nvidia/nsight-compute/ncu",
		} {
			if _, statErr := os.Stat(candidate); statErr == nil {
				ncuBin = candidate
				err = nil
				break
			}
		}
		if err != nil {
			t.Fatalf("%s=1: ncu binary not found in PATH: %v", ncuOracleGateEnv, err)
		}
	}
	if verOut, err := exec.Command(ncuBin, "--version").CombinedOutput(); err == nil {
		t.Logf("ncu provenance (%s): %s", ncuBin, strings.TrimSpace(string(verOut)))
	}

	selfExe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}

	workloads := []string{
		"ncu_oracle_uint4_triad",
		"ncu_oracle_bf16_gemm",
		"ServeRMSNorm",
		"ServeAttention",
	}

	tmpDir := t.TempDir()
	var allComparisons []*NCUOracleComparison

	for _, workload := range workloads {
		t.Run(workload, func(t *testing.T) {
			// Step 1: Collect cudaprof kernel input via cuptirange in an isolated child process,
			// then run `cudaprof kernel -json` CLI to produce the structured KernelProfileReport.
			inputJSONPath := filepath.Join(tmpDir, workload+".input.json")
			cuptiCmd := exec.Command(selfExe, "-test.run=^TestNativeKernelReportNCUOracle$", "-test.v")
			cuptiCmd.Env = append(os.Environ(),
				ncuOracleChildEnv+"=cuptirange",
				ncuOracleWorkloadEnv+"="+workload,
				ncuOracleOutFileEnv+"="+inputJSONPath,
			)
			cuptiOut, err := cuptiCmd.CombinedOutput()
			if err != nil {
				t.Fatalf("cuptirange child failed for %s: %v\n%s", workload, err, string(cuptiOut))
			}

			var reportJSON bytes.Buffer
			if err := runKernelCLI([]string{"kernel", "-json", inputJSONPath}, &reportJSON); err != nil {
				t.Fatalf("runKernelCLI(%s) failed: %v", workload, err)
			}
			var rep KernelProfileReport
			if err := json.Unmarshal(reportJSON.Bytes(), &rep); err != nil {
				t.Fatalf("unmarshal KernelProfileReport(%s): %v", workload, err)
			}

			// Step 2: Run the identical workload under `ncu --csv --page raw`.
			chipKey := rep.Arch
			if strings.Contains(strings.ToUpper(rep.DeviceName), "GB10") {
				chipKey = "GB20B"
			}
			ncuMetrics := make(map[string]float64)
			for gIdx, grp := range ncuOracleMetricGroupsForChip(chipKey) {
				ncuArgs := []string{
					"--csv",
					"--page", "raw",
					"--replay-mode", "application",
					"--cache-control", "none",
					"--clock-control", "none",
					"--kernel-name", workload,
					"--launch-skip", fmt.Sprintf("%d", oracleWarmupLaunches),
					"--launch-count", "1",
					"--metrics", strings.Join(grp, ","),
					selfExe,
					"-test.run=^TestNativeKernelReportNCUOracle$",
				}
				ncuCmd := exec.Command(ncuBin, ncuArgs...)
				ncuCmd.Env = append(os.Environ(),
					ncuOracleChildEnv+"=ncu",
					ncuOracleWorkloadEnv+"="+workload,
				)
				ncuCSV, err := ncuCmd.CombinedOutput()
				if err != nil {
					t.Fatalf("ncu failed for %s (group=%d): %v\n%s", workload, gIdx, err, string(ncuCSV))
				}
				part, err := ParseNCURawOracleMetrics(ncuCSV, workload)
				if err != nil {
					t.Fatalf("ParseNCURawOracleMetrics(%s, group=%d) failed: %v\nraw output:\n%s", workload, gIdx, err, string(ncuCSV))
				}
				for k, v := range part {
					if v > 0 {
						ncuMetrics[k] = v
					}
				}
			}

			comp, cmpErr := CompareKernelReportWithNCU(&rep, ncuMetrics, ncuOracleMaxRelErr)
			if comp != nil {
				allComparisons = append(allComparisons, comp)
				var tableBuf bytes.Buffer
				tw := tabwriter.NewWriter(&tableBuf, 0, 4, 2, ' ', 0)
				fmt.Fprintf(tw, "KERNEL\tDEVICE\tARCH\tMETRIC\tNCU\tCUDAPROF\tREL_DIFF%%\tPASS\n")
				for _, m := range comp.Metrics {
					fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%.6g\t%.6g\t%.2f%%\t%t\n",
						comp.KernelName, comp.DeviceName, comp.Arch, m.Metric,
						m.NCUValue, m.CudaprofVal, m.RelDiffPct, m.WithinOracle)
				}
				_ = tw.Flush()
				t.Logf("\n%s", tableBuf.String())
			}
			if cmpErr != nil {
				t.Fatalf("oracle comparison failed for %s: %v", workload, cmpErr)
			}

			// Step 3: Native 2x mutation control on the live hardware metrics.
			for _, metricName := range NCUOracleMetricNames {
				mutated := make(map[string]float64, len(ncuMetrics))
				for k, v := range ncuMetrics {
					mutated[k] = v
				}
				mutated[metricName] *= 2.0
				if _, mutErr := CompareKernelReportWithNCU(&rep, mutated, ncuOracleMaxRelErr); !errors.Is(mutErr, ErrNCUOracleMismatch) {
					t.Fatalf("live 2x mutation control for %s/%s did not fail with ErrNCUOracleMismatch: got %v",
						workload, metricName, mutErr)
				}
			}
		})
	}

	if len(allComparisons) != len(workloads) {
		t.Fatalf("completed %d oracle comparisons, want %d", len(allComparisons), len(workloads))
	}
}
