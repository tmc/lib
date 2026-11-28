package instrument

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

const peakSchema = "devicetable-peak-flops/v1"

const (
	peakBlock  = 256
	fmaChains  = 16
	peakUnroll = 8
	mmaM       = 128
	mmaN       = 128
	mmaK       = 16
)

// PeakFLOPSMeasurement reports achieved dense operation rates for one launch shape.
type PeakFLOPSMeasurement struct {
	Median         float64   `json:"median"`
	Min            float64   `json:"min"`
	Max            float64   `json:"max"`
	Samples        []float64 `json:"samples"`
	FLOPsPerLaunch uint64    `json:"flops_per_launch"`
	Grid           int       `json:"grid"`
	Block          int       `json:"block"`
	Iters          int       `json:"iters"`
	M              int       `json:"m,omitempty"`
	N              int       `json:"n,omitempty"`
	K              int       `json:"k,omitempty"`
	Opcode         string    `json:"opcode,omitempty"`
}

// PeakFLOPSReceipt records achieved FP32 and BF16 throughput on a single GB300.
type PeakFLOPSReceipt struct {
	Schema        string               `json:"schema"`
	DeviceName    string               `json:"device_name"`
	Arch          string               `json:"arch"`
	SMCount       int                  `json:"sm_count"`
	DriverVersion string               `json:"driver_version"`
	CUDAVersion   string               `json:"cuda_version"`
	NVCCVersion   string               `json:"nvcc_version"`
	GitRev        string               `json:"git_rev"`
	MeasuredAt    *time.Time           `json:"measured_at,omitempty"`
	FP32          PeakFLOPSMeasurement `json:"fp32_fma_tflops"`
	BF16          PeakFLOPSMeasurement `json:"bf16_tcgen05_mma_tflops"`
}

func peakFLOPs(grid, iters int, tensor bool) uint64 {
	per := 2 * peakBlock * fmaChains
	if tensor {
		per = 2 * mmaM * mmaN * mmaK
	}
	return uint64(per) * uint64(grid) * uint64(iters)
}

func peakStats(samples []float64) (min, median, max float64, ok bool) {
	if len(samples) == 0 {
		return 0, 0, 0, false
	}
	s := slices.Clone(samples)
	for _, x := range s {
		if x <= 0 || math.IsNaN(x) || math.IsInf(x, 0) {
			return 0, 0, 0, false
		}
	}
	slices.Sort(s)
	median = s[len(s)/2]
	if len(s)%2 == 0 {
		median = s[len(s)/2-1] + (median-s[len(s)/2-1])/2
	}
	return s[0], median, s[len(s)-1], true
}

// Validate checks receipt provenance, workload geometry and sample summaries.
func (r PeakFLOPSReceipt) Validate() error {
	if r.Schema != peakSchema || r.Arch != "sm_103a" || r.SMCount <= 0 || r.SMCount > 1024 ||
		(r.DeviceName != "NVIDIA GB300" && r.DeviceName != "NVIDIA GB300 Max-Q") {
		return errors.New("invalid GB300 peak receipt identity")
	}
	for _, s := range []string{r.DriverVersion, r.CUDAVersion, r.NVCCVersion, r.GitRev} {
		if strings.TrimSpace(s) == "" {
			return errors.New("missing peak receipt provenance")
		}
	}
	for i, m := range []PeakFLOPSMeasurement{r.FP32, r.BF16} {
		tensor := i == 1
		if m.Grid < r.SMCount || m.Grid > 64*r.SMCount || m.Grid%r.SMCount != 0 ||
			m.Block != peakBlock || m.Iters <= 0 || m.Iters > 1<<20 || m.Iters%peakUnroll != 0 ||
			m.FLOPsPerLaunch != peakFLOPs(m.Grid, m.Iters, tensor) {
			return errors.New("invalid peak launch geometry or FLOP count")
		}
		if tensor && (m.M != mmaM || m.N != mmaN || m.K != mmaK || m.Opcode != "tcgen05.mma") ||
			!tensor && (m.M != 0 || m.N != 0 || m.K != 0 || m.Opcode != "") {
			return errors.New("invalid peak instruction shape")
		}
		lo, mid, hi, ok := peakStats(m.Samples)
		if !ok || lo != m.Min || mid != m.Median || hi != m.Max {
			return errors.New("invalid peak sample summary")
		}
	}
	return nil
}

// MarshalJSON encodes a validated peak receipt.
func (r PeakFLOPSReceipt) MarshalJSON() ([]byte, error) {
	if err := r.Validate(); err != nil {
		return nil, err
	}
	type wire PeakFLOPSReceipt
	return json.Marshal(wire(r))
}

// UnmarshalJSON decodes and validates a peak receipt before replacing r.
func (r *PeakFLOPSReceipt) UnmarshalJSON(data []byte) error {
	type wire PeakFLOPSReceipt
	var w wire
	if err := json.Unmarshal(data, &w); err != nil {
		return err
	}
	next := PeakFLOPSReceipt(w)
	if err := next.Validate(); err != nil {
		return err
	}
	*r = next
	return nil
}

// ToDeviceCeiling adds measured dense compute limits to the named device's resident ceiling.
func (r PeakFLOPSReceipt) ToDeviceCeiling() (obsmodel.Ceiling, error) {
	if err := r.Validate(); err != nil {
		return obsmodel.Ceiling{}, err
	}
	c, err := obsmodel.LookupDeviceCeiling(r.DeviceName, obsmodel.DeviceResident)
	if err != nil {
		return c, err
	}
	c.DeviceName = r.DeviceName
	c.PeakTFLOPS, c.ComputeProvenance = r.FP32.Median, obsmodel.Measured
	c.PrecisionPeaks = map[obsmodel.Precision]obsmodel.PrecisionPeak{
		obsmodel.BF16Tensor: {PeakTFLOPS: r.BF16.Median, Provenance: obsmodel.Measured, Citation: r.Schema + " " + r.GitRev},
	}
	return c, obsmodel.ValidateCeiling(c)
}

func peakFMA() string {
	var b strings.Builder
	b.WriteString("__global__ void fp32(float *out, int iters, float alpha, float beta) {\n")
	for i := range fmaChains {
		fmt.Fprintf(&b, "  float a%d = (float)(threadIdx.x + %d);\n", i, i)
	}
	fmt.Fprintf(&b, "  for (int i = 0; i < iters; i += %d) {\n", peakUnroll)
	for range peakUnroll {
		for i := range fmaChains {
			fmt.Fprintf(&b, `    asm volatile("fma.rn.f32 %%0, %%0, %%1, %%2;" : "+f"(a%d) : "f"(alpha), "f"(beta));`+"\n", i)
		}
	}
	b.WriteString("  }\n  out[blockIdx.x * blockDim.x + threadIdx.x] = a0")
	for i := 1; i < fmaChains; i++ {
		fmt.Fprintf(&b, " + a%d", i)
	}
	b.WriteString(";\n}\n")
	return b.String()
}

// Both K-major operands use the repository's 128-byte swizzled descriptor
// layout. Uniform BF16 ones are invariant under the swizzle.
func peakMMA() string {
	return `
__device__ unsigned saddr(const void *p) { return __cvta_generic_to_shared(p); }
__device__ unsigned long long desc(const void *p) {
  return ((saddr(p) >> 4) & 0x3fffu) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
__global__ void bf16(float *out, int iters) {
  __shared__ __align__(1024) unsigned short a[128*64], b[128*64];
  __shared__ unsigned slot;
  __shared__ __align__(8) unsigned long long done;
  const unsigned t = threadIdx.x;
  for (unsigned i=t; i<128*64; i+=blockDim.x) { a[i]=0x3f80; b[i]=0x3f80; }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (t == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(saddr(&done)) : "memory");
  }
  if (t < 32) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;\n"
                 "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" :: "r"(saddr(&slot)) : "memory");
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const unsigned d = slot;
  if (t == 0) {
    for (int base=0; base<iters; base+=8) {
      #pragma unroll
      for (int i=0; i<8; ++i) {
        unsigned accum = (base+i) != 0;
        asm volatile("{.reg .pred p; setp.ne.u32 p, %4, 0;\n"
          "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
          :: "r"(d), "l"(desc(a)), "l"(desc(b)), "r"(0x8200490u), "r"(accum) : "memory");
      }
    }
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
      :: "r"(saddr(&done)) : "memory");
  }
  if (t < 32) {
    asm volatile("{.reg .pred p; peak_wait:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra peak_wait; }"
      :: "r"(saddr(&done)) : "memory");
    __syncwarp();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    unsigned bits;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];\n"
      "tcgen05.wait::ld.sync.aligned;" : "=r"(bits) : "r"(d) : "memory");
    if (t == 0) out[blockIdx.x] = __uint_as_float(bits);
    __syncwarp();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;" :: "r"(d) : "memory");
  }
}
`
}
