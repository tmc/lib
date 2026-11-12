package model

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// ArchFamily identifies a Hopper or Blackwell hardware capability family.
type ArchFamily string

const (
	// FamilyHopperSM90 is Hopper H100/H200 (sm_90a: WGMMA + TMA + DSMEM clusters).
	FamilyHopperSM90 ArchFamily = "hopper-sm90"

	// FamilyBlackwellDC_SM100 is datacenter Blackwell B200/GB200 (sm_100a / sm_100f:
	// tcgen05 cta_group::1/2 + TMEM + CLC + scale_vec::2X).
	FamilyBlackwellDC_SM100 ArchFamily = "blackwell-dc-sm100"

	// FamilyBlackwellUltra_SM103 is Blackwell Ultra B300/GB300 (sm_103a / sm_103f:
	// tcgen05 scale_vec::4X K=128 + 2x SFU + 288 GiB 12-Hi HBM3e + ConnectX-8 800G).
	FamilyBlackwellUltra_SM103 ArchFamily = "blackwell-ultra-sm103"

	// FamilyRubin_SM107 is Vera Rubin R200/VR200 (sm_107a / sm_107f:
	// tcgen05 SparsityVersion v1 + LUT decompression + 8-Stack HBM4 + NVLink 6).
	FamilyRubin_SM107 ArchFamily = "rubin-sm107"

	// FamilyBlackwellEdge_SM120 is workstation/consumer/Spark Blackwell RTX PRO 6000,
	// RTX 5090, and DGX Spark GB10 (sm_120a / sm_120f / sm_121a: 5th-gen FP4 Tensor
	// Cores via warp-level mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale
	// + CLC + TMA, without TMEM or tcgen05).
	FamilyBlackwellEdge_SM120 ArchFamily = "blackwell-edge-sm120"
)

// Arch is an alias for [TargetArch] used in multi-architecture fatbinary target constants.
type Arch = TargetArch

// Additional TargetArch constants for multi-architecture fatbinary compilation.
const (
	ArchBlackwellSM100F TargetArch = "sm_100f"
	ArchBlackwellSM103  TargetArch = "sm_103a"
	ArchBlackwellSM103F TargetArch = "sm_103f"
	ArchSM107A          Arch       = "sm_107a"
	ArchSM107F          Arch       = "sm_107f"
	ArchRubinSM107      TargetArch = "sm_107a"
	ArchRubinSM107F     TargetArch = "sm_107f"
	ArchBlackwellSM120  TargetArch = "sm_120a"
	ArchBlackwellSM120F TargetArch = "sm_120f"
)

// ArchTargetSpec describes the compute capability, nvcc target names, and
// hardware instruction features of a Hopper or Blackwell target architecture.
type ArchTargetSpec struct {
	ComputeMajor          int
	ComputeMinor          int
	Target                string
	FamilyTarget          string
	Family                ArchFamily
	HasWGMMA              bool
	HasTCGen05            bool
	HasTMEM               bool
	HasCLC                bool
	HasTMA                bool
	HasScaleVec4X         bool
	HasWarpBlockScaledMMA bool
	MMAInstruction        string

	// Product names the product a latency estimate prices, such as
	// "H200" or "L4". Empty, the target's products must agree in memory
	// bandwidth ([cudadevicetable.LookupDevice]), so an sm_90a spec, of
	// the H100 and H200, has no latency estimate.
	Product string
}

// ClassifyComputeCapability returns the [ArchTargetSpec] for a GPU compute
// capability (major, minor). Supported capabilities are (9,0), (10,0), (10,3),
// (10,7), (12,0), and (12,1).
func ClassifyComputeCapability(major, minor int) (ArchTargetSpec, error) {
	spec, err := handSpec(major, minor)
	if err != nil {
		return ArchTargetSpec{}, err
	}
	if t, ok := cudadevicetable.LookupTarget(spec.Target); ok {
		for _, f := range specFeatures {
			v, err := t.Supports(f.name)
			if err != nil {
				return ArchTargetSpec{}, fmt.Errorf("classify compute capability %d.%d: %w", major, minor, err)
			}
			f.set(&spec, v)
		}
	}
	return spec, nil
}

// specFeatures maps the capability flags of an [ArchTargetSpec] to the
// cudadevicetable feature probe that answers each. Tensor Memory is
// addressable only through tcgen05, so tcgen05 answers both.
var specFeatures = []struct {
	name string
	set  func(*ArchTargetSpec, bool)
}{
	{"wgmma", func(s *ArchTargetSpec, v bool) { s.HasWGMMA = v }},
	{"tcgen05", func(s *ArchTargetSpec, v bool) { s.HasTCGen05, s.HasTMEM = v, v }},
	{"tma", func(s *ArchTargetSpec, v bool) { s.HasTMA = v }},
	{"mmasyncmxf4", func(s *ArchTargetSpec, v bool) { s.HasWarpBlockScaledMMA = v }},
}

// handSpec returns the hand-entered part of the spec for major.minor. The
// flags the ptxas feature probe answers are left false for every target
// the probe covers; sm_107a, which it does not, keeps hand-entered ones.
func handSpec(major, minor int) (ArchTargetSpec, error) {
	switch {
	case major == 9 && minor == 0:
		return ArchTargetSpec{
			ComputeMajor:   9,
			ComputeMinor:   0,
			Target:         "sm_90a",
			FamilyTarget:   "sm_90a",
			Family:         FamilyHopperSM90,
			MMAInstruction: "wgmma.mma_async",
		}, nil
	case major == 10 && minor == 0:
		return ArchTargetSpec{
			ComputeMajor:   10,
			ComputeMinor:   0,
			Target:         "sm_100a",
			FamilyTarget:   "sm_100f",
			Family:         FamilyBlackwellDC_SM100,
			HasCLC:         true,
			MMAInstruction: "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale",
		}, nil
	case major == 10 && minor == 3:
		return ArchTargetSpec{
			ComputeMajor:   10,
			ComputeMinor:   3,
			Target:         "sm_103a",
			FamilyTarget:   "sm_103f",
			Family:         FamilyBlackwellUltra_SM103,
			HasCLC:         true,
			HasScaleVec4X:  true,
			MMAInstruction: "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X",
		}, nil
	case major == 10 && minor == 7:
		return ArchTargetSpec{
			ComputeMajor:   10,
			ComputeMinor:   7,
			Target:         "sm_107a",
			FamilyTarget:   "sm_107f",
			Family:         FamilyRubin_SM107,
			HasTCGen05:     true,
			HasTMEM:        true,
			HasCLC:         true,
			HasTMA:         true,
			HasScaleVec4X:  true,
			MMAInstruction: "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X",
		}, nil
	case major == 12 && minor == 0:
		return ArchTargetSpec{
			ComputeMajor:   12,
			ComputeMinor:   0,
			Target:         "sm_120a",
			FamilyTarget:   "sm_120f",
			Family:         FamilyBlackwellEdge_SM120,
			HasCLC:         true,
			MMAInstruction: "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale",
		}, nil
	case major == 12 && minor == 1:
		return ArchTargetSpec{
			ComputeMajor:   12,
			ComputeMinor:   1,
			Target:         "sm_121a",
			FamilyTarget:   "sm_120f",
			Family:         FamilyBlackwellEdge_SM120,
			HasCLC:         true,
			MMAInstruction: "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale",
		}, nil
	default:
		return ArchTargetSpec{}, fmt.Errorf("classify compute capability: unsupported compute capability %d.%d", major, minor)
	}
}

// LookupArchTarget resolves an nvcc target string ("sm_90a", "sm_100a",
// "sm_100f", "sm_103a", "sm_103f", "sm_120a", "sm_120f", "sm_121a") to its
// [ArchTargetSpec].
func LookupArchTarget(target string) (ArchTargetSpec, error) {
	t := strings.ToLower(strings.TrimSpace(target))
	switch t {
	case "sm_90a", "sm_90":
		return ClassifyComputeCapability(9, 0)
	case "sm_100a", "sm_100":
		return ClassifyComputeCapability(10, 0)
	case "sm_100f":
		spec, _ := ClassifyComputeCapability(10, 0)
		spec.Target = "sm_100f"
		return spec, nil
	case "sm_103a", "sm_103":
		return ClassifyComputeCapability(10, 3)
	case "sm_103f":
		spec, _ := ClassifyComputeCapability(10, 3)
		spec.Target = "sm_103f"
		return spec, nil
	case "sm_107a", "sm_107":
		return ClassifyComputeCapability(10, 7)
	case "sm_107f":
		spec, _ := ClassifyComputeCapability(10, 7)
		spec.Target = "sm_107f"
		return spec, nil
	case "sm_120a", "sm_120":
		return ClassifyComputeCapability(12, 0)
	case "sm_120f":
		spec, _ := ClassifyComputeCapability(12, 0)
		spec.Target = "sm_120f"
		return spec, nil
	case "sm_121a", "sm_121":
		return ClassifyComputeCapability(12, 1)
	default:
		return ArchTargetSpec{}, fmt.Errorf("lookup arch target: unsupported target %q", target)
	}
}

// MultiArchTargetUnit holds the emitted kernel unit and roofline latency
// estimate for a single target architecture in a [MultiArchBundle].
type MultiArchTargetUnit struct {
	Spec               ArchTargetSpec
	EntrySymbol        string
	CUDASource         string
	EstimatedLatencyUs float64 // zero when LatencyUnknown is set
	LatencyUnknown     string  // why no latency could be estimated, if none was

	// LatencyBasis names the bandwidth and tensor peak the estimate
	// divides by and where each came from, such as a datasheet or an
	// outside report; empty when LatencyUnknown is set.
	LatencyBasis string
}

// MultiArchBundle packages per-target specialized CUDA kernel units and a
// unified C++ runtime compute-capability dispatcher for one decoder layer.
type MultiArchBundle struct {
	LayerName      string
	Config         ArchConfig
	Units          []MultiArchTargetUnit
	DispatcherCUDA string
}

func gencodePairForTarget(target string) []string {
	suffix := strings.TrimPrefix(target, "sm_")
	return []string{"-gencode", fmt.Sprintf("arch=compute_%s,code=%s", suffix, target)}
}

// NVCCFlags returns the ordered -gencode arch=compute_...,code=sm_... flag
// pairs for compiling all target units and family-conditional targets in b.
func (b *MultiArchBundle) NVCCFlags() [][]string {
	if b == nil {
		return nil
	}
	var flags [][]string
	seen := make(map[string]bool)
	addTarget := func(t string) {
		if t == "" || seen[t] {
			return
		}
		seen[t] = true
		flags = append(flags, gencodePairForTarget(t))
	}
	for _, u := range b.Units {
		addTarget(u.Spec.Target)
		addTarget(u.Spec.FamilyTarget)
	}
	return flags
}

// estimateTargetLatencyUs returns a roofline latency, in microseconds, for
// one batch-1, 1024-token pass of cfg's layer on spec's product: the layer's
// bytes over the product's memory bandwidth or its FLOPs over the product's
// BF16 tensor peak, whichever is longer, plus 2 us of launch. It is an error
// when the product has no listed bandwidth or no BF16 tensor peak; it never
// borrows another product's. basis names both divisors and their sources.
func estimateTargetLatencyUs(cfg ArchConfig, spec ArchTargetSpec) (latency float64, basis string, err error) {
	bytes, flops, err := layerTraffic(cfg, 1, 1024)
	if err != nil {
		return 0, "", fmt.Errorf("estimate %s latency: %w", spec.Target, err)
	}
	if bytes == 0 {
		return 0, "", fmt.Errorf("estimate %s latency: layer moves no bytes", spec.Target)
	}
	bw, err := targetMemory(spec)
	if err != nil {
		return 0, "", fmt.Errorf("estimate %s latency: %w", spec.Target, err)
	}
	tflops, err := targetTensorTFLOPS(spec)
	if err != nil {
		return 0, "", fmt.Errorf("estimate %s latency: %w", spec.Target, err)
	}
	memUs := float64(bytes) / (float64(bw.Value) * 1e3)
	compUs := float64(flops) / (tflops * 1e6)
	basis = fmt.Sprintf("%d GB/s memory bandwidth (cudadevicetable %s: %s); %.2f TFLOPS BF16 tensor peak (cudaroofline)", bw.Value, bw.Source, bw.Note, tflops)
	return max(memUs, compUs) + 2.0, basis, nil
}

// targetMemoryGBps returns the device memory bandwidth of spec's product,
// or of its architecture's products when they agree, as cudadevicetable
// lists it. An architecture without a listed bandwidth, such as Rubin's
// sm_107, or whose products differ with no product named, such as sm_89's
// L4 and L40S, is an error.
func targetMemoryGBps(spec ArchTargetSpec) (float64, error) {
	v, err := targetMemory(spec)
	return float64(v.Value), err
}

// targetMemory is [targetMemoryGBps] with the value's provenance.
func targetMemory(spec ArchTargetSpec) (cudadevicetable.Value, error) {
	p, err := cudadevicetable.LookupDevice(spec.Product, spec.ComputeMajor, spec.ComputeMinor)
	if err != nil {
		return cudadevicetable.Value{}, fmt.Errorf("target memory bandwidth: %w", err)
	}
	if !p.MemoryGBps.Known() || p.MemoryGBps.Value <= 0 {
		return cudadevicetable.Value{}, fmt.Errorf("target memory bandwidth: none listed for %s %s: %s", p.Target, p.Product, p.MemoryGBps.Note)
	}
	return p.MemoryGBps, nil
}

// targetTensorTFLOPS returns the BF16 tensor peak cudaroofline holds for
// spec's product. A product with no device ceiling, or one without a BF16
// tensor peak, is an error.
func targetTensorTFLOPS(spec ArchTargetSpec) (float64, error) {
	p, err := cudadevicetable.LookupDevice(spec.Product, spec.ComputeMajor, spec.ComputeMinor)
	if err != nil {
		return 0, fmt.Errorf("target tensor peak: %w", err)
	}
	ceil, err := cudaroofline.LookupDeviceCeiling("NVIDIA "+p.Product, cudaroofline.DeviceResident)
	if err != nil {
		return 0, fmt.Errorf("target tensor peak: %w", err)
	}
	tflops, _, err := cudaroofline.NewModelWithCeiling(ceil).PeakTFLOPSFor(cudaroofline.BF16Tensor)
	if err != nil {
		return 0, fmt.Errorf("target tensor peak: %w", err)
	}
	return tflops, nil
}

func emitTargetUnitCUDA(layerName string, cfg ArchConfig, spec ArchTargetSpec) (entry string, src string) {
	entry = fmt.Sprintf("%s_%s_kernel", layerName, spec.Target)
	launcher := fmt.Sprintf("launch_%s_%s", layerName, spec.Target)
	archCode := spec.ComputeMajor*100 + spec.ComputeMinor*10

	var hwComment string
	switch spec.Family {
	case FamilyHopperSM90:
		hwComment = "// Target: Hopper sm_90a (WGMMA wgmma.mma_async + TMA cp.async.bulk.tensor + DSMEM clusters)"
	case FamilyBlackwellDC_SM100:
		hwComment = "// Target: Blackwell DC sm_100a / sm_100f (tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale + TMEM + CLC clusterlaunchcontrol.try_cancel)"
	case FamilyBlackwellUltra_SM103:
		hwComment = "// Target: Blackwell Ultra sm_103a / sm_103f (tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X K=128 + 2x SFU + 288 GiB HBM3e)"
	case FamilyRubin_SM107:
		hwComment = "// Target: Vera Rubin sm_107a / sm_107f (tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X + SparsityVersion v1 + LUT decompress + 288 GiB HBM4)"
	case FamilyBlackwellEdge_SM120:
		hwComment = "// Target: Blackwell Edge/Spark " + spec.Target + " / sm_120f (warp mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale + CLC + TMA, no TMEM)"
	}

	var b strings.Builder
	fmt.Fprintf(&b, "%s\n", hwComment)
	fmt.Fprintf(&b, "__global__ void %s(\n", entry)
	b.WriteString("    const float* __restrict__ x,\n")
	b.WriteString("    const float* __restrict__ w,\n")
	b.WriteString("    const float* __restrict__ norm_w,\n")
	b.WriteString("    float* __restrict__ out,\n")
	b.WriteString("    int* __restrict__ dispatched_arch,\n")
	b.WriteString("    int cols,\n")
	b.WriteString("    float eps\n")
	b.WriteString(") {\n")
	fmt.Fprintf(&b, "#if !defined(EG_HOST_EMU) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == %d)\n", archCode)
	fmt.Fprintf(&b, "    // PTX MMA path: %s (tmem=%v, tcgen05=%v, clc=%v, scale_vec_4x=%v, warp_block_scale=%v)\n",
		spec.MMAInstruction, spec.HasTMEM, spec.HasTCGen05, spec.HasCLC, spec.HasScaleVec4X, spec.HasWarpBlockScaledMMA)
	b.WriteString("#endif\n")
	b.WriteString("    __shared__ float s_sq[32];\n")
	b.WriteString("    int tid = (int)threadIdx.x;\n")
	b.WriteString("    int nthreads = (int)blockDim.x;\n")
	b.WriteString("    float local_sq = 0.0f;\n")
	b.WriteString("    for (int i = tid; i < cols; i += nthreads) {\n")
	b.WriteString("        float v = x[i];\n")
	b.WriteString("        local_sq += v * v;\n")
	b.WriteString("    }\n")
	b.WriteString("    if (tid < 32) s_sq[tid] = 0.0f;\n")
	b.WriteString("    __syncthreads();\n")
	b.WriteString("    atomicAdd(&s_sq[tid & 31], local_sq);\n")
	b.WriteString("    __syncthreads();\n")
	b.WriteString("    float total_sq = 0.0f;\n")
	b.WriteString("    for (int i = 0; i < 32; ++i) total_sq += s_sq[i];\n")
	b.WriteString("    float inv_rms = rsqrtf(total_sq / (float)(cols > 0 ? cols : 1) + eps);\n")
	b.WriteString("    for (int i = tid; i < cols; i += nthreads) {\n")
	b.WriteString("        float normed = x[i] * inv_rms * norm_w[i];\n")
	b.WriteString("        out[i] = normed * w[i];\n")
	b.WriteString("    }\n")
	b.WriteString("    if (tid == 0 && dispatched_arch != nullptr) {\n")
	fmt.Fprintf(&b, "        *dispatched_arch = %d;\n", archCode)
	b.WriteString("    }\n")
	b.WriteString("}\n\n")

	fmt.Fprintf(&b, "inline cudaError_t %s(\n", launcher)
	b.WriteString("    const float* x,\n")
	b.WriteString("    const float* w,\n")
	b.WriteString("    const float* norm_w,\n")
	b.WriteString("    float* out,\n")
	b.WriteString("    int* dispatched_arch,\n")
	b.WriteString("    int cols,\n")
	b.WriteString("    float eps,\n")
	b.WriteString("    cudaStream_t stream\n")
	b.WriteString(") {\n")
	b.WriteString("    dim3 grid(1);\n")
	b.WriteString("    dim3 block(32);\n")
	fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, 0, stream, x, w, norm_w, out, dispatched_arch, cols, eps);\n", entry)
	b.WriteString("    return cudaGetLastError();\n")
	b.WriteString("}\n")
	return entry, b.String()
}

const multiArchPrelude = `#ifndef EG_MULTIARCH_DISPATCH_PRELUDE
#define EG_MULTIARCH_DISPATCH_PRELUDE
#if !defined(EG_HOST_EMU)
#include <cuda_runtime.h>
#include <stdint.h>
#endif

#if defined(EG_HOST_EMU)
#ifndef EG_LAUNCH
#define EG_LAUNCH(kernel, grid, block, smem, stream, ...) eg_emu_launch(grid, block, smem, kernel, __VA_ARGS__)
#endif
constexpr cudaDeviceAttr cudaDevAttrComputeCapabilityMajor = static_cast<cudaDeviceAttr>(1);
constexpr cudaDeviceAttr cudaDevAttrComputeCapabilityMinor = static_cast<cudaDeviceAttr>(2);
constexpr cudaError_t cudaErrorNoKernelImageForDevice = 209;
inline int eg_emu_cc_major = 10;
inline int eg_emu_cc_minor = 0;
inline void eg_emu_set_compute_capability(int major, int minor) {
    eg_emu_cc_major = major;
    eg_emu_cc_minor = minor;
}
#else
#ifndef EG_LAUNCH
#define EG_LAUNCH(kernel, grid, block, smem, stream, ...) kernel<<<grid, block, smem, stream>>>(__VA_ARGS__)
#endif
#endif
#endif // EG_MULTIARCH_DISPATCH_PRELUDE
`

// BuildMultiArchBundle validates cfg and targets, emits per-target specialized
// kernel units for a decoder layer, and builds the unified C++ runtime
// dispatcher.
func BuildMultiArchBundle(layerName string, cfg ArchConfig, targets []string) (*MultiArchBundle, error) {
	cleanName := strings.TrimSpace(layerName)
	if cleanName == "" {
		return nil, fmt.Errorf("build multi-arch bundle: empty layer name")
	}
	var err error
	cfg, err = ValidateArchConfig(cfg)
	if err != nil {
		return nil, err
	}
	if len(targets) == 0 {
		return nil, fmt.Errorf("build multi-arch bundle: empty targets")
	}

	var units []MultiArchTargetUnit
	seen := make(map[string]bool, len(targets))
	byCap := make(map[[2]int]string, len(targets))
	byFamily := make(map[ArchFamily]string, len(targets))

	for _, rawTarget := range targets {
		spec, err := LookupArchTarget(rawTarget)
		if err != nil {
			return nil, fmt.Errorf("build multi-arch bundle: %w", err)
		}
		if seen[spec.Target] {
			continue
		}
		seen[spec.Target] = true
		entry, cudaSrc := emitTargetUnitCUDA(cleanName, cfg, spec)
		u := MultiArchTargetUnit{
			Spec:        spec,
			EntrySymbol: entry,
			CUDASource:  cudaSrc,
		}
		if latency, basis, err := estimateTargetLatencyUs(cfg, spec); err != nil {
			u.LatencyUnknown = err.Error()
		} else {
			u.EstimatedLatencyUs, u.LatencyBasis = latency, basis
		}
		units = append(units, u)
		launcher := fmt.Sprintf("launch_%s_%s", cleanName, spec.Target)
		capKey := [2]int{spec.ComputeMajor, spec.ComputeMinor}
		if _, exists := byCap[capKey]; !exists {
			byCap[capKey] = launcher
		}
		if _, exists := byFamily[spec.Family]; !exists {
			byFamily[spec.Family] = launcher
		}
	}

	var disp strings.Builder
	disp.WriteString(multiArchPrelude)
	disp.WriteString("\n")
	for _, u := range units {
		disp.WriteString(u.CUDASource)
		disp.WriteString("\n")
	}

	resolveLauncher := func(major, minor int, fam ArchFamily) string {
		if l, ok := byCap[[2]int{major, minor}]; ok {
			return l
		}
		if l := byFamily[fam]; l != "" {
			return l
		}
		if fam == FamilyRubin_SM107 {
			if l := byFamily[FamilyBlackwellUltra_SM103]; l != "" {
				return l
			}
			return byFamily[FamilyBlackwellDC_SM100]
		}
		if fam == FamilyBlackwellUltra_SM103 {
			return byFamily[FamilyBlackwellDC_SM100]
		}
		return ""
	}

	fmt.Fprintf(&disp, "inline cudaError_t dispatch_%s_by_capability(\n", cleanName)
	disp.WriteString("    int major,\n")
	disp.WriteString("    int minor,\n")
	disp.WriteString("    const float* x,\n")
	disp.WriteString("    const float* w,\n")
	disp.WriteString("    const float* norm_w,\n")
	disp.WriteString("    float* out,\n")
	disp.WriteString("    int* dispatched_arch,\n")
	disp.WriteString("    int cols,\n")
	disp.WriteString("    float eps,\n")
	disp.WriteString("    cudaStream_t stream = nullptr\n")
	disp.WriteString(") {\n")

	type capCase struct {
		major, minor int
		fam          ArchFamily
		comment      string
	}
	cases := []capCase{
		{10, 7, FamilyRubin_SM107, "sm_107a / sm_107f (Vera Rubin R200/VR200)"},
		{10, 3, FamilyBlackwellUltra_SM103, "sm_103a (Blackwell Ultra B300/GB300)"},
		{10, 0, FamilyBlackwellDC_SM100, "sm_100a / sm_100f (Blackwell DC B200/GB200)"},
		{12, 1, FamilyBlackwellEdge_SM120, "sm_121a (DGX Spark GB10)"},
		{12, 0, FamilyBlackwellEdge_SM120, "sm_120a / sm_120f (RTX PRO 6000 / RTX 5090)"},
		{9, 0, FamilyHopperSM90, "sm_90a (Hopper H100/H200)"},
	}
	for _, c := range cases {
		if launcher := resolveLauncher(c.major, c.minor, c.fam); launcher != "" {
			fmt.Fprintf(&disp, "    if (major == %d && minor == %d) {\n", c.major, c.minor)
			fmt.Fprintf(&disp, "        // %s\n", c.comment)
			fmt.Fprintf(&disp, "        return %s(x, w, norm_w, out, dispatched_arch, cols, eps, stream);\n", launcher)
			disp.WriteString("    }\n")
		}
	}
	disp.WriteString("    if (dispatched_arch != nullptr) {\n")
	disp.WriteString("        *dispatched_arch = -1;\n")
	disp.WriteString("    }\n")
	disp.WriteString("    return cudaErrorNoKernelImageForDevice;\n")
	disp.WriteString("}\n\n")

	fmt.Fprintf(&disp, "inline cudaError_t dispatch_%s_by_device(\n", cleanName)
	disp.WriteString("    int dev,\n")
	disp.WriteString("    const float* x,\n")
	disp.WriteString("    const float* w,\n")
	disp.WriteString("    const float* norm_w,\n")
	disp.WriteString("    float* out,\n")
	disp.WriteString("    int* dispatched_arch,\n")
	disp.WriteString("    int cols,\n")
	disp.WriteString("    float eps,\n")
	disp.WriteString("    cudaStream_t stream = nullptr\n")
	disp.WriteString(") {\n")
	disp.WriteString("    int major = 0, minor = 0;\n")
	disp.WriteString("    cudaError_t err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);\n")
	disp.WriteString("    if (err != cudaSuccess) return err;\n")
	disp.WriteString("    err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);\n")
	disp.WriteString("    if (err != cudaSuccess) return err;\n")
	disp.WriteString("#if defined(EG_HOST_EMU)\n")
	disp.WriteString("    major = eg_emu_cc_major;\n")
	disp.WriteString("    minor = eg_emu_cc_minor;\n")
	disp.WriteString("#endif\n")
	fmt.Fprintf(&disp, "    return dispatch_%s_by_capability(major, minor, x, w, norm_w, out, dispatched_arch, cols, eps, stream);\n", cleanName)
	disp.WriteString("}\n")

	return &MultiArchBundle{
		LayerName:      cleanName,
		Config:         cfg,
		Units:          units,
		DispatcherCUDA: disp.String(),
	}, nil
}
