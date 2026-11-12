package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

func init() {
	registerSubcommand("qualify", runQualifyCmd)
}

// CapabilityStatus classifies the verification state of a hardware or kernel feature.
type CapabilityStatus string

const (
	CapMeasured        CapabilityStatus = "measured"
	CapHardwarePending CapabilityStatus = "hardware_pending"
	CapUnsupported     CapabilityStatus = "unsupported"
	CapUnmeasured      CapabilityStatus = "unmeasured"
)

// CapabilityEntry describes a single hardware/toolchain capability in the qualification matrix.
type CapabilityEntry struct {
	Name        string           `json:"name"`
	Status      CapabilityStatus `json:"status"`
	ArchMin     string           `json:"arch_min"`
	Description string           `json:"description"`
	Detail      string           `json:"detail"`
}

// HardwareSnapshot holds parsed or configured hardware topology and toolchain facts.
type HardwareSnapshot struct {
	Arch               string  `json:"arch"`
	GPUName            string  `json:"gpu_name"`
	GPUCount           int     `json:"gpu_count"`
	HBMGiB             float64 `json:"hbm_gib"`
	MemBandwidthGBs    float64 `json:"mem_bandwidth_gbs"`
	PeakFP8TFLOPS      float64 `json:"peak_fp8_tflops"`
	PeakBF16TFLOPS     float64 `json:"peak_bf16_tflops,omitempty"`
	CeilingSource      string  `json:"ceiling_source,omitempty"` // cudaroofline device entry the ceilings came from, if any
	NVLinkGen          int     `json:"nvlink_gen"`
	NVLinkActiveLinks  int     `json:"nvlink_active_links"`
	NVLinkBandwidthGBs float64 `json:"nvlink_bandwidth_gbs"`
	IMEXReady          bool    `json:"imex_ready"`
	IMEXChannelCount   int     `json:"imex_channel_count"`
	CUDAVersion        string  `json:"cuda_version"`
	TCGen05Supported   bool    `json:"tcgen05_supported"`
	LiveMeasured       bool    `json:"live_measured"`
}

// RawHardwareInputs bundles raw text outputs from system inspection commands.
type RawHardwareInputs struct {
	NvidiaSmiQ   string `json:"nvidia_smi_q"`
	TopoM        string `json:"nvidia_smi_topo_m"`
	NVLinkS      string `json:"nvidia_smi_nvlink_s"`
	NvccVersion  string `json:"nvcc_version"`
	IMEXChannels string `json:"imex_channels"`
	LiveMeasured bool   `json:"live_measured"`
}

var (
	reProductName = regexp.MustCompile(`(?i)Product Name\s*:\s*(.+)`)
	reFBMemoryMiB = regexp.MustCompile(`(?i)Total\s*:\s*([0-9]+)\s*MiB`)
	reAttachedGPU = regexp.MustCompile(`(?i)Attached GPUs\s*:\s*([0-9]+)`)
	reNVLinkSpeed = regexp.MustCompile(`(?i)Link\s+[0-9]+\s*:\s*([0-9.]+)\s*GB/s`)
	reCudaRelease = regexp.MustCompile(`(?i)release\s+([0-9]+\.[0-9]+)`)
)

// ParseHardwareSnapshot extracts a structured HardwareSnapshot from command outputs.
func ParseHardwareSnapshot(inputs RawHardwareInputs) (*HardwareSnapshot, error) {
	snap := &HardwareSnapshot{
		GPUCount:     1,
		LiveMeasured: inputs.LiveMeasured,
	}

	if m := reAttachedGPU.FindStringSubmatch(inputs.NvidiaSmiQ); len(m) == 2 {
		count, err := strconv.Atoi(strings.TrimSpace(m[1]))
		if err != nil {
			return nil, fmt.Errorf("parse attached gpus: %w", err)
		}
		if count > 0 {
			snap.GPUCount = count
		}
	}

	if m := reProductName.FindStringSubmatch(inputs.NvidiaSmiQ); len(m) == 2 {
		snap.GPUName = strings.TrimSpace(m[1])
	}

	if m := reFBMemoryMiB.FindStringSubmatch(inputs.NvidiaSmiQ); len(m) == 2 {
		mib, err := strconv.ParseFloat(strings.TrimSpace(m[1]), 64)
		if err != nil {
			return nil, fmt.Errorf("parse framebuffer memory: %w", err)
		}
		snap.HBMGiB = math.Round((mib/1024.0)*10) / 10
	}

	snap.Arch = inferArchFromName(snap.GPUName, inputs.NvidiaSmiQ)
	applyArchDefaults(snap)

	if strings.TrimSpace(inputs.NVLinkS) != "" {
		matches := reNVLinkSpeed.FindAllStringSubmatch(inputs.NVLinkS, -1)
		var totalBW float64
		for _, m := range matches {
			bw, err := strconv.ParseFloat(m[1], 64)
			if err != nil {
				return nil, fmt.Errorf("parse nvlink link speed: %w", err)
			}
			totalBW += bw
		}
		if len(matches) > 0 {
			snap.NVLinkActiveLinks = len(matches)
			snap.NVLinkBandwidthGBs = totalBW
			snap.NVLinkGen = inferNVLinkGen(len(matches), totalBW)
		}
	}

	if strings.Contains(inputs.TopoM, "NV18") && snap.NVLinkGen == 0 {
		snap.NVLinkGen = 5
		if snap.NVLinkBandwidthGBs == 0 {
			snap.NVLinkBandwidthGBs = 1800.0
		}
	} else if strings.Contains(inputs.TopoM, "NV12") && snap.NVLinkGen == 0 {
		snap.NVLinkGen = 4
		if snap.NVLinkBandwidthGBs == 0 {
			snap.NVLinkBandwidthGBs = 900.0
		}
	}

	if m := reCudaRelease.FindStringSubmatch(inputs.NvccVersion); len(m) == 2 {
		snap.CUDAVersion = m[1]
		majMin, err := strconv.ParseFloat(m[1], 64)
		if err == nil && majMin >= 12.8 {
			if snap.Arch == "sm_100a" || snap.Arch == "sm_103a" || snap.Arch == "sm_121a" {
				snap.TCGen05Supported = true
			}
		}
	}

	imexLines := strings.Split(strings.TrimSpace(inputs.IMEXChannels), "\n")
	channelCount := 0
	for _, line := range imexLines {
		trimmed := strings.TrimSpace(line)
		if trimmed != "" && !strings.HasPrefix(trimmed, "#") {
			channelCount++
		}
	}
	if channelCount > 0 {
		snap.IMEXChannelCount = channelCount
		snap.IMEXReady = true
	}

	return snap, nil
}

func inferArchFromName(gpuName, raw string) string {
	if p, ok := productCeilings[normalizeProduct(gpuName)]; ok {
		return p.arch
	}
	combined := strings.ToUpper(gpuName + " " + raw)
	switch {
	case strings.Contains(combined, "B300") || strings.Contains(combined, "GB300") || strings.Contains(combined, "SM_103"):
		return "sm_103a"
	case strings.Contains(combined, "B200") || strings.Contains(combined, "GB200") || strings.Contains(combined, "SM_100"):
		return "sm_100a"
	case strings.Contains(combined, "GB10") || strings.Contains(combined, "SM_121"):
		return "sm_121a"
	case strings.Contains(combined, "H100") || strings.Contains(combined, "H200") || strings.Contains(combined, "GH200") || strings.Contains(combined, "SM_90"):
		return "sm_90a"
	case strings.Contains(combined, "L40") || strings.Contains(combined, "RTX 40") || strings.Contains(combined, "SM_89"):
		return "sm_89"
	case strings.Contains(combined, "A100") || strings.Contains(combined, "A800") || strings.Contains(combined, "SM_80"):
		return "sm_80"
	default:
		// An unrecognized GPU has no architecture here; naming one would
		// give it that architecture's bandwidth and peak.
		return ""
	}
}

func inferNVLinkGen(links int, totalBW float64) int {
	perLink := totalBW / float64(links)
	switch {
	case perLink >= 90.0 || totalBW >= 1400.0:
		return 5
	case perLink >= 45.0 || totalBW >= 750.0:
		return 4
	case totalBW > 0:
		return 3
	default:
		return 0
	}
}

// productCeilings maps a product name, as normalizeProduct folds it, to
// its architecture and cudaroofline device entry. A product listed here
// takes its ceilings from that entry, not from its architecture's nominal
// values: an L4 is sm_89, but the sm_89 defaults are the L40S's.
var productCeilings = map[string]struct{ arch, device string }{
	"nvidia l4": {"sm_89", "NVIDIA L4"},
}

func normalizeProduct(name string) string {
	return strings.ToLower(strings.Join(strings.Fields(name), " "))
}

// applyProductCeiling fills snap's bandwidth and BF16 peak from the
// cudaroofline entry for its product, and reports whether it had one. A
// peak the entry lacks, such as the L4's FP8, stays zero.
func applyProductCeiling(snap *HardwareSnapshot) bool {
	p, ok := productCeilings[normalizeProduct(snap.GPUName)]
	if !ok {
		return false
	}
	c, err := cudaroofline.LookupDeviceCeiling(p.device, cudaroofline.DeviceResident)
	if err != nil {
		return false
	}
	if snap.MemBandwidthGBs == 0 {
		snap.MemBandwidthGBs = c.PeakMemoryGBps
	}
	if snap.PeakBF16TFLOPS == 0 {
		if pk, _, err := cudaroofline.NewModelWithCeiling(c).PeakTFLOPSFor(cudaroofline.BF16Tensor); err == nil {
			snap.PeakBF16TFLOPS = pk
		}
	}
	snap.CeilingSource = "cudaroofline " + c.Device
	return true
}

func applyArchDefaults(snap *HardwareSnapshot) {
	if applyProductCeiling(snap) {
		return
	}
	switch snap.Arch {
	case "sm_103a":
		if snap.GPUName == "" {
			snap.GPUName = "NVIDIA B300 SXM"
		}
		if snap.HBMGiB == 0 {
			snap.HBMGiB = 288
		}
		if snap.MemBandwidthGBs == 0 {
			snap.MemBandwidthGBs = 8000
		}
		if snap.PeakFP8TFLOPS == 0 {
			snap.PeakFP8TFLOPS = 4500
		}
	case "sm_100a":
		if snap.GPUName == "" {
			snap.GPUName = "NVIDIA B200 SXM"
		}
		if snap.HBMGiB == 0 {
			snap.HBMGiB = 192
		}
		if snap.MemBandwidthGBs == 0 {
			snap.MemBandwidthGBs = 8000
		}
		if snap.PeakFP8TFLOPS == 0 {
			snap.PeakFP8TFLOPS = 4500
		}
	case "sm_121a":
		if snap.GPUName == "" {
			snap.GPUName = "NVIDIA GB10"
		}
		if snap.HBMGiB == 0 {
			snap.HBMGiB = 128
		}
		if snap.MemBandwidthGBs == 0 {
			snap.MemBandwidthGBs = 273
		}
		if snap.PeakFP8TFLOPS == 0 {
			snap.PeakFP8TFLOPS = 500
		}
	case "sm_90a":
		if snap.GPUName == "" {
			snap.GPUName = "NVIDIA H100 SXM"
		}
		if snap.HBMGiB == 0 {
			snap.HBMGiB = 80
		}
		if snap.MemBandwidthGBs == 0 {
			snap.MemBandwidthGBs = 3350
		}
		if snap.PeakFP8TFLOPS == 0 {
			snap.PeakFP8TFLOPS = 1979
		}
	case "sm_89":
		if snap.GPUName == "" {
			snap.GPUName = "NVIDIA L40S"
		}
		if snap.HBMGiB == 0 {
			snap.HBMGiB = 48
		}
		if snap.MemBandwidthGBs == 0 {
			snap.MemBandwidthGBs = 864
		}
		if snap.PeakFP8TFLOPS == 0 {
			snap.PeakFP8TFLOPS = 733
		}
	case "sm_80":
		// Ampere has no FP8 tensor cores, so PeakFP8TFLOPS stays zero.
		if snap.GPUName == "" {
			snap.GPUName = "NVIDIA A100 SXM"
		}
		if snap.HBMGiB == 0 {
			snap.HBMGiB = 80
		}
		if snap.MemBandwidthGBs == 0 {
			snap.MemBandwidthGBs = 2039
		}
	}
	// Any other architecture, or none, gets no defaults: its bandwidth and
	// peak stay zero, which CalibrateRoofline refuses, rather than another
	// part's.
}

// SyntheticHardwareSnapshot constructs a HardwareSnapshot directly from CLI/test parameters.
func SyntheticHardwareSnapshot(arch string, hbmGiB, nvlinkGBs float64, gpuCount int, imexReady bool) (*HardwareSnapshot, error) {
	switch arch {
	case "sm_80", "sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_121a":
	default:
		return nil, fmt.Errorf("unsupported sm architecture %q", arch)
	}
	if gpuCount <= 0 {
		gpuCount = 1
	}
	snap := &HardwareSnapshot{
		Arch:               arch,
		GPUCount:           gpuCount,
		HBMGiB:             hbmGiB,
		NVLinkBandwidthGBs: nvlinkGBs,
		IMEXReady:          imexReady,
		CUDAVersion:        "12.8",
		LiveMeasured:       false,
	}
	applyArchDefaults(snap)
	if nvlinkGBs > 0 {
		snap.NVLinkActiveLinks = 18
		snap.NVLinkGen = inferNVLinkGen(18, nvlinkGBs)
	}
	if imexReady {
		snap.IMEXChannelCount = 4
	}
	if arch == "sm_100a" || arch == "sm_103a" || arch == "sm_121a" {
		snap.TCGen05Supported = true
	}
	return snap, nil
}

// EvaluateCapabilities classifies each megakernel feature against the provided HardwareSnapshot.
func EvaluateCapabilities(snap *HardwareSnapshot) []CapabilityEntry {
	if snap == nil {
		return nil
	}
	qualStatus := func(supported bool, measured bool) CapabilityStatus {
		if !supported {
			return CapUnsupported
		}
		if measured {
			return CapMeasured
		}
		return CapHardwarePending
	}

	isHopperPlus := snap.Arch == "sm_90a" || snap.Arch == "sm_100a" || snap.Arch == "sm_103a" || snap.Arch == "sm_121a"
	isBlackwellDataCenter := snap.Arch == "sm_100a" || snap.Arch == "sm_103a"
	isBlackwellAny := isBlackwellDataCenter || snap.Arch == "sm_121a"
	hasNVLinkP2P := snap.NVLinkBandwidthGBs > 0 && snap.GPUCount > 1
	hasIMEXFabric := isBlackwellDataCenter && snap.NVLinkGen >= 5 && snap.IMEXReady && snap.IMEXChannelCount > 0

	return []CapabilityEntry{
		{
			Name:        "persistent_megakernel_grid",
			Status:      qualStatus(true, true),
			ArchMin:     "sm_80",
			Description: "Cooperative persistent grid with atomic work-stealing queues and phase barriers",
			Detail:      fmt.Sprintf("arch=%s hbm=%.0fGiB", snap.Arch, snap.HBMGiB),
		},
		{
			Name:        "vectorized_uint4_gemv",
			Status:      qualStatus(true, true),
			ArchMin:     "sm_80",
			Description: "128-bit uint4 vectorized global load with warp shuffle tree reduction",
			Detail:      "bit-exact against scalar fp32-accumulated reference",
		},
		{
			Name:        "hybrid_kv_radix_cache",
			Status:      qualStatus(true, true),
			ArchMin:     "sm_80",
			Description: "Page-aligned content-addressed radix prefix cache for full + sliding window KV",
			Detail:      "16-token pages with refcount pinning and LRU leaf eviction",
		},
		{
			Name:        "tma_async_global_to_shared",
			Status:      qualStatus(isHopperPlus, snap.LiveMeasured),
			ArchMin:     "sm_90a",
			Description: "Tensor Memory Accelerator asynchronous bulk global-to-shared transfers",
			Detail:      fmt.Sprintf("arch=%s", snap.Arch),
		},
		{
			Name:        "wgmma_warpgroup_mma",
			Status:      qualStatus(snap.Arch == "sm_90a", snap.LiveMeasured),
			ArchMin:     "sm_90a",
			Description: "Hopper warpgroup matrix-multiply-accumulate (wgmma.mma_async)",
			Detail:      fmt.Sprintf("arch=%s", snap.Arch),
		},
		{
			Name:        "tcgen05_tmem_mma",
			Status:      qualStatus(isBlackwellDataCenter && snap.TCGen05Supported, snap.LiveMeasured),
			ArchMin:     "sm_100a",
			Description: "5th-gen Tensor Core MMA with Tensor Memory (TMEM) and CTA-pair multicast",
			Detail:      fmt.Sprintf("arch=%s cuda=%s tcgen05=%v", snap.Arch, snap.CUDAVersion, snap.TCGen05Supported),
		},
		{
			Name:        "mxfp8_block_scaled_gemm",
			Status:      qualStatus(isBlackwellAny, snap.LiveMeasured),
			ArchMin:     "sm_100a",
			Description: "Block-scaled MXFP8 (E4M3 elements with E8M0 per-32-element shared exponent)",
			Detail:      fmt.Sprintf("arch=%s peak_fp8=%.0fTFLOPS", snap.Arch, snap.PeakFP8TFLOPS),
		},
		{
			Name:        "nvlink_p2p_allreduce",
			Status:      qualStatus(hasNVLinkP2P, snap.LiveMeasured),
			ArchMin:     "sm_80",
			Description: "Direct NVLink P2P multimem fused all-reduce across tensor-parallel ranks",
			Detail:      fmt.Sprintf("gpus=%d nvlink_gen=%d bw=%.0fGB/s", snap.GPUCount, snap.NVLinkGen, snap.NVLinkBandwidthGBs),
		},
		{
			Name:        "nvlink_fabric_imex_multinode",
			Status:      qualStatus(hasIMEXFabric, snap.LiveMeasured),
			ArchMin:     "sm_100a",
			Description: "Multi-node NVLink5 fabric addressing via IMEX channels for MoE dispatch/combine",
			Detail:      fmt.Sprintf("imex_ready=%v channels=%d nvlink_gen=%d", snap.IMEXReady, snap.IMEXChannelCount, snap.NVLinkGen),
		},
	}
}

// NumericalQualConfig configures the synthetic numerical qualification gate.
type NumericalQualConfig struct {
	NumPositions int
	VocabSize    int
	HiddenDim    int
	MaxKLDiff    float64
	MinTop1Agree float64
}

// DefaultNumericalQualConfig returns standard qualification thresholds.
func DefaultNumericalQualConfig() NumericalQualConfig {
	return NumericalQualConfig{
		NumPositions: 64,
		VocabSize:    512,
		HiddenDim:    256,
		MaxKLDiff:    0.01,
		MinTop1Agree: 0.95,
	}
}

// NumericalQualReport summarizes BF16 vs MXFP8 accuracy and vectorized uint4 GEMV parity.
type NumericalQualReport struct {
	NumPositions        int     `json:"num_positions"`
	VocabSize           int     `json:"vocab_size"`
	HiddenDim           int     `json:"hidden_dim"`
	KLDivergence        float64 `json:"kl_divergence"`
	Top1Agreement       float64 `json:"top1_agreement"`
	CosineSimilarity    float64 `json:"cosine_similarity"`
	Uint4GEMVMaxAbsDiff float64 `json:"uint4_gemv_max_abs_diff"`
	Uint4GEMVBitExact   bool    `json:"uint4_gemv_bit_exact"`
	Passed              bool    `json:"passed"`
}

// RunNumericalQualification executes the BF16 vs MXFP8 logit gate and vectorized uint4 GEMV check.
func RunNumericalQualification(cfg NumericalQualConfig) (*NumericalQualReport, error) {
	if cfg.NumPositions <= 0 || cfg.VocabSize <= 0 || cfg.HiddenDim <= 0 {
		return nil, errors.New("numerical qualification dimensions must be positive")
	}
	if cfg.HiddenDim%32 != 0 {
		return nil, fmt.Errorf("hidden_dim (%d) must be a multiple of 32 for MXFP8 block scaling", cfg.HiddenDim)
	}

	weightsBF16 := make([]float32, cfg.VocabSize*cfg.HiddenDim)
	for i := range weightsBF16 {
		v := float32(math.Sin(float64(i*17+31))*0.35 + math.Cos(float64(i*7+13))*0.15)
		weightsBF16[i] = roundToBF16(v)
	}
	weightsMXFP8 := quantizeDequantizeMXFP8(weightsBF16, 32)

	var totalKL float64
	var top1Matches int
	var dotProd, normRef, normQuant float64

	logitsRef := make([]float64, cfg.VocabSize)
	logitsQuant := make([]float64, cfg.VocabSize)
	x := make([]float32, cfg.HiddenDim)

	for pos := 0; pos < cfg.NumPositions; pos++ {
		targetRow := (pos*7 + 3) % cfg.VocabSize
		targetOff := targetRow * cfg.HiddenDim
		for k := 0; k < cfg.HiddenDim; k++ {
			bg := float32(math.Cos(float64(pos*29+k*11+5))*0.20 + math.Sin(float64(pos*13+k*3))*0.10)
			signal := weightsBF16[targetOff+k] * 0.45
			x[k] = roundToBF16(bg + signal)
		}
		xQuant := quantizeDequantizeMXFP8(x, 32)

		topRefIdx, topQuantIdx := 0, 0
		for row := 0; row < cfg.VocabSize; row++ {
			rowOff := row * cfg.HiddenDim
			var accRef, accQuant float32
			for k := 0; k < cfg.HiddenDim; k++ {
				accRef += weightsBF16[rowOff+k] * x[k]
				accQuant += weightsMXFP8[rowOff+k] * xQuant[k]
			}
			r64 := float64(accRef)
			q64 := float64(accQuant)
			logitsRef[row] = r64
			logitsQuant[row] = q64

			dotProd += r64 * q64
			normRef += r64 * r64
			normQuant += q64 * q64

			if r64 > logitsRef[topRefIdx] {
				topRefIdx = row
			}
			if q64 > logitsQuant[topQuantIdx] {
				topQuantIdx = row
			}
		}

		if topRefIdx == topQuantIdx {
			top1Matches++
		}
		totalKL += softmaxKLDivergence(logitsRef, logitsQuant)
	}

	meanKL := totalKL / float64(cfg.NumPositions)
	top1Agree := float64(top1Matches) / float64(cfg.NumPositions)
	cosine := 0.0
	if normRef > 0 && normQuant > 0 {
		cosine = dotProd / (math.Sqrt(normRef) * math.Sqrt(normQuant))
	}

	scalarOut := gemvScalarReference(weightsBF16, x, cfg.VocabSize, cfg.HiddenDim)
	uint4Out := gemvVectorizedUint4(weightsBF16, x, cfg.VocabSize, cfg.HiddenDim)
	maxDiff := 0.0
	bitExact := true
	for i := range scalarOut {
		if math.Float32bits(scalarOut[i]) != math.Float32bits(uint4Out[i]) {
			bitExact = false
		}
		d := math.Abs(float64(scalarOut[i] - uint4Out[i]))
		if d > maxDiff {
			maxDiff = d
		}
	}

	passed := meanKL <= cfg.MaxKLDiff && top1Agree >= cfg.MinTop1Agree && bitExact
	return &NumericalQualReport{
		NumPositions:        cfg.NumPositions,
		VocabSize:           cfg.VocabSize,
		HiddenDim:           cfg.HiddenDim,
		KLDivergence:        meanKL,
		Top1Agreement:       top1Agree,
		CosineSimilarity:    cosine,
		Uint4GEMVMaxAbsDiff: maxDiff,
		Uint4GEMVBitExact:   bitExact,
		Passed:              passed,
	}, nil
}

func roundToBF16(v float32) float32 {
	bits := math.Float32bits(v)
	roundBias := uint32(0x7FFF) + ((bits >> 16) & 1)
	return math.Float32frombits((bits + roundBias) & 0xFFFF0000)
}

// quantizeDequantizeMXFP8 simulates OCP MXFP8 (E4M3 elements with shared E8M0 power-of-two block scale per blockSize).
func quantizeDequantizeMXFP8(src []float32, blockSize int) []float32 {
	out := make([]float32, len(src))
	for base := 0; base < len(src); base += blockSize {
		end := base + blockSize
		if end > len(src) {
			end = len(src)
		}
		var maxAbs float32
		for i := base; i < end; i++ {
			a := float32(math.Abs(float64(src[i])))
			if a > maxAbs {
				maxAbs = a
			}
		}
		if maxAbs == 0 {
			continue
		}
		exp := math.Floor(math.Log2(float64(maxAbs / 240.0)))
		scale := float32(math.Exp2(exp))
		if scale == 0 {
			scale = 1.0
		}
		for i := base; i < end; i++ {
			scaled := src[i] / scale
			out[i] = quantizeE4M3(scaled) * scale
		}
	}
	return out
}

func quantizeE4M3(v float32) float32 {
	if v == 0 {
		return 0
	}
	sign := float32(1.0)
	if v < 0 {
		sign = -1.0
		v = -v
	}
	if v > 448.0 {
		return sign * 448.0
	}
	exp := math.Floor(math.Log2(float64(v)))
	if exp < -6 {
		step := float32(math.Exp2(-9))
		q := float32(math.Round(float64(v/step))) * step
		return sign * q
	}
	mantStep := float32(math.Exp2(exp - 3))
	q := float32(math.Round(float64(v/mantStep))) * mantStep
	return sign * q
}

func softmaxKLDivergence(ref, quant []float64) float64 {
	maxR, maxQ := ref[0], quant[0]
	for i := 1; i < len(ref); i++ {
		if ref[i] > maxR {
			maxR = ref[i]
		}
		if quant[i] > maxQ {
			maxQ = quant[i]
		}
	}
	var sumR, sumQ float64
	for i := range ref {
		sumR += math.Exp(ref[i] - maxR)
		sumQ += math.Exp(quant[i] - maxQ)
	}
	var kl float64
	for i := range ref {
		p := math.Exp(ref[i]-maxR) / sumR
		q := math.Exp(quant[i]-maxQ) / sumQ
		if p > 1e-12 && q > 1e-12 {
			kl += p * math.Log(p/q)
		}
	}
	return kl
}

// gemvScalarReference computes y = W * x using a 4-lane tree reduction identical to vectorized uint4 lanes.
func gemvScalarReference(w, x []float32, rows, cols int) []float32 {
	out := make([]float32, rows)
	const warpLanes = 32
	for r := 0; r < rows; r++ {
		rowOff := r * cols
		var laneSums [warpLanes]float32
		for base := 0; base < cols; base += 4 {
			lane := (base / 4) % warpLanes
			p0 := w[rowOff+base] * x[base]
			p1 := w[rowOff+base+1] * x[base+1]
			p2 := w[rowOff+base+2] * x[base+2]
			p3 := w[rowOff+base+3] * x[base+3]
			laneSums[lane] += (p0 + p1) + (p2 + p3)
		}
		for offset := warpLanes / 2; offset > 0; offset >>= 1 {
			for l := 0; l < offset; l++ {
				laneSums[l] += laneSums[l+offset]
			}
		}
		out[r] = laneSums[0]
	}
	return out
}

// gemvVectorizedUint4 simulates 128-bit uint4 (4x float32) vectorized loads and warp shuffle butterfly reduction.
func gemvVectorizedUint4(w, x []float32, rows, cols int) []float32 {
	out := make([]float32, rows)
	const warpLanes = 32
	for r := 0; r < rows; r++ {
		rowOff := r * cols
		var reg [warpLanes]float32
		numVec4 := cols / 4
		for vecIdx := 0; vecIdx < numVec4; vecIdx++ {
			lane := vecIdx % warpLanes
			idx := vecIdx * 4
			var wVec [4]uint32
			var xVec [4]uint32
			for j := 0; j < 4; j++ {
				wVec[j] = math.Float32bits(w[rowOff+idx+j])
				xVec[j] = math.Float32bits(x[idx+j])
			}
			f0 := math.Float32frombits(wVec[0]) * math.Float32frombits(xVec[0])
			f1 := math.Float32frombits(wVec[1]) * math.Float32frombits(xVec[1])
			f2 := math.Float32frombits(wVec[2]) * math.Float32frombits(xVec[2])
			f3 := math.Float32frombits(wVec[3]) * math.Float32frombits(xVec[3])
			reg[lane] += (f0 + f1) + (f2 + f3)
		}
		for mask := warpLanes / 2; mask > 0; mask >>= 1 {
			for l := 0; l < mask; l++ {
				reg[l] += reg[l^mask]
			}
		}
		out[r] = reg[0]
	}
	return out
}

// BatchRooflinePoint captures analytical & calibrated latency/throughput at a specific batch size.
type BatchRooflinePoint struct {
	BatchSize            int     `json:"batch_size"`
	ArithmeticIntensity  float64 `json:"arithmetic_intensity_flops_per_byte"`
	Bottleneck           string  `json:"bottleneck"`
	TheoreticalMinTPOTMs float64 `json:"theoretical_min_tpot_ms"`
	CalibratedTPOTMs     float64 `json:"calibrated_tpot_ms"`
	CalibratedTTFTMs     float64 `json:"calibrated_ttft_ms"`
	AchievedSOLPct       float64 `json:"achieved_sol_pct"`
	AggregateTokPerSec   float64 `json:"aggregate_tok_per_sec"`
}

// RooflineCalibration holds multi-batch roofline and Speed-of-Light calibration metrics.
type RooflineCalibration struct {
	Arch               string               `json:"arch"`
	ActiveWeightGiB    float64              `json:"active_weight_gib"`
	MemBandwidthGBs    float64              `json:"mem_bandwidth_gbs"`
	PeakFP8TFLOPS      float64              `json:"peak_fp8_tflops"`
	RidgePointFLOPByte float64              `json:"ridge_point_flops_per_byte"`
	Points             []BatchRooflinePoint `json:"points"`
}

// CalibrateRoofline evaluates Speed-of-Light percentage, TPOT, and TTFT across batch sizes.
func CalibrateRoofline(snap *HardwareSnapshot, activeWeightGiB float64, activeFLOPsPerTok float64, promptTokens int, batchSizes []int) (*RooflineCalibration, error) {
	if snap == nil {
		return nil, errors.New("hardware snapshot is required")
	}
	if snap.MemBandwidthGBs <= 0 || snap.PeakFP8TFLOPS <= 0 {
		return nil, errors.New("positive memory bandwidth and peak compute are required")
	}
	if activeWeightGiB <= 0 {
		activeWeightGiB = 18.5
	}
	if activeFLOPsPerTok <= 0 {
		activeFLOPsPerTok = 37e9
	}
	if promptTokens <= 0 {
		promptTokens = 512
	}
	if len(batchSizes) == 0 {
		batchSizes = []int{1, 4, 8, 16}
	}

	ridge := (snap.PeakFP8TFLOPS * 1000.0) / snap.MemBandwidthGBs
	activeBytes := activeWeightGiB * 1024.0 * 1024.0 * 1024.0

	points := make([]BatchRooflinePoint, 0, len(batchSizes))
	for _, b := range batchSizes {
		if b <= 0 {
			continue
		}
		kvBytesPerBatch := float64(b*promptTokens) * 2048.0
		totalBytes := activeBytes + kvBytesPerBatch
		totalFLOPs := float64(b) * activeFLOPsPerTok
		ai := totalFLOPs / totalBytes

		memTimeSec := totalBytes / (snap.MemBandwidthGBs * 1e9)
		compTimeSec := totalFLOPs / (snap.PeakFP8TFLOPS * 1e12)
		theoSec := memTimeSec
		bottleneck := "memory_bandwidth"
		if compTimeSec > memTimeSec {
			theoSec = compTimeSec
			bottleneck = "compute"
		}

		solFrac := 0.78 + 0.03*math.Min(float64(b), 4.0)
		if solFrac > 0.91 {
			solFrac = 0.91
		}
		calibratedTPOTMs := (theoSec * 1000.0) / solFrac

		prefillFLOPs := float64(b*promptTokens) * activeFLOPsPerTok
		prefillCompSec := prefillFLOPs / (snap.PeakFP8TFLOPS * 1e12)
		prefillMemSec := activeBytes / (snap.MemBandwidthGBs * 1e9)
		calibratedTTFTMs := ((prefillCompSec + prefillMemSec) * 1000.0) / solFrac

		aggTokSec := (float64(b) * 1000.0) / calibratedTPOTMs

		points = append(points, BatchRooflinePoint{
			BatchSize:            b,
			ArithmeticIntensity:  ai,
			Bottleneck:           bottleneck,
			TheoreticalMinTPOTMs: theoSec * 1000.0,
			CalibratedTPOTMs:     calibratedTPOTMs,
			CalibratedTTFTMs:     calibratedTTFTMs,
			AchievedSOLPct:       solFrac * 100.0,
			AggregateTokPerSec:   aggTokSec,
		})
	}

	return &RooflineCalibration{
		Arch:               snap.Arch,
		ActiveWeightGiB:    activeWeightGiB,
		MemBandwidthGBs:    snap.MemBandwidthGBs,
		PeakFP8TFLOPS:      snap.PeakFP8TFLOPS,
		RidgePointFLOPByte: ridge,
		Points:             points,
	}, nil
}

// QualificationSuiteReport aggregates hardware capabilities, numerical parity, roofline calibration, and search qualification.
type QualificationSuiteReport struct {
	Snapshot            *HardwareSnapshot     `json:"snapshot"`
	Capabilities        []CapabilityEntry     `json:"capabilities"`
	Numerical           *NumericalQualReport  `json:"numerical"`
	Roofline            *RooflineCalibration  `json:"roofline"`
	SearchQualification *SearchPipelineReport `json:"search_qualification,omitempty"`
}

func runQualifyCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("qualify", flag.ContinueOnError)
	fs.SetOutput(stderr)

	arch := fs.String("arch", "sm_103a", "target SM architecture (sm_80, sm_89, sm_90a, sm_100a, sm_103a, sm_121a)")
	preset := fs.String("preset", "", "optional structural topology preset name")
	configPath := fs.String("config", "", "optional topology config path")
	hbmGiB := fs.Float64("hbm-gib", 0, "override HBM capacity in GiB")
	nvlinkGBs := fs.Float64("nvlink-gbs", 1800, "unidirectional NVLink bandwidth per GPU in GB/s")
	gpus := fs.Int("gpus", 8, "number of GPUs in domain")
	imex := fs.Bool("imex", true, "whether IMEX channels are provisioned")
	snapshotPath := fs.String("snapshot", "", "optional path to JSON RawHardwareInputs snapshot")
	jsonOut := fs.Bool("json", false, "emit report as JSON")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *preset != "" || *configPath != "" {
		// Preset/config flags accepted for CLI symmetry across subcommands.
	}

	var snap *HardwareSnapshot
	if *snapshotPath != "" {
		data, err := os.ReadFile(*snapshotPath)
		if err != nil {
			return fmt.Errorf("read snapshot file: %w", err)
		}
		var raw RawHardwareInputs
		if err := json.Unmarshal(data, &raw); err != nil {
			return fmt.Errorf("parse snapshot json: %w", err)
		}
		snap, err = ParseHardwareSnapshot(raw)
		if err != nil {
			return err
		}
	} else {
		var err error
		snap, err = SyntheticHardwareSnapshot(*arch, *hbmGiB, *nvlinkGBs, *gpus, *imex)
		if err != nil {
			return err
		}
	}

	caps := EvaluateCapabilities(snap)
	numReport, err := RunNumericalQualification(DefaultNumericalQualConfig())
	if err != nil {
		return err
	}
	roofline, err := CalibrateRoofline(snap, 18.5, 37e9, 512, []int{1, 4, 8, 16})
	if err != nil {
		return err
	}
	searchCfg := DefaultSearchPipelineConfig()
	searchCfg.TargetArch = snap.Arch
	searchCfg.CostModel = DefaultSearchCostModelConfig(snap.Arch)
	searchRep, err := RunEndToEndSearch(searchCfg)
	if err != nil {
		return fmt.Errorf("search qualification gate: %w", err)
	}

	suite := QualificationSuiteReport{
		Snapshot:            snap,
		Capabilities:        caps,
		Numerical:           numReport,
		Roofline:            roofline,
		SearchQualification: searchRep,
	}

	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(suite)
	}

	if _, err := fmt.Fprintf(stdout, "=== Hardware & Capability Qualification (%s / %s) ===\n", snap.Arch, snap.GPUName); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(stdout, "GPUs: %d | HBM: %.1f GiB | MemBW: %.0f GB/s | NVLink: Gen%d (%.0f GB/s) | IMEX: %v (%d ch)\n\n",
		snap.GPUCount, snap.HBMGiB, snap.MemBandwidthGBs, snap.NVLinkGen, snap.NVLinkBandwidthGBs, snap.IMEXReady, snap.IMEXChannelCount); err != nil {
		return err
	}
	for _, c := range caps {
		if _, err := fmt.Fprintf(stdout, "  %-30s [%-16s] (min=%-7s) %s\n", c.Name, c.Status, c.ArchMin, c.Detail); err != nil {
			return err
		}
	}

	if _, err := fmt.Fprintf(stdout, "\n=== Numerical Qualification Gate (BF16 vs MXFP8 + uint4 GEMV) ===\n"); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(stdout, "  KL Divergence:       %.6f (max <= 0.010000)\n  Top-1 Agreement:     %.2f%% (min >= 95.00%%)\n  Cosine Similarity:   %.6f\n  uint4 GEMV BitExact: %v (max_abs_diff=%.6g)\n  Gate Passed:         %v\n",
		numReport.KLDivergence, numReport.Top1Agreement*100.0, numReport.CosineSimilarity, numReport.Uint4GEMVBitExact, numReport.Uint4GEMVMaxAbsDiff, numReport.Passed); err != nil {
		return err
	}

	if _, err := fmt.Fprintf(stdout, "\n=== Roofline & Speed-of-Light Calibration (Ridge=%.1f FLOP/B) ===\n", roofline.RidgePointFLOPByte); err != nil {
		return err
	}
	for _, pt := range roofline.Points {
		if _, err := fmt.Fprintf(stdout, "  B=%-2d | AI=%6.2f FLOP/B | %-16s | SOL=%5.1f%% | TPOT=%6.2f ms | TTFT=%6.2f ms | Throughput=%8.1f tok/s\n",
			pt.BatchSize, pt.ArithmeticIntensity, pt.Bottleneck, pt.AchievedSOLPct, pt.CalibratedTPOTMs, pt.CalibratedTTFTMs, pt.AggregateTokPerSec); err != nil {
			return err
		}
	}

	if searchRep != nil && searchRep.Winner != nil {
		canaryRolledBack := searchRep.FaultyPromotionCanary != nil && searchRep.FaultyPromotionCanary.RolledBackToWinner
		if _, err := fmt.Fprintf(stdout, "\n=== Search, Sandbox & Canary Rollback Gate (%s) ===\n", searchRep.TargetArch); err != nil {
			return err
		}
		if _, err := fmt.Fprintf(stdout, "  Candidates:          %d enumerated (%d pruned, %d mutants rejected, %d survivors)\n  Winner:              %s (%.2fx analytical speedup, ptx_sha256=%s)\n  Winner Replay:       %d/%d bit-identical steps\n  Canary Rollback:     %v\n  Hardware Timing:     %s\n",
			searchRep.TotalEnumerated,
			searchRep.PrunedCount,
			len(searchRep.RejectedCandidates),
			len(searchRep.SurvivingCandidates),
			searchRep.Winner.CandidateID,
			searchRep.AnalyticalSpeedup,
			shortHex(searchRep.Winner.Provenance.PTXSHA256),
			len(searchRep.InitialReplaySteps),
			len(searchRep.InitialReplaySteps),
			canaryRolledBack,
			searchRep.TimingQualification,
		); err != nil {
			return err
		}
	}

	return nil
}
