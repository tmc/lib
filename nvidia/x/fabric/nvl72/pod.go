package nvl72

import (
	"fmt"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// GB200 and GB300 NVL72 pod generation names and the per-GPU figures that
// differ between them. Sources, accessed 2026-11-15:
//
//	[gb200] www.nvidia.com/en-us/data-center/gb200-nvl72/
//	[gb300] www.nvidia.com/en-us/data-center/gb300-nvl72/
//
// The per-GPU figures shared by both racks are in wide_ep.go. A figure
// marked derived is arithmetic on the quoted text; a figure no source
// states is absent, and the planners that need it decline.
const (
	// GenGB200 selects the GB200 NVL72 rack generation.
	GenGB200 = "GB200"

	// GenGB300 selects the GB300 NVL72 (Blackwell Ultra) rack generation.
	GenGB300 = "GB300"

	// GB200HBM3eCapGB and GB300HBM3eCapGB are the HBM3e capacity per GPU,
	// in GB. Derived: [gb200] gives the superchip "372 GB HBM3E" for "2
	// Blackwell GPU"; [gb300] gives the 72-GPU rack "GPU Memory | Bandwidth
	// 20 TB", a rounded figure, so 20000/72 rounded down. Measure: the
	// driver's total device memory, cudaMemGetInfo.
	GB200HBM3eCapGB = 186
	GB300HBM3eCapGB = 277

	// ConnectX8NICGbps is GB300's scale-out network bandwidth per GPU.
	// [gb300]: "800 gigabits per second (Gb/s) of network connectivity for
	// each GPU". No source here gives GB200's. Measure: ib_write_bw from
	// one GPU's NIC, or NCCL all-reduce bus bandwidth across two racks,
	// nccl-tests.
	ConnectX8NICGbps = 800.0
	// ConnectX8GBps is ConnectX8NICGbps in GB/s (derived: 800 / 8). The
	// source gives no direction.
	ConnectX8GBps = 100.0

	// GB200TensorTFLOPS and GB300TensorTFLOPS are the per-GPU dense
	// FP16/BF16 tensor-core peaks in TFLOPS. Derived: [gb200] gives the
	// superchip 10 PFLOPS sparse, "Dense is one-half sparse spec shown", for
	// two GPUs; [gb300] gives the 72-GPU rack "360 PFLOPS", noting "All
	// Tensor Core specifications are with sparsity unless otherwise noted".
	// Measure: a large dense BF16 GEMM, cuBLAS.
	GB200TensorTFLOPS = NVL72BlackwellTensorTFLOPS
	GB300TensorTFLOPS = 2500.0
)

// PodSpec describes the 4-tier memory and fabric hierarchy of a GB200,
// GB300 or Vera Rubin NVL72 rack inside a multi-rack pod:
//
//   - Tier 1: Local HBM (HBM3e at 8 TB/s; 186 GB per GPU on GB200, 277 GB
//     on GB300; HBM4 at 19.2 TB/s and 288 GB on Vera Rubin)
//   - Tier 2: Intra-Rack 72-GPU NVLink (NVLink 5 at 1.8 TB/s per GPU;
//     NVLink 6 at 3 TB/s on Vera Rubin)
//   - Tier 3: Intra-Tray CPU LPDDR5X over NVLink-C2C (the superchip's 900
//     GB/s; 1.8 TB/s on Vera Rubin)
//   - Tier 4: Inter-Rack Scale-Out RDMA (unknown on GB200; 100 GB/s on
//     GB300; 225 GB/s each way on Vera Rubin)
//
// A zero field is a figure no cited source states.
type PodSpec struct {
	Generation        string
	Rack              Topology // trays and GPUs of one rack
	HBMCapacityGB     int
	RackHBMCapacityTB float64
	Tier1HBMGBps      float64
	Tier2NVLinkGBps   float64
	Tier3C2CGBps      float64
	Tier4ScaleOutNIC  string
	Tier4ScaleOutGbps float64
	Tier4ScaleOutGBps float64
	TensorTFLOPS      float64
	FP4DensePFLOPS    float64 // per-GPU dense FP4 peak

	// Conflicts maps a field whose sources disagree to the disagreement,
	// as "... priced at [vr] 3000; [rubinarch] (2026-07-21) states 3600".
	// A result priced from that field repeats it.
	Conflicts map[string]string
}

// conflicts returns spec's conflicts for fields, in order.
func (spec PodSpec) conflicts(fields ...string) []string {
	var out []string
	for _, f := range fields {
		if c := spec.Conflicts[f]; c != "" {
			out = append(out, f+": "+c)
		}
	}
	return out
}

// LookupPodSpec returns the 4-tier hardware specification for gen ("GB200",
// "GB300" or "VeraRubinNVL72", case-insensitive).
func LookupPodSpec(gen string) (PodSpec, error) {
	switch strings.ToUpper(strings.TrimSpace(gen)) {
	case GenGB200:
		hbm, nvlink, err := datasheetGBps("GB200")
		if err != nil {
			return PodSpec{}, err
		}
		return PodSpec{
			Generation:        GenGB200,
			Rack:              GB200NVL72,
			HBMCapacityGB:     GB200HBM3eCapGB,
			RackHBMCapacityTB: float64(NVL72MaxRanks*GB200HBM3eCapGB) / 1000.0,
			Tier1HBMGBps:      hbm,
			Tier2NVLinkGBps:   nvlink,
			Tier3C2CGBps:      NVL72GraceC2CGBps,
			Tier4ScaleOutNIC:  "ConnectX-7",
			TensorTFLOPS:      GB200TensorTFLOPS,
		}, nil
	case GenGB300:
		hbm, nvlink, err := datasheetGBps("GB300")
		if err != nil {
			return PodSpec{}, err
		}
		return PodSpec{
			Generation:        GenGB300,
			Rack:              GB300NVL72,
			HBMCapacityGB:     GB300HBM3eCapGB,
			RackHBMCapacityTB: 20,
			Tier1HBMGBps:      hbm,
			Tier2NVLinkGBps:   nvlink,
			Tier3C2CGBps:      NVL72GraceC2CGBps,
			Tier4ScaleOutNIC:  "ConnectX-8",
			Tier4ScaleOutGbps: ConnectX8NICGbps,
			Tier4ScaleOutGBps: ConnectX8GBps,
			TensorTFLOPS:      GB300TensorTFLOPS,
		}, nil
	case strings.ToUpper(GenVeraRubinNVL72):
		hbm, nvlink, err := datasheetGBps("Rubin")
		if err != nil {
			return PodSpec{}, err
		}
		return PodSpec{
			Generation:        GenVeraRubinNVL72,
			Rack:              VeraRubinNVL72,
			HBMCapacityGB:     VeraRubinHBM4CapGB,
			RackHBMCapacityTB: VeraRubinRackHBM4TB,
			Tier1HBMGBps:      hbm,
			Tier2NVLinkGBps:   nvlink,
			Tier3C2CGBps:      VeraRubinC2CGBps,
			Tier4ScaleOutNIC:  "ConnectX-9",
			Tier4ScaleOutGbps: VeraRubinScaleOutGbps,
			Tier4ScaleOutGBps: VeraRubinScaleOutGBps,
			TensorTFLOPS:      VeraRubinTensorTFLOPS,
			FP4DensePFLOPS:    VeraRubinFP4DensePFLOPS,
			Conflicts: map[string]string{
				"Tier1HBMGBps":      devicetable.Conflict("Rubin", "MemoryGBps"),
				"Tier2NVLinkGBps":   devicetable.Conflict("Rubin", "NVLinkGBps"),
				"Tier4ScaleOutGBps": veraRubinScaleOutConflict(),
			},
		}, nil
	default:
		return PodSpec{}, fmt.Errorf("nvl72: unsupported pod generation %q (want %q, %q or %q)", gen, GenGB200, GenGB300, GenVeraRubinNVL72)
	}
}

// datasheetGBps returns cudadevicetable's per-GPU memory and NVLink
// bandwidths for product, in GB/s, or an error if either is unknown.
func datasheetGBps(product string) (memory, nvlink float64, err error) {
	p, err := devicetable.LookupProfile(product)
	if err != nil {
		return 0, 0, fmt.Errorf("nvl72: %w", err)
	}
	if !p.MemoryGBps.Known() || !p.NVLinkGBps.Known() {
		return 0, 0, fmt.Errorf("nvl72: cudadevicetable does not know %s's memory or NVLink bandwidth", product)
	}
	return float64(p.MemoryGBps.Value), float64(p.NVLinkGBps.Value), nil
}

// PodEPEstimate models hierarchical Two-Stage All-to-All Wide-EP traffic,
// rack-deduped RDMA routing, 4-tier memory/fabric residency, and Two-Batch
// Overlap (TBO) across numRacks * 72 GPUs (e.g., 2 racks = 144 GPUs, 4 racks =
// 288 GPUs, 8 racks = 576 GPUs).
type PodEPEstimate struct {
	// Conflicts lists the bandwidths this estimate used whose sources
	// disagree (see [PodSpec.Conflicts]).
	Conflicts []string

	Generation    string
	NumRacks      int
	TotalGPUs     int
	TokensPerGPU  int
	HiddenSize    int
	TopK          int
	TotalExperts  int
	ExpertsPerGPU int
	Spec          PodSpec

	// 4-Tier capacity and per-GPU bandwidths.
	HBMCapacityPerGPUGB int
	PodHBMCapacityTB    float64
	Tier1HBMGBps        float64
	Tier2NVLinkGBps     float64
	Tier3C2CGBps        float64
	Tier4RDMAGBps       float64

	// Per-token routing fan-out across racks.
	ExpectedRemoteRoutesPerToken float64 // Flat remote-rack routes per token: K * (numRacks - 1) / numRacks
	ExpectedUniqueRemoteRacks    float64 // Rack-deduped remote racks per token: (R - 1) * (1 - ((R - 1) / R)^K)
	RackDedupSavingsRatio        float64 // Fraction of inter-rack RDMA bytes saved by rack-deduped Stage 1 dispatch

	// Per-GPU traffic in bytes across the 4-tier hierarchy.
	FlatInterRackDispatchBytes         uint64 // Non-hierarchical outbound Tier 4 RDMA dispatch bytes per GPU
	HierarchicalInterRackDispatchBytes uint64 // Stage 1 rack-deduped outbound Tier 4 RDMA dispatch bytes per GPU
	Stage2IntraRackNVLinkDispatchBytes uint64 // Stage 2 intra-rack Tier 2 NVLink 5 fan-out bytes per GPU
	Stage1IntraRackNVLinkCombineBytes  uint64 // Stage 1 intra-rack Tier 2 NVLink 5 partial-sum combine bytes per GPU
	HierarchicalInterRackCombineBytes  uint64 // Stage 2 rack-deduped inbound Tier 4 RDMA combine bytes per GPU
	LocalHBMBytes                      uint64 // Tier 1 HBM3e expert MLP + RMSNorm bytes per GPU

	// Stage latencies in nanoseconds.
	FlatDispatchNs            float64 // Non-deduped Tier 4 RDMA + Tier 2 NVLink dispatch latency
	Stage1InterRackDispatchNs float64 // Hierarchical Stage 1 Tier 4 RDMA dispatch latency (ConnectX-7/8)
	Stage2IntraRackDispatchNs float64 // Hierarchical Stage 2 Tier 2 NVLink 5 fan-out + multicast barrier latency
	HierarchicalDispatchNs    float64 // Stage1InterRackDispatchNs + Stage2IntraRackDispatchNs
	ExpertComputeNs           float64 // Local Tier 1 HBM3e / Tensor Core expert MLP latency
	Stage1IntraRackCombineNs  float64 // Hierarchical Stage 1 Tier 2 NVLink 5 partial reduction latency
	Stage2InterRackCombineNs  float64 // Hierarchical Stage 2 Tier 4 RDMA combine latency (ConnectX-7/8)
	HierarchicalCombineNs     float64 // Stage1IntraRackCombineNs + Stage2InterRackCombineNs + RMSNorm latency
	SingleBatchTotalNs        float64 // HierarchicalDispatchNs + ExpertComputeNs + HierarchicalCombineNs

	// Two-Batch Overlap (TBO) metrics across a 2-microbatch window.
	SequentialTwoBatchNs float64 // 2 * SingleBatchTotalNs without communication/compute overlap
	TBOTwoBatchNs        float64 // 2 microbatches overlapping hierarchical RDMA+NVLink comm with expert compute
	TBOOverlapSavingsNs  float64 // SequentialTwoBatchNs - TBOTwoBatchNs
	TBOSpeedup           float64 // SequentialTwoBatchNs / TBOTwoBatchNs
}

// EstimateMultiRackPodEP models hierarchical Two-Stage All-to-All / Wide-EP
// latency across numRacks * 72 GPUs (e.g., 2 racks = 144 GPUs, 4 racks = 288
// GPUs, 8 racks = 576 GPUs) on GB200 or GB300. Each time is bytes over the
// cited bandwidth, with no fixed per-hop latency, which no source states.
// More than one rack needs the scale-out bandwidth, so GB200, for which no
// source here gives one, is refused above one rack.
//
// In hierarchical rack-deduped dispatch:
//   - Stage 1 (Tier 4 Inter-Rack RDMA): each token is sent at most once to
//     each remote destination rack over ConnectX-7/8 RDMA, eliminating
//     duplicate cross-rack transfers when multiple Top-K experts for the same
//     token reside in the same destination rack.
//   - Stage 2 (Tier 2 Intra-Rack NVLink 5): the ingress rank on each
//     destination rack fans the token out over the 72-GPU NVSwitch fabric to
//     all target experts in that rack.
//   - Combine reverses the hierarchy: intra-rack NVLink 5 partial reduction
//     first collapses multiple expert outputs per rack into one vector per
//     originating token before returning a single rack-deduped vector over
//     Tier 4 RDMA.
func EstimateMultiRackPodEP(gen string, numRacks, tokensPerGPU, hiddenSize, topK, totalExperts int) (PodEPEstimate, error) {
	spec, err := LookupPodSpec(gen)
	if err != nil {
		return PodEPEstimate{}, err
	}
	if numRacks < 1 {
		return PodEPEstimate{}, fmt.Errorf("nvl72: numRacks %d must be >= 1", numRacks)
	}
	if numRacks > 1 && spec.Tier4ScaleOutGBps <= 0 {
		return PodEPEstimate{}, fmt.Errorf("nvl72: %s: no recorded scale-out bandwidth for %d racks", spec.Generation, numRacks)
	}
	if tokensPerGPU < 1 {
		return PodEPEstimate{}, fmt.Errorf("nvl72: tokensPerGPU %d must be >= 1", tokensPerGPU)
	}
	if hiddenSize < 2 || hiddenSize%2 != 0 {
		return PodEPEstimate{}, fmt.Errorf("nvl72: hiddenSize %d must be a positive multiple of 2", hiddenSize)
	}
	if totalExperts < 1 {
		return PodEPEstimate{}, fmt.Errorf("nvl72: totalExperts %d must be >= 1", totalExperts)
	}
	if topK < 1 || topK > totalExperts {
		return PodEPEstimate{}, fmt.Errorf("nvl72: topK %d must be in 1..%d", topK, totalExperts)
	}

	totalGPUs := numRacks * spec.Rack.GPUs()
	expertsPerGPU := max((totalExperts+totalGPUs-1)/totalGPUs, 1)

	// BF16 token payload (2B/elem) + 16B routing/provenance metadata for dispatch,
	// and BF16 payload (2B/elem) for combine.
	dispatchBytesPerToken := hiddenSize*2 + 16
	combineBytesPerToken := hiddenSize * 2

	var (
		expectedRemoteRoutesPerToken float64
		expectedUniqueRemoteRacks    float64
		rackDedupSavingsRatio        float64
	)
	if numRacks > 1 {
		rFloat := float64(numRacks)
		expectedRemoteRoutesPerToken = float64(topK) * (rFloat - 1.0) / rFloat
		// Probability a specific remote rack is not selected in K draws = ((R-1)/R)^K.
		probMissRack := math.Pow((rFloat-1.0)/rFloat, float64(topK))
		expectedUniqueRemoteRacks = (rFloat - 1.0) * (1.0 - probMissRack)
		if expectedRemoteRoutesPerToken > 0 {
			rackDedupSavingsRatio = math.Max(0.0, 1.0-expectedUniqueRemoteRacks/expectedRemoteRoutesPerToken)
		}
	}

	flatInterRackDispatchBytes := uint64(math.Round(float64(tokensPerGPU) * expectedRemoteRoutesPerToken * float64(dispatchBytesPerToken)))
	hierInterRackDispatchBytes := uint64(math.Round(float64(tokensPerGPU) * expectedUniqueRemoteRacks * float64(dispatchBytesPerToken)))

	// Stage 2 Intra-Rack NVLink 5 fan-out: every one of the K routed tokens
	// (both locally originated and RDMA-forwarded from remote racks) is
	// distributed across the 72-GPU intra-rack NVSwitch domain.
	routesPerGPU := tokensPerGPU * topK
	stage2IntraRackNVLinkDispatchBytes := uint64(routesPerGPU * (hiddenSize*2 + 8))

	// Hierarchical Combine:
	// Stage 1 Intra-Rack NVLink 5 partial reduction aggregates local rack
	// expert outputs, and Stage 2 Inter-Rack RDMA sends one partially-reduced
	// vector per unique remote rack back to the source rack.
	stage1IntraRackNVLinkCombineBytes := uint64(routesPerGPU * combineBytesPerToken)
	hierInterRackCombineBytes := uint64(math.Round(float64(tokensPerGPU) * expectedUniqueRemoteRacks * float64(combineBytesPerToken)))

	// Local Tier 1 HBM3e traffic: expert MLP activations + local expert weights + residual RMSNorm.
	expertMLPActBytes := uint64(routesPerGPU * hiddenSize * 2 * 6)
	expertWeightBytes := uint64(expertsPerGPU) * uint64(hiddenSize) * uint64(hiddenSize) * 2
	rmsNormBytes := uint64(tokensPerGPU * hiddenSize * 6)
	localHBMBytes := expertMLPActBytes + expertWeightBytes + rmsNormBytes

	// Times in nanoseconds (bytes / (GB/s) = ns). With one rack nothing
	// crosses Tier 4.
	rdmaNs := func(bytes uint64) float64 {
		if numRacks == 1 {
			return 0
		}
		return float64(bytes) / spec.Tier4ScaleOutGBps
	}
	flatRDMANs := rdmaNs(flatInterRackDispatchBytes)
	stage1InterRackDispatchNs := rdmaNs(hierInterRackDispatchBytes)
	stage2IntraRackDispatchNs := float64(stage2IntraRackNVLinkDispatchBytes) / spec.Tier2NVLinkGBps
	flatDispatchNs := flatRDMANs + stage2IntraRackDispatchNs
	hierDispatchNs := stage1InterRackDispatchNs + stage2IntraRackDispatchNs

	expertFLOPs := float64(2 * 3 * routesPerGPU * hiddenSize * hiddenSize)
	hbmComputeNs := float64(localHBMBytes) / spec.Tier1HBMGBps
	tensorComputeNs := expertFLOPs / (spec.TensorTFLOPS * 1000.0)
	expertComputeNs := math.Max(hbmComputeNs, tensorComputeNs)

	stage1IntraRackCombineNs := float64(stage1IntraRackNVLinkCombineBytes) / spec.Tier2NVLinkGBps
	stage2InterRackCombineNs := rdmaNs(hierInterRackCombineBytes)
	rmsNormNs := float64(rmsNormBytes) / spec.Tier1HBMGBps
	hierCombineNs := stage1IntraRackCombineNs + stage2InterRackCombineNs + rmsNormNs

	singleBatchTotalNs := hierDispatchNs + expertComputeNs + hierCombineNs
	seqTwoBatchNs := 2.0 * singleBatchTotalNs

	// Two-Batch Overlap (TBO) schedule across 2 microbatches (MB0, MB1):
	//   Step 1: MB0 Hierarchical Dispatch (RDMA Stage 1 + NVLink Stage 2)
	//   Step 2: overlap(MB0 ExpertCompute, MB1 Hierarchical Dispatch)
	//   Step 3: overlap(MB1 ExpertCompute, MB0 Hierarchical Combine)
	//   Step 4: MB1 Hierarchical Combine
	tboTwoBatchNs := hierDispatchNs +
		math.Max(expertComputeNs, hierDispatchNs) +
		math.Max(expertComputeNs, hierCombineNs) +
		hierCombineNs
	savingsNs := seqTwoBatchNs - tboTwoBatchNs
	speedup := 1.0
	if tboTwoBatchNs > 0 {
		speedup = seqTwoBatchNs / tboTwoBatchNs
	}

	conflicts := spec.conflicts("Tier1HBMGBps", "Tier2NVLinkGBps")
	if numRacks > 1 {
		conflicts = append(conflicts, spec.conflicts("Tier4ScaleOutGBps")...)
	}
	return PodEPEstimate{
		Conflicts:                          conflicts,
		Generation:                         spec.Generation,
		NumRacks:                           numRacks,
		TotalGPUs:                          totalGPUs,
		TokensPerGPU:                       tokensPerGPU,
		HiddenSize:                         hiddenSize,
		TopK:                               topK,
		TotalExperts:                       totalExperts,
		ExpertsPerGPU:                      expertsPerGPU,
		Spec:                               spec,
		HBMCapacityPerGPUGB:                spec.HBMCapacityGB,
		PodHBMCapacityTB:                   float64(numRacks) * spec.RackHBMCapacityTB,
		Tier1HBMGBps:                       spec.Tier1HBMGBps,
		Tier2NVLinkGBps:                    spec.Tier2NVLinkGBps,
		Tier3C2CGBps:                       spec.Tier3C2CGBps,
		Tier4RDMAGBps:                      spec.Tier4ScaleOutGBps,
		ExpectedRemoteRoutesPerToken:       expectedRemoteRoutesPerToken,
		ExpectedUniqueRemoteRacks:          expectedUniqueRemoteRacks,
		RackDedupSavingsRatio:              rackDedupSavingsRatio,
		FlatInterRackDispatchBytes:         flatInterRackDispatchBytes,
		HierarchicalInterRackDispatchBytes: hierInterRackDispatchBytes,
		Stage2IntraRackNVLinkDispatchBytes: stage2IntraRackNVLinkDispatchBytes,
		Stage1IntraRackNVLinkCombineBytes:  stage1IntraRackNVLinkCombineBytes,
		HierarchicalInterRackCombineBytes:  hierInterRackCombineBytes,
		LocalHBMBytes:                      localHBMBytes,
		FlatDispatchNs:                     flatDispatchNs,
		Stage1InterRackDispatchNs:          stage1InterRackDispatchNs,
		Stage2IntraRackDispatchNs:          stage2IntraRackDispatchNs,
		HierarchicalDispatchNs:             hierDispatchNs,
		ExpertComputeNs:                    expertComputeNs,
		Stage1IntraRackCombineNs:           stage1IntraRackCombineNs,
		Stage2InterRackCombineNs:           stage2InterRackCombineNs,
		HierarchicalCombineNs:              hierCombineNs,
		SingleBatchTotalNs:                 singleBatchTotalNs,
		SequentialTwoBatchNs:               seqTwoBatchNs,
		TBOTwoBatchNs:                      tboTwoBatchNs,
		TBOOverlapSavingsNs:                savingsNs,
		TBOSpeedup:                         speedup,
	}, nil
}
