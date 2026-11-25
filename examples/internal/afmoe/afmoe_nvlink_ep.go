package afmoe

import (
	_ "embed"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

//go:embed afmoe_nvlink_ep.cu
var afmoeNVLinkEPCUDA string

const (
	// afmoeArenaAlignBytes is the 256-byte alignment boundary used for all
	// symmetric NVLink P2P and NVLS multicast arena segments.
	afmoeArenaAlignBytes int64 = 256

	// afmoeNVLink4BandwidthGBps is the bidirectional per-GPU NVLink 4 bandwidth (Hopper).
	afmoeNVLink4BandwidthGBps = 900.0

	// afmoeNVLink5BandwidthGBps is the bidirectional per-GPU NVLink 5 bandwidth (Blackwell GB200/GB300).
	afmoeNVLink5BandwidthGBps = 1800.0

	// afmoeDispatchMetaBytes is sizeof(AfmoeEP4DispatchMeta) == 16 bytes.
	afmoeDispatchMetaBytes int64 = 16
)

// AfmoeNVLinkEPCUDASource returns the embedded CUDA C++ source for the EP=4
// NVLink P2P dispatch/combine and NVLS multimem all-reduce kernels.
func AfmoeNVLinkEPCUDASource() string {
	return afmoeNVLinkEPCUDA
}

// AfmoeNVLinkEPKernelNames returns the exported CUDA entry points in
// afmoe_nvlink_ep.cu in deterministic registration order.
func AfmoeNVLinkEPKernelNames() []string {
	return []string{
		"afmoe_ep4_nvlink_dispatch_bf16",
		"afmoe_ep4_nvlink_dispatch_mxfp8",
		"afmoe_ep4_nvlink_combine_bf16",
		"afmoe_nvls_multimem_allreduce_bf16",
	}
}

// AfmoeNVLinkEPKernels holds the resolved CUDA function handles for EP=4
// device-initiated NVLink dispatch, combine, and NVLS multicast all-reduce.
type AfmoeNVLinkEPKernels struct {
	DispatchBF16          driver.Function
	DispatchMXFP8         driver.Function
	CombineBF16           driver.Function
	NVLSMultimemAllReduce driver.Function
}

// ResolveAfmoeNVLinkEPKernels resolves all 4 CUDA kernel handles from
// afmoe_nvlink_ep.cu using the caller-provided lookup function.
func ResolveAfmoeNVLinkEPKernels(lookup func(name string) (driver.Function, error)) (*AfmoeNVLinkEPKernels, error) {
	if lookup == nil {
		return nil, fmt.Errorf("afmoe nvlink ep: nil lookup callback")
	}
	var k AfmoeNVLinkEPKernels
	for _, entry := range []struct {
		name string
		dst  *driver.Function
	}{
		{"afmoe_ep4_nvlink_dispatch_bf16", &k.DispatchBF16},
		{"afmoe_ep4_nvlink_dispatch_mxfp8", &k.DispatchMXFP8},
		{"afmoe_ep4_nvlink_combine_bf16", &k.CombineBF16},
		{"afmoe_nvls_multimem_allreduce_bf16", &k.NVLSMultimemAllReduce},
	} {
		fn, err := lookup(entry.name)
		if err != nil {
			return nil, fmt.Errorf("afmoe nvlink ep lookup %s: %w", entry.name, err)
		}
		if fn == 0 {
			return nil, fmt.Errorf("afmoe nvlink ep lookup %s: zero function", entry.name)
		}
		*entry.dst = fn
	}
	return &k, nil
}

// NVLinkTransportMode identifies the inter-GPU communication transport selected
// for EP=4 expert dispatch, combine, and collective reductions.
type NVLinkTransportMode string

const (
	// NVLinkTransportLoopback emulates 4 EP ranks within a single GPU's HBM
	// arena when fewer than 4 physical GPUs are present.
	NVLinkTransportLoopback NVLinkTransportMode = "loopback"

	// NVLinkTransportP2P uses direct device-initiated NVLink peer-to-peer
	// load/store transactions across 4 peer-mapped GPUs.
	NVLinkTransportP2P NVLinkTransportMode = "nvlink_p2p"

	// NVLinkTransportNVLSMulticast uses NVLink SHARP (NVLS) fabric multicast
	// (multimem.ld_reduce / multimem.st) over IMEX channels on Hopper/Blackwell.
	NVLinkTransportNVLSMulticast NVLinkTransportMode = "nvls_multimem"
)

// AfmoeNVLinkTopology models the discovered NVLink P2P and NVLS / IMEX fabric
// capabilities for a 4-rank expert-parallel AFMoE deployment.
type AfmoeNVLinkTopology struct {
	NumDevices             int
	EPDegree               int
	ExpertsPerRank         int
	IMEXRoot               string
	IMEXChannels           []string
	IMEXAvailable          bool
	NVLSMulticastSupported bool
	MultiNodeNVL72         bool
	NVLinkGeneration       int
	PeerAccessMatrix       [afmoeEP4Degree][afmoeEP4Degree]bool
	LinkBandwidthGBps      [afmoeEP4Degree][afmoeEP4Degree]float64
	PerGPUBandwidthGBps    float64
	AggregateFabricBWGBps  float64
	TransportMode          NVLinkTransportMode
}

// DiscoverAfmoeNVLinkTopology inspects the device count and optional IMEX
// devfs directory (e.g. "/dev/nvidia-caps-imex-channels"), constructs the 4x4
// peer-access and link-bandwidth matrices, and selects the optimal NVLink
// transport mode (Loopback, P2P, or NVLS Multicast).
func DiscoverAfmoeNVLinkTopology(numDevices int, imexRoot string) (*AfmoeNVLinkTopology, error) {
	if numDevices <= 0 {
		return nil, fmt.Errorf("afmoe nvlink topology: invalid numDevices %d", numDevices)
	}

	var channels []string
	if strings.TrimSpace(imexRoot) != "" {
		info, err := os.Stat(imexRoot)
		if err == nil {
			if info.IsDir() {
				entries, readErr := os.ReadDir(imexRoot)
				if readErr != nil {
					return nil, fmt.Errorf("afmoe nvlink topology: read imex root %q: %w", imexRoot, readErr)
				}
				for _, e := range entries {
					name := e.Name()
					if strings.HasPrefix(name, "channel") || strings.Contains(name, "imex") {
						channels = append(channels, filepath.Join(imexRoot, name))
					}
				}
				sort.Strings(channels)
			} else {
				channels = []string{imexRoot}
			}
		}
	}

	imexAvail := len(channels) > 0
	nvl72 := numDevices >= 72 || (imexAvail && numDevices >= 8)

	topo := &AfmoeNVLinkTopology{
		NumDevices:     numDevices,
		EPDegree:       afmoeEP4Degree,
		ExpertsPerRank: afmoeEP4ExpertsPerRank,
		IMEXRoot:       imexRoot,
		IMEXChannels:   channels,
		IMEXAvailable:  imexAvail,
		MultiNodeNVL72: nvl72,
	}

	if numDevices < afmoeEP4Degree {
		// Single-GPU (or <4 GPU) loopback emulation mode.
		topo.NVLinkGeneration = 4
		topo.TransportMode = NVLinkTransportLoopback
		topo.PerGPUBandwidthGBps = afmoeNVLink4BandwidthGBps
		for r := range afmoeEP4Degree {
			topo.PeerAccessMatrix[r][r] = true
			topo.LinkBandwidthGBps[r][r] = afmoeNVLink4BandwidthGBps
		}
		topo.AggregateFabricBWGBps = afmoeNVLink4BandwidthGBps
		return topo, nil
	}

	// 4 or more GPUs: full 4x4 NVLink peer-to-peer mesh across the 4 EP ranks.
	if imexAvail || nvl72 {
		topo.NVLinkGeneration = 5
		topo.PerGPUBandwidthGBps = afmoeNVLink5BandwidthGBps
		topo.NVLSMulticastSupported = true
		topo.TransportMode = NVLinkTransportNVLSMulticast
	} else {
		topo.NVLinkGeneration = 4
		topo.PerGPUBandwidthGBps = afmoeNVLink4BandwidthGBps
		topo.NVLSMulticastSupported = false
		topo.TransportMode = NVLinkTransportP2P
	}

	for r := range afmoeEP4Degree {
		for peer := range afmoeEP4Degree {
			topo.PeerAccessMatrix[r][peer] = true
			topo.LinkBandwidthGBps[r][peer] = topo.PerGPUBandwidthGBps
		}
	}
	topo.AggregateFabricBWGBps = float64(afmoeEP4Degree) * topo.PerGPUBandwidthGBps
	return topo, nil
}

// CanPeerAccess reports whether srcRank and dstRank have direct NVLink peer
// access in the discovered topology.
func (t *AfmoeNVLinkTopology) CanPeerAccess(srcRank, dstRank int) bool {
	if t == nil || srcRank < 0 || srcRank >= afmoeEP4Degree || dstRank < 0 || dstRank >= afmoeEP4Degree {
		return false
	}
	return t.PeerAccessMatrix[srcRank][dstRank]
}

// AfmoeEP4DeviceArenaLayout defines the deterministic 256-byte-aligned
// symmetric memory offsets within each rank's NVLink-mapped device arena.
// Because all offsets are static functions of (MaxTokensPerRank, HiddenSize, TopK),
// the entire dispatch -> expert GEMM -> combine pipeline can be captured in a
// single CUDA Graph without host synchronization barriers.
type AfmoeEP4DeviceArenaLayout struct {
	MaxTokensPerRank    int
	HiddenSize          int
	TopK                int
	MaxRecvSlots        int
	CompressedMXFP8     bool
	RecvTokensOffset    int64
	RecvTokensBytes     int64
	RecvScalesOffset    int64
	RecvScalesBytes     int64
	RecvMetaOffset      int64
	RecvMetaBytes       int64
	RecvCountsOffset    int64
	RecvCountsBytes     int64
	DispatchSlotsOffset int64
	DispatchSlotsBytes  int64
	ExpertOutOffset     int64
	ExpertOutBytes      int64
	BarrierOffset       int64
	BarrierBytes        int64
	FaultOffset         int64
	FaultBytes          int64
	TotalBytes          int64
}

func alignAfmoeArenaOffset(v int64) int64 {
	return (v + afmoeArenaAlignBytes - 1) &^ (afmoeArenaAlignBytes - 1)
}

// ComputeAfmoeEP4DeviceArenaLayout calculates the symmetric per-rank NVLink
// arena offsets for CUDA-graph-captured EP=4 execution.
func ComputeAfmoeEP4DeviceArenaLayout(maxTokensPerRank, hiddenSize, topK int, compressedMXFP8 bool) (*AfmoeEP4DeviceArenaLayout, error) {
	if maxTokensPerRank <= 0 || hiddenSize <= 0 || hiddenSize%mxfp8BlockSize != 0 || topK <= 0 || topK > afmoeEP4Degree*afmoeEP4ExpertsPerRank {
		return nil, fmt.Errorf("afmoe ep4 arena layout: invalid maxTokensPerRank=%d hiddenSize=%d topK=%d", maxTokensPerRank, hiddenSize, topK)
	}
	// In the worst case, all 4 ranks route all of their (maxTokensPerRank * topK)
	// expert assignments to a single destination rank.
	maxRecvSlots := afmoeEP4Degree * maxTokensPerRank * topK
	h := int64(hiddenSize)
	slots := int64(maxRecvSlots)

	var recvTokensBytes int64
	var recvScalesBytes int64
	if compressedMXFP8 {
		recvTokensBytes = slots * h // 1 byte E4M3 per element
		recvScalesBytes = slots * (h / int64(mxfp8BlockSize))
	} else {
		recvTokensBytes = slots * h * 2 // 2 bytes BF16 per element
	}

	recvMetaBytes := slots * afmoeDispatchMetaBytes
	recvCountsBytes := int64(afmoeEP4Degree * 4)
	dispatchSlotsBytes := int64(maxTokensPerRank * topK * 4)
	expertOutBytes := slots * h * 2 // BF16 expert outputs ready for combine
	barrierBytes := int64(afmoeEP4Degree * 8)
	faultBytes := int64(16)

	var cursor int64
	recvTokensOff := cursor
	cursor = alignAfmoeArenaOffset(cursor + recvTokensBytes)

	recvScalesOff := cursor
	if recvScalesBytes > 0 {
		cursor = alignAfmoeArenaOffset(cursor + recvScalesBytes)
	}

	recvMetaOff := cursor
	cursor = alignAfmoeArenaOffset(cursor + recvMetaBytes)

	recvCountsOff := cursor
	cursor = alignAfmoeArenaOffset(cursor + recvCountsBytes)

	dispatchSlotsOff := cursor
	cursor = alignAfmoeArenaOffset(cursor + dispatchSlotsBytes)

	expertOutOff := cursor
	cursor = alignAfmoeArenaOffset(cursor + expertOutBytes)

	barrierOff := cursor
	cursor = alignAfmoeArenaOffset(cursor + barrierBytes)

	faultOff := cursor
	cursor = alignAfmoeArenaOffset(cursor + faultBytes)

	return &AfmoeEP4DeviceArenaLayout{
		MaxTokensPerRank:    maxTokensPerRank,
		HiddenSize:          hiddenSize,
		TopK:                topK,
		MaxRecvSlots:        maxRecvSlots,
		CompressedMXFP8:     compressedMXFP8,
		RecvTokensOffset:    recvTokensOff,
		RecvTokensBytes:     recvTokensBytes,
		RecvScalesOffset:    recvScalesOff,
		RecvScalesBytes:     recvScalesBytes,
		RecvMetaOffset:      recvMetaOff,
		RecvMetaBytes:       recvMetaBytes,
		RecvCountsOffset:    recvCountsOff,
		RecvCountsBytes:     recvCountsBytes,
		DispatchSlotsOffset: dispatchSlotsOff,
		DispatchSlotsBytes:  dispatchSlotsBytes,
		ExpertOutOffset:     expertOutOff,
		ExpertOutBytes:      expertOutBytes,
		BarrierOffset:       barrierOff,
		BarrierBytes:        barrierBytes,
		FaultOffset:         faultOff,
		FaultBytes:          faultBytes,
		TotalBytes:          cursor,
	}, nil
}

// AfmoeEP4DispatchMetaEntry represents the 16-byte metadata record written by
// afmoe_ep4_nvlink_dispatch_bf16 / afmoe_ep4_nvlink_dispatch_mxfp8 into the
// destination rank's receive ring.
type AfmoeEP4DispatchMetaEntry struct {
	SrcRank     int
	SrcToken    int
	Slot        int
	LocalExpert int
	GlobalExpID int
	Weight      float32
}

// PackSrcToken packs (srcRank, srcToken) into the 32-bit word format used by
// AfmoeEP4DispatchMeta.src_token in afmoe_nvlink_ep.cu.
func (m AfmoeEP4DispatchMetaEntry) PackSrcToken() int32 {
	return int32(((m.SrcRank & 0xff) << 24) | (m.SrcToken & 0x00ffffff))
}

// AfmoeEP4NVLinkDispatchResult holds the per-rank receive buffers, atomic slot
// assignments, and NVLink wire byte counters produced by an EP=4 dispatch step.
type AfmoeEP4NVLinkDispatchResult struct {
	HiddenSize       int
	TopK             int
	CompressedMXFP8  bool
	RecvCounts       [afmoeEP4Degree]int
	RecvTokensBF16   [afmoeEP4Degree][][]uint16
	RecvTokensE4M3   [afmoeEP4Degree][][]uint8
	RecvScalesE8M0   [afmoeEP4Degree][][]uint8
	RecvMeta         [afmoeEP4Degree][]AfmoeEP4DispatchMetaEntry
	DispatchDstSlots [afmoeEP4Degree][]int
	BF16PayloadBytes int64
	WirePayloadBytes int64
	MetaWireBytes    int64
}

// ExecuteEP4NVLinkDispatchBF16 emulates the device-initiated
// afmoe_ep4_nvlink_dispatch_bf16 kernel across all 4 EP ranks.
// If fault != nil and *fault != 0 on entry, it immediately aborts (fail-stop)
// without modifying peer receive counts or buffers.
func ExecuteEP4NVLinkDispatchBF16(
	rankTokens [afmoeEP4Degree][][]float32,
	rankTopIdx [afmoeEP4Degree][][]int,
	rankTopWeight [afmoeEP4Degree][][]float32,
	hiddenSize, topK, maxRecvTokens int,
	fault *int32,
) (*AfmoeEP4NVLinkDispatchResult, error) {
	if fault != nil && *fault != 0 {
		return nil, fmt.Errorf("afmoe ep4 nvlink dispatch bf16: fail-stop active (d_fault=%d)", *fault)
	}
	if hiddenSize <= 0 || hiddenSize%8 != 0 || topK <= 0 || topK > afmoeEP4Degree*afmoeEP4ExpertsPerRank {
		if fault != nil {
			*fault |= 1
		}
		return nil, fmt.Errorf("afmoe ep4 nvlink dispatch bf16: invalid hiddenSize=%d or topK=%d", hiddenSize, topK)
	}

	res := &AfmoeEP4NVLinkDispatchResult{
		HiddenSize:      hiddenSize,
		TopK:            topK,
		CompressedMXFP8: false,
	}

	totalExperts := afmoeEP4Degree * afmoeEP4ExpertsPerRank
	for srcRank := range afmoeEP4Degree {
		tokens := rankTokens[srcRank]
		indices := rankTopIdx[srcRank]
		weights := rankTopWeight[srcRank]
		if len(tokens) != len(indices) || len(tokens) != len(weights) {
			if fault != nil {
				*fault |= 1
			}
			return nil, fmt.Errorf("afmoe ep4 nvlink dispatch bf16: rank %d mismatched token/route slice lengths", srcRank)
		}
		res.DispatchDstSlots[srcRank] = make([]int, len(tokens)*topK)
		for m, tok := range tokens {
			if len(tok) != hiddenSize || len(indices[m]) != topK || len(weights[m]) != topK {
				if fault != nil {
					*fault |= 1
				}
				return nil, fmt.Errorf("afmoe ep4 nvlink dispatch bf16: rank %d token %d invalid dimensions", srcRank, m)
			}
			bf16Row := make([]uint16, hiddenSize)
			for c, v := range tok {
				if !afmoeFinite(v) {
					if fault != nil {
						*fault |= 1
					}
					return nil, fmt.Errorf("afmoe ep4 nvlink dispatch bf16: rank %d token %d non-finite activation at %d", srcRank, m, c)
				}
				bf16Row[c] = safetensors.Float32ToBFloat16(v)
			}
			for s := range topK {
				expID := indices[m][s]
				w := weights[m][s]
				if expID < 0 || expID >= totalExperts || !afmoeFinite(w) {
					if fault != nil {
						*fault |= 1
					}
					return nil, fmt.Errorf("afmoe ep4 nvlink dispatch bf16: rank %d token %d slot %d invalid expert=%d or weight=%v", srcRank, m, s, expID, w)
				}
				dstRank := expID / afmoeEP4ExpertsPerRank
				localExp := expID % afmoeEP4ExpertsPerRank
				recvSlot := res.RecvCounts[dstRank]
				if maxRecvTokens > 0 && recvSlot >= maxRecvTokens {
					if fault != nil {
						*fault |= 2
					}
					return nil, fmt.Errorf("afmoe ep4 nvlink dispatch bf16: dstRank %d recv slot %d exceeds max %d", dstRank, recvSlot, maxRecvTokens)
				}
				res.RecvCounts[dstRank]++
				res.DispatchDstSlots[srcRank][m*topK+s] = recvSlot

				rowCopy := make([]uint16, hiddenSize)
				copy(rowCopy, bf16Row)
				res.RecvTokensBF16[dstRank] = append(res.RecvTokensBF16[dstRank], rowCopy)
				res.RecvMeta[dstRank] = append(res.RecvMeta[dstRank], AfmoeEP4DispatchMetaEntry{
					SrcRank:     srcRank,
					SrcToken:    m,
					Slot:        s,
					LocalExpert: localExp,
					GlobalExpID: expID,
					Weight:      w,
				})

				rowBytes := int64(hiddenSize * 2)
				res.BF16PayloadBytes += rowBytes
				res.WirePayloadBytes += rowBytes
				res.MetaWireBytes += afmoeDispatchMetaBytes
			}
		}
	}
	return res, nil
}

// ExecuteEP4NVLinkDispatchMXFP8 emulates the device-initiated
// afmoe_ep4_nvlink_dispatch_mxfp8 kernel across all 4 EP ranks, quantizing
// each H-element BF16 activation row on the fly into block-32 OCP MXFP8
// (H E4M3 bytes + H/32 E8M0 scale bytes) before sending over NVLink.
func ExecuteEP4NVLinkDispatchMXFP8(
	rankTokens [afmoeEP4Degree][][]float32,
	rankTopIdx [afmoeEP4Degree][][]int,
	rankTopWeight [afmoeEP4Degree][][]float32,
	hiddenSize, topK, maxRecvTokens int,
	fault *int32,
) (*AfmoeEP4NVLinkDispatchResult, error) {
	if fault != nil && *fault != 0 {
		return nil, fmt.Errorf("afmoe ep4 nvlink dispatch mxfp8: fail-stop active (d_fault=%d)", *fault)
	}
	if hiddenSize <= 0 || hiddenSize%mxfp8BlockSize != 0 || topK <= 0 || topK > afmoeEP4Degree*afmoeEP4ExpertsPerRank {
		if fault != nil {
			*fault |= 1
		}
		return nil, fmt.Errorf("afmoe ep4 nvlink dispatch mxfp8: invalid hiddenSize=%d or topK=%d", hiddenSize, topK)
	}

	res := &AfmoeEP4NVLinkDispatchResult{
		HiddenSize:      hiddenSize,
		TopK:            topK,
		CompressedMXFP8: true,
	}

	totalExperts := afmoeEP4Degree * afmoeEP4ExpertsPerRank
	for srcRank := range afmoeEP4Degree {
		tokens := rankTokens[srcRank]
		indices := rankTopIdx[srcRank]
		weights := rankTopWeight[srcRank]
		if len(tokens) != len(indices) || len(tokens) != len(weights) {
			if fault != nil {
				*fault |= 1
			}
			return nil, fmt.Errorf("afmoe ep4 nvlink dispatch mxfp8: rank %d mismatched token/route slice lengths", srcRank)
		}
		res.DispatchDstSlots[srcRank] = make([]int, len(tokens)*topK)
		for m, tok := range tokens {
			if len(tok) != hiddenSize || len(indices[m]) != topK || len(weights[m]) != topK {
				if fault != nil {
					*fault |= 1
				}
				return nil, fmt.Errorf("afmoe ep4 nvlink dispatch mxfp8: rank %d token %d invalid dimensions", srcRank, m)
			}
			bf16Row := make([]uint16, hiddenSize)
			for c, v := range tok {
				if !afmoeFinite(v) {
					if fault != nil {
						*fault |= 1
					}
					return nil, fmt.Errorf("afmoe ep4 nvlink dispatch mxfp8: rank %d token %d non-finite activation at %d", srcRank, m, c)
				}
				bf16Row[c] = safetensors.Float32ToBFloat16(v)
			}
			e4m3Row, e8m0Row := QuantizeBF16ToMXFP8(bf16Row)
			for s := range topK {
				expID := indices[m][s]
				w := weights[m][s]
				if expID < 0 || expID >= totalExperts || !afmoeFinite(w) {
					if fault != nil {
						*fault |= 1
					}
					return nil, fmt.Errorf("afmoe ep4 nvlink dispatch mxfp8: rank %d token %d slot %d invalid expert=%d or weight=%v", srcRank, m, s, expID, w)
				}
				dstRank := expID / afmoeEP4ExpertsPerRank
				localExp := expID % afmoeEP4ExpertsPerRank
				recvSlot := res.RecvCounts[dstRank]
				if maxRecvTokens > 0 && recvSlot >= maxRecvTokens {
					if fault != nil {
						*fault |= 2
					}
					return nil, fmt.Errorf("afmoe ep4 nvlink dispatch mxfp8: dstRank %d recv slot %d exceeds max %d", dstRank, recvSlot, maxRecvTokens)
				}
				res.RecvCounts[dstRank]++
				res.DispatchDstSlots[srcRank][m*topK+s] = recvSlot

				dataCopy := make([]uint8, len(e4m3Row))
				copy(dataCopy, e4m3Row)
				scaleCopy := make([]uint8, len(e8m0Row))
				copy(scaleCopy, e8m0Row)

				res.RecvTokensE4M3[dstRank] = append(res.RecvTokensE4M3[dstRank], dataCopy)
				res.RecvScalesE8M0[dstRank] = append(res.RecvScalesE8M0[dstRank], scaleCopy)
				res.RecvMeta[dstRank] = append(res.RecvMeta[dstRank], AfmoeEP4DispatchMetaEntry{
					SrcRank:     srcRank,
					SrcToken:    m,
					Slot:        s,
					LocalExpert: localExp,
					GlobalExpID: expID,
					Weight:      w,
				})

				res.BF16PayloadBytes += int64(hiddenSize * 2)
				res.WirePayloadBytes += int64(len(dataCopy) + len(scaleCopy))
				res.MetaWireBytes += afmoeDispatchMetaBytes
			}
		}
	}
	return res, nil
}

// EvaluateEP4RankLocalExperts evaluates each rank's 32 local experts on all
// tokens received in its NVLink dispatch buffer and returns the 4 peer expert
// output arenas ready for ExecuteEP4NVLinkCombineBF16.
func EvaluateEP4RankLocalExperts(
	disp *AfmoeEP4NVLinkDispatchResult,
	rankExperts [afmoeEP4Degree][]afmoeExpertFullF32,
	fault *int32,
) ([afmoeEP4Degree][][]float32, error) {
	var peerExpertOut [afmoeEP4Degree][][]float32
	if fault != nil && *fault != 0 {
		return peerExpertOut, fmt.Errorf("afmoe ep4 local experts: fail-stop active (d_fault=%d)", *fault)
	}
	if disp == nil {
		return peerExpertOut, fmt.Errorf("afmoe ep4 local experts: nil dispatch result")
	}
	h := disp.HiddenSize
	for r := range afmoeEP4Degree {
		if len(rankExperts[r]) != afmoeEP4ExpertsPerRank {
			return peerExpertOut, fmt.Errorf("afmoe ep4 local experts: rank %d has %d experts, want %d", r, len(rankExperts[r]), afmoeEP4ExpertsPerRank)
		}
		count := disp.RecvCounts[r]
		peerExpertOut[r] = make([][]float32, count)
		for slot := range count {
			meta := disp.RecvMeta[r][slot]
			inF32 := make([]float32, h)
			if disp.CompressedMXFP8 {
				DequantizeMXFP8ToF32(disp.RecvTokensE4M3[r][slot], disp.RecvScalesE8M0[r][slot], inF32)
				for c := range h {
					inF32[c] = afmoeBF16(inF32[c])
				}
			} else {
				rowBF16 := disp.RecvTokensBF16[r][slot]
				for c := range h {
					inF32[c] = safetensors.BFloat16ToFloat32(rowBF16[c])
				}
			}
			y, err := rankExperts[r][meta.LocalExpert].forwardBF16(inF32)
			if err != nil {
				if fault != nil {
					*fault |= 4
				}
				return peerExpertOut, fmt.Errorf("afmoe ep4 local experts: rank %d slot %d expert %d: %w", r, slot, meta.LocalExpert, err)
			}
			peerExpertOut[r][slot] = y
		}
	}
	return peerExpertOut, nil
}

// ExecuteEP4NVLinkCombineBF16 emulates afmoe_ep4_nvlink_combine_bf16 across
// all 4 ranks. It gathers each token's top-k expert outputs from peerExpertOut
// using the dispatched slot table, weights them by rankTopWeight, combines
// them with routeScale * sharedOut + residual, and rounds to BF16.
// When wide is false, expert contributions are accumulated in increasing
// global expert-ID order with per-addition BF16 rounding (matching
// afmoeCombineExperts(wide=false)); when wide is true, weighted BF16
// contributions are accumulated in FP32 and rounded to BF16 at the end.
func ExecuteEP4NVLinkCombineBF16(
	peerExpertOut [afmoeEP4Degree][][]float32,
	rankTopIdx [afmoeEP4Degree][][]int,
	rankTopWeight [afmoeEP4Degree][][]float32,
	dispatchDstSlots [afmoeEP4Degree][]int,
	rankSharedOut [afmoeEP4Degree][][]float32,
	rankResidual [afmoeEP4Degree][][]float32,
	routeScale float32,
	hiddenSize, topK int,
	wide bool,
	fault *int32,
) ([afmoeEP4Degree][][]float32, error) {
	var combined [afmoeEP4Degree][][]float32
	if fault != nil && *fault != 0 {
		return combined, fmt.Errorf("afmoe ep4 nvlink combine bf16: fail-stop active (d_fault=%d)", *fault)
	}
	if hiddenSize <= 0 || topK <= 0 || topK > afmoeEP4Degree*afmoeEP4ExpertsPerRank || !afmoeFinite(routeScale) {
		if fault != nil {
			*fault |= 1
		}
		return combined, fmt.Errorf("afmoe ep4 nvlink combine bf16: invalid hiddenSize=%d topK=%d routeScale=%v", hiddenSize, topK, routeScale)
	}

	totalExperts := afmoeEP4Degree * afmoeEP4ExpertsPerRank
	for srcRank := range afmoeEP4Degree {
		numTokens := len(rankTopIdx[srcRank])
		if len(rankTopWeight[srcRank]) != numTokens {
			if fault != nil {
				*fault |= 1
			}
			return combined, fmt.Errorf("afmoe ep4 nvlink combine bf16: rank %d weight count mismatch", srcRank)
		}
		combined[srcRank] = make([][]float32, numTokens)
		for m := range numTokens {
			ids := rankTopIdx[srcRank][m]
			weights := rankTopWeight[srcRank][m]
			if len(ids) != topK || len(weights) != topK {
				if fault != nil {
					*fault |= 1
				}
				return combined, fmt.Errorf("afmoe ep4 nvlink combine bf16: rank %d token %d topK mismatch", srcRank, m)
			}

			routedOuts := make([][]float32, topK)
			for s := range topK {
				expID := ids[s]
				w := weights[s]
				if expID < 0 || expID >= totalExperts || !afmoeFinite(w) {
					if fault != nil {
						*fault |= 2
					}
					return combined, fmt.Errorf("afmoe ep4 nvlink combine bf16: rank %d token %d slot %d invalid expert=%d or weight=%v", srcRank, m, s, expID, w)
				}
				dstRank := expID / afmoeEP4ExpertsPerRank
				peerSlot := m*topK + s
				if len(dispatchDstSlots[srcRank]) > m*topK+s {
					peerSlot = dispatchDstSlots[srcRank][m*topK+s]
				}
				if peerSlot < 0 || peerSlot >= len(peerExpertOut[dstRank]) {
					if fault != nil {
						*fault |= 2
					}
					return combined, fmt.Errorf("afmoe ep4 nvlink combine bf16: rank %d token %d slot %d peerSlot %d out of range", srcRank, m, s, peerSlot)
				}
				y := peerExpertOut[dstRank][peerSlot]
				if len(y) != hiddenSize {
					if fault != nil {
						*fault |= 2
					}
					return combined, fmt.Errorf("afmoe ep4 nvlink combine bf16: peer output len %d, want %d", len(y), hiddenSize)
				}
				routedOuts[s] = y
			}

			baseShared := make([]float32, hiddenSize)
			if len(rankSharedOut[srcRank]) > m && len(rankSharedOut[srcRank][m]) == hiddenSize {
				for c := range hiddenSize {
					baseShared[c] = afmoeBF16(routeScale * afmoeBF16(rankSharedOut[srcRank][m][c]))
				}
			}

			weighted, err := afmoeWeightedExperts(routedOuts, weights)
			if err != nil {
				if fault != nil {
					*fault |= 4
				}
				return combined, err
			}
			rowOut, err := afmoeCombineExperts(baseShared, weighted, ids, wide)
			if err != nil {
				if fault != nil {
					*fault |= 4
				}
				return combined, err
			}

			if len(rankResidual[srcRank]) > m && len(rankResidual[srcRank][m]) == hiddenSize {
				resRow := rankResidual[srcRank][m]
				for c := range hiddenSize {
					sum := rowOut[c] + afmoeBF16(resRow[c])
					if !afmoeFinite(sum) {
						if fault != nil {
							*fault |= 4
						}
						return combined, fmt.Errorf("afmoe ep4 nvlink combine bf16: non-finite residual sum at col %d", c)
					}
					rowOut[c] = afmoeBF16(sum)
				}
			}
			combined[srcRank][m] = rowOut
		}
	}
	return combined, nil
}

// afmoeMoEFullLayerHost executes the single-GPU (EP=1) full MoE layer
// reference (router projection + sigmoid top-k routing + shared expert +
// 128 routed experts + expert-ID-ordered combine + optional residual) across
// tokens rows.
func afmoeMoEFullLayerHost(
	x, router, bias, sharedGate, sharedUp, sharedDown []float32,
	expertGate, expertUp, expertDown [][]float32,
	residual []float32,
	tokens, hidden, intermediate, topK int,
	normalize bool, eps, routeScale float32, wide bool,
) ([]float32, error) {
	out, err := afmoeMoELayerFullF32(
		x, router, bias, sharedGate, sharedUp, sharedDown,
		expertGate, expertUp, expertDown,
		tokens, hidden, intermediate, topK,
		normalize, eps, routeScale, wide,
	)
	if err != nil {
		return nil, err
	}
	if len(residual) > 0 {
		if len(residual) != tokens*hidden {
			return nil, fmt.Errorf("afmoeMoEFullLayerHost: residual len %d, want %d", len(residual), tokens*hidden)
		}
		for i := range out {
			out[i] = afmoeBF16(out[i] + afmoeBF16(residual[i]))
		}
	}
	return out, nil
}

// ExecuteNVLSMultimemAllReduceBF16 emulates afmoe_nvls_multimem_allreduce_bf16
// (multimem.ld_reduce.global.add.v4.bf16x2 + multimem.st.global.v4.bf16x2)
// across all 4 NVLink ranks in 8-element (128-bit) BF16 vector transactions.
// If fault != nil and *fault != 0 on entry, it immediately returns an error
// without modifying the peer buffers (fail-stop).
func ExecuteNVLSMultimemAllReduceBF16(
	peerBuffers *[afmoeEP4Degree][]float32,
	fault *int32,
) ([]float32, error) {
	if fault != nil && *fault != 0 {
		return nil, fmt.Errorf("afmoe nvls multimem allreduce bf16: fail-stop active (d_fault=%d)", *fault)
	}
	if peerBuffers == nil {
		return nil, fmt.Errorf("afmoe nvls multimem allreduce bf16: nil peerBuffers")
	}
	n := len(peerBuffers[0])
	if n <= 0 || n%8 != 0 {
		if fault != nil {
			*fault |= 1
		}
		return nil, fmt.Errorf("afmoe nvls multimem allreduce bf16: num_elements %d must be a positive multiple of 8", n)
	}
	for r := range afmoeEP4Degree {
		if len(peerBuffers[r]) != n {
			if fault != nil {
				*fault |= 1
			}
			return nil, fmt.Errorf("afmoe nvls multimem allreduce bf16: rank %d buffer len %d, want %d", r, len(peerBuffers[r]), n)
		}
	}

	reduced := make([]float32, n)
	for i := 0; i < n; i += 8 {
		for j := range 8 {
			idx := i + j
			var sum float32
			for r := range afmoeEP4Degree {
				v := peerBuffers[r][idx]
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					if fault != nil {
						*fault |= 4
					}
					return nil, fmt.Errorf("afmoe nvls multimem allreduce bf16: non-finite input on rank %d at index %d", r, idx)
				}
				sum += afmoeBF16(v)
			}
			if math.IsNaN(float64(sum)) || math.IsInf(float64(sum), 0) {
				if fault != nil {
					*fault |= 4
				}
				return nil, fmt.Errorf("afmoe nvls multimem allreduce bf16: non-finite sum at index %d", idx)
			}
			reduced[idx] = afmoeBF16(sum)
		}
	}

	// Broadcast reduced result back to all 4 peer arenas (multimem.st.global.v4.bf16x2).
	for r := range afmoeEP4Degree {
		copy(peerBuffers[r], reduced)
	}
	return reduced, nil
}
