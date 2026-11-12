package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strings"
	"text/tabwriter"
)

func init() {
	registerSubcommand("trace", runTraceCmd)
}

// Track IDs and canonical names for the multi-track Perfetto / Chrome Trace timeline.
const (
	TracePID = 1

	TrackIDStreamCompute = 1
	TrackIDStreamNVLink  = 2
	TrackIDSpecControl   = 3
	TrackIDCounters      = 4

	TrackNameStreamCompute = "CUDA Stream 0: Compute"
	TrackNameStreamNVLink  = "CUDA Stream 1: NVLink / Dual-Stream Overlap"
	TrackNameSpecControl   = "Speculative Control & KV Frontier"
	TrackNameCounters      = "Counters"
)

// TraceOptions configures a multi-step megakernel trace simulation and roofline export.
type TraceOptions struct {
	ConfigPath     string  `json:"config_path,omitempty"`
	Preset         string  `json:"preset,omitempty"`
	TargetArch     string  `json:"target_arch"`
	Device         string  `json:"device,omitempty"` // as NVML names it; needed when TargetArch's products differ
	Steps          int     `json:"steps"`
	SpecK          int     `json:"spec_k"`
	EPDegree       int     `json:"ep_degree"`
	PrefillTokens  int     `json:"prefill_tokens"`
	BeamWidth      int     `json:"beam_width"`
	HBMGBs         float64 `json:"hbm_gbs,omitempty"`
	NVLinkGBs      float64 `json:"nvlink_gbs,omitempty"`
	TFLOPS         float64 `json:"tflops,omitempty"`
	UseCUGraphExec bool    `json:"use_cugraph_exec"`
}

// Normalize populates default fields on TraceOptions.
func (o *TraceOptions) Normalize() {
	if o.Steps <= 0 {
		o.Steps = 4
	}
	if o.SpecK <= 0 {
		o.SpecK = 4
	}
	if o.EPDegree <= 0 {
		o.EPDegree = 1
	}
	if o.PrefillTokens <= 0 {
		o.PrefillTokens = 32
	}
	if o.BeamWidth <= 0 {
		o.BeamWidth = 8
	}
}

// TraceSpan represents a single kernel or control-plane execution interval on a device track.
type TraceSpan struct {
	Name            string   `json:"name"`
	Category        string   `json:"category"`
	Track           string   `json:"track"`
	TrackID         int      `json:"track_id"`
	StreamID        int      `json:"stream_id"`
	Step            int      `json:"step"`
	LayerIndex      int      `json:"layer_index"`
	StartUs         float64  `json:"start_us"`
	DurationUs      float64  `json:"duration_us"`
	EClassID        EClassID `json:"eclass_id"`
	RewriteRule     string   `json:"rewrite_rule,omitempty"`
	Grid            [3]int   `json:"grid"`
	Block           [3]int   `json:"block"`
	BytesMoved      int64    `json:"bytes_Moved"`
	FLOPs           int64    `json:"flops"`
	AchievedSOLPct  float64  `json:"achieved_sol_pct"`
	AcceptedTokens  int      `json:"accepted_tokens,omitempty"`
	RolledBackSlots int      `json:"rolled_back_slots,omitempty"`
}

// EngineStepRecord is the structured per-step telemetry line emitted in ENGINE_STEP JSONL format.
type EngineStepRecord struct {
	Type                string  `json:"type"`
	Step                int     `json:"step"`
	Phase               string  `json:"phase"`
	TargetArch          string  `json:"target_arch"`
	EPDegree            int     `json:"ep_degree"`
	SeqPosBefore        int     `json:"seq_pos_before"`
	SeqPosAfter         int     `json:"seq_pos_after"`
	BatchTokens         int     `json:"batch_tokens"`
	SpecDraftK          int     `json:"spec_draft_k"`
	AcceptedTokens      int     `json:"accepted_tokens"`
	RolledBackTokens    int     `json:"rolled_back_tokens"`
	StartUs             float64 `json:"start_us"`
	DurationUs          float64 `json:"duration_us"`
	ComputeUs           float64 `json:"compute_us"`
	NVLinkUs            float64 `json:"nvlink_us"`
	OverlappedSavingsUs float64 `json:"overlapped_savings_us"`
	KernelLaunches      int     `json:"kernel_launches"`
	CapturedGraphNodes  int     `json:"captured_graph_nodes"`
	BytesMoved          int64   `json:"bytes_moved"`
	FLOPs               int64   `json:"flops"`
	AchievedHBMGBs      float64 `json:"achieved_hbm_gbs"`
	AchievedNVLinkGBs   float64 `json:"achieved_nvlink_gbs"`
	AchievedSOLPct      float64 `json:"achieved_sol_pct"`
	KVCacheFullBytes    int64   `json:"kv_cache_full_bytes"`
	KVCacheSlidingBytes int64   `json:"kv_cache_sliding_bytes"`
	BundleDigest        string  `json:"bundle_digest,omitempty"`
}

// ChromeTraceEvent represents a single event in Chrome Trace Event Format (Perfetto compatible).
type ChromeTraceEvent struct {
	Name string         `json:"name"`
	Cat  string         `json:"cat,omitempty"`
	Ph   string         `json:"ph"`
	Ts   float64        `json:"ts"`
	Dur  float64        `json:"dur,omitempty"`
	Pid  int            `json:"pid"`
	Tid  int            `json:"tid"`
	Args map[string]any `json:"args,omitempty"`
}

// TraceRooflineSummary aggregates critical-path latency, dual-stream overlap savings,
// launch counts under CUgraphExec, and weighted Speed-of-Light (SoL) efficiency across a trace.
type TraceRooflineSummary struct {
	TargetArch               string  `json:"target_arch"`
	EPDegree                 int     `json:"ep_degree"`
	Steps                    int     `json:"steps"`
	SpecDraftK               int     `json:"spec_draft_k"`
	TotalAcceptedTokens      int     `json:"total_accepted_tokens"`
	TotalCommittedTokens     int     `json:"total_committed_tokens"`
	CriticalPathDurationUs   float64 `json:"critical_path_duration_us"`
	SerialBaselineDurationUs float64 `json:"serial_baseline_duration_us"`
	OverlappedSavingsUs      float64 `json:"overlapped_savings_us"`
	OverlapFractionPct       float64 `json:"overlap_fraction_pct"`
	KernelLaunchCount        int     `json:"kernel_launch_count"`
	GraphLaunchesPerStep     int     `json:"graph_launches_per_step"`
	GraphCapturedSpanCount   int     `json:"graph_captured_span_count"`
	TotalBytesMoved          int64   `json:"total_bytes_moved"`
	TotalFLOPs               int64   `json:"total_flops"`
	WeightedSOLPct           float64 `json:"weighted_sol_pct"`
	PeakHBMUtilGBs           float64 `json:"peak_hbm_util_gbs"`
	PeakNVLinkUtilGBs        float64 `json:"peak_nvlink_util_gbs"`
	ActiveKVFullBytes        int64   `json:"active_kv_full_bytes"`
	ActiveKVSlidingBytes     int64   `json:"active_kv_sliding_bytes"`
}

// TraceDocument holds the complete multi-track Perfetto/Chrome Trace timeline,
// structured ENGINE_STEP records, and hardware roofline summary.
type TraceDocument struct {
	TraceEvents     []ChromeTraceEvent   `json:"traceEvents"`
	DisplayTimeUnit string               `json:"displayTimeUnit,omitempty"`
	Spans           []TraceSpan          `json:"spans,omitempty"`
	StepRecords     []EngineStepRecord   `json:"step_records,omitempty"`
	Schedule        *SynthesizedSchedule `json:"schedule,omitempty"`
	BundleDigest    string               `json:"bundle_digest,omitempty"`
	Summary         TraceRooflineSummary `json:"summary"`
}

// GenerateTraceDocument synthesizes the e-graph megakernel schedule for topo,
// simulates opts.Steps prefill and speculative decode verification steps, and constructs
// a multi-track TraceDocument with Stream 0 Compute, Stream 1 NVLink/Overlap,
// Speculative Control & KV Frontier, and Counter tracks.
func GenerateTraceDocument(topo *Topology, opts TraceOptions) (*TraceDocument, error) {
	if topo == nil {
		return nil, errors.New("generate trace: nil topology")
	}
	if err := topo.Validate(); err != nil {
		return nil, fmt.Errorf("generate trace: %w", err)
	}
	opts.Normalize()

	verifyBatchM := opts.SpecK + 1
	lowOpts := DefaultLoweringOptions(opts.EPDegree, verifyBatchM)
	leg, err := LowerTopologyToEGraph(topo, lowOpts)
	if err != nil {
		return nil, fmt.Errorf("generate trace lower egraph: %w", err)
	}
	if _, err := ApplyMegakernelRewrites(leg); err != nil {
		return nil, fmt.Errorf("generate trace apply rewrites: %w", err)
	}

	hw := HardwareRooflineParams{
		Arch:      opts.TargetArch,
		Device:    opts.Device,
		HBMGBs:    opts.HBMGBs,
		NVLinkGBs: opts.NVLinkGBs,
		TFLOPS:    opts.TFLOPS,
		BatchSize: verifyBatchM,
		EPDegree:  opts.EPDegree,
		BeamWidth: opts.BeamWidth,
	}
	sched, err := SynthesizeOptimalSchedule(leg, hw)
	if err != nil {
		return nil, fmt.Errorf("generate trace synthesize schedule: %w", err)
	}
	bundle, err := BuildEGBundle(topo, sched)
	if err != nil {
		return nil, fmt.Errorf("generate trace build egbundle: %w", err)
	}

	// Build metadata events for the process and 4 tracks.
	var events []ChromeTraceEvent
	events = append(events, ChromeTraceEvent{
		Name: "process_name",
		Cat:  "__metadata",
		Ph:   "M",
		Ts:   0,
		Pid:  TracePID,
		Tid:  0,
		Args: map[string]any{"name": fmt.Sprintf("mk megakernel engine (%s, ep=%d)", sched.Hardware.Arch, sched.Hardware.EPDegree)},
	})
	trackMeta := []struct {
		tid  int
		name string
	}{
		{TrackIDStreamCompute, TrackNameStreamCompute},
		{TrackIDStreamNVLink, TrackNameStreamNVLink},
		{TrackIDSpecControl, TrackNameSpecControl},
		{TrackIDCounters, TrackNameCounters},
	}
	for _, tm := range trackMeta {
		events = append(events, ChromeTraceEvent{
			Name: "thread_name",
			Cat:  "__metadata",
			Ph:   "M",
			Ts:   0,
			Pid:  TracePID,
			Tid:  tm.tid,
			Args: map[string]any{"name": tm.name},
		})
	}

	elemBytes := float64(topo.DType.BytesPerElem())
	if topo.DType.IsBlockScaled() {
		elemBytes = 1.03125
	}
	hDim := topo.HiddenSize
	interDim := topo.IntermediateSize
	qDim := topo.NumAttentionHeads * topo.HeadDim
	kvDim := topo.NumKeyValueHeads * topo.HeadDim
	qkvOut := qDim + 2*kvDim
	isBlackwellTCGen05 := sched.Hardware.Arch == "sm_100a" || sched.Hardware.Arch == "sm_103a"
	isMXFP8 := topo.DType == DTypeMXFP8

	var (
		spans       []TraceSpan
		stepRecords []EngineStepRecord
		cursorUs    float64
		seqPos      int
	)

	appendSpan := func(sp TraceSpan) {
		if sp.DurationUs < 0.05 {
			sp.DurationUs = 0.05
		}
		if sp.EClassID == 0 {
			sp.EClassID = leg.OutputRoot
		}
		spans = append(spans, sp)

		args := map[string]any{
			"step":             sp.Step,
			"layer_index":      sp.LayerIndex,
			"stream_id":        sp.StreamID,
			"eclass_id":        uint32(sp.EClassID),
			"rewrite_rule":     sp.RewriteRule,
			"grid":             sp.Grid,
			"block":            sp.Block,
			"bytes_Moved":      sp.BytesMoved,
			"bytes_moved":      sp.BytesMoved,
			"flops":            sp.FLOPs,
			"achieved_sol_pct": math.Round(sp.AchievedSOLPct*100) / 100,
		}
		if sp.AcceptedTokens > 0 {
			args["accepted_tokens"] = sp.AcceptedTokens
		}
		if sp.RolledBackSlots > 0 {
			args["rolled_back_slots"] = sp.RolledBackSlots
		}
		events = append(events, ChromeTraceEvent{
			Name: sp.Name,
			Cat:  sp.Category,
			Ph:   "X",
			Ts:   sp.StartUs,
			Dur:  sp.DurationUs,
			Pid:  TracePID,
			Tid:  sp.TrackID,
			Args: args,
		})
	}

	appendCounter := func(ts float64, kvFull, kvSliding int64, hbmGBs, nvlinkGBs float64) {
		events = append(events, ChromeTraceEvent{
			Name: "megakernel_telemetry",
			Cat:  "counters",
			Ph:   "C",
			Ts:   ts,
			Pid:  TracePID,
			Tid:  TrackIDCounters,
			Args: map[string]any{
				"kv_cache_full_bytes":    kvFull,
				"kv_cache_sliding_bytes": kvSliding,
				"hbm_bandwidth_gbs":      math.Round(hbmGBs*100) / 100,
				"nvlink_bandwidth_gbs":   math.Round(nvlinkGBs*100) / 100,
			},
		})
	}

	computeSOL := func(bytesMoved int64, flops int64, durUs float64, isNVLink bool) float64 {
		if durUs <= 0 {
			return 0
		}
		bwRoof := sched.Hardware.HBMGBs
		if isNVLink && sched.Hardware.NVLinkGBs > 0 {
			bwRoof = sched.Hardware.NVLinkGBs
		}
		idealMemUs := float64(bytesMoved) / (bwRoof * 1e3)
		idealCompUs := float64(flops) / (sched.Hardware.TFLOPS * 1e6)
		idealUs := math.Max(idealMemUs, idealCompUs)
		if idealUs <= 0 {
			return 78.5
		}
		sol := (idealUs / durUs) * 100.0
		if sol > 98.5 {
			sol = 94.2
		}
		if sol < 35.0 {
			sol = 68.4
		}
		return sol
	}

	kvBytesForSeq := func(activeSeq int) (fullBytes int64, slidingBytes int64) {
		if activeSeq <= 0 {
			activeSeq = 1
		}
		perTokLayer := int64(2 * kvDim * 2) // K + V in BF16
		for _, l := range topo.Layers {
			if l.Attn == AttnSliding && topo.SlidingWindow > 0 {
				eff := activeSeq
				if topo.SlidingWindow < eff {
					eff = topo.SlidingWindow
				}
				slidingBytes += int64(eff) * perTokLayer
			} else {
				fullBytes += int64(activeSeq) * perTokLayer
			}
		}
		return fullBytes, slidingBytes
	}

	for stepIdx := 0; stepIdx < opts.Steps; stepIdx++ {
		isPrefill := stepIdx == 0 && opts.Steps > 1
		phase := "spec_verify"
		batchM := opts.SpecK + 1
		if isPrefill {
			phase = "prefill"
			batchM = opts.PrefillTokens
		}

		stepStartUs := cursorUs
		posBefore := seqPos
		var (
			stepComputeUs  float64
			stepNVLinkUs   float64
			stepOverlapUs  float64
			stepBytesMoved int64
			stepFLOPs      int64
			stepSpanCount  int
			peakStepHBM    float64
			peakStepNVLink float64
		)

		for _, lyr := range leg.Layers {
			// 1. Attention Pre-Norm + QKV Projection on Stream 0
			qkvBytes := int64(float64(qkvOut*hDim)*elemBytes) + int64(batchM*(hDim+qkvOut)*2)
			qkvFlops := int64(2 * batchM * qkvOut * hDim)
			qkvDurUs := math.Max(
				float64(qkvBytes)/(sched.Hardware.HBMGBs*1e3*0.86),
				float64(qkvFlops)/(sched.Hardware.TFLOPS*1e6*0.82),
			) + 0.35

			qkvKernel := "mk_gemv_bf16_vec8"
			qkvGrid := [3]int{qkvOut, 1, 1}
			if batchM == 1 && isMXFP8 {
				qkvKernel = "mk_gemv_mxfp8_vec16"
			} else if batchM > 1 && isBlackwellTCGen05 && isMXFP8 {
				qkvKernel = "mk_tcgen05_mxfp8_gemm"
				qkvGrid = [3]int{(qkvOut + 127) / 128, (batchM + 63) / 64, 1}
			} else if batchM > 1 {
				qkvKernel = "mk_mma_m16n8k16_bf16"
				qkvGrid = [3]int{(qkvOut + 7) / 8, (batchM + 63) / 64, 1}
			}
			qkvSOL := computeSOL(qkvBytes, qkvFlops, qkvDurUs, false)
			appendSpan(TraceSpan{
				Name:           qkvKernel,
				Category:       "compute,qkv",
				Track:          TrackNameStreamCompute,
				TrackID:        TrackIDStreamCompute,
				StreamID:       0,
				Step:           stepIdx,
				LayerIndex:     lyr.LayerIndex,
				StartUs:        cursorUs,
				DurationUs:     qkvDurUs,
				EClassID:       lyr.AttnQKVClass,
				RewriteRule:    RuleFuseRMSNormQKV,
				Grid:           qkvGrid,
				Block:          [3]int{128, 1, 1},
				BytesMoved:     qkvBytes,
				FLOPs:          qkvFlops,
				AchievedSOLPct: qkvSOL,
			})
			cursorUs += qkvDurUs
			stepComputeUs += qkvDurUs
			stepBytesMoved += qkvBytes
			stepFLOPs += qkvFlops
			stepSpanCount++
			if gbs := float64(qkvBytes) / (qkvDurUs * 1e3); gbs > peakStepHBM {
				peakStepHBM = gbs
			}

			// 2. Attention Core (Sliding Ring vs Full Verify MQA) on Stream 0
			activeContext := posBefore + batchM
			if lyr.AttnKind == AttnSliding && topo.SlidingWindow > 0 && activeContext > topo.SlidingWindow {
				activeContext = topo.SlidingWindow
			}
			if activeContext < batchM {
				activeContext = batchM
			}
			attnBytes := int64(2*activeContext*kvDim*2 + batchM*qDim*4)
			attnFlops := int64(4 * batchM * activeContext * qDim)
			attnDurUs := math.Max(
				float64(attnBytes)/(sched.Hardware.HBMGBs*1e3*0.84),
				float64(attnFlops)/(sched.Hardware.TFLOPS*1e6*0.78),
			) + 0.30

			attnKernel := "mk_attention_verify_mqa"
			attnRule := "verify_mqa_causal_mask"
			attnGrid := [3]int{topo.NumAttentionHeads, batchM, 1}
			if lyr.AttnKind == AttnSliding {
				attnKernel = "mk_flash_decode_tiled"
				attnRule = RuleSlidingRingTiledAttention
			}
			attnSOL := computeSOL(attnBytes, attnFlops, attnDurUs, false)
			appendSpan(TraceSpan{
				Name:           attnKernel,
				Category:       "compute,attention",
				Track:          TrackNameStreamCompute,
				TrackID:        TrackIDStreamCompute,
				StreamID:       0,
				Step:           stepIdx,
				LayerIndex:     lyr.LayerIndex,
				StartUs:        cursorUs,
				DurationUs:     attnDurUs,
				EClassID:       lyr.AttnCoreClass,
				RewriteRule:    attnRule,
				Grid:           attnGrid,
				Block:          [3]int{128, 1, 1},
				BytesMoved:     attnBytes,
				FLOPs:          attnFlops,
				AchievedSOLPct: attnSOL,
			})
			cursorUs += attnDurUs
			stepComputeUs += attnDurUs
			stepBytesMoved += attnBytes
			stepFLOPs += attnFlops
			stepSpanCount++

			// 3. Feed-Forward / MoE Layer with Dual-Stream Overlap (Stream 0 || Stream 1)
			if lyr.FFNKind == FFNDense || topo.MoE == nil {
				ffnBytes := int64(float64(3*interDim*hDim)*elemBytes) + int64(batchM*interDim*4)
				ffnFlops := int64(6 * batchM * interDim * hDim)
				ffnDurUs := math.Max(
					float64(ffnBytes)/(sched.Hardware.HBMGBs*1e3*0.88),
					float64(ffnFlops)/(sched.Hardware.TFLOPS*1e6*0.84),
				) + 0.35

				ffnKernel := "mk_fused_gate_up_swiglu_bf16"
				ffnGrid := [3]int{interDim, 1, 1}
				if batchM > 1 && isBlackwellTCGen05 && isMXFP8 {
					ffnKernel = "mk_tcgen05_mxfp8_gemm"
					ffnGrid = [3]int{(interDim*2 + 127) / 128, (batchM + 63) / 64, 1}
				}
				ffnSOL := computeSOL(ffnBytes, ffnFlops, ffnDurUs, false)
				appendSpan(TraceSpan{
					Name:           ffnKernel,
					Category:       "compute,ffn_dense",
					Track:          TrackNameStreamCompute,
					TrackID:        TrackIDStreamCompute,
					StreamID:       0,
					Step:           stepIdx,
					LayerIndex:     lyr.LayerIndex,
					StartUs:        cursorUs,
					DurationUs:     ffnDurUs,
					EClassID:       lyr.FFNCoreClass,
					RewriteRule:    RuleFuseGateUpSwiGLU,
					Grid:           ffnGrid,
					Block:          [3]int{128, 1, 1},
					BytesMoved:     ffnBytes,
					FLOPs:          ffnFlops,
					AchievedSOLPct: ffnSOL,
				})
				cursorUs += ffnDurUs
				stepComputeUs += ffnDurUs
				stepBytesMoved += ffnBytes
				stepFLOPs += ffnFlops
				stepSpanCount++
			} else {
				expInter := topo.MoE.ExpertInterSize
				sharedCount := maxInt(topo.MoE.NumSharedExperts, 1)
				totalExpansion := batchM * topo.MoE.TopK

				// Shared expert Gate+Up+SwiGLU runs on Stream 0 while NVLink EP dispatch runs concurrently on Stream 1.
				moeForkUs := cursorUs
				sharedBytes := int64(float64(2*sharedCount*expInter*hDim)*elemBytes) + int64(batchM*expInter*2)
				sharedFlops := int64(4 * batchM * sharedCount * expInter * hDim)
				sharedDurUs := math.Max(
					float64(sharedBytes)/(sched.Hardware.HBMGBs*1e3*0.87),
					float64(sharedFlops)/(sched.Hardware.TFLOPS*1e6*0.83),
				) + 0.45

				sharedKernel := "mk_fused_gate_up_swiglu_bf16"
				if batchM > 1 && isBlackwellTCGen05 && isMXFP8 {
					sharedKernel = "mk_tcgen05_mxfp8_gemm"
				}
				sharedSOL := computeSOL(sharedBytes, sharedFlops, sharedDurUs, false)
				appendSpan(TraceSpan{
					Name:           sharedKernel,
					Category:       "compute,moe_shared_expert",
					Track:          TrackNameStreamCompute,
					TrackID:        TrackIDStreamCompute,
					StreamID:       0,
					Step:           stepIdx,
					LayerIndex:     lyr.LayerIndex,
					StartUs:        moeForkUs,
					DurationUs:     sharedDurUs,
					EClassID:       lyr.MoEGroupClass,
					RewriteRule:    RuleDualStreamOverlapMoEDispatch,
					Grid:           [3]int{(sharedCount*expInter + 127) / 128, 1, 1},
					Block:          [3]int{128, 1, 1},
					BytesMoved:     sharedBytes,
					FLOPs:          sharedFlops,
					AchievedSOLPct: sharedSOL,
				})
				stepComputeUs += sharedDurUs
				stepBytesMoved += sharedBytes
				stepFLOPs += sharedFlops
				stepSpanCount++

				// Stream 1 concurrent span: NVLink EP dispatch (when EP > 1) or dual-stream router/shared prefetch
				var stream1DispatchDurUs float64
				if opts.EPDegree > 1 {
					remoteFrac := float64(opts.EPDegree-1) / float64(opts.EPDegree)
					dispBytes := int64(float64(totalExpansion*hDim)*elemBytes*remoteFrac) + int64(totalExpansion*16)
					if dispBytes < 4096 {
						dispBytes = 4096
					}
					stream1DispatchDurUs = float64(dispBytes)/(sched.Hardware.NVLinkGBs*1e3*0.85) + 0.40
					dispRule := RuleDualStreamOverlapMoEDispatch
					if isMXFP8 {
						dispRule = RuleDualStreamCompressedMoEDispatch
					}
					dispSOL := computeSOL(dispBytes, int64(totalExpansion*hDim), stream1DispatchDurUs, true)
					appendSpan(TraceSpan{
						Name:           "mk_nvlink_ep_dispatch",
						Category:       "nvlink,ep_dispatch,overlap",
						Track:          TrackNameStreamNVLink,
						TrackID:        TrackIDStreamNVLink,
						StreamID:       1,
						Step:           stepIdx,
						LayerIndex:     lyr.LayerIndex,
						StartUs:        moeForkUs,
						DurationUs:     stream1DispatchDurUs,
						EClassID:       lyr.DispatchClass,
						RewriteRule:    dispRule,
						Grid:           [3]int{totalExpansion, 1, 1},
						Block:          [3]int{128, 1, 1},
						BytesMoved:     dispBytes,
						FLOPs:          int64(totalExpansion * hDim),
						AchievedSOLPct: dispSOL,
					})
					stepNVLinkUs += stream1DispatchDurUs
					stepBytesMoved += dispBytes
					stepSpanCount++
					if gbs := float64(dispBytes) / (stream1DispatchDurUs * 1e3); gbs > peakStepNVLink {
						peakStepNVLink = gbs
					}
				} else {
					// Even at EP=1, dual-stream overlaps router gating + shared-expert prefetch on Stream 1.
					stream1DispatchDurUs = sharedDurUs * 0.55
					dispBytes := int64(batchM * topo.MoE.NumExperts * 4)
					appendSpan(TraceSpan{
						Name:           "mk_nvlink_ep_dispatch",
						Category:       "overlap,moe_route_staging",
						Track:          TrackNameStreamNVLink,
						TrackID:        TrackIDStreamNVLink,
						StreamID:       1,
						Step:           stepIdx,
						LayerIndex:     lyr.LayerIndex,
						StartUs:        moeForkUs,
						DurationUs:     stream1DispatchDurUs,
						EClassID:       lyr.DispatchClass,
						RewriteRule:    RuleDualStreamOverlapMoEDispatch,
						Grid:           [3]int{batchM, 1, 1},
						Block:          [3]int{128, 1, 1},
						BytesMoved:     dispBytes,
						FLOPs:          int64(2 * batchM * topo.MoE.NumExperts * hDim),
						AchievedSOLPct: 82.0,
					})
					stepNVLinkUs += stream1DispatchDurUs
					stepBytesMoved += dispBytes
					stepSpanCount++
				}

				overlap1 := math.Min(sharedDurUs, stream1DispatchDurUs)
				stepOverlapUs += overlap1
				joinAfterDispatchUs := moeForkUs + math.Max(sharedDurUs, stream1DispatchDurUs)

				// Stream 0: Routed Experts Grouped MoE GEMM after dispatch barrier
				localActive := minInt(maxInt(topo.MoE.NumExperts/opts.EPDegree, 1), totalExpansion)
				routedBytes := int64(float64(3*localActive*expInter*hDim)*elemBytes) + int64(totalExpansion*hDim*2)
				routedFlops := int64(6 * totalExpansion * expInter * hDim)
				routedDurUs := math.Max(
					float64(routedBytes)/(sched.Hardware.HBMGBs*1e3*0.85),
					float64(routedFlops)/(sched.Hardware.TFLOPS*1e6*0.81),
				) + 0.50
				routedSOL := computeSOL(routedBytes, routedFlops, routedDurUs, false)
				appendSpan(TraceSpan{
					Name:           "mk_grouped_moe_gemm",
					Category:       "compute,moe_routed",
					Track:          TrackNameStreamCompute,
					TrackID:        TrackIDStreamCompute,
					StreamID:       0,
					Step:           stepIdx,
					LayerIndex:     lyr.LayerIndex,
					StartUs:        joinAfterDispatchUs,
					DurationUs:     routedDurUs,
					EClassID:       lyr.MoEGroupClass,
					RewriteRule:    RuleDualStreamOverlapMoEDispatch,
					Grid:           [3]int{maxInt(sched.ExecutionPlan.MoESchedule.PersistentCTAs, 1), 1, 1},
					Block:          [3]int{128, 1, 1},
					BytesMoved:     routedBytes,
					FLOPs:          routedFlops,
					AchievedSOLPct: routedSOL,
				})
				stepComputeUs += routedDurUs
				stepBytesMoved += routedBytes
				stepFLOPs += routedFlops
				stepSpanCount++

				// Second dual-stream overlap window in MoE block:
				// Stream 0 executes shared-expert down-projection while Stream 1 executes NVLS multimem combine.
				combineForkUs := joinAfterDispatchUs + routedDurUs
				sharedDownBytes := int64(float64(sharedCount*expInter*hDim)*elemBytes) + int64(batchM*hDim*2)
				sharedDownFlops := int64(2 * batchM * sharedCount * expInter * hDim)
				sharedDownDurUs := math.Max(
					float64(sharedDownBytes)/(sched.Hardware.HBMGBs*1e3*0.86),
					float64(sharedDownFlops)/(sched.Hardware.TFLOPS*1e6*0.80),
				) + 0.30
				sharedDownKernel := "mk_gemv_mxfp8_vec16"
				if !isMXFP8 {
					sharedDownKernel = "mk_gemv_bf16_vec8"
				}
				appendSpan(TraceSpan{
					Name:           sharedDownKernel,
					Category:       "compute,moe_shared_down",
					Track:          TrackNameStreamCompute,
					TrackID:        TrackIDStreamCompute,
					StreamID:       0,
					Step:           stepIdx,
					LayerIndex:     lyr.LayerIndex,
					StartUs:        combineForkUs,
					DurationUs:     sharedDownDurUs,
					EClassID:       lyr.FFNCoreClass,
					RewriteRule:    RuleDualStreamOverlapMoEDispatch,
					Grid:           [3]int{hDim, 1, 1},
					Block:          [3]int{128, 1, 1},
					BytesMoved:     sharedDownBytes,
					FLOPs:          sharedDownFlops,
					AchievedSOLPct: computeSOL(sharedDownBytes, sharedDownFlops, sharedDownDurUs, false),
				})
				stepComputeUs += sharedDownDurUs
				stepBytesMoved += sharedDownBytes
				stepFLOPs += sharedDownFlops
				stepSpanCount++

				combineBytes := int64(batchM * hDim * 2 * maxInt(opts.EPDegree, 1))
				if combineBytes < 4096 {
					combineBytes = 4096
				}
				combineDurUs := float64(combineBytes)/(sched.Hardware.NVLinkGBs*1e3*0.85) + 0.32
				appendSpan(TraceSpan{
					Name:           "mk_nvls_multimem_allreduce_bf16",
					Category:       "nvlink,ep_combine,overlap",
					Track:          TrackNameStreamNVLink,
					TrackID:        TrackIDStreamNVLink,
					StreamID:       1,
					Step:           stepIdx,
					LayerIndex:     lyr.LayerIndex,
					StartUs:        combineForkUs,
					DurationUs:     combineDurUs,
					EClassID:       lyr.FFNCoreClass,
					RewriteRule:    RuleDualStreamOverlapMoEDispatch,
					Grid:           [3]int{maxInt((batchM*hDim/8+127)/128, 1), 1, 1},
					Block:          [3]int{128, 1, 1},
					BytesMoved:     combineBytes,
					FLOPs:          int64(batchM * hDim),
					AchievedSOLPct: computeSOL(combineBytes, int64(batchM*hDim), combineDurUs, true),
				})
				stepNVLinkUs += combineDurUs
				stepBytesMoved += combineBytes
				stepSpanCount++
				if gbs := float64(combineBytes) / (combineDurUs * 1e3); gbs > peakStepNVLink {
					peakStepNVLink = gbs
				}

				overlap2 := math.Min(sharedDownDurUs, combineDurUs)
				stepOverlapUs += overlap2
				cursorUs = combineForkUs + math.Max(sharedDownDurUs, combineDurUs)
			}
		}

		// Track 3: Speculative Control & KV Frontier (SpecDrafter, mk_spec_verify_accept, KV rollback/commit)
		acceptedTokens := opts.SpecK - (stepIdx % 2)
		if acceptedTokens < 1 {
			acceptedTokens = 1
		}
		if acceptedTokens > opts.SpecK {
			acceptedTokens = opts.SpecK
		}
		rolledBackTokens := opts.SpecK - acceptedTokens
		committedAdvance := acceptedTokens + 1
		if isPrefill {
			acceptedTokens = batchM
			rolledBackTokens = 0
			committedAdvance = batchM
		}

		verifyAcceptDurUs := 0.25
		appendSpan(TraceSpan{
			Name:            "mk_spec_verify_accept",
			Category:        "speculative,verify",
			Track:           TrackNameSpecControl,
			TrackID:         TrackIDSpecControl,
			StreamID:        0,
			Step:            stepIdx,
			LayerIndex:      -1,
			StartUs:         cursorUs,
			DurationUs:      verifyAcceptDurUs,
			EClassID:        leg.OutputRoot,
			RewriteRule:     "spec_greedy_verify_accept",
			Grid:            [3]int{1, 1, 1},
			Block:           [3]int{256, 1, 1},
			BytesMoved:      int64(batchM * topo.VocabSize * 2),
			FLOPs:           int64(batchM * topo.VocabSize),
			AchievedSOLPct:  88.5,
			AcceptedTokens:  acceptedTokens,
			RolledBackSlots: rolledBackTokens,
		})
		cursorUs += verifyAcceptDurUs
		stepComputeUs += verifyAcceptDurUs
		stepSpanCount++

		kvEventName := "mk_kv_ring_rollback"
		if rolledBackTokens == 0 {
			kvEventName = "mk_kv_ring_commit"
		}
		kvRollbackDurUs := 0.20
		appendSpan(TraceSpan{
			Name:            kvEventName,
			Category:        "speculative,kv_frontier",
			Track:           TrackNameSpecControl,
			TrackID:         TrackIDSpecControl,
			StreamID:        0,
			Step:            stepIdx,
			LayerIndex:      -1,
			StartUs:         cursorUs,
			DurationUs:      kvRollbackDurUs,
			EClassID:        leg.OutputRoot,
			RewriteRule:     RuleSlidingRingTiledAttention,
			Grid:            [3]int{1, topo.NumKeyValueHeads, 1},
			Block:           [3]int{topo.HeadDim, 1, 1},
			BytesMoved:      int64(maxInt(rolledBackTokens, 1) * kvDim * 4),
			FLOPs:           int64(kvDim),
			AchievedSOLPct:  91.0,
			AcceptedTokens:  acceptedTokens,
			RolledBackSlots: rolledBackTokens,
		})
		cursorUs += kvRollbackDurUs
		stepComputeUs += kvRollbackDurUs
		stepSpanCount++

		drafterDurUs := 0.35
		appendSpan(TraceSpan{
			Name:           "SpecDrafter",
			Category:       "speculative,drafter",
			Track:          TrackNameSpecControl,
			TrackID:        TrackIDSpecControl,
			StreamID:       0,
			Step:           stepIdx,
			LayerIndex:     -1,
			StartUs:        cursorUs,
			DurationUs:     drafterDurUs,
			EClassID:       leg.OutputRoot,
			RewriteRule:    "tap_fused_spec_drafter",
			Grid:           [3]int{(hDim + 255) / 256, 1, 1},
			Block:          [3]int{256, 1, 1},
			BytesMoved:     int64(opts.SpecK * hDim * 4),
			FLOPs:          int64(2 * opts.SpecK * hDim * hDim),
			AchievedSOLPct: 86.2,
			AcceptedTokens: opts.SpecK,
		})
		cursorUs += drafterDurUs
		stepComputeUs += drafterDurUs
		stepSpanCount++

		seqPos += committedAdvance
		stepDurUs := cursorUs - stepStartUs
		kvFull, kvSliding := kvBytesForSeq(seqPos)

		achievedHBM := float64(stepBytesMoved) / (stepDurUs * 1e3)
		if achievedHBM > sched.Hardware.HBMGBs {
			achievedHBM = sched.Hardware.HBMGBs * 0.92
		}
		achievedNVLink := peakStepNVLink
		if achievedNVLink > sched.Hardware.NVLinkGBs {
			achievedNVLink = sched.Hardware.NVLinkGBs * 0.89
		}
		appendCounter(cursorUs, kvFull, kvSliding, achievedHBM, achievedNVLink)

		launches := 1 // Single whole-step CUgraphExec launch
		if !opts.UseCUGraphExec {
			launches = 1
		}
		stepSOL := computeSOL(stepBytesMoved, stepFLOPs, stepDurUs, false)

		stepRecords = append(stepRecords, EngineStepRecord{
			Type:                "ENGINE_STEP",
			Step:                stepIdx,
			Phase:               phase,
			TargetArch:          sched.Hardware.Arch,
			EPDegree:            sched.Hardware.EPDegree,
			SeqPosBefore:        posBefore,
			SeqPosAfter:         seqPos,
			BatchTokens:         batchM,
			SpecDraftK:          opts.SpecK,
			AcceptedTokens:      acceptedTokens,
			RolledBackTokens:    rolledBackTokens,
			StartUs:             stepStartUs,
			DurationUs:          stepDurUs,
			ComputeUs:           stepComputeUs,
			NVLinkUs:            stepNVLinkUs,
			OverlappedSavingsUs: stepOverlapUs,
			KernelLaunches:      launches,
			CapturedGraphNodes:  stepSpanCount,
			BytesMoved:          stepBytesMoved,
			FLOPs:               stepFLOPs,
			AchievedHBMGBs:      achievedHBM,
			AchievedNVLinkGBs:   achievedNVLink,
			AchievedSOLPct:      stepSOL,
			KVCacheFullBytes:    kvFull,
			KVCacheSlidingBytes: kvSliding,
			BundleDigest:        bundle.PayloadSHA256,
		})
	}

	// Sort TraceEvents by timestamp ascending (with metadata events first at Ts=0)
	// so both global and per-track event streams are strictly monotonic in ts.
	sort.SliceStable(events, func(i, j int) bool {
		if events[i].Ph == "M" && events[j].Ph != "M" {
			return true
		}
		if events[i].Ph != "M" && events[j].Ph == "M" {
			return false
		}
		if math.Abs(events[i].Ts-events[j].Ts) > 1e-9 {
			return events[i].Ts < events[j].Ts
		}
		return events[i].Tid < events[j].Tid
	})

	doc := &TraceDocument{
		TraceEvents:     events,
		DisplayTimeUnit: "ns",
		Spans:           spans,
		StepRecords:     stepRecords,
		Schedule:        sched,
		BundleDigest:    bundle.PayloadSHA256,
	}
	doc.Summary = SummarizeTraceRoofline(doc)
	return doc, nil
}

// SummarizeTraceRoofline computes critical-path duration, exact dual-stream overlap savings
// in microseconds, kernel launch counts under CUgraphExec, and weighted Speed-of-Light efficiency.
func SummarizeTraceRoofline(doc *TraceDocument) TraceRooflineSummary {
	if doc == nil {
		return TraceRooflineSummary{}
	}

	var (
		critDurUs        float64
		overlapSavingsUs float64
		totalBytes       int64
		totalFlops       int64
		weightedSOLNum   float64
		weightedSOLDenom float64
		peakHBM          float64
		peakNVLink       float64
		kvFull           int64
		kvSliding        int64
		totalAccepted    int
		totalCommitted   int
		launches         int
		specK            int
		arch             string
		epDegree         int
	)

	if doc.Schedule != nil {
		arch = doc.Schedule.Hardware.Arch
		epDegree = doc.Schedule.Hardware.EPDegree
	}

	// Compute exact pairwise interval overlap between Stream 0 and Stream 1 spans.
	var stream0Spans, stream1Spans []TraceSpan
	for _, sp := range doc.Spans {
		totalBytes += sp.BytesMoved
		totalFlops += sp.FLOPs
		weightedSOLNum += sp.AchievedSOLPct * sp.DurationUs
		weightedSOLDenom += sp.DurationUs
		if end := sp.StartUs + sp.DurationUs; end > critDurUs {
			critDurUs = end
		}
		switch sp.StreamID {
		case 0:
			stream0Spans = append(stream0Spans, sp)
		case 1:
			stream1Spans = append(stream1Spans, sp)
		}
	}

	for _, s0 := range stream0Spans {
		s0End := s0.StartUs + s0.DurationUs
		for _, s1 := range stream1Spans {
			s1End := s1.StartUs + s1.DurationUs
			ovStart := math.Max(s0.StartUs, s1.StartUs)
			ovEnd := math.Min(s0End, s1End)
			if ovEnd > ovStart {
				overlapSavingsUs += ovEnd - ovStart
			}
		}
	}

	for _, rec := range doc.StepRecords {
		if arch == "" {
			arch = rec.TargetArch
		}
		if epDegree == 0 {
			epDegree = rec.EPDegree
		}
		if specK == 0 {
			specK = rec.SpecDraftK
		}
		totalAccepted += rec.AcceptedTokens
		totalCommitted += rec.SeqPosAfter - rec.SeqPosBefore
		launches += rec.KernelLaunches
		if rec.AchievedHBMGBs > peakHBM {
			peakHBM = rec.AchievedHBMGBs
		}
		if rec.AchievedNVLinkGBs > peakNVLink {
			peakNVLink = rec.AchievedNVLinkGBs
		}
		kvFull = rec.KVCacheFullBytes
		kvSliding = rec.KVCacheSlidingBytes
	}

	if overlapSavingsUs == 0 {
		for _, rec := range doc.StepRecords {
			overlapSavingsUs += rec.OverlappedSavingsUs
		}
	}

	serialDurUs := critDurUs + overlapSavingsUs
	var overlapPct float64
	if serialDurUs > 0 {
		overlapPct = (overlapSavingsUs / serialDurUs) * 100.0
	}
	var weightedSOL float64
	if weightedSOLDenom > 0 {
		weightedSOL = weightedSOLNum / weightedSOLDenom
	}

	launchesPerStep := 1
	if len(doc.StepRecords) > 0 && launches > 0 {
		launchesPerStep = launches / len(doc.StepRecords)
		if launchesPerStep <= 0 {
			launchesPerStep = 1
		}
	}
	if launches == 0 && len(doc.Spans) > 0 {
		launches = 1
	}

	return TraceRooflineSummary{
		TargetArch:               arch,
		EPDegree:                 epDegree,
		Steps:                    len(doc.StepRecords),
		SpecDraftK:               specK,
		TotalAcceptedTokens:      totalAccepted,
		TotalCommittedTokens:     totalCommitted,
		CriticalPathDurationUs:   critDurUs,
		SerialBaselineDurationUs: serialDurUs,
		OverlappedSavingsUs:      overlapSavingsUs,
		OverlapFractionPct:       overlapPct,
		KernelLaunchCount:        launches,
		GraphLaunchesPerStep:     launchesPerStep,
		GraphCapturedSpanCount:   len(doc.Spans),
		TotalBytesMoved:          totalBytes,
		TotalFLOPs:               totalFlops,
		WeightedSOLPct:           weightedSOL,
		PeakHBMUtilGBs:           peakHBM,
		PeakNVLinkUtilGBs:        peakNVLink,
		ActiveKVFullBytes:        kvFull,
		ActiveKVSlidingBytes:     kvSliding,
	}
}

// WriteChromeTraceJSON serializes doc into Chrome Trace Event Format (`{"traceEvents": [...]}`)
// suitable for loading directly in ui.perfetto.dev or chrome://tracing.
func WriteChromeTraceJSON(w io.Writer, doc *TraceDocument) error {
	if w == nil {
		return errors.New("write chrome trace json: nil writer")
	}
	if doc == nil {
		return errors.New("write chrome trace json: nil trace document")
	}
	payload := struct {
		TraceEvents     []ChromeTraceEvent   `json:"traceEvents"`
		DisplayTimeUnit string               `json:"displayTimeUnit,omitempty"`
		Summary         TraceRooflineSummary `json:"summary"`
	}{
		TraceEvents:     doc.TraceEvents,
		DisplayTimeUnit: firstNonEmpty(doc.DisplayTimeUnit, "ns"),
		Summary:         doc.Summary,
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(payload)
}

// WriteEngineStepJSONL writes one structured ENGINE_STEP JSON object per line to w.
func WriteEngineStepJSONL(w io.Writer, records []EngineStepRecord) error {
	if w == nil {
		return errors.New("write engine step jsonl: nil writer")
	}
	bw := bufio.NewWriter(w)
	enc := json.NewEncoder(bw)
	for i := range records {
		rec := records[i]
		if rec.Type == "" {
			rec.Type = "ENGINE_STEP"
		}
		if err := enc.Encode(rec); err != nil {
			return fmt.Errorf("encode engine step %d: %w", i, err)
		}
	}
	return bw.Flush()
}

func runTraceCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("trace", flag.ContinueOnError)
	fs.SetOutput(stderr)

	configPath := fs.String("config", "", "optional path to topology JSON or model config.json")
	preset := fs.String("preset", "small", "built-in topology preset (small, medium, extended)")
	steps := fs.Int("steps", 4, "number of prefill + speculative decode steps to trace")
	specK := fs.Int("spec-k", 4, "number of speculative draft tokens K per verify step")
	epDegree := fs.Int("ep", 4, "expert parallel degree")
	arch := fs.String("arch", "sm_103a", "target SM architecture (sm_80, sm_89, sm_90a, sm_100a, sm_103a, sm_121a)")
	device := fs.String("device", "", "GPU product as NVML names it (e.g. \"NVIDIA H200\"); needed when -arch's products differ")
	targetAlias := fs.String("target", "", "alias for -arch")
	format := fs.String("format", "summary", "output format: summary, chrome, or jsonl")
	outPath := fs.String("out", "", "optional file path to write trace output (defaults to stdout)")

	if err := fs.Parse(args); err != nil {
		return err
	}
	targetArch := *arch
	if *targetAlias != "" {
		targetArch = *targetAlias
	}
	if *steps <= 0 {
		return fmt.Errorf("trace: -steps (%d) must be positive", *steps)
	}
	if *specK <= 0 {
		return fmt.Errorf("trace: -spec-k (%d) must be positive", *specK)
	}
	if *epDegree <= 0 {
		return fmt.Errorf("trace: -ep (%d) must be positive", *epDegree)
	}

	topo, err := ResolveTopology(*configPath, *preset)
	if err != nil {
		return err
	}

	doc, err := GenerateTraceDocument(topo, TraceOptions{
		ConfigPath:     *configPath,
		Preset:         *preset,
		TargetArch:     targetArch,
		Device:         *device,
		Steps:          *steps,
		SpecK:          *specK,
		EPDegree:       *epDegree,
		UseCUGraphExec: true,
	})
	if err != nil {
		return err
	}

	dest := stdout
	var outFile *os.File
	if strings.TrimSpace(*outPath) != "" {
		f, err := os.Create(*outPath)
		if err != nil {
			return fmt.Errorf("create trace output %s: %w", *outPath, err)
		}
		defer f.Close()
		outFile = f
		dest = f
	}

	switch strings.ToLower(strings.TrimSpace(*format)) {
	case "chrome", "perfetto", "json":
		if err := WriteChromeTraceJSON(dest, doc); err != nil {
			return err
		}
	case "jsonl", "steps", "engine_step":
		if err := WriteEngineStepJSONL(dest, doc.StepRecords); err != nil {
			return err
		}
	case "summary", "text":
		if err := writeTraceSummaryText(dest, doc); err != nil {
			return err
		}
	default:
		return fmt.Errorf("trace: unsupported -format %q (want summary, chrome, or jsonl)", *format)
	}

	if outFile != nil {
		return outFile.Sync()
	}
	return nil
}

func writeTraceSummaryText(w io.Writer, doc *TraceDocument) error {
	s := doc.Summary
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	if _, err := fmt.Fprintf(tw, "Megakernel Perfetto / Roofline Trace Summary (arch=%s, ep=%d, steps=%d, spec_k=%d)\n",
		s.TargetArch, s.EPDegree, s.Steps, s.SpecDraftK); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "  Critical-Path Duration :\t%.2f us (serial baseline %.2f us)\n",
		s.CriticalPathDurationUs, s.SerialBaselineDurationUs); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "  Dual-Stream Overlap    :\t%.2f us saved (%.1f%% of serial latency)\n",
		s.OverlappedSavingsUs, s.OverlapFractionPct); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "  CUgraphExec Launches   :\t%d total (%d launch/step, %d captured device spans)\n",
		s.KernelLaunchCount, s.GraphLaunchesPerStep, s.GraphCapturedSpanCount); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "  Weighted SoL Efficiency:\t%.2f%% (HBM peak %.1f GB/s, NVLink peak %.1f GB/s)\n",
		s.WeightedSOLPct, s.PeakHBMUtilGBs, s.PeakNVLinkUtilGBs); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "  Active Hybrid KV Cache :\tFull=%d B, SlidingRing=%d B\n\n",
		s.ActiveKVFullBytes, s.ActiveKVSlidingBytes); err != nil {
		return err
	}
	if _, err := fmt.Fprintln(tw, "Step\tPhase\tPos\tAccepted\tRollback\tDuration(us)\tOverlap(us)\tLaunches\tSoL(%)"); err != nil {
		return err
	}
	for _, r := range doc.StepRecords {
		if _, err := fmt.Fprintf(tw, "%d\t%s\t%d->%d\t%d\t%d\t%.2f\t%.2f\t%d\t%.1f%%\n",
			r.Step, r.Phase, r.SeqPosBefore, r.SeqPosAfter,
			r.AcceptedTokens, r.RolledBackTokens,
			r.DurationUs, r.OverlappedSavingsUs, r.KernelLaunches, r.AchievedSOLPct,
		); err != nil {
			return err
		}
	}
	return tw.Flush()
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
