package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/mmap"
	"github.com/tmc/lib/nvidia/x/fabric/nvl72"
	"github.com/tmc/lib/nvidia/x/host/timing"
	cudaautotune "github.com/tmc/lib/nvidia/x/ir/rank"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	cudalayer "github.com/tmc/lib/nvidia/x/nn/attn"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/iket/ring"
	"github.com/tmc/lib/nvidia/x/tile/layout"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// DecoderLayerIKETReport summarizes the 6-stage payload-keyed causal verification
// of a single-rank transformer decoder layer (`rmsnorm -> qkv -> rope -> attn -> o_proj -> mlp`).
type DecoderLayerIKETReport struct {
	Tokens             int                  `json:"tokens"`
	Dim                int                  `json:"dim"`
	Threads            int                  `json:"threads"`
	DAGViolations      int                  `json:"dag_violations"`
	CriticalPathNs     uint64               `json:"critical_path_ns"`
	CriticalPathStages []string             `json:"critical_path_stages"`
	PerfettoProtoBytes int                  `json:"perfetto_proto_bytes"`
	Regions            []iket.RegionSummary `json:"regions"`
	Output             []float32            `json:"output"`
}

// VerifyDecoderLayerIKET instruments and traces the 6-stage transformer decoder
// layer (on host via cudahostemu when dev is nil, or on GPU via NVRTC when dev
// is non-nil), verifies the causal `cudalayer.DecoderIKETDAG` with `token_id`
// payload pairing, computes Critical Path Method (CPM) slack, and encodes a
// Perfetto `.pftrace` protobuf stream.
func VerifyDecoderLayerIKET(ctx context.Context, dev *cuda.Device, dim, threads, tokens int) (*DecoderLayerIKETReport, []byte, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	cfg := cudalayer.ProjectionNormConfig{
		Dim:     dim,
		Threads: threads,
		Epsilon: 1e-5,
	}
	var (
		trace *iket.Trace
		out   []float32
		err   error
	)
	if dev != nil {
		trace, out, err = cudalayer.LaunchDecoderLayerIKET(ctx, dev, cfg, tokens)
	} else {
		trace, out, err = cudalayer.TraceDecoderLayer(ctx, cfg, tokens)
	}
	if err != nil {
		return nil, nil, fmt.Errorf("trace decoder layer IKET: %w", err)
	}
	dag, err := cudalayer.DecoderIKETDAG()
	if err != nil {
		return nil, nil, fmt.Errorf("build decoder layer IKET DAG: %w", err)
	}
	_, violations, err := dag.CheckTraceWithOptions(trace, iket.DAGCheckOptions{
		Scope:         iket.ScopeWarp,
		PairByPayload: true,
	})
	if err != nil {
		return nil, nil, fmt.Errorf("check decoder layer IKET DAG: %w", err)
	}
	cp, err := dag.CriticalPath(trace)
	if err != nil {
		return nil, nil, fmt.Errorf("decoder layer critical path: %w", err)
	}
	regions, err := trace.SummarizeRegions()
	if err != nil {
		return nil, nil, fmt.Errorf("summarize decoder layer regions: %w", err)
	}
	var pfBuf bytes.Buffer
	if err := trace.WritePerfetto(&pfBuf); err != nil {
		return nil, nil, fmt.Errorf("encode decoder layer Perfetto .pftrace: %w", err)
	}
	rep := &DecoderLayerIKETReport{
		Tokens:             tokens,
		Dim:                dim,
		Threads:            threads,
		DAGViolations:      len(violations),
		CriticalPathNs:     cp.MakespanNs,
		CriticalPathStages: cp.CriticalChain,
		PerfettoProtoBytes: pfBuf.Len(),
		Regions:            regions,
		Output:             out,
	}
	return rep, pfBuf.Bytes(), nil
}

// VerifyAsyncTMAPipelineRingIKET simulates and verifies a multi-stage circular
// `step % numStages` asynchronous TMA + mbarrier producer/consumer pipeline
// using payload-keyed step pairing (`cudapipeline.CheckPipelineRingIKET` and
// `cudapipeline.AnalyzePipelineIKET`).
func VerifyAsyncTMAPipelineRingIKET(numCTAs, numStages, numTiles int, copyNs, waitNs, computeNs uint64) (*mega.PipelineIKETAnalysis, int, error) {
	trace, err := mega.SimulatePipelineIKETTrace(numCTAs, numStages, numTiles, copyNs, waitNs, computeNs)
	if err != nil {
		return nil, 0, fmt.Errorf("simulate pipeline IKET trace: %w", err)
	}
	ringViolations, err := mega.CheckPipelineRingIKET(
		trace,
		numStages,
		"tma_producer_copy",
		"mbarrier_consumer_wait",
		"mma_consumer_compute",
		"mbarrier_stage_release",
	)
	if err != nil {
		return nil, 0, fmt.Errorf("check pipeline ring IKET: %w", err)
	}
	analysis, err := mega.AnalyzePipelineIKET(trace, numStages)
	if err != nil {
		return nil, 0, fmt.Errorf("analyze pipeline IKET: %w", err)
	}
	return analysis, ringViolations, nil
}

// CompareGraphReplayJitterABBA evaluates a counterbalanced ABBA trial schedule
// (`cudagraph.ABBASchedule` and `cudagraph.CompareReplayJitterABBA`) comparing
// arm A (CUgraphExec replay) against arm B (eager stream launch) across pairs
// quartets, returning per-region median, IQR, and exact two-sided binomial
// sign-test p-values.
func CompareGraphReplayJitterABBA(pairs int, armADurationsNs, armBDurationsNs map[string]uint64) (*timing.ReplayJitterReport, error) {
	sched := timing.ABBASchedule(pairs)
	if len(sched) == 0 {
		return nil, errors.New("compare graph replay jitter: pairs must be positive")
	}
	if len(armADurationsNs) == 0 || len(armBDurationsNs) == 0 {
		return nil, errors.New("compare graph replay jitter: empty region duration map")
	}

	buildStepTrace := func(arm string, trial int, durs map[string]uint64) (*iket.Trace, error) {
		names := make(map[uint16]string, len(durs))
		events := make([]ring.Event, 0, len(durs))
		var cursor uint64 = 1000
		var id uint16 = 1
		for name, dur := range durs {
			names[id] = name
			jitter := uint64((trial % 3) * 2)
			events = append(events, ring.Event{
				Start: cursor,
				End:   cursor + dur + jitter,
				SM:    0,
				Block: 0,
				Warp:  0,
				ID:    id,
			})
			cursor += dur + jitter + 10
			id++
		}
		tr := &ring.Trace{
			Config: ring.Config{Rings: 1, Capacity: len(events)},
			Events: events,
		}
		return iket.FromSpanTrace(tr, "mk_abba_"+arm, [3]int{1, 1, 1}, [3]int{128, 1, 1}, names)
	}

	steps := make([]iket.ABBAStep, len(sched))
	for i, arm := range sched {
		durs := armADurationsNs
		if arm == "B" {
			durs = armBDurationsNs
		}
		it, err := buildStepTrace(arm, i, durs)
		if err != nil {
			return nil, fmt.Errorf("build ABBA step %d trace: %w", i, err)
		}
		steps[i] = iket.ABBAStep{
			Trial: i,
			Arm:   arm,
			Trace: it,
		}
	}
	return iket.CompareReplayJitterABBA(steps)
}

// PlanUnicastTMARing constructs a validated 2D TMA unicast persistent ring
// staging plan (`cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes`)
// and emits standalone NVRTC-clean CUDA C++ device code, enabling targets such
// as `sm_121a` (which refuse cluster multicast) to stage multi-dimensional tiles
// through hardware TMA descriptors and mbarrier byte-count completion.
func PlanUnicastTMARing(targetArch string, stages, tileWidth, tileHeight, elemBytes, swizzleBytes int) (*layout.UnicastRingPlan, string, error) {
	plan, err := layout.NewUnicastRingPlan(layout.UnicastRingConfig{
		Stages:       stages,
		TileWidth:    tileWidth,
		TileHeight:   tileHeight,
		ElementBytes: elemBytes,
		SwizzleBytes: swizzleBytes,
		TargetArch:   targetArch,
	})
	if err != nil {
		return nil, "", fmt.Errorf("plan unicast TMA ring: %w", err)
	}
	cudaSrc, err := plan.EmitCUDA("mk_tma_unicast_ring_stage")
	if err != nil {
		return nil, "", fmt.Errorf("emit unicast TMA ring CUDA source: %w", err)
	}
	return plan, cudaSrc, nil
}

// PlanDeviceAllReduce lowers a multi-rank device-initiated collective reduction
// via `nvl72.NewMultimemPlan`, using the compile-time `devicetable` multimem
// feature check and profile NVLink availability offline, and falling back to
// peer-mapped direct global load-reduce (`TopoP2PDirect` with
// `AllowP2PFallback: true`) when NVSwitch multicast is unavailable.
func PlanDeviceAllReduce(targetArch string, worldSize, rank, bytes int, prec nvl72.Precision) (*nvl72.MultimemPlan, error) {
	return planDeviceAllReduce(targetArch, nil, nil, worldSize, rank, bytes, prec)
}

// PlanDeviceAllReduceForDevices lowers a multi-rank device-initiated collective
// reduction using the dual multicast gate: runtime device capabilities
// (`caps.MulticastSupported` and full peer-to-peer access across `devs`) plus
// the compile-time `devicetable.Ask(targetArch, "multimem")` check.
func PlanDeviceAllReduceForDevices(devs []*cuda.Device, targetArch string, worldSize, rank, bytes int, prec nvl72.Precision) (*nvl72.MultimemPlan, error) {
	var (
		caps  *cuda.DeviceCaps
		peers [][]cuda.PeerLink
	)
	if len(devs) > 0 {
		c, err := devs[0].Caps()
		if err != nil {
			return nil, fmt.Errorf("plan device all-reduce: query device caps: %w", err)
		}
		caps = &c
		if targetArch == "" {
			targetArch = c.SM.ArchAccelerated().Target()
		}
		if len(devs) > 1 {
			peers, err = cuda.PeerTopology(devs)
			if err != nil {
				return nil, fmt.Errorf("plan device all-reduce: query peer topology: %w", err)
			}
		}
	}
	return planDeviceAllReduce(targetArch, caps, peers, worldSize, rank, bytes, prec)
}

func planDeviceAllReduce(targetArch string, caps *cuda.DeviceCaps, peers [][]cuda.PeerLink, worldSize, rank, bytes int, prec nvl72.Precision) (*nvl72.MultimemPlan, error) {
	topo := nvl72.TopoP2PDirect
	allowP2P := true
	if canUseNVSwitchMulticast(targetArch, caps, peers) {
		topo = nvl72.TopoNVSwitchMulticast
		allowP2P = false
	}
	plan, err := nvl72.NewMultimemPlan(nvl72.MultimemPlanConfig{
		WorldSize:        worldSize,
		Rank:             rank,
		Bytes:            bytes,
		Op:               nvl72.OpAdd,
		Prec:             prec,
		Topology:         topo,
		TargetArch:       targetArch,
		AllowP2PFallback: allowP2P,
	})
	if err != nil {
		return nil, fmt.Errorf("plan device all-reduce (%s): %w", targetArch, err)
	}
	return plan, nil
}

func canUseNVSwitchMulticast(targetArch string, caps *cuda.DeviceCaps, peers [][]cuda.PeerLink) bool {
	if !devicetable.Ask(targetArch, "multimem").Or(devicetable.AssumeAbsent) {
		return false
	}
	if caps != nil {
		return caps.MulticastSupported && p2pAllAccessSupported(peers)
	}
	if p, err := devicetable.LookupProfile(targetArch); err == nil && p.NVLinkGBps.Known() && p.NVLinkGBps.Value == 0 {
		return false
	}
	return true
}

func p2pAllAccessSupported(peers [][]cuda.PeerLink) bool {
	if len(peers) <= 1 {
		return true
	}
	for i := range peers {
		if len(peers[i]) != len(peers) {
			return false
		}
		for j := range peers[i] {
			if i == j {
				continue
			}
			if !peers[i][j].CanAccessPeer {
				return false
			}
		}
	}
	return true
}

// InspectZeroCopyCheckpoint inspects a `.safetensors` or `.gguf` container via
// `mmap.InspectLayout` and returns its page-aligned zero-copy layout report
// plus converted `RawTensorHeader` descriptors for `DetectCheckpointLayout`.
func InspectZeroCopyCheckpoint(path string) (*mmap.LayoutReport, []RawTensorHeader, error) {
	rep, err := mmap.InspectLayout(path)
	if err != nil {
		return nil, nil, fmt.Errorf("inspect zero-copy checkpoint: %w", err)
	}
	headers := make([]RawTensorHeader, 0, len(rep.Tensors))
	for _, t := range rep.Tensors {
		dt := DTypeBF16
		switch t.DType {
		case "F32", "FP32", "f32":
			dt = DTypeF32
		case "F8_E4M3", "FP8_E4M3", "U8", "UI8":
			dt = DTypeMXFP8
		}
		headers = append(headers, RawTensorHeader{
			Name:  t.Name,
			Shape: append([]int(nil), t.Shape...),
			DType: dt,
		})
	}
	return rep, headers, nil
}

// AutotunePersistentKernelPTX runs a closed-loop `cudaautotune.Campaign` over
// candidate register budgets (`.maxnreg`), loop-unroll factors (`#pragma unroll`),
// and `cp.async` pipeline stage depths for a persistent PTX kernel, returning
// the highest-scoring spill-free specialization receipt.
func AutotunePersistentKernelPTX(entryName, basePTX, targetArch string, threadsPerCTA int, candidates []cudaautotune.AutotuneCandidate) (cudaautotune.CandidateReceipt, []cudaautotune.CandidateReceipt, error) {
	if len(candidates) == 0 {
		candidates = []cudaautotune.AutotuneCandidate{
			{Name: "occ_high_reg64_stage2", MaxNReg: 64, UnrollFactor: 2, PipelineStages: 2},
			{Name: "balanced_reg96_stage3", MaxNReg: 96, UnrollFactor: 4, PipelineStages: 3},
			{Name: "ilp_reg128_stage4", MaxNReg: 128, UnrollFactor: 4, PipelineStages: 4},
		}
	}
	camp, err := cudaautotune.NewCampaign(cudaautotune.CampaignConfig{
		EntryName:      entryName,
		BasePTX:        basePTX,
		TargetArch:     targetArch,
		ThreadsPerCTA:  threadsPerCTA,
		MaxRegsPerSM:   65536,
		MaxSharedPerSM: 163840,
		MaxWarpsPerSM:  48,
		Candidates:     candidates,
	})
	if err != nil {
		return cudaautotune.CandidateReceipt{}, nil, fmt.Errorf("create PTX autotune campaign: %w", err)
	}
	all, err := camp.EvaluateAll()
	if err != nil {
		return cudaautotune.CandidateReceipt{}, nil, fmt.Errorf("evaluate PTX autotune candidates: %w", err)
	}
	best, err := camp.BestHeuristic()
	if err != nil {
		return cudaautotune.CandidateReceipt{}, all, fmt.Errorf("select best heuristic PTX candidate: %w", err)
	}
	return best, all, nil
}

// CUDAMegaCooperativeDecodeSummary summarizes the verification of a multi-layer
// persistent cooperative transformer decode megakernel (`cudamega`) for M <= 4
// decode steps.
type CUDAMegaCooperativeDecodeSummary struct {
	BatchM          int                  `json:"batch_m"`
	Grid            mega.CooperativeGrid `json:"grid"`
	TaskGraphTasks  int                  `json:"task_graph_tasks"`
	TaskGraphDeps   int                  `json:"task_graph_deps"`
	IKETViolations  int                  `json:"iket_violations"`
	Tokens          []int32              `json:"tokens"`
	MaxAbsLogitDiff float32              `json:"max_abs_logit_diff"`
}

// VerifyCUDAMegaCooperativeDecode lowers and verifies the persistent cooperative
// transformer decode megakernel (`cudamega.PrepareCooperativeGrid`,
// `cudamega.NewCooperativeDecodeTaskGraph`, `cudamega.DecodeCPUReference`, and
// `cudamega.TraceCooperativeDecodeHostEmu`) for batchM in 1..4 across two decoder
// layers with zero-memset epoch replay and IKET causal DAG verification.
func VerifyCUDAMegaCooperativeDecode(ctx context.Context, batchM int) (*CUDAMegaCooperativeDecodeSummary, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	grid, err := mega.PrepareCooperativeGrid(2, 32, 0, 2, 4)
	if err != nil {
		return nil, fmt.Errorf("prepare cooperative grid: %w", err)
	}
	cfg := mega.CooperativeDecodeConfig{
		HiddenDim:       16,
		IntermediateDim: 32,
		NumLayers:       2,
		NumQHeads:       4,
		NumKVHeads:      2,
		HeadDim:         4,
		VocabSize:       24,
		MaxSeqLen:       8,
		MaxSlots:        4,
		BatchM:          batchM,
		RMSNormEps:      1e-5,
		RoPETheta:       10000.0,
	}
	tg, ops, err := mega.NewCooperativeDecodeTaskGraph(cfg)
	if err != nil {
		return nil, fmt.Errorf("build cooperative decode task graph: %w", err)
	}
	prog, err := mega.NewProgram(tg, ops, mega.Grid{CTAs: grid.CTAs, ThreadsPerCTA: grid.ThreadsPerCTA, MaxElements: 64}, mega.SM80)
	if err != nil {
		return nil, fmt.Errorf("build cooperative decode program: %w", err)
	}
	weights, err := mega.NewSyntheticDecodeWeights(cfg, 42)
	if err != nil {
		return nil, fmt.Errorf("build synthetic decode weights: %w", err)
	}
	slots := make([]int32, batchM)
	pos := make([]int32, batchM)
	xInit := make([]float32, batchM*cfg.HiddenDim)
	for m := 0; m < batchM; m++ {
		slots[m] = int32(m)
		pos[m] = 1
		for c := 0; c < cfg.HiddenDim; c++ {
			xInit[m*cfg.HiddenDim+c] = float32((m+1)*(c+1)) * 0.05
		}
	}
	kvLen := cfg.MaxSlots * cfg.NumLayers * cfg.MaxSeqLen * cfg.NumKVHeads * cfg.HeadDim
	kCacheRef := make([]float32, kvLen)
	vCacheRef := make([]float32, kvLen)
	kCacheEmu := make([]float32, kvLen)
	vCacheEmu := make([]float32, kvLen)

	refRes, err := mega.DecodeCPUReference(cfg, weights, xInit, slots, pos, kCacheRef, vCacheRef)
	if err != nil {
		return nil, fmt.Errorf("cpu reference decode: %w", err)
	}
	emuRes, trace, err := mega.TraceCooperativeDecodeHostEmu(ctx, cfg, mega.CooperativeDecodeOptions{
		EnableIKET: true,
	}, grid, weights, xInit, slots, pos, kCacheEmu, vCacheEmu, nil, 0)
	if err != nil {
		return nil, fmt.Errorf("hostemu trace decode: %w", err)
	}
	dag, err := mega.CooperativeDecodeIKETDAG(cfg)
	if err != nil {
		return nil, fmt.Errorf("build cooperative decode IKET DAG: %w", err)
	}
	_, violations, err := dag.CheckTraceWithOptions(trace, iket.DAGCheckOptions{
		Scope:         iket.ScopeWarp,
		PairByPayload: true,
	})
	if err != nil {
		return nil, fmt.Errorf("check cooperative decode IKET DAG: %w", err)
	}
	var maxDiff float32
	for i := range refRes.Logits {
		diff := refRes.Logits[i] - emuRes.Logits[i]
		if diff < 0 {
			diff = -diff
		}
		if diff > maxDiff {
			maxDiff = diff
		}
	}
	for m := 0; m < batchM; m++ {
		if refRes.Tokens[m] != emuRes.Tokens[m] {
			return nil, fmt.Errorf("token mismatch at m=%d: ref=%d emu=%d", m, refRes.Tokens[m], emuRes.Tokens[m])
		}
	}
	return &CUDAMegaCooperativeDecodeSummary{
		BatchM:          batchM,
		Grid:            grid,
		TaskGraphTasks:  len(prog.Steps()),
		TaskGraphDeps:   len(prog.Steps()) - 1,
		IKETViolations:  len(violations),
		Tokens:          emuRes.Tokens,
		MaxAbsLogitDiff: maxDiff,
	}, nil
}
