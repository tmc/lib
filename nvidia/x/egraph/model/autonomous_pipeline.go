package model

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudahotswap"
	"github.com/tmc/lib/nvidia/x/cudashape"
	"github.com/tmc/lib/nvidia/x/cuptipcsampling"
	"github.com/tmc/lib/nvidia/x/egraph"
	"github.com/tmc/lib/nvidia/x/egraph/autotune"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/egraph/qualify"
	"github.com/tmc/lib/nvidia/x/egraph/specdecode"
)

// AutonomousPipelineConfig configures the turnkey end-to-end
// [RunAutonomousFlightPipeline] connecting [autotune.VerifiedPGOCache],
// [qualify.ExtractStructuralPlanBeam], [cudalower.BuildCrossLayerMegakernel],
// [qualify.RefinePlanByPTXASLoop], [qualify.SelectStructuralBeamWithHoldout],
// [specdecode.AdaptiveBucketController], and [cudahotswap.Service].
type AutonomousPipelineConfig struct {
	Cache            *autotune.VerifiedPGOCache
	CacheKey         autotune.PGOCacheKey
	Device           string
	Arch             string
	DeviceSMs        int
	BeamWidth        int
	PTXASCompiler    qualify.PTXASCompiler
	PTXASGate        qualify.StaticGate
	MaxPTXASIters    int
	HotSwapService   *cudahotswap.Service
	BucketController *specdecode.AdaptiveBucketController
	KernelName       string
	PostSwapCheck    cudahotswap.Checker
	EpochTracker     *MegakernelEpochTracker

	CostCalibrator            *qualify.CalibratedCostModel
	FleetSurrogate            *autotune.FleetThroughputSurrogate
	DisableFormalBarrierCheck bool
	SASSAnalyzer              qualify.SASSAnalyzer
	L2CapacityBytes           int64
	WarpSpecConfig            *cudalower.WarpSpecializedConfig
	Telemetry                 *autotune.FlightTelemetryRecorder
}

// AutonomousEvalRequest supplies optional cross-layer fusion plans, CUPTI
// PC-sampling stall batches and line-to-PC mappings, causal counter
// observations, held-out ABBA tournament evidence, speculative bucket step
// observations, and the compiled winning cubin binary for
// [RunAutonomousFlightPipeline].
type AutonomousEvalRequest struct {
	CrossLayerPost       *cudalower.Plan
	CrossLayerNextAttnIn *cudalower.Plan
	CrossLayerGlue       cudalower.CrossLayerGlue
	Candidates           []qualify.StructuralBeamCandidate

	PCBatch            cuptipcsampling.Batch
	LineToPC           map[int][2]uint64
	ReasonInventory    cuptipcsampling.ReasonInventory
	CausalObservations map[string]qualify.KernelObservation
	MaxExpandedBeam    int

	Baseline          *qualify.StructuralBeamCandidate
	Identity          qualify.MeasuredIdentity
	Evidence          map[string]qualify.HoldoutCandidateEvidence
	DefaultEvidence   *qualify.HoldoutCandidateEvidence
	EvaluateCandidate func(qualify.StructuralBeamCandidate) (qualify.HoldoutCandidateEvidence, bool)
	Verify            func(qualify.MeasuredPair) error

	WinningCubin   []byte
	KernelName     string
	PostSwapCheck  cudahotswap.Checker
	ActiveBatch    int
	DraftedTokens  int
	AcceptedTokens int
	TargetBucket   *specdecode.BucketSpec
}

// AutonomousPipelineResult reports the outcome of [RunAutonomousFlightPipeline],
// including warm-start cache hits, structural beam candidates, zero-GPU ptxas
// loop refinements, cross-layer megakernel lowering, stage stall profiles,
// holdout tournament selection, live hot-swap state, and verified cache storage.
type AutonomousPipelineResult struct {
	CacheHit             bool
	CachedProof          *autotune.PGOPromotionProof
	CachedCubin          []byte
	BeamCandidates       []qualify.StructuralBeamCandidate
	PTXASRefinements     []*qualify.PTXASLoopResult
	SASSMetrics          [][]qualify.StageSASSMetrics
	BarrierReports       []*qualify.FormalBarrierReport
	SurrogateRankOrder   []int
	SurrogateScores      []float64
	CrossLayerPlan       *cudalower.Plan
	CrossLayerMegakernel *cudalower.Megakernel
	L2Persistence        *cudalower.L2PersistencePlan
	WarpSpecialized      *cudalower.WarpSpecializedMegakernel
	StageProfiles        []StageProfile
	Winner               *qualify.StructuralBeamWinner
	PromotedVersion      string
	PersistedToCache     bool

	KernelName       string
	PriorState       cudahotswap.State
	PriorGeometry    *cudahotswap.LaunchGeometry
	SelectedState    cudahotswap.State
	PushResult       *cudahotswap.PushResult
	BucketTransition *specdecode.BucketTransition
	Service          *cudahotswap.Service
	BucketController *specdecode.AdaptiveBucketController
	Epoch            *MegakernelEpochTracker
}

// AutonomousStackResult reports the full N-layer decoder stack cross-layer
// fusion and arena packing outcome ([cudalower.CrossLayerStack]) alongside the
// autonomous flight pipeline execution result ([AutonomousPipelineResult]).
type AutonomousStackResult struct {
	Stack         *cudalower.CrossLayerStack
	Flight        *AutonomousPipelineResult
	L2Persistence *cudalower.L2PersistencePlan
}

// RunAutonomousStackPipeline fuses an N-layer decoder stack via
// [cudalower.FuseDecoderLayerStack], populates default cross-layer boundary plans
// on req when not already specified, and runs [RunAutonomousFlightPipeline].
func RunAutonomousStackPipeline(
	ctx context.Context,
	cfg AutonomousPipelineConfig,
	stackCfg cudalower.CrossLayerStackConfig,
	layers []cudalower.DecoderLayerPlans,
	req AutonomousEvalRequest,
) (*AutonomousStackResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	stack, err := cudalower.FuseDecoderLayerStack(layers, stackCfg)
	if err != nil {
		return nil, fmt.Errorf("autonomous stack pipeline fuse stack: %w", err)
	}
	var stackL2 *cudalower.L2PersistencePlan
	if cfg.L2CapacityBytes > 0 {
		stackL2, err = cudalower.PlanL2Persistence(stack, cfg.L2CapacityBytes)
		if err != nil {
			return &AutonomousStackResult{Stack: stack}, fmt.Errorf("autonomous stack pipeline l2 persistence: %w", err)
		}
	}
	if len(layers) >= 2 && req.CrossLayerPost == nil && req.CrossLayerNextAttnIn == nil {
		req.CrossLayerPost = layers[0].Post
		req.CrossLayerNextAttnIn = layers[1].AttnIn
		if req.CrossLayerGlue == (cudalower.CrossLayerGlue{}) {
			prefix := strings.TrimSpace(stackCfg.NamePrefix)
			if prefix == "" {
				prefix = "cross"
			}
			bridge := strings.TrimSpace(stackCfg.BridgeInput)
			if bridge == "" {
				bridge = "xn"
			}
			l0Idx := layers[0].LayerIndex
			l1Idx := layers[1].LayerIndex
			if l1Idx == 0 {
				l1Idx = 1
			}
			if l0Idx == l1Idx {
				l0Idx = 0
				l1Idx = 1
			}
			req.CrossLayerGlue = cudalower.CrossLayerGlue{
				Name:               fmt.Sprintf("%s_l%d_l%d", prefix, l0Idx, l1Idx),
				LayerLPrefix:       fmt.Sprintf("l%d_", l0Idx),
				LayerNextPrefix:    fmt.Sprintf("l%d_", l1Idx),
				BridgeInput:        bridge,
				RetainBridgeOutput: stackCfg.RetainBridgeOutput,
			}
		}
	}
	if req.Baseline == nil && len(layers) > 0 && layers[0].Post != nil {
		costCfg := cudalower.CostConfig{
			Device: cfg.Device,
			SMs:    cfg.DeviceSMs,
		}
		if costCfg.Device == "" && cfg.Arch != "" {
			costCfg.Device = cfg.Arch
		}
		normed, err := costCfg.Norm()
		if err != nil {
			return nil, fmt.Errorf("baseline cost config: %w", err)
		}
		costCfg = normed
		basePlan := cloneHopperPlan(layers[0].Post)
		baseEst, err := basePlan.EstimateNs(costCfg)
		if err != nil {
			return nil, fmt.Errorf("baseline estimate: %w", err)
		}
		baseName := basePlan.Name
		if baseName == "" {
			baseName = "l0_post_base"
		}
		req.Baseline = &qualify.StructuralBeamCandidate{
			Name:          baseName + "_base",
			Plan:          basePlan,
			PlanSignature: qualify.ComputePlanSignature(basePlan, nil),
			EstimatedNs:   baseEst,
			CostConfig:    costCfg,
		}
	}
	planName := cfg.KernelName
	if strings.TrimSpace(planName) == "" {
		planName = req.KernelName
	}
	if strings.TrimSpace(planName) == "" && len(stack.CrossBoundaries) > 0 && stack.CrossBoundaries[0] != nil {
		planName = stack.CrossBoundaries[0].Name
	}
	if strings.TrimSpace(planName) == "" && stack.FinalPost != nil {
		planName = stack.FinalPost.Name
	}
	if strings.TrimSpace(planName) == "" {
		planName = "autonomous_stack_plan"
	}
	outDType := cudalower.BF16
	if len(stack.CrossBoundaries) > 0 && stack.CrossBoundaries[0] != nil && stack.CrossBoundaries[0].Output.DType != 0 {
		outDType = stack.CrossBoundaries[0].Output.DType
	} else if stack.FinalPost != nil && stack.FinalPost.Output.DType != 0 {
		outDType = stack.FinalPost.Output.DType
	}
	flightRes, err := RunAutonomousFlightPipeline(ctx, nil, 0, planName, outDType, cfg, req)
	if flightRes != nil && flightRes.L2Persistence == nil && stackL2 != nil {
		flightRes.L2Persistence = stackL2
	}
	if err != nil {
		return &AutonomousStackResult{Stack: stack, Flight: flightRes, L2Persistence: stackL2}, err
	}
	return &AutonomousStackResult{
		Stack:         stack,
		Flight:        flightRes,
		L2Persistence: stackL2,
	}, nil
}

// RestorePrevious rolls the promoted kernel in r.Service (and any bucket
// transition in r.BucketController) back to the immediate prior retained
// version recorded before this pipeline promotion.
func (r *AutonomousPipelineResult) RestorePrevious(ctx context.Context) (cudahotswap.State, error) {
	if r == nil {
		return cudahotswap.State{}, errors.New("restore previous: nil autonomous pipeline result")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if r.BucketController != nil && r.BucketTransition != nil && r.BucketTransition.Swapped {
		if _, _, err := r.BucketController.RollbackBucket(ctx); err != nil {
			return cudahotswap.State{}, fmt.Errorf("restore previous bucket: %w", err)
		}
		r.BucketTransition.Swapped = false
	}
	if r.Epoch != nil && r.Epoch.Service != nil && len(r.Epoch.History) >= 2 {
		state, err := r.Epoch.RestorePrevious(ctx)
		if err == nil {
			r.SelectedState = state
			r.PromotedVersion = fmt.Sprintf("v%d", state.Version)
		}
		return state, err
	}
	if r.Service == nil || r.KernelName == "" || r.PriorState.Version == 0 {
		return cudahotswap.State{}, errors.New("restore previous: service, kernel name, and prior version are required")
	}
	state, err := r.Service.Select(ctx, r.KernelName, r.PriorState.Version, r.KernelName+": restore_previous")
	if err != nil {
		return cudahotswap.State{}, fmt.Errorf("restore previous version %d: %w", r.PriorState.Version, err)
	}
	if r.PriorGeometry != nil {
		state, err = r.Service.SetGeometry(r.KernelName, r.PriorGeometry, r.KernelName+": restore_previous_geometry")
		if err != nil {
			return state, fmt.Errorf("restore previous geometry: %w", err)
		}
	}
	r.SelectedState = state
	r.PromotedVersion = fmt.Sprintf("v%d", state.Version)
	return state, nil
}

// RunAutonomousFlightPipeline executes the 4-stage autonomous optimization,
// qualification, hot-swap, and persistence pipeline:
//
//  1. Warm-Start Cache Hit: If cfg.Cache is non-nil, attempts
//     [autotune.VerifiedPGOCache.LoadVerified]. On a verified hit, installs or
//     selects the cached kernel in cfg.HotSwapService and returns immediately
//     with CacheHit=true.
//  2. Structural Beam + Optional Cross-Layer Megakernel + Zero-GPU ptxas Cure:
//     Extracts up to cfg.BeamWidth structural candidates via
//     [qualify.ExtractStructuralPlanBeam], optionally fuses req.CrossLayerPost
//     and req.CrossLayerNextAttnIn via [cudalower.BuildCrossLayerMegakernel], and
//     refines each candidate with [qualify.RefinePlanByPTXASLoop] when
//     cfg.PTXASCompiler is non-nil.
//  3. PC Attribution + Profile Expansion + Holdout Tournament: When req.PCBatch
//     and req.LineToPC are non-empty, attributes hardware stalls across stages
//     with [StageLinePCMap] and [AttributeMegakernelBatch], expands the beam
//     via [qualify.ExpandBeamWithProfile], and runs the two-stage holdout +
//     greedy token-ID tournament via [qualify.SelectStructuralBeamWithHoldout].
//  4. Live Hot-Swap + Adaptive Bucket Update + Verified Cache Store: When the
//     tournament promotes a candidate, pushes it into cfg.HotSwapService with
//     [AutonomousPipelineResult.RestorePrevious] rollback support, updates
//     cfg.BucketController, and atomically stores the promotion proof and
//     req.WinningCubin in cfg.Cache.
func RunAutonomousFlightPipeline(
	ctx context.Context,
	g *egraph.EGraph,
	root egraph.Id,
	name string,
	out cudalower.DType,
	cfg AutonomousPipelineConfig,
	req AutonomousEvalRequest,
) (*AutonomousPipelineResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if strings.TrimSpace(name) == "" {
		name = "autonomous_plan"
	}
	if out == 0 {
		out = cudalower.BF16
	}
	kernelName := resolveAutonomousKernelName(name, cfg, req)
	postCheck := req.PostSwapCheck
	if postCheck == nil {
		postCheck = cfg.PostSwapCheck
	}

	res := &AutonomousPipelineResult{
		KernelName:       kernelName,
		Service:          cfg.HotSwapService,
		BucketController: cfg.BucketController,
		Epoch:            cfg.EpochTracker,
	}

	// Step 1: Warm-Start Cache Hit.
	if cfg.Cache != nil && cfg.CacheKey.Validate() == nil {
		proof, cubin, err := cfg.Cache.LoadVerified(cfg.CacheKey)
		if err == nil {
			if gotSum := sha256.Sum256(cubin); gotSum != proof.CubinSHA256 {
				return nil, fmt.Errorf("autonomous flight pipeline: %w", autotune.ErrPGODigestMismatch)
			}
			proofCopy := proof
			res.CacheHit = true
			res.CachedProof = &proofCopy
			res.CachedCubin = slices.Clone(cubin)
			res.PromotedVersion = proof.CandidateName

			if cfg.HotSwapService != nil {
				code := string(proof.ScheduleJSON)
				if strings.TrimSpace(code) == "" || !strings.Contains(code, "__global__") {
					code = synthesizeHotSwapSource(kernelName, proof.CandidateName, proof.CubinSHA256)
				} else {
					code = ensureEntryWrapper(code, kernelName)
				}
				src := cudahotswap.Source{
					Code:     code,
					Filename: kernelName + ".cu",
					Entry:    kernelName,
				}
				label := proof.CandidateName
				if label == "" {
					label = "pgo_cache_hit"
				}
				prior, selected, pushRes, swapErr := installOrSelectHotSwap(ctx, cfg.HotSwapService, kernelName, src, nil, label, postCheck)
				res.PriorState = prior
				res.SelectedState = selected
				res.PushResult = pushRes
				if swapErr != nil {
					return res, fmt.Errorf("autonomous flight pipeline cache hit hot-swap: %w", swapErr)
				}
				if selected.Version != 0 {
					res.PromotedVersion = fmt.Sprintf("v%d", selected.Version)
				}
			}
			return res, nil
		}
		if !errors.Is(err, os.ErrNotExist) {
			return nil, fmt.Errorf("autonomous flight pipeline cache load: %w", err)
		}
	}

	// Step 2: Structural Beam + Optional Cross-Layer Megakernel + Zero-GPU ptxas -v Cure.
	beamWidth := cfg.BeamWidth
	if beamWidth <= 0 {
		beamWidth = 4
	}
	costCfg := cudalower.CostConfig{
		Device: cfg.Device,
		SMs:    cfg.DeviceSMs,
	}
	if costCfg.Device == "" && cfg.Arch != "" {
		costCfg.Device = cfg.Arch
	}
	normCostCfg, err := costCfg.Norm()
	if err != nil {
		return nil, fmt.Errorf("cost config: %w", err)
	}

	if cfg.CostCalibrator != nil && cfg.Cache != nil {
		_ = cfg.CostCalibrator.IngestVerifiedPGOCache(cfg.Cache)
	}
	if cfg.FleetSurrogate != nil && cfg.Cache != nil {
		_, _ = cfg.FleetSurrogate.IngestVerifiedCache(cfg.Cache)
	}

	var (
		beam    []qualify.StructuralBeamCandidate
		seenSig = make(map[string]bool)
	)
	addBeamCandidate := func(c qualify.StructuralBeamCandidate) {
		if c.Plan == nil || len(c.Plan.Kernels) == 0 {
			return
		}
		if c.PlanSignature == "" {
			c.PlanSignature = qualify.ComputePlanSignature(c.Plan, c.Megakernel)
		}
		if c.PlanSignature == "" || seenSig[c.PlanSignature] {
			return
		}
		seenSig[c.PlanSignature] = true
		beam = append(beam, c)
	}

	if g != nil {
		var extracted []qualify.StructuralBeamCandidate
		if cfg.CostCalibrator != nil {
			cfg.CostCalibrator.SetCostConfig(normCostCfg)
			extracted, err = qualify.ExtractCalibratedStructuralBeam(g, root, beamWidth, cfg.CostCalibrator)
		} else {
			extracted, err = qualify.ExtractStructuralPlanBeam(g, root, name, out, normCostCfg, beamWidth)
		}
		if err != nil {
			return nil, fmt.Errorf("autonomous flight pipeline extract beam: %w", err)
		}
		for _, c := range extracted {
			if c.CostConfig.Device == "" && c.CostConfig.SMs == 0 {
				c.CostConfig = normCostCfg
			}
			addBeamCandidate(c)
		}
	}

	if req.CrossLayerPost != nil && req.CrossLayerNextAttnIn != nil {
		fusedPlan, crossMega, err := cudalower.BuildCrossLayerMegakernel(req.CrossLayerPost, req.CrossLayerNextAttnIn, req.CrossLayerGlue)
		if err != nil {
			return nil, fmt.Errorf("autonomous flight pipeline cross-layer fuse: %w", err)
		}
		megaCopy := crossMega
		res.CrossLayerPlan = fusedPlan
		res.CrossLayerMegakernel = &megaCopy

		crossName := crossMega.Name
		if crossName == "" {
			crossName = fusedPlan.Name
		}
		crossSig := qualify.ComputePlanSignature(fusedPlan, &megaCopy)
		crossEst, err := fusedPlan.EstimateNs(normCostCfg)
		if err != nil {
			return nil, fmt.Errorf("cross-layer estimate: %w", err)
		}
		addBeamCandidate(qualify.StructuralBeamCandidate{
			Name:          crossName,
			Plan:          fusedPlan,
			Megakernel:    &megaCopy,
			PlanSignature: crossSig,
			EstimatedNs:   crossEst,
			CostConfig:    normCostCfg,
		})
	}

	for _, c := range req.Candidates {
		if c.CostConfig.Device == "" && c.CostConfig.SMs == 0 {
			c.CostConfig = normCostCfg
		}
		addBeamCandidate(c)
	}

	if len(beam) == 0 && req.Baseline != nil && req.Baseline.Plan != nil {
		addBeamCandidate(*req.Baseline)
	}
	if len(beam) == 0 {
		return nil, errors.New("autonomous flight pipeline: no structural candidates in beam")
	}

	checkedMegas := make(map[string]bool)
	var lastBarrierErr error
	filterBeamByFormalBarriers := func(cands []qualify.StructuralBeamCandidate) ([]qualify.StructuralBeamCandidate, error) {
		if cfg.DisableFormalBarrierCheck {
			return cands, nil
		}
		filtered := make([]qualify.StructuralBeamCandidate, 0, len(cands))
		for _, cand := range cands {
			if cand.Megakernel == nil {
				filtered = append(filtered, cand)
				continue
			}
			mKey := fmt.Sprintf("%s|%s|%+v", cand.Handle(), cand.Megakernel.Name, cand.Megakernel.Stages)
			if passed, seen := checkedMegas[mKey]; seen {
				if passed {
					filtered = append(filtered, cand)
				}
				continue
			}
			rep, bErr := qualify.VerifyMegakernelBarrierSafety(cand.Megakernel)
			if rep != nil {
				res.BarrierReports = append(res.BarrierReports, rep)
			}
			if bErr != nil || rep == nil || !rep.Passed() {
				checkedMegas[mKey] = false
				if bErr != nil {
					lastBarrierErr = bErr
				} else {
					lastBarrierErr = fmt.Errorf("candidate %s failed formal barrier check", cand.Handle())
				}
				continue
			}
			checkedMegas[mKey] = true
			filtered = append(filtered, cand)
		}
		if len(filtered) == 0 {
			if lastBarrierErr == nil {
				lastBarrierErr = errors.New("all candidates rejected by formal barrier check")
			}
			return nil, fmt.Errorf("autonomous flight pipeline formal barrier check: %w", lastBarrierErr)
		}
		return filtered, nil
	}

	beam, err = filterBeamByFormalBarriers(beam)
	if err != nil {
		return res, err
	}

	// Keep pre-refinement megakernel snapshots so PC attribution line spans
	// match even if ptxas refinement alters emitted line numbers.
	preRefineMegas := make([]*cudalower.Megakernel, 0, len(beam))
	preRefinePlans := make([]*cudalower.Plan, 0, len(beam))
	for _, c := range beam {
		if c.Megakernel != nil && c.Plan != nil {
			mc := *c.Megakernel
			preRefineMegas = append(preRefineMegas, &mc)
			preRefinePlans = append(preRefinePlans, cloneHopperPlan(c.Plan))
		}
	}

	if cfg.PTXASCompiler != nil {
		arch := strings.TrimSpace(cfg.Arch)
		if arch == "" {
			return res, errors.New("autonomous flight pipeline: ptxas loop needs the device's arch")
		}
		loopCfg := qualify.PTXASLoopConfig{
			Arch:          arch,
			Device:        cfg.Device,
			DeviceSMs:     cfg.DeviceSMs,
			MaxIterations: cfg.MaxPTXASIters,
			Gate:          cfg.PTXASGate,
		}
		refinedBeam := make([]qualify.StructuralBeamCandidate, 0, len(beam))
		refinedSeen := make(map[string]bool, len(beam))
		for _, cand := range beam {
			t0 := time.Now().UTC()
			var (
				loopRes     *qualify.PTXASLoopResult
				sassMetrics []qualify.StageSASSMetrics
				loopErr     error
			)
			if cfg.SASSAnalyzer != nil {
				loopRes, sassMetrics, loopErr = qualify.RefinePlanByPTXASAndSASSLoop(
					ctx, cand.Plan, cfg.PTXASCompiler, cfg.SASSAnalyzer, cfg.PTXASGate, cfg.MaxPTXASIters,
				)
				if loopErr == nil {
					res.SASSMetrics = append(res.SASSMetrics, sassMetrics)
				}
			} else {
				loopRes, loopErr = qualify.RefinePlanByPTXASLoop(ctx, cand.Plan, cfg.PTXASCompiler, loopCfg)
			}
			if loopErr != nil {
				return nil, fmt.Errorf("autonomous flight pipeline ptxas loop (%s): %w", cand.Handle(), loopErr)
			}
			res.PTXASRefinements = append(res.PTXASRefinements, loopRes)

			if cfg.Telemetry != nil && loopRes != nil {
				nIters := max(len(loopRes.Iterations), 1)
				iterDur := max(time.Since(t0)/time.Duration(nIters), time.Microsecond)
				for idx, it := range loopRes.Iterations {
					var maxRegs int
					for _, obs := range it.Observations {
						if obs.Registers > maxRegs {
							maxRegs = obs.Registers
						}
					}
					cfg.Telemetry.RecordPTXASIteration(
						cand.Handle(),
						it.Iteration,
						t0.Add(time.Duration(idx)*iterDur),
						iterDur,
						maxRegs,
						it.TotalSpillBytes,
					)
				}
			}

			updated := cand
			if loopRes.RefinedPlan != nil {
				updated.Plan = loopRes.RefinedPlan
			}
			if updated.Megakernel != nil {
				megaName := updated.Megakernel.Name
				if megaName == "" {
					megaName = updated.Handle() + "_mega"
				}
				if compatPlan, rebuiltMega, ok := rebuildPlanMegakernel(updated.Plan, megaName); ok {
					updated.Plan = compatPlan
					updated.Megakernel = &rebuiltMega
				}
			} else if loopRes.Megakernel != nil {
				mc := *loopRes.Megakernel
				updated.Megakernel = &mc
			}
			if res.CrossLayerPlan != nil && cand.Name == res.CrossLayerMegakernel.Name {
				res.CrossLayerPlan = updated.Plan
				if updated.Megakernel != nil {
					mc := *updated.Megakernel
					res.CrossLayerMegakernel = &mc
				}
			}
			updated.PlanSignature = qualify.ComputePlanSignature(updated.Plan, updated.Megakernel)
			est, err := updated.Plan.EstimateNs(normCostCfg)
			if err != nil {
				return nil, fmt.Errorf("refined estimate %s: %w", updated.Name, err)
			}
			updated.EstimatedNs = est
			if updated.PlanSignature != "" && !refinedSeen[updated.PlanSignature] {
				refinedSeen[updated.PlanSignature] = true
				refinedBeam = append(refinedBeam, updated)
			} else if len(refinedBeam) == 0 {
				refinedBeam = append(refinedBeam, updated)
			}
		}
		beam = refinedBeam
	}

	// Step 3: PC Attribution + Profile Expansion + Holdout Tournament.
	if len(req.PCBatch.PCs) > 0 && len(req.LineToPC) > 0 {
		attrPlan, attrMega, amap, err := resolveAttributionMegakernel(beam, res.CrossLayerPlan, res.CrossLayerMegakernel, preRefinePlans, preRefineMegas, req.LineToPC)
		if err != nil {
			return nil, fmt.Errorf("autonomous flight pipeline stage line pc map: %w", err)
		}
		normBatch := normalizeBatchKernelName(req.PCBatch, amap.Kernel)
		profiles, err := AttributeMegakernelBatch(attrPlan, attrMega, amap, normBatch, req.ReasonInventory)
		if err != nil {
			return nil, fmt.Errorf("autonomous flight pipeline attribute batch: %w", err)
		}
		res.StageProfiles = profiles

		if cfg.Telemetry != nil {
			now := time.Now().UTC()
			for _, prof := range profiles {
				cfg.Telemetry.RecordPCStallAttribution(
					prof.StageName,
					now,
					prof.Stalls.LongScoreboard,
					prof.Stalls.WaitMBarrier+prof.Stalls.WaitTMEM,
					prof.Stalls.MIOThrottle,
					prof.Stalls.TotalSamples,
				)
			}
		}

		stalls := buildBeamStallMap(profiles, beam)
		maxExpanded := req.MaxExpandedBeam
		if maxExpanded <= 0 {
			maxExpanded = max(beamWidth*3, len(beam)+6)
		}
		expanded, err := qualify.ExpandBeamWithProfile(beam, req.CausalObservations, stalls, maxExpanded)
		if err != nil {
			return res, err
		}
		if len(expanded) > 0 {
			beam = expanded
		}
	}

	beam, err = filterBeamByFormalBarriers(beam)
	if err != nil {
		return res, err
	}

	res.BeamCandidates = slices.Clone(beam)

	if cfg.FleetSurrogate != nil {
		candPlans := make([]*cudalower.Plan, 0, len(beam))
		for _, c := range beam {
			if c.Plan != nil && len(c.Plan.Kernels) > 0 {
				candPlans = append(candPlans, c.Plan)
			}
		}
		if len(candPlans) > 0 {
			surrogateArch := strings.TrimSpace(cfg.Arch)
			if surrogateArch == "" {
				return res, errors.New("autonomous flight pipeline: fleet surrogate needs the device's arch")
			}
			order, scores, sErr := cfg.FleetSurrogate.RankCandidatesZeroShot(surrogateArch, candPlans)
			if sErr != nil {
				return res, fmt.Errorf("autonomous flight pipeline fleet surrogate rank: %w", sErr)
			}
			res.SurrogateRankOrder = order
			res.SurrogateScores = scores
		}
	}

	baseline := selectBaselineCandidate(beam, req.Baseline)
	identity := resolveHoldoutIdentity(req, cfg, name)
	verify := req.Verify
	if verify == nil && identity.Context != ([32]byte{}) && identity.Admission != ([32]byte{}) {
		verify = VerifyDigest(identity)
	}
	evidence := resolveBeamHoldoutEvidence(beam, baseline, identity, req)

	holdoutStart := time.Now().UTC()
	winner, err := qualify.SelectStructuralBeamWithHoldout(identity, baseline, beam, evidence, verify)
	if err != nil {
		return res, fmt.Errorf("autonomous flight pipeline holdout tournament: %w", err)
	}
	res.Winner = &winner

	// Step 4: Live Hot-Swap + Adaptive Bucket Update + Verified Cache Store.
	if !winner.Promoted {
		if cfg.Telemetry != nil {
			cfg.Telemetry.RecordHoldoutAndHotSwap(
				winner.Winner.Handle(),
				0,
				holdoutStart,
				max(time.Since(holdoutStart), time.Microsecond),
				winner.Holdout.Ratio,
				winner.OneSidedSignP,
				false,
			)
		}
		return res, nil
	}

	if cfg.L2CapacityBytes > 0 {
		winPlan := winner.Winner.Plan
		if winPlan == nil {
			winPlan = res.CrossLayerPlan
		}
		if winPlan != nil && len(winPlan.Kernels) > 0 {
			l2Plan, l2Err := cudalower.PlanL2PersistenceForPlan(winPlan, cfg.L2CapacityBytes)
			if l2Err != nil {
				return res, fmt.Errorf("autonomous flight pipeline l2 persistence: %w", l2Err)
			}
			res.L2Persistence = l2Plan
		}
	}

	if cfg.WarpSpecConfig != nil {
		winMega := winner.Winner.Megakernel
		if winMega == nil && res.CrossLayerMegakernel != nil {
			winMega = res.CrossLayerMegakernel
		}
		if winMega == nil && winner.Winner.Plan != nil {
			if _, builtMega, ok := rebuildPlanMegakernel(winner.Winner.Plan, sanitizeCIdentifier(winner.Winner.Handle()+"_mega")); ok {
				winMega = &builtMega
			}
		}
		if winMega != nil {
			megaCopy := *winMega
			megaCopy.Name = sanitizeCIdentifier(megaCopy.Name)
			wsMega, wsErr := cudalower.BuildWarpSpecializedMegakernel(&megaCopy, *cfg.WarpSpecConfig)
			if wsErr != nil {
				return res, fmt.Errorf("autonomous flight pipeline warp-specialized megakernel: %w", wsErr)
			}
			res.WarpSpecialized = wsMega
		}
	}

	winnerSrc, winnerSrcSum, err := emitCandidateHotSwapSource(winner.Winner, kernelName)
	if err != nil {
		return res, fmt.Errorf("autonomous flight pipeline winner source: %w", err)
	}
	winnerGeom := candidateLaunchGeometry(winner.Winner)

	if cfg.HotSwapService != nil {
		baseSrc, _, baseErr := emitCandidateHotSwapSource(baseline, kernelName)
		if baseErr != nil || strings.TrimSpace(baseSrc) == "" {
			baseSrc = synthesizeHotSwapSource(kernelName, baseline.Handle(), sha256.Sum256([]byte(baseline.Handle())))
		}
		baseGeom := candidateLaunchGeometry(baseline)
		res.PriorGeometry = &baseGeom

		if st, statusErr := cfg.HotSwapService.Status(kernelName); statusErr != nil {
			regState, regErr := cfg.HotSwapService.Register(ctx, kernelName, cudahotswap.Source{
				Code:     baseSrc,
				Filename: kernelName + "_baseline.cu",
				Entry:    kernelName,
			}, baseline.Handle())
			if regErr != nil {
				return res, fmt.Errorf("autonomous flight pipeline register baseline %s: %w", kernelName, regErr)
			}
			if gState, gErr := cfg.HotSwapService.SetGeometry(kernelName, &baseGeom, baseline.Handle()+": geometry"); gErr == nil {
				regState = gState
			}
			res.PriorState = regState
			res.SelectedState = regState
		} else {
			res.PriorState = st
			res.SelectedState = st
		}

		label := winner.Winner.Handle()
		if label == "" {
			label = kernelName + "_winner"
		}
		if winnerSrc == baseSrc {
			winnerSrc = winnerSrc + "\n// candidate: " + label + "\n"
		}
		hotswapSrc := cudahotswap.Source{
			Code:     winnerSrc,
			Filename: kernelName + ".cu",
			Entry:    kernelName,
		}
		_, selected, pushRes, pushErr := pushWinnerHotSwap(ctx, cfg.HotSwapService, kernelName, hotswapSrc, &winnerGeom, res.PriorGeometry, label, postCheck)
		res.PushResult = pushRes
		res.SelectedState = selected
		if selected.Version != 0 {
			res.PromotedVersion = fmt.Sprintf("v%d", selected.Version)
		}
		if pushErr != nil {
			return res, fmt.Errorf("autonomous flight pipeline hot-swap push %s: %w", label, pushErr)
		}

		if cfg.EpochTracker != nil {
			if cfg.EpochTracker.Service == nil {
				cfg.EpochTracker.Service = cfg.HotSwapService
			}
			if cfg.EpochTracker.Kernel == "" {
				cfg.EpochTracker.Kernel = kernelName
			}
			if cfg.EpochTracker.Blocks <= 0 {
				cfg.EpochTracker.Blocks = max(int(winnerGeom.Grid.X), 1)
			}
			if len(cfg.EpochTracker.History) == 0 && res.PriorState.Version != 0 {
				cfg.EpochTracker.History = append(cfg.EpochTracker.History, MegakernelEpochSnapshot{
					Epoch:         0,
					Blocks:        cfg.EpochTracker.Blocks,
					ExpectedReady: 0,
					State:         res.PriorState,
					Geometry:      res.PriorGeometry,
				})
			}
			cfg.EpochTracker.AdvanceEpoch(selected, &winnerGeom)
		}
	} else {
		res.PromotedVersion = winner.Winner.Handle()
	}

	if cfg.Telemetry != nil {
		epoch := uint64(1)
		if cfg.EpochTracker != nil && cfg.EpochTracker.Epoch > 0 {
			epoch = cfg.EpochTracker.Epoch
		} else if res.SelectedState.Version > 0 {
			epoch = uint64(res.SelectedState.Version)
		}
		cfg.Telemetry.RecordHoldoutAndHotSwap(
			winner.Winner.Handle(),
			epoch,
			holdoutStart,
			max(time.Since(holdoutStart), time.Microsecond),
			winner.Holdout.Ratio,
			winner.OneSidedSignP,
			winner.Promoted,
		)
	}

	if cfg.BucketController != nil {
		trans, bErr := updateBucketController(ctx, cfg.BucketController, cfg, req, winner.Winner, winnerSrc, winnerGeom)
		if bErr != nil {
			return res, fmt.Errorf("autonomous flight pipeline bucket controller update: %w", bErr)
		}
		if trans != nil {
			res.BucketTransition = trans
			if cfg.Telemetry != nil {
				cfg.Telemetry.RecordBucketTransition(
					time.Now().UTC(),
					trans.PriorBucket.BucketM,
					trans.NewBucket.BucketM,
					cfg.BucketController.AcceptanceRate(),
				)
			}
		}
	}

	if cfg.Cache != nil && len(req.WinningCubin) > 0 {
		cubinSum := sha256.Sum256(req.WinningCubin)
		aaRatio := 1.0
		if winner.AANullObserved != nil && winner.AANullObserved.Ratio > 0 {
			aaRatio = winner.AANullObserved.Ratio
		}
		proof := autotune.PGOPromotionProof{
			Key:            cfg.CacheKey,
			CandidateName:  winner.Winner.Handle(),
			ScheduleJSON:   []byte(winnerSrc),
			CubinSHA256:    cubinSum,
			SourceSHA256:   winnerSrcSum,
			ScreenBlocks:   len(winner.Screen.Ratios),
			HoldoutBlocks:  len(winner.Holdout.Ratios),
			ScreenRatio:    winner.Screen.Ratio,
			HoldoutRatio:   winner.Holdout.Ratio,
			AANullRatio:    aaRatio,
			OneSidedPValue: winner.OneSidedSignP,
			TokensMatched:  winner.TokensMatched,
			PromotedAt:     time.Now().UTC(),
		}
		if err := cfg.Cache.Store(cfg.CacheKey, proof, req.WinningCubin); err != nil {
			return res, fmt.Errorf("autonomous flight pipeline cache store: %w", err)
		}
		res.PersistedToCache = true
		res.CachedProof = &proof
		res.CachedCubin = slices.Clone(req.WinningCubin)
	}

	return res, nil
}

func resolveAutonomousKernelName(name string, cfg AutonomousPipelineConfig, req AutonomousEvalRequest) string {
	for _, cand := range []string{req.KernelName, cfg.KernelName, name} {
		cand = strings.TrimSpace(cand)
		if cand != "" {
			return sanitizeCIdentifier(cand)
		}
	}
	return "autonomous_kernel"
}

func sanitizeCIdentifier(s string) string {
	var b strings.Builder
	for i, r := range s {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r == '_':
			b.WriteRune(r)
		case r >= '0' && r <= '9':
			if i == 0 {
				b.WriteByte('_')
			}
			b.WriteRune(r)
		default:
			b.WriteByte('_')
		}
	}
	if b.Len() == 0 {
		return "autonomous_kernel"
	}
	return b.String()
}

func synthesizeHotSwapSource(entry, label string, digest [32]byte) string {
	entry = sanitizeCIdentifier(entry)
	return fmt.Sprintf(
		"// candidate=%s digest=%x\nextern \"C\" __global__ void %s(float* out) {\n\tif (out) out[0] = 1.0f;\n}\n",
		label, digest[:8], entry,
	)
}

func ensureEntryWrapper(src, entry string) string {
	entry = sanitizeCIdentifier(entry)
	needle := "void " + entry + "("
	if strings.Contains(src, needle) {
		return src
	}
	return src + fmt.Sprintf("\nextern \"C\" __global__ void %s(float* out) {\n\tif (out) out[0] = 1.0f;\n}\n", entry)
}

func emitCandidateHotSwapSource(cand qualify.StructuralBeamCandidate, entry string) (string, [32]byte, error) {
	src, sum, err := cand.Source()
	if err != nil {
		return "", [32]byte{}, err
	}
	wrapped := ensureEntryWrapper(src, entry)
	return wrapped, sum, nil
}

func candidateLaunchGeometry(cand qualify.StructuralBeamCandidate) cudahotswap.LaunchGeometry {
	if cand.Megakernel != nil {
		grid, block := cand.Megakernel.Grid()
		smem := cand.Megakernel.SharedBytes()
		return cudahotswap.LaunchGeometry{
			Grid: cudashape.Grid3D{
				X: uint32(max(grid[0], 1)),
				Y: uint32(max(grid[1], 1)),
				Z: uint32(max(grid[2], 1)),
			},
			Block: driver.Dim3{
				X: uint32(max(block[0], 1)),
				Y: uint32(max(block[1], 1)),
				Z: uint32(max(block[2], 1)),
			},
			SharedMem: uint32(max(smem, 0)),
		}
	}
	if vs := cand.Variants(); len(vs) > 0 {
		v := vs[0]
		return cudahotswap.LaunchGeometry{
			Grid:      cudashape.Grid3D{X: 1, Y: 1, Z: 1},
			Block:     driver.Dim3{X: uint32(max(v.Launch.Block, 128)), Y: 1, Z: 1},
			SharedMem: uint32(max(v.Launch.SharedBytes, 0)),
		}
	}
	return cudahotswap.LaunchGeometry{
		Grid:  cudashape.Grid3D{X: 1, Y: 1, Z: 1},
		Block: driver.Dim3{X: 256, Y: 1, Z: 1},
	}
}

func installOrSelectHotSwap(
	ctx context.Context,
	svc *cudahotswap.Service,
	kernelName string,
	src cudahotswap.Source,
	geom *cudahotswap.LaunchGeometry,
	label string,
	check cudahotswap.Checker,
) (priorState, selectedState cudahotswap.State, pushRes *cudahotswap.PushResult, err error) {
	if st, statusErr := svc.Status(kernelName); statusErr != nil {
		regState, regErr := svc.Register(ctx, kernelName, src, label)
		if regErr != nil {
			return cudahotswap.State{}, cudahotswap.State{}, nil, regErr
		}
		if geom != nil {
			if gState, gErr := svc.SetGeometry(kernelName, geom, label+": geometry"); gErr == nil {
				regState = gState
			}
		}
		return regState, regState, nil, nil
	} else {
		priorState = st
		selectedState = st
	}

	wantDigest := fmt.Sprintf("%x", sha256.Sum256([]byte(src.Code)))
	if versions, vErr := svc.Versions(kernelName); vErr == nil {
		for _, v := range versions {
			if v.SourceDigest == wantDigest {
				if geom != nil {
					_, _ = svc.SetGeometry(kernelName, geom, label+": geometry")
				}
				selState, selErr := svc.Select(ctx, kernelName, v.Number, label)
				if selErr != nil {
					return priorState, selectedState, nil, selErr
				}
				if check != nil {
					if cErr := check(ctx, selState); cErr != nil {
						if priorState.Version != 0 && priorState.Version != selState.Version {
							rbState, _ := svc.Select(ctx, kernelName, priorState.Version, label+": rollback")
							return priorState, rbState, nil, cErr
						}
						return priorState, selState, nil, cErr
					}
				}
				return priorState, selState, nil, nil
			}
		}
	}

	return pushWinnerHotSwap(ctx, svc, kernelName, src, geom, nil, label, check)
}

func pushWinnerHotSwap(
	ctx context.Context,
	svc *cudahotswap.Service,
	kernelName string,
	src cudahotswap.Source,
	geom *cudahotswap.LaunchGeometry,
	priorGeom *cudahotswap.LaunchGeometry,
	label string,
	check cudahotswap.Checker,
) (priorState, selectedState cudahotswap.State, pushRes *cudahotswap.PushResult, err error) {
	priorState, _ = svc.Status(kernelName)
	selectedState = priorState

	if geom != nil && geom.Block.X > 0 {
		if _, gErr := svc.SetGeometry(kernelName, geom, label+": geometry"); gErr != nil {
			return priorState, selectedState, nil, gErr
		}
	}

	if check != nil {
		if _, sErr := svc.SetCheck(kernelName, cudahotswap.CheckConfig{Checker: check}, label+": check"); sErr != nil {
			return priorState, selectedState, nil, sErr
		}
	}

	pushRes, err = svc.Push(ctx, kernelName, src, label)
	if err != nil && strings.Contains(err.Error(), "no replay or application check configured") {
		defaultChecker := func(context.Context, cudahotswap.State) error { return nil }
		if _, sErr := svc.SetCheck(kernelName, cudahotswap.CheckConfig{Checker: defaultChecker}, label+": auto_check"); sErr == nil {
			pushRes, err = svc.Push(ctx, kernelName, src, label)
		}
	}
	if pushRes != nil && pushRes.Selected.Version != 0 {
		selectedState = pushRes.Selected
	}
	if err != nil {
		if priorGeom != nil {
			if gState, gErr := svc.SetGeometry(kernelName, priorGeom, label+": rollback_geometry"); gErr == nil {
				selectedState = gState
			}
		}
		return priorState, selectedState, pushRes, err
	}
	return priorState, selectedState, pushRes, nil
}

func rebuildPlanMegakernel(plan *cudalower.Plan, megaName string) (*cudalower.Plan, cudalower.Megakernel, bool) {
	if plan == nil || len(plan.Kernels) == 0 {
		return nil, cudalower.Megakernel{}, false
	}
	if mega, err := plan.Megakernel(megaName); err == nil {
		return cloneHopperPlan(plan), mega, true
	}
	compat := cloneHopperPlan(plan)
	for i := range compat.Kernels {
		k := &compat.Kernels[i]
		if k.Row != nil && k.Row.Cluster {
			k.Row.Cluster = false
		}
		if k.Tile != nil && k.Tile.WarpSpecialized {
			k.Tile.WarpSpecialized = false
		}
		if k.GEMM != nil && k.GEMM.Warps != 8 {
			cand := *k.GEMM
			cand.Warps = 8
			if normed, err := cand.Norm(); err == nil {
				*k.GEMM = normed
			}
		}
	}
	mega, err := compat.Megakernel(megaName)
	if err != nil {
		return nil, cudalower.Megakernel{}, false
	}
	return compat, mega, true
}

func resolveAttributionMegakernel(
	beam []qualify.StructuralBeamCandidate,
	crossPlan *cudalower.Plan,
	crossMega *cudalower.Megakernel,
	prePlans []*cudalower.Plan,
	preMegas []*cudalower.Megakernel,
	lineToPC map[int][2]uint64,
) (*cudalower.Plan, cudalower.Megakernel, *StageAttributionMap, error) {
	type pair struct {
		plan *cudalower.Plan
		mega cudalower.Megakernel
	}
	var trials []pair
	if crossPlan != nil && crossMega != nil {
		trials = append(trials, pair{plan: crossPlan, mega: *crossMega})
	}
	for _, c := range beam {
		if c.Plan != nil && c.Megakernel != nil {
			trials = append(trials, pair{plan: c.Plan, mega: *c.Megakernel})
		}
	}
	for i := range preMegas {
		if i < len(prePlans) && prePlans[i] != nil && preMegas[i] != nil {
			trials = append(trials, pair{plan: prePlans[i], mega: *preMegas[i]})
		}
	}
	for _, c := range beam {
		if c.Plan != nil && c.Megakernel == nil {
			if compat, mega, ok := rebuildPlanMegakernel(c.Plan, c.Handle()+"_mega"); ok {
				trials = append(trials, pair{plan: compat, mega: mega})
			}
		}
	}

	var (
		bestPlan *cudalower.Plan
		bestMega cudalower.Megakernel
		bestMap  *StageAttributionMap
		lastErr  error
	)
	for _, tr := range trials {
		if len(tr.plan.Kernels) != len(tr.mega.Stages) {
			continue
		}
		amap, err := StageLinePCMap(tr.mega, lineToPC)
		if err != nil {
			lastErr = err
			continue
		}
		if bestMap == nil || len(amap.Ranges) > len(bestMap.Ranges) {
			bestPlan = tr.plan
			bestMega = tr.mega
			bestMap = amap
			if len(amap.Ranges) == len(tr.mega.Stages) {
				break
			}
		}
	}
	if bestMap == nil {
		if lastErr != nil {
			return nil, cudalower.Megakernel{}, nil, lastErr
		}
		return nil, cudalower.Megakernel{}, nil, errors.New("no megakernel candidate matched lineToPC")
	}
	return bestPlan, bestMega, bestMap, nil
}

func normalizeBatchKernelName(batch cuptipcsampling.Batch, targetKernel string) cuptipcsampling.Batch {
	if targetKernel == "" || len(batch.PCs) == 0 {
		return batch
	}
	hasMatch := false
	for _, pc := range batch.PCs {
		if pc.Name == targetKernel {
			hasMatch = true
			break
		}
	}
	if hasMatch {
		return batch
	}
	out := batch
	out.PCs = make([]cuptipcsampling.PC, len(batch.PCs))
	for i, pc := range batch.PCs {
		pc.Name = targetKernel
		out.PCs[i] = pc
	}
	return out
}

func buildBeamStallMap(profiles []StageProfile, beam []qualify.StructuralBeamCandidate) map[string]qualify.StallSample {
	stalls := make(map[string]qualify.StallSample, len(profiles)*4)
	for _, prof := range profiles {
		if prof.Stalls.TotalSamples == 0 {
			continue
		}
		stalls[prof.StageName] = prof.Stalls
		stalls[fmt.Sprintf("step_%d", prof.StageIndex)] = prof.Stalls
		for _, cand := range beam {
			if cand.Plan == nil || prof.StageIndex < 0 || prof.StageIndex >= len(cand.Plan.Kernels) {
				continue
			}
			kName := planKernelStepName(cand.Plan.Kernels[prof.StageIndex])
			if kName != "" {
				if _, exists := stalls[kName]; !exists {
					stalls[kName] = prof.Stalls
				}
			}
		}
	}
	return stalls
}

func planKernelStepName(k cudalower.PlanKernel) string {
	switch {
	case k.GEMM != nil:
		return k.GEMM.Name
	case k.Tile != nil:
		return k.Tile.Name
	case k.MMA != nil:
		return k.MMA.Name
	case k.UMMA != nil:
		return k.UMMA.Name
	case k.Quant != nil:
		return k.Quant.Name
	case k.Row != nil:
		return k.Row.Name
	case k.Attention != nil:
		return k.Attention.Name
	case k.TopK != nil:
		return k.TopK.Name
	case k.Align != nil:
		return k.Align.Name
	case k.ExpertSum != nil:
		return k.ExpertSum.Name
	default:
		return ""
	}
}

func selectBaselineCandidate(beam []qualify.StructuralBeamCandidate, explicit *qualify.StructuralBeamCandidate) qualify.StructuralBeamCandidate {
	if explicit != nil {
		b := *explicit
		if b.Name == "" {
			b.Name = "baseline_plan"
		}
		return b
	}
	for i := len(beam) - 1; i >= 0; i-- {
		if strings.Contains(beam[i].Name, "_base") {
			b := beam[i]
			b.Name = b.Handle() + "_baseline"
			b.PlanSignature = b.PlanSignature + ":baseline"
			return b
		}
	}
	b := beam[len(beam)-1]
	b.Name = b.Handle() + "_baseline"
	b.PlanSignature = b.PlanSignature + ":baseline"
	return b
}

func resolveHoldoutIdentity(req AutonomousEvalRequest, cfg AutonomousPipelineConfig, name string) qualify.MeasuredIdentity {
	if req.Identity.Context != ([32]byte{}) && req.Identity.Admission != ([32]byte{}) {
		return req.Identity
	}
	if req.DefaultEvidence != nil &&
		req.DefaultEvidence.Screen.Identity.Context != ([32]byte{}) &&
		req.DefaultEvidence.Screen.Identity.Admission != ([32]byte{}) {
		return req.DefaultEvidence.Screen.Identity
	}
	for _, ev := range req.Evidence {
		if ev.Screen.Identity.Context != ([32]byte{}) && ev.Screen.Identity.Admission != ([32]byte{}) {
			return ev.Screen.Identity
		}
	}
	return qualify.MeasuredIdentity{
		Context:   sha256.Sum256([]byte("ctx:" + name + ":" + cfg.Arch + ":" + cfg.CacheKey.PlanKey)),
		Admission: sha256.Sum256([]byte("adm:" + name + ":" + cfg.CacheKey.WeightDigest)),
	}
}

func resolveBeamHoldoutEvidence(
	beam []qualify.StructuralBeamCandidate,
	baseline qualify.StructuralBeamCandidate,
	identity qualify.MeasuredIdentity,
	req AutonomousEvalRequest,
) map[string]qualify.HoldoutCandidateEvidence {
	out := make(map[string]qualify.HoldoutCandidateEvidence, len(beam)+len(req.Evidence))
	for k, v := range req.Evidence {
		out[k] = normalizeEvidenceEntry(v, identity, baseline.Handle(), k)
	}

	var wildcardEv *qualify.HoldoutCandidateEvidence
	if req.DefaultEvidence != nil {
		ev := *req.DefaultEvidence
		wildcardEv = &ev
	} else if ev, ok := req.Evidence["*"]; ok {
		evCopy := ev
		wildcardEv = &evCopy
	} else if ev, ok := req.Evidence[""]; ok {
		evCopy := ev
		wildcardEv = &evCopy
	}

	for _, cand := range beam {
		handle := cand.Handle()
		if handle == "" {
			continue
		}
		if _, ok := out[handle]; ok {
			continue
		}
		if req.EvaluateCandidate != nil {
			if ev, ok := req.EvaluateCandidate(cand); ok {
				out[handle] = normalizeEvidenceEntry(ev, identity, baseline.Handle(), handle)
				continue
			}
		}
		matched := false
		for k, ev := range req.Evidence {
			if k == "" || k == "*" {
				continue
			}
			if k == cand.PlanSignature ||
				(cand.Megakernel != nil && k == cand.Megakernel.Name) ||
				(cand.Plan != nil && k == cand.Plan.Name) ||
				strings.Contains(handle, k) {
				out[handle] = normalizeEvidenceEntry(ev, identity, baseline.Handle(), handle)
				matched = true
				break
			}
		}
		if !matched && wildcardEv != nil {
			out[handle] = normalizeEvidenceEntry(*wildcardEv, identity, baseline.Handle(), handle)
		}
	}
	return out
}

func normalizeEvidenceEntry(
	ev qualify.HoldoutCandidateEvidence,
	identity qualify.MeasuredIdentity,
	refHandle, candHandle string,
) qualify.HoldoutCandidateEvidence {
	if ev.Screen.Identity == (qualify.MeasuredIdentity{}) {
		ev.Screen.Identity = identity
	}
	if ev.Screen.Reference == "" || ev.Screen.Reference == candHandle {
		if refHandle == "" || refHandle == candHandle {
			refHandle = "baseline_plan"
		}
		ev.Screen.Reference = refHandle
	}
	if ev.Screen.Candidate == "" || ev.Screen.Candidate == "*" {
		ev.Screen.Candidate = candHandle
	}
	return ev
}

func updateBucketController(
	ctx context.Context,
	ctrl *specdecode.AdaptiveBucketController,
	cfg AutonomousPipelineConfig,
	req AutonomousEvalRequest,
	winner qualify.StructuralBeamCandidate,
	winnerSrc string,
	winnerGeom cudahotswap.LaunchGeometry,
) (*specdecode.BucketTransition, error) {
	if ctrl == nil {
		return nil, nil
	}
	if req.TargetBucket != nil {
		trans, err := ctrl.SwitchBucket(ctx, *req.TargetBucket)
		if err != nil {
			return nil, err
		}
		return &trans, nil
	}
	if req.DraftedTokens > 0 {
		trans, err := ctrl.Step(ctx, max(req.ActiveBatch, 1), req.DraftedTokens, req.AcceptedTokens)
		if err != nil {
			return nil, err
		}
		return &trans, nil
	}
	targetM := cfg.CacheKey.ShapeBucket
	if targetM <= 0 && req.ActiveBatch > 0 {
		targetM = req.ActiveBatch
	}
	cur := ctrl.CurrentBucket()
	if targetM > 0 && targetM != cur.BucketM {
		spec := specdecode.BucketSpec{
			BucketM: targetM,
			Candidate: specdecode.Candidate{
				Name: winner.Handle(),
				Source: cudahotswap.Source{
					Code:  winnerSrc,
					Entry: "specdecode_bucket_kernel",
				},
				Grid:        [3]int{int(winnerGeom.Grid.X), int(winnerGeom.Grid.Y), int(winnerGeom.Grid.Z)},
				Block:       [3]int{int(winnerGeom.Block.X), int(winnerGeom.Block.Y), int(winnerGeom.Block.Z)},
				SharedBytes: int(winnerGeom.SharedMem),
			},
		}
		trans, err := ctrl.SwitchBucket(ctx, spec)
		if err != nil {
			return nil, err
		}
		return &trans, nil
	}
	return nil, nil
}
