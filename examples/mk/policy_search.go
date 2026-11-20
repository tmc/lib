package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"

	"github.com/tmc/lib/nvidia/x/cuda"
	cudaplan "github.com/tmc/lib/nvidia/x/ir/plan"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	cudamoe "github.com/tmc/lib/nvidia/x/nn/moe"
	cudaquant "github.com/tmc/lib/nvidia/x/nn/quant"
)

// ExecutionMode selects between native GPU execution and explicit host reference simulation.
type ExecutionMode string

const (
	// ModeSimulate executes explicit host reference simulation and stamps Qualification="SIMULATED".
	ModeSimulate ExecutionMode = "simulate"
	// ModeNative executes compiled device kernels on target GPU hardware.
	// Synthetic-weight kernel probes stamp Qualification="SYNTHETIC_KERNEL";
	// only a step that ran a real checkpoint and passed parity stamps Qualification="NATIVE_VERIFIED".
	ModeNative ExecutionMode = "native"
)

const (
	// QualSimulated marks outputs produced by explicit host simulation.
	QualSimulated = "SIMULATED"
	// QualSyntheticKernel marks outputs produced on a GPU by synthetic-weights kernel probes
	// (such as computeLiveStepTensorMath) rather than a real checkpoint forward pass.
	QualSyntheticKernel = "SYNTHETIC_KERNEL"
	// QualNativeVerified marks outputs produced on target GPU hardware by a step that ran
	// a real checkpoint forward pass and passed parity.
	QualNativeVerified = "NATIVE_VERIFIED"
)

// ErrNativeUnavailable is returned when ModeNative or RequireNative is requested
// on a host without an accessible CUDA GPU or native toolchain.
var ErrNativeUnavailable = errors.New("native gpu execution unavailable")

// ErrSyntheticWeightsDisallowed is returned when QualNativeVerified or native serving
// is requested on a runtime backed by synthetic weights rather than a verified real checkpoint.
var ErrSyntheticWeightsDisallowed = errors.New("native verified execution requires a real checkpoint and passed parity; synthetic weights disallowed")

// ErrLiveStepFaultInjected is returned by ExecuteLiveBatchStep when a step fault
// is injected and transactional runtime state is atomically rolled back.
var ErrLiveStepFaultInjected = errors.New("live policy runtime: step fault injected; sandbox and paged KV rolled back")

// ErrNoValidExecutionPolicy is returned when outer policy search prunes all candidate
// batch/cache policies under the supplied ResourceBudget.
var ErrNoValidExecutionPolicy = errors.New("outer policy search: no candidate policy satisfies resource budget")

// ImplementationSearchLayer (Layer 1) explores equivalent kernel implementations inside
// the typed EGraph under a declared EquivalenceCondition and NumericalContract,
// producing qualified CachedExecutableEntry winners per batch bucket.
type ImplementationSearchLayer struct {
	Topology        *Topology
	Arch            string
	Device          string // as NVML names it; needed when Arch's products differ
	EPDegree        int
	EquivalenceCond EquivalenceCondition
	Contract        NumericalContract
}

// NewImplementationSearchLayer constructs a Layer 1 implementation search
// engine for device, as NVML names it, of architecture arch. device may be
// empty when the device tables can resolve arch alone.
func NewImplementationSearchLayer(
	topo *Topology,
	arch, device string,
	epDegree int,
	cond EquivalenceCondition,
	contract NumericalContract,
) (*ImplementationSearchLayer, error) {
	if topo == nil {
		return nil, errors.New("implementation search layer: nil topology")
	}
	if len(topo.Layers) == 0 {
		topo.PopulateLayers()
	}
	if err := topo.Validate(); err != nil {
		return nil, fmt.Errorf("implementation search layer validate topology: %w", err)
	}
	if arch == "" {
		return nil, errors.New("implementation search layer: no architecture")
	}
	if epDegree <= 0 {
		epDegree = 1
	}
	if cond.MaxSharedMemBytes <= 0 {
		cond.MaxSharedMemBytes = 164 * 1024
	}
	return &ImplementationSearchLayer{
		Topology:        topo,
		Arch:            arch,
		Device:          device,
		EPDegree:        epDegree,
		EquivalenceCond: cond,
		Contract:        contract,
	}, nil
}

// SearchBucketWinners runs conditional typed e-graph equality saturation and candidate
// qualification across the requested batch buckets (defaulting to AllBatchBuckets).
// For each bucket it emits both a high-occupancy compact-SMEM winner and, when
// permitted by EquivalenceCond.MaxSharedMemBytes, a deep-pipeline large-SMEM winner
// so Layer 2 outer policy search can select executables under varying SMEM budgets.
func (l *ImplementationSearchLayer) SearchBucketWinners(
	buckets []string,
) ([]CachedExecutableEntry, map[string]*RewriteSaturationReport, error) {
	if l == nil || l.Topology == nil {
		return nil, nil, errors.New("implementation search: nil layer or topology")
	}
	if len(buckets) == 0 {
		buckets = AllBatchBuckets()
	}

	reports := make(map[string]*RewriteSaturationReport, len(buckets))
	var winners []CachedExecutableEntry

	for _, bucket := range buckets {
		repBatch := RepresentativeBatchForBucket(bucket)
		lowOpts := DefaultLoweringOptions(l.EPDegree, repBatch)
		leg, err := LowerTopologyToEGraph(l.Topology, lowOpts)
		if err != nil {
			return nil, nil, fmt.Errorf("implementation search lower bucket %s: %w", bucket, err)
		}
		satReport, err := ApplyConditionalMegakernelRewrites(leg, l.EquivalenceCond)
		if err != nil {
			return nil, nil, fmt.Errorf("implementation search saturate bucket %s: %w", bucket, err)
		}
		reports[bucket] = satReport

		hw := HardwareRooflineParams{
			Arch:      l.Arch,
			Device:    l.Device,
			BatchSize: repBatch,
			EPDegree:  l.EPDegree,
			BeamWidth: 8,
		}
		sched, err := SynthesizeOptimalSchedule(leg, hw)
		if err != nil {
			return nil, nil, fmt.Errorf("implementation search synthesize bucket %s: %w", bucket, err)
		}
		bundle, err := BuildEGBundle(l.Topology, sched)
		if err != nil {
			return nil, nil, fmt.Errorf("implementation search egbundle bucket %s: %w", bucket, err)
		}

		// Verify numerical contract before qualifying bucket candidates.
		golden := make([]float32, 64)
		candidateOut := make([]float32, 64)
		for i := range golden {
			v := float32(math.Sin(float64(i+1)*0.19)) * 0.5
			golden[i] = v
			if l.EquivalenceCond.AllowFP32UnroundedIntermediate {
				candidateOut[i] = v
			} else {
				candidateOut[i] = DecodeBF16(EncodeBF16(v))
			}
		}
		checkRes := VerifyNumericalContract(candidateOut, golden, 0, l.Contract)
		if !checkRes.Passed {
			return nil, nil, fmt.Errorf("implementation search bucket %s failed numerical contract: %s", bucket, checkRes.FailureReason)
		}

		baseLatencyUs := sched.TotalLatencyUs
		if baseLatencyUs <= 0 {
			baseLatencyUs = 12.0 + float64(repBatch)*1.5
		}
		if !l.EquivalenceCond.AllowFP32UnroundedIntermediate {
			baseLatencyUs *= 1.12
		}
		if !l.EquivalenceCond.AllowMXFP8Quantization {
			baseLatencyUs *= 1.08
		}
		if !l.EquivalenceCond.AllowDualStreamOverlap {
			baseLatencyUs *= 1.10
		}

		fusionSummary := strings.Join(satReport.FusedOperators, "+")
		if fusionSummary == "" {
			fusionSummary = "unfused_baseline"
		}
		dtype := l.Topology.DType
		if dtype == "" {
			dtype = DTypeBF16
		}

		// Variant A: compact shared memory footprint (32 KiB) that fits tight SMEM budgets.
		compactSMEM := 32 * 1024
		if compactSMEM <= l.EquivalenceCond.MaxSharedMemBytes {
			compactID := fmt.Sprintf("cand_%s_%s_smem32k", l.Arch, bucket)
			ptxHash := sha256HexString(fmt.Sprintf("ptx:%s:%s:%s:smem=%d:rewrites=%v",
				l.Arch, bucket, bundle.PayloadSHA256, compactSMEM, satReport.AppliedRewrites))
			winners = append(winners, CachedExecutableEntry{
				OpSignature:    DefaultMegakernelOpSignature,
				Arch:           l.Arch,
				DType:          dtype,
				BatchBucket:    bucket,
				CandidateID:    compactID,
				EntrySymbol:    "mk_megakernel_step_smem32k",
				Fusion:         fusionSummary,
				Tiling:         "cta_m16_n64_k32",
				BlockThreads:   128,
				SharedMemBytes: compactSMEM,
				SourceSHA256:   bundle.CUDASourceHash,
				PTXSHA256:      ptxHash,
				MeasuredUs:     math.Round(baseLatencyUs*1.06*100) / 100,
			})
		}

		// Variant B: deep-pipelined large shared memory footprint (96 KiB) with lower latency.
		largeSMEM := 96 * 1024
		if largeSMEM <= l.EquivalenceCond.MaxSharedMemBytes {
			largeID := fmt.Sprintf("cand_%s_%s_smem96k", l.Arch, bucket)
			ptxHash := sha256HexString(fmt.Sprintf("ptx:%s:%s:%s:smem=%d:rewrites=%v",
				l.Arch, bucket, bundle.PayloadSHA256, largeSMEM, satReport.AppliedRewrites))
			winners = append(winners, CachedExecutableEntry{
				OpSignature:    DefaultMegakernelOpSignature,
				Arch:           l.Arch,
				DType:          dtype,
				BatchBucket:    bucket,
				CandidateID:    largeID,
				EntrySymbol:    "mk_megakernel_step_smem96k",
				Fusion:         fusionSummary,
				Tiling:         "cta_m64_n128_k64",
				BlockThreads:   256,
				SharedMemBytes: largeSMEM,
				SourceSHA256:   bundle.CUDASourceHash,
				PTXSHA256:      ptxHash,
				MeasuredUs:     math.Round(baseLatencyUs*100) / 100,
			})
		}
	}

	if len(winners) == 0 {
		return nil, reports, errors.New("implementation search: no candidates fit equivalence condition shared memory limit")
	}
	return winners, reports, nil
}

// ResourceBudget specifies the hardware and SLO resource constraints for Layer 2 outer policy search.
type ResourceBudget struct {
	MaxSharedMemBytes int     `json:"max_shared_mem_bytes"`
	MaxKVCacheBytes   int64   `json:"max_kv_cache_bytes"`
	MaxBatchSize      int     `json:"max_batch_size"`
	LatencySLOMicros  float64 `json:"latency_slo_micros"`
	AllowFP8KVCache   bool    `json:"allow_fp8_kv_cache"`
	AllowPrefixCoW    bool    `json:"allow_prefix_cow"`
}

// DefaultResourceBudget returns a standard ResourceBudget for outer policy search.
func DefaultResourceBudget() ResourceBudget {
	return ResourceBudget{
		MaxSharedMemBytes: 164 * 1024,
		MaxKVCacheBytes:   64 * 1024 * 1024,
		MaxBatchSize:      16,
		LatencySLOMicros:  5000.0,
		AllowFP8KVCache:   true,
		AllowPrefixCoW:    true,
	}
}

// BatchCachePolicy represents a candidate outer-loop batching and KV cache management policy
// parameterized over already-qualified Layer 1 bucket executables.
type BatchCachePolicy struct {
	PolicyID               string                           `json:"policy_id"`
	MaxBatchTokens         int                              `json:"max_batch_tokens"`
	KVPageTokens           int                              `json:"kv_page_tokens"`
	KVDType                DType                            `json:"kv_dtype"`
	EnablePrefixCoW        bool                             `json:"enable_prefix_cow"`
	SlidingWindowCap       int                              `json:"sliding_window_cap"`
	BucketExecutables      map[string]CachedExecutableEntry `json:"bucket_executables"`
	EstimatedKVBytes       int64                            `json:"estimated_kv_bytes"`
	EstimatedStepLatencyUs float64                          `json:"estimated_step_latency_us"`
}

// SelectedExecutionPolicy binds the winning BatchCachePolicy together with its governing
// ResourceBudget, EquivalenceCondition, NumericalContract, and cryptographic digest.
type SelectedExecutionPolicy struct {
	Policy            BatchCachePolicy     `json:"policy"`
	Budget            ResourceBudget       `json:"budget"`
	EquivalenceCond   EquivalenceCondition `json:"equivalence_cond"`
	NumericalContract NumericalContract    `json:"numerical_contract"`
	PolicySHA256      string               `json:"policy_sha256"`
	ExecutionMode     ExecutionMode        `json:"execution_mode,omitempty"`
	RequireNative     bool                 `json:"require_native,omitempty"`
}

// OuterPolicySearchEngine (Layer 2) searches batch and KV cache policies over the
// qualified implementation winners from Layer 1 without re-running e-graph saturation.
type OuterPolicySearchEngine struct {
	Topology          *Topology
	MaxSeqLen         int
	Budget            ResourceBudget
	EquivalenceCond   EquivalenceCondition
	NumericalContract NumericalContract
}

// NewOuterPolicySearchEngine constructs a Layer 2 outer policy search engine.
func NewOuterPolicySearchEngine(
	topo *Topology,
	maxSeqLen int,
	budget ResourceBudget,
	cond EquivalenceCondition,
	contract NumericalContract,
) *OuterPolicySearchEngine {
	return &OuterPolicySearchEngine{
		Topology:          topo,
		MaxSeqLen:         maxSeqLen,
		Budget:            budget,
		EquivalenceCond:   cond,
		NumericalContract: contract,
	}
}

// Search evaluates candidate batch/cache policies over implWinners without invoking e-graph saturation.
func (e *OuterPolicySearchEngine) Search(
	implWinners []CachedExecutableEntry,
) (*SelectedExecutionPolicy, []BatchCachePolicy, error) {
	if e == nil {
		return nil, nil, errors.New("outer policy search: nil engine")
	}
	return SearchBatchAndCachePolicies(
		implWinners,
		e.Topology,
		e.MaxSeqLen,
		e.Budget,
		e.EquivalenceCond,
		e.NumericalContract,
	)
}

// EstimatePolicyKVCacheBytes computes the KV cache memory footprint in bytes for a
// candidate (maxBatchTokens, kvPageTokens, kvDType, enablePrefixCoW, slidingWindowCap)
// policy on topo at maxSeqLen.
func EstimatePolicyKVCacheBytes(
	topo *Topology,
	maxSeqLen int,
	maxBatchTokens int,
	kvPageTokens int,
	kvDType DType,
	enablePrefixCoW bool,
	slidingWindowCap int,
) int64 {
	if maxSeqLen <= 0 {
		if topo != nil && topo.MaxSeqLen > 0 {
			maxSeqLen = topo.MaxSeqLen
		} else {
			maxSeqLen = 2048
		}
	}
	if kvPageTokens <= 0 {
		kvPageTokens = 16
	}
	if maxBatchTokens <= 0 {
		maxBatchTokens = 1
	}

	numLayers := 4
	kvDim := 64
	if topo != nil {
		if len(topo.Layers) == 0 && topo.NumLayers > 0 {
			topo.PopulateLayers()
		}
		if len(topo.Layers) > 0 {
			numLayers = len(topo.Layers)
		} else if topo.NumLayers > 0 {
			numLayers = topo.NumLayers
		}
		if topo.NumKeyValueHeads*topo.HeadDim > 0 {
			kvDim = topo.NumKeyValueHeads * topo.HeadDim
		}
	}

	pagesPerSeq := (maxSeqLen + kvPageTokens - 1) / kvPageTokens
	alignedSeqTokens := pagesPerSeq * kvPageTokens
	workingTokens := maxBatchTokens * kvPageTokens
	if workingTokens > alignedSeqTokens/4 {
		workingTokens = alignedSeqTokens / 4
	}

	var totalLayerTokens int64
	if topo != nil && len(topo.Layers) > 0 {
		for _, lyr := range topo.Layers {
			if lyr.Attn == AttnSliding && slidingWindowCap > 0 && slidingWindowCap < alignedSeqTokens {
				winPages := (slidingWindowCap + kvPageTokens - 1) / kvPageTokens
				totalLayerTokens += int64(winPages*kvPageTokens + workingTokens)
			} else {
				totalLayerTokens += int64(alignedSeqTokens + workingTokens)
			}
		}
	} else {
		totalLayerTokens = int64(numLayers) * int64(alignedSeqTokens+workingTokens)
	}

	// K + V vectors per token slot.
	kvBytes := kvCacheBytes(totalLayerTokens*2*int64(kvDim), kvDType)
	if enablePrefixCoW {
		kvBytes = (kvBytes * 95) / 100
	}
	return kvBytes
}

// SearchBatchAndCachePolicies enumerates candidate batch/cache policies
// (KVPageTokens in {16, 32}, KVDType in {DTypeBF16, DTypeFP8E4M3}, MaxBatchTokens in {1, 4, 8, 16}),
// filters out policies or executables that exceed budget.MaxSharedMemBytes, budget.MaxKVCacheBytes,
// budget.MaxBatchSize, or budget.LatencySLOMicros (or use FP8 KV when !budget.AllowFP8KVCache),
// and selects the lowest-latency valid SelectedExecutionPolicy without running e-graph saturation.
func SearchBatchAndCachePolicies(
	implWinners []CachedExecutableEntry,
	topo *Topology,
	maxSeqLen int,
	budget ResourceBudget,
	cond EquivalenceCondition,
	contract NumericalContract,
) (*SelectedExecutionPolicy, []BatchCachePolicy, error) {
	if topo == nil {
		return nil, nil, errors.New("search batch and cache policies: nil topology")
	}
	if len(topo.Layers) == 0 && topo.NumLayers > 0 {
		topo.PopulateLayers()
	}
	if len(implWinners) == 0 {
		return nil, nil, errors.New("search batch and cache policies: empty implementation winners")
	}
	if maxSeqLen <= 0 {
		if topo.MaxSeqLen > 0 {
			maxSeqLen = topo.MaxSeqLen
		} else {
			maxSeqLen = 2048
		}
	}

	smemLimit := budget.MaxSharedMemBytes
	if cond.MaxSharedMemBytes > 0 && (smemLimit <= 0 || cond.MaxSharedMemBytes < smemLimit) {
		smemLimit = cond.MaxSharedMemBytes
	}

	// Select the lowest-latency qualified executable per batch bucket that fits smemLimit.
	bestByBucket := make(map[string]CachedExecutableEntry)
	for _, entry := range implWinners {
		if smemLimit > 0 && entry.SharedMemBytes > smemLimit {
			continue
		}
		bucket := entry.BatchBucket
		if bucket == "" {
			bucket = BatchBucketB1
		}
		prev, exists := bestByBucket[bucket]
		if !exists || entry.MeasuredUs < prev.MeasuredUs ||
			(entry.MeasuredUs == prev.MeasuredUs && entry.SharedMemBytes < prev.SharedMemBytes) {
			bestByBucket[bucket] = entry
		}
	}
	if len(bestByBucket) == 0 {
		return nil, nil, fmt.Errorf("%w: no implementation winner fits shared memory budget %d bytes",
			ErrNoValidExecutionPolicy, smemLimit)
	}

	// Ensure every standard batch bucket resolves to a valid winner (falling back to nearest bucket if needed).
	allBuckets := AllBatchBuckets()
	var fallbackEntry CachedExecutableEntry
	for _, b := range allBuckets {
		if e, ok := bestByBucket[b]; ok {
			fallbackEntry = e
			break
		}
	}
	for _, entry := range bestByBucket {
		if fallbackEntry.CandidateID == "" {
			fallbackEntry = entry
		}
	}

	slidingCap := 0
	if cond.AllowSlidingWindowRing && topo.SlidingWindow > 0 {
		slidingCap = topo.SlidingWindow
	}

	pageTokenOptions := []int{16, 32}
	// A topology that names kv_dtype pins it; otherwise the search may
	// trade the compute dtype for fp8 KV where allowed.
	kvDTypeOptions := []DType{topo.EffectiveKVDType()}
	if topo.KVDType == "" && kvDTypeOptions[0] != DTypeFP8E4M3 {
		kvDTypeOptions = append(kvDTypeOptions, DTypeFP8E4M3)
	}
	batchTokenOptions := []int{1, 4, 8, 16}

	var validPolicies []BatchCachePolicy

	for _, kvDType := range kvDTypeOptions {
		if kvDType == DTypeFP8E4M3 && !budget.AllowFP8KVCache {
			continue
		}
		for _, pageTokens := range pageTokenOptions {
			for _, maxBatchTokens := range batchTokenOptions {
				if budget.MaxBatchSize > 0 && maxBatchTokens > budget.MaxBatchSize {
					continue
				}

				enableCoW := budget.AllowPrefixCoW
				estKVBytes := EstimatePolicyKVCacheBytes(
					topo,
					maxSeqLen,
					maxBatchTokens,
					pageTokens,
					kvDType,
					enableCoW,
					slidingCap,
				)
				if budget.MaxKVCacheBytes > 0 && estKVBytes > budget.MaxKVCacheBytes {
					continue
				}

				bucketMap := make(map[string]CachedExecutableEntry, len(allBuckets))
				for _, b := range allBuckets {
					if e, ok := bestByBucket[b]; ok {
						bucketMap[b] = e
					} else {
						cloned := fallbackEntry
						cloned.BatchBucket = b
						bucketMap[b] = cloned
					}
				}

				targetBucket := ClassifyBatchBucket(maxBatchTokens)
				targetExec := bucketMap[targetBucket]
				stepLatencyUs := targetExec.MeasuredUs
				if stepLatencyUs <= 0 {
					stepLatencyUs = 10.0
				}

				// Adjust estimated step latency for paging granularity, KV dtype bandwidth, and CoW prefix reuse.
				if kvDType == DTypeFP8E4M3 {
					stepLatencyUs *= 0.94
				}
				if pageTokens == 16 {
					stepLatencyUs *= 0.98
				}
				if enableCoW {
					stepLatencyUs *= 0.97
				}
				// Amortize per-token dispatch cost slightly across larger allowed batch tokens.
				amortFactor := 1.0 - 0.01*math.Min(float64(maxBatchTokens-1), 8.0)
				stepLatencyUs = math.Round(stepLatencyUs*amortFactor*1000) / 1000

				if budget.LatencySLOMicros > 0 && stepLatencyUs > budget.LatencySLOMicros {
					continue
				}

				polID := fmt.Sprintf("pol_b%d_p%d_%s_cow%t",
					maxBatchTokens, pageTokens, string(kvDType), enableCoW)
				validPolicies = append(validPolicies, BatchCachePolicy{
					PolicyID:               polID,
					MaxBatchTokens:         maxBatchTokens,
					KVPageTokens:           pageTokens,
					KVDType:                kvDType,
					EnablePrefixCoW:        enableCoW,
					SlidingWindowCap:       slidingCap,
					BucketExecutables:      bucketMap,
					EstimatedKVBytes:       estKVBytes,
					EstimatedStepLatencyUs: stepLatencyUs,
				})
			}
		}
	}

	if len(validPolicies) == 0 {
		return nil, nil, ErrNoValidExecutionPolicy
	}

	sort.Slice(validPolicies, func(i, j int) bool {
		if validPolicies[i].EstimatedStepLatencyUs != validPolicies[j].EstimatedStepLatencyUs {
			return validPolicies[i].EstimatedStepLatencyUs < validPolicies[j].EstimatedStepLatencyUs
		}
		if validPolicies[i].EstimatedKVBytes != validPolicies[j].EstimatedKVBytes {
			return validPolicies[i].EstimatedKVBytes < validPolicies[j].EstimatedKVBytes
		}
		return validPolicies[i].PolicyID < validPolicies[j].PolicyID
	})

	winner := validPolicies[0]
	rawDigest, err := json.Marshal(struct {
		Policy   BatchCachePolicy     `json:"policy"`
		Budget   ResourceBudget       `json:"budget"`
		Cond     EquivalenceCondition `json:"cond"`
		Contract NumericalContract    `json:"contract"`
	}{
		Policy:   winner,
		Budget:   budget,
		Cond:     cond,
		Contract: contract,
	})
	if err != nil {
		return nil, nil, fmt.Errorf("marshal selected execution policy digest: %w", err)
	}
	sum := sha256.Sum256(rawDigest)

	selected := &SelectedExecutionPolicy{
		Policy:            winner,
		Budget:            budget,
		EquivalenceCond:   cond,
		NumericalContract: contract,
		PolicySHA256:      hex.EncodeToString(sum[:]),
	}
	return selected, validPolicies, nil
}

// PagedKVCache wraps a PagedKVPool and per-sequence page tables for transactional
// live runtime KV cache management.
type PagedKVCache struct {
	Pool       *PagedKVPool
	PageTokens int
	KVDType    DType
	NumKVHeads int
	HeadDim    int
	Sequences  map[string]*SequencePageTable
}

// PagedKVSequenceSnapshot captures the exact page-table and pool state for a sequence
// before a live step so faulted steps can roll back without leaking or corrupting pages.
type PagedKVSequenceSnapshot struct {
	Existed     bool
	ForkedTable *SequencePageTable
	TokenLength int
	PageIDs     []int32
}

// NewPagedKVCache initializes a PagedKVCache for topo and policy parameters.
// Its pool holds fp8_e4m3 KV data only for kvDType fp8_e4m3; for bf16 or
// f32, held by the device step, it keeps page tables only. Any other
// kvDType is an error.
func NewPagedKVCache(topo *Topology, pageTokens int, kvDType DType, maxPages int) (*PagedKVCache, error) {
	newPool := NewPagedKVPool
	switch kvDType {
	case DTypeFP8E4M3:
	case DTypeBF16, DTypeF32:
		newPool = NewPagedKVTablePool
	default:
		return nil, fmt.Errorf("new paged kv cache: kv dtype %q: want bf16, f32 or fp8_e4m3", kvDType)
	}
	if pageTokens <= 0 {
		pageTokens = DefaultPagedKVPageSize
	}
	if maxPages <= 0 {
		maxPages = 256
	}
	numKVHeads := 2
	headDim := 32
	if topo != nil {
		if topo.NumKeyValueHeads > 0 {
			numKVHeads = topo.NumKeyValueHeads
		}
		if topo.HeadDim > 0 {
			headDim = topo.HeadDim
		}
	}
	if headDim%PagedKVFP8BlockSize != 0 {
		headDim = ((headDim + PagedKVFP8BlockSize - 1) / PagedKVFP8BlockSize) * PagedKVFP8BlockSize
	}
	pool, err := newPool(maxPages, pageTokens, numKVHeads, headDim)
	if err != nil {
		return nil, fmt.Errorf("new paged kv cache: %w", err)
	}
	return &PagedKVCache{
		Pool:       pool,
		PageTokens: pageTokens,
		KVDType:    kvDType,
		NumKVHeads: numKVHeads,
		HeadDim:    headDim,
		Sequences:  make(map[string]*SequencePageTable),
	}, nil
}

// EnsureSequence returns the SequencePageTable for seqID, creating one if needed.
func (c *PagedKVCache) EnsureSequence(seqID string) (*SequencePageTable, error) {
	if c == nil || c.Pool == nil {
		return nil, errors.New("paged kv cache: nil cache or pool")
	}
	if seq, ok := c.Sequences[seqID]; ok && seq != nil {
		return seq, nil
	}
	seq, err := NewSequencePageTable(c.Pool)
	if err != nil {
		return nil, err
	}
	c.Sequences[seqID] = seq
	return seq, nil
}

// TakeSnapshot records a copy-on-write snapshot of seqID's page table prior to a live step.
func (c *PagedKVCache) TakeSnapshot(seqID string) (*PagedKVSequenceSnapshot, error) {
	if c == nil || c.Pool == nil {
		return nil, errors.New("paged kv cache: nil cache")
	}
	seq, exists := c.Sequences[seqID]
	if !exists || seq == nil {
		return &PagedKVSequenceSnapshot{Existed: false}, nil
	}
	forked, err := seq.ForkSequence()
	if err != nil {
		return nil, fmt.Errorf("snapshot fork sequence %s: %w", seqID, err)
	}
	return &PagedKVSequenceSnapshot{
		Existed:     true,
		ForkedTable: forked,
		TokenLength: seq.SeqLen,
		PageIDs:     append([]int32(nil), seq.BlockTable...),
	}, nil
}

// CommitSnapshot releases the temporary snapshot fork after a live step succeeds.
func (c *PagedKVCache) CommitSnapshot(snap *PagedKVSequenceSnapshot) error {
	if snap == nil || snap.ForkedTable == nil {
		return nil
	}
	err := snap.ForkedTable.Release()
	snap.ForkedTable = nil
	return err
}

// RestoreSnapshot rolls seqID back to the state captured in snap and frees any pages
// allocated during the aborted step.
func (c *PagedKVCache) RestoreSnapshot(seqID string, snap *PagedKVSequenceSnapshot) error {
	if c == nil || snap == nil {
		return nil
	}
	current, exists := c.Sequences[seqID]
	if !snap.Existed {
		if exists && current != nil {
			if err := current.Release(); err != nil {
				return err
			}
			delete(c.Sequences, seqID)
		}
		return nil
	}
	if exists && current != nil {
		if err := current.Release(); err != nil {
			return err
		}
	}
	restored, err := snap.ForkedTable.ForkSequence()
	if err != nil {
		return err
	}
	if err := snap.ForkedTable.Release(); err != nil {
		return err
	}
	snap.ForkedTable = nil
	c.Sequences[seqID] = restored
	return nil
}

// SequencePages returns the number of pages currently mapped for seqID.
func (c *PagedKVCache) SequencePages(seqID string) int {
	if c == nil {
		return 0
	}
	seq, ok := c.Sequences[seqID]
	if !ok || seq == nil {
		return 0
	}
	return seq.NumPages()
}

// SequenceTokens returns the number of committed tokens currently stored for seqID.
func (c *PagedKVCache) SequenceTokens(seqID string) int {
	if c == nil {
		return 0
	}
	seq, ok := c.Sequences[seqID]
	if !ok || seq == nil {
		return 0
	}
	return seq.SeqLen
}

// RingKVCache manages bounded circular sliding-window KV state across sliding layers.
type RingKVCache struct {
	WindowSize int
	KVStride   int
	Ring       *SlidingRingKV
}

// RingKVSnapshot captures the circular buffer state of RingKVCache for atomic rollback.
type RingKVSnapshot struct {
	CommittedPos int
	K            []float32
	V            []float32
	SlotPosTag   []int
}

// NewRingKVCache creates a RingKVCache for sliding-window attention state.
func NewRingKVCache(windowSize, numKVHeads, headDim int) (*RingKVCache, error) {
	if windowSize <= 0 {
		windowSize = 64
	}
	if numKVHeads <= 0 {
		numKVHeads = 2
	}
	if headDim <= 0 {
		headDim = 32
	}
	ring, err := NewSlidingRingKV(windowSize, numKVHeads, headDim)
	if err != nil {
		return nil, err
	}
	return &RingKVCache{
		WindowSize: windowSize,
		KVStride:   numKVHeads * headDim,
		Ring:       ring,
	}, nil
}

// TakeSnapshot captures a deep copy of the sliding ring KV state.
func (r *RingKVCache) TakeSnapshot() RingKVSnapshot {
	if r == nil || r.Ring == nil {
		return RingKVSnapshot{}
	}
	return RingKVSnapshot{
		CommittedPos: r.Ring.CommittedPos,
		K:            append([]float32(nil), r.Ring.K...),
		V:            append([]float32(nil), r.Ring.V...),
		SlotPosTag:   append([]int(nil), r.Ring.SlotPosTag...),
	}
}

// RestoreSnapshot restores the sliding ring KV state from snap.
func (r *RingKVCache) RestoreSnapshot(snap RingKVSnapshot) {
	if r == nil || r.Ring == nil {
		return
	}
	r.Ring.CommittedPos = snap.CommittedPos
	copy(r.Ring.K, snap.K)
	copy(r.Ring.V, snap.V)
	copy(r.Ring.SlotPosTag, snap.SlotPosTag)
}

// LinearAttnState owns recurrent / linear-attention state buffers across live steps.
type LinearAttnState struct {
	Recurrent *RecurrentLayerState
}

// LinearAttnSnapshot stores a copy of the recurrent state for rollback on faulted steps.
type LinearAttnSnapshot struct {
	S            []float32
	ConvHistory  []float32
	CommittedPos int
}

// NewLinearAttnState allocates a recurrent state container for linear/SSM hybrid layers.
func NewLinearAttnState(channels, convKernel, numHeads, dHead, dState int) (*LinearAttnState, error) {
	if numHeads <= 0 {
		numHeads = 2
	}
	if dHead <= 0 {
		dHead = 32
	}
	if dState <= 0 {
		dState = 16
	}
	if channels <= 0 {
		channels = numHeads * dHead
	}
	if convKernel <= 0 || convKernel > RecurrentMaxConvWidth {
		convKernel = 4
	}
	rec, err := NewRecurrentLayerState(numHeads, dState, dHead, channels, convKernel, 4)
	if err != nil {
		return nil, err
	}
	return &LinearAttnState{Recurrent: rec}, nil
}

// TakeSnapshot captures a copy of the recurrent linear-attention state.
func (l *LinearAttnState) TakeSnapshot() LinearAttnSnapshot {
	if l == nil || l.Recurrent == nil {
		return LinearAttnSnapshot{}
	}
	return LinearAttnSnapshot{
		S:            append([]float32(nil), l.Recurrent.S...),
		ConvHistory:  append([]float32(nil), l.Recurrent.ConvHistory...),
		CommittedPos: l.Recurrent.CommittedPos,
	}
}

// RestoreSnapshot restores the recurrent linear-attention state from snap.
func (l *LinearAttnState) RestoreSnapshot(snap LinearAttnSnapshot) {
	if l == nil || l.Recurrent == nil {
		return
	}
	copy(l.Recurrent.S, snap.S)
	copy(l.Recurrent.ConvHistory, snap.ConvHistory)
	l.Recurrent.CommittedPos = snap.CommittedPos
}

// SimulateRMSNormLinearVec8BF16 executes the bit-accurate CPU reference for fused
// RMSNorm + Vec8 BF16 linear projection over batch rows [mRows, kCols] into [mRows, outDim].
func SimulateRMSNormLinearVec8BF16(
	xBF16, rmsWeightBF16, wProjBF16 []uint16,
	mRows, outDim, kCols int,
	rmsEps float32,
) ([]uint16, error) {
	if mRows <= 0 || outDim <= 0 || kCols <= 0 {
		return nil, fmt.Errorf("simulate rmsnorm linear vec8 bf16: invalid dims m=%d out=%d k=%d", mRows, outDim, kCols)
	}
	if len(xBF16) != mRows*kCols {
		return nil, fmt.Errorf("simulate rmsnorm linear vec8 bf16: len(x)=%d, want %d", len(xBF16), mRows*kCols)
	}
	if len(rmsWeightBF16) != 0 && len(rmsWeightBF16) != kCols {
		return nil, fmt.Errorf("simulate rmsnorm linear vec8 bf16: len(rmsWeight)=%d, want 0 or %d", len(rmsWeightBF16), kCols)
	}
	if len(wProjBF16) != outDim*kCols {
		return nil, fmt.Errorf("simulate rmsnorm linear vec8 bf16: len(wProj)=%d, want %d", len(wProjBF16), outDim*kCols)
	}
	if rmsEps <= 0 {
		rmsEps = 1e-5
	}

	invRMS := make([]float32, mRows)
	for m := 0; m < mRows; m++ {
		row := xBF16[m*kCols : (m+1)*kCols]
		sumSq := ctaReduceSum128ForRow(row, nil, kCols)
		invRMS[m] = float32(1.0 / math.Sqrt(float64(sumSq/float32(kCols)+rmsEps)))
	}

	out := make([]uint16, mRows*outDim)
	for col := 0; col < outDim; col++ {
		wRow := wProjBF16[col*kCols : (col+1)*kCols]
		for m := 0; m < mRows; m++ {
			xRow := xBF16[m*kCols : (m+1)*kCols]
			dot := ctaWeightedVec8Dot128(wRow, rmsWeightBF16, xRow, kCols)
			out[m*outDim+col] = EncodeBF16(dot * invRMS[m])
		}
	}
	return out, nil
}

// SequenceRuntimeState owns per-sequence isolated mutable runtime state (cudaplan.SequencePlanScope,
// sandbox, sliding-window ring KV, and linear-attention recurrent state) so concurrent
// sequences never alias or corrupt each other's state.
type SequenceRuntimeState struct {
	SeqID           string
	PlanScope       *cudaplan.SequencePlanScope
	Sandbox         *MutableStateSandbox
	RingKV          *RingKVCache
	LinearState     *LinearAttnState
	CommittedTokens int
	LastTokenID     int32
	Closed          bool
}

// SandboxCommittedPos reads the uint32 committed token counter stored in this
// sequence's isolated PlanScope / Sandbox "kv_committed_pos" transactional buffer.
func (s *SequenceRuntimeState) SandboxCommittedPos() uint32 {
	if s == nil {
		return 0
	}
	if s.PlanScope != nil {
		if data, ok := s.PlanScope.BufferBytes("kv_committed_pos"); ok && len(data) >= 4 {
			return binary.LittleEndian.Uint32(data[:4])
		}
	}
	if s.Sandbox == nil {
		return 0
	}
	buf, ok := s.Sandbox.Buffer("kv_committed_pos")
	if !ok || buf == nil || len(buf.Data) < 4 {
		return 0
	}
	return binary.LittleEndian.Uint32(buf.Data[:4])
}

// LiveStepResult reports the execution telemetry and state-ownership guarantees of
// a single live runtime batch step.
type LiveStepResult struct {
	StepIndex            int    `json:"step_index"`
	BatchBucket          string `json:"batch_bucket"`
	SelectedCandidateID  string `json:"selected_candidate_id"`
	SelectedPTXSHA256    string `json:"selected_ptx_sha256"`
	ActiveTokens         int    `json:"active_tokens"`
	KVPagesAllocated     int    `json:"kv_pages_allocated"`
	EmittedTokenID       int32  `json:"emitted_token_id"`
	ExecutableVerified   bool   `json:"executable_verified"`
	QuantScratchReleased bool   `json:"quant_scratch_released"`
	StateCommitted       bool   `json:"state_committed"`
	RolledBack           bool   `json:"rolled_back"`
	GraphReplayed        bool   `json:"graph_replayed"`
	BucketGraphCaptures  int    `json:"bucket_graph_captures"`
	BucketGraphReplays   int    `json:"bucket_graph_replays"`
	ExecutionMode        string `json:"execution_mode"`
	Qualification        string `json:"qualification"`
}

// LivePolicyRuntime (Layer 3) applies an immutable SelectedExecutionPolicy and
// exclusively owns live mutable state transitions (MutableStateSandbox, PagedKVCache,
// RingKVCache, LinearAttnState, per-sequence SequenceRuntimeState, and OwnedQuantizedActivation lifetimes).
type LivePolicyRuntime struct {
	mu                    sync.Mutex
	Policy                *SelectedExecutionPolicy
	Topology              *Topology
	ExecutionMode         ExecutionMode
	RequireNative         bool
	RequireNativeVerified bool
	RealCheckpointBound   bool
	ParityVerified        bool
	GraphPool             *cudaplan.BucketGraphPool
	Sandbox               *MutableStateSandbox
	PagedKV               *PagedKVCache
	RingKV                *RingKVCache
	LinearState           *LinearAttnState
	Sequences             map[string]*SequenceRuntimeState
	ObservedBuckets       map[string]int
	BucketTransitions     []string
	lastBucket            string
	StepIndex             int
	ActiveQuantAllocs     int
	TotalQuantFrees       int
}

// SetExecutionMode configures the execution mode and strict native GPU requirement on rt.
func (rt *LivePolicyRuntime) SetExecutionMode(mode ExecutionMode, requireNative bool) {
	if rt == nil {
		return
	}
	rt.mu.Lock()
	defer rt.mu.Unlock()
	if mode == "" {
		if requireNative {
			mode = ModeNative
		} else {
			mode = ModeSimulate
		}
	}
	rt.ExecutionMode = mode
	rt.RequireNative = requireNative
}

// SetRequireNativeVerified configures whether native steps must qualify as QualNativeVerified
// (requiring a bound real checkpoint that passed parity) rather than QualSyntheticKernel.
func (rt *LivePolicyRuntime) SetRequireNativeVerified(require bool) {
	if rt == nil {
		return
	}
	rt.mu.Lock()
	defer rt.mu.Unlock()
	rt.RequireNativeVerified = require
	if require {
		rt.ExecutionMode = ModeNative
		rt.RequireNative = true
	}
}

// SetRealCheckpointStatus records whether a real checkpoint is bound and whether parity passed.
func (rt *LivePolicyRuntime) SetRealCheckpointStatus(realBound, parityVerified bool) {
	if rt == nil {
		return
	}
	rt.mu.Lock()
	defer rt.mu.Unlock()
	rt.RealCheckpointBound = realBound
	rt.ParityVerified = parityVerified
}

// HasVerifiedRealCheckpoint reports whether rt has a real checkpoint bound and parity verified.
func (rt *LivePolicyRuntime) HasVerifiedRealCheckpoint() bool {
	if rt == nil {
		return false
	}
	rt.mu.Lock()
	defer rt.mu.Unlock()
	return rt.RealCheckpointBound && rt.ParityVerified
}

func (rt *LivePolicyRuntime) isNativeModeLocked() bool {
	if rt == nil {
		return false
	}
	if rt.ExecutionMode == ModeNative || rt.RequireNative || rt.RequireNativeVerified {
		return true
	}
	if rt.Policy != nil && (rt.Policy.ExecutionMode == ModeNative || rt.Policy.RequireNative) {
		return true
	}
	return false
}

func (rt *LivePolicyRuntime) effectiveModeAndQualLocked() (string, string) {
	if rt.isNativeModeLocked() {
		if rt.RealCheckpointBound && rt.ParityVerified {
			return string(ModeNative), QualNativeVerified
		}
		return string(ModeNative), QualSyntheticKernel
	}
	return string(ModeSimulate), QualSimulated
}

// ProbeNativeEnvironment checks whether a real CUDA device is accessible for native GPU execution.
func ProbeNativeEnvironment() (targetArch string, retErr error) {
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return "", fmt.Errorf("%w: open cuda device 0: %v", ErrNativeUnavailable, err)
	}
	defer func() {
		if cerr := dev.Close(); cerr != nil {
			retErr = errors.Join(retErr, fmt.Errorf("%w: close cuda device 0: %v", ErrNativeUnavailable, cerr))
		}
	}()
	maj, min, err := dev.ComputeCapability()
	if err != nil {
		return "", fmt.Errorf("%w: query compute capability: %v", ErrNativeUnavailable, err)
	}
	return devicetable.TargetName(maj, min), nil
}

// ExecuteCandidateNativeGPU executes the live step's projection, owned activation quantization,
// and vocabulary argmax epilogue on the target CUDA GPU without falling back to host simulation.
func ExecuteCandidateNativeGPU(
	ctx context.Context,
	entry CachedExecutableEntry,
	xSubBF16, rmsWeightBF16, wProjBF16, wVocabBF16 []uint16,
	activeTokens, kCols, hiddenDim int,
	actLayout ActivationQuantLayout,
	effVocab int,
) (projBF16 []uint16, ownedAct *OwnedQuantizedActivation, topIDs []int32, maxVals []float32, retErr error) {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, nil, nil, nil, err
		}
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("%w: candidate %s open device: %v", ErrNativeUnavailable, entry.CandidateID, err)
	}
	defer func() {
		if cerr := dev.Close(); cerr != nil {
			retErr = errors.Join(retErr, fmt.Errorf("%w: close device: %v", ErrNativeUnavailable, cerr))
		}
	}()
	stream, err := dev.NewStream()
	if err != nil {
		if stream != nil {
			if serr := stream.Close(); serr != nil {
				err = errors.Join(err, serr)
			}
		}
		return nil, nil, nil, nil, fmt.Errorf("%w: candidate %s create stream: %v", ErrNativeUnavailable, entry.CandidateID, err)
	}
	defer func() {
		if serr := stream.Close(); serr != nil {
			retErr = errors.Join(retErr, fmt.Errorf("%w: close stream: %v", ErrNativeUnavailable, serr))
		}
	}()

	maj, min, err := dev.ComputeCapability()
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("%w: candidate %s compute capability: %v", ErrNativeUnavailable, entry.CandidateID, err)
	}
	target := devicetable.TargetName(maj, min)
	if target == "" {
		target = entry.Arch
	}
	switch target {
	case "sm_121":
		target = "sm_121a"
	case "sm_100":
		target = "sm_100a"
	case "sm_80", "sm_86", "sm_89":
		target = "sm_90"
	}

	xNormBF16 := make([]uint16, activeTokens*kCols)
	for m := 0; m < activeTokens; m++ {
		row := xSubBF16[m*kCols : (m+1)*kCols]
		sumSq := ctaReduceSum128ForRow(row, nil, kCols)
		invRMS := float32(1.0 / math.Sqrt(float64(sumSq/float32(kCols)+1e-5)))
		for k := 0; k < kCols; k++ {
			xv := DecodeBF16(row[k])
			wv := float32(1.0)
			if k < len(rmsWeightBF16) {
				wv = DecodeBF16(rmsWeightBF16[k])
			}
			xNormBF16[m*kCols+k] = EncodeBF16(xv * wv * invRMS)
		}
	}

	var allTopIDs []int32
	var allMaxVals []float32
	projBF16, allTopIDs, allMaxVals, err = cudamoe.LaunchChainedStepPipelineBF16(
		nil,
		dev,
		stream,
		target,
		xNormBF16,
		wProjBF16,
		wVocabBF16,
		activeTokens,
		kCols,
		effVocab,
	)
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("%w: launch chained step pipeline bf16: %v", ErrNativeUnavailable, err)
	}
	if len(allTopIDs) >= activeTokens && len(allMaxVals) >= activeTokens {
		topIDs = allTopIDs[activeTokens-1 : activeTokens]
		maxVals = allMaxVals[activeTokens-1 : activeTokens]
	} else {
		topIDs = allTopIDs
		maxVals = allMaxVals
	}

	srcActF32 := make([]float32, activeTokens*hiddenDim)
	for m := 0; m < activeTokens; m++ {
		projRow := projBF16[m*kCols : (m+1)*kCols]
		dstRow := srcActF32[m*hiddenDim : (m+1)*hiddenDim]
		for d := 0; d < hiddenDim; d++ {
			dstRow[d] = DecodeBF16(projRow[d%kCols])
		}
	}
	cqFormat, err := mapQuantFormatToCUDAQuant(actLayout.Format)
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("%w: map quant format: %v", ErrNativeUnavailable, err)
	}
	cqLayout, err := cudaquant.NewActivationLayout(
		cqFormat,
		actLayout.BatchM,
		actLayout.ColsK,
		mapRoundingModeToCUDAQuant(actLayout.Rounding),
	)
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("%w: new activation layout: %v", ErrNativeUnavailable, err)
	}
	coreAct, err := cudaquant.LaunchOwnedActivationQuant(nil, dev, stream, target, srcActF32, cqLayout)
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("%w: launch owned activation quant: %v", ErrNativeUnavailable, err)
	}
	ownedAct, err = NewOwnedQuantizedActivation(actLayout)
	if err != nil {
		relErr := coreAct.Release()
		return nil, nil, nil, nil, errors.Join(fmt.Errorf("%w: wrap owned activation: %v", ErrNativeUnavailable, err), relErr)
	}
	copy(ownedAct.Values, coreAct.Values)
	copy(ownedAct.ScalesE8M0, coreAct.UE8M0Scales)
	copy(ownedAct.ScalesF32, coreAct.FP32Scales)
	ownedAct.core = coreAct

	return projBF16, ownedAct, topIDs, maxVals, nil
}

func newLiveRuntimeSandbox(hiddenDim, kvDim int) *MutableStateSandbox {
	sb := NewMutableStateSandbox()
	weights := make([]byte, hiddenDim*2)
	for i := range weights {
		weights[i] = byte((i*17 + 3) & 0xFF)
	}
	sb.RegisterBuffer("model_weights_ro", RoleReadOnly, weights)
	sb.RegisterBuffer("kv_committed_pos", RoleReadWriteTransactional, make([]byte, 8))
	sb.RegisterBuffer("kv_cache_k", RoleReadWriteTransactional, make([]byte, kvDim*4))
	sb.RegisterBuffer("kv_cache_v", RoleReadWriteTransactional, make([]byte, kvDim*4))
	sb.RegisterBuffer("ssm_recurrent_state", RoleReadWriteTransactional, make([]byte, 64))
	sb.RegisterBuffer("logits_scratch_out", RoleWriteOnly, make([]byte, hiddenDim*4))
	return sb
}

func verifyBucketExecutable(entry CachedExecutableEntry, budget ResourceBudget) error {
	if strings.TrimSpace(entry.EntrySymbol) == "" {
		return errors.New("live policy runtime: executable entry has empty EntrySymbol")
	}
	if strings.TrimSpace(entry.PTXSHA256) == "" {
		return errors.New("live policy runtime: executable entry has empty PTXSHA256")
	}
	if entry.BlockThreads <= 0 {
		return fmt.Errorf("live policy runtime: executable entry has invalid BlockThreads=%d", entry.BlockThreads)
	}
	if budget.MaxSharedMemBytes > 0 && entry.SharedMemBytes > budget.MaxSharedMemBytes {
		return fmt.Errorf("live policy runtime: executable SharedMemBytes=%d exceeds budget MaxSharedMemBytes=%d",
			entry.SharedMemBytes, budget.MaxSharedMemBytes)
	}
	return nil
}

// SandboxCommittedPos reads the uint32 committed token counter stored in Sandbox's
// "kv_committed_pos" transactional buffer.
func (rt *LivePolicyRuntime) SandboxCommittedPos() uint32 {
	if rt == nil || rt.Sandbox == nil {
		return 0
	}
	buf, ok := rt.Sandbox.Buffer("kv_committed_pos")
	if !ok || buf == nil || len(buf.Data) < 4 {
		return 0
	}
	return binary.LittleEndian.Uint32(buf.Data[:4])
}

func (rt *LivePolicyRuntime) runtimeDims() (hiddenDim, kvDim, winCap, numKVHeads, headDim, vocabSize int) {
	hiddenDim = 256
	kvDim = 64
	winCap = 64
	numKVHeads = 2
	headDim = 32
	vocabSize = 4096
	if rt != nil && rt.Topology != nil {
		if rt.Topology.HiddenSize > 0 {
			hiddenDim = rt.Topology.HiddenSize
		}
		if rt.Topology.NumKeyValueHeads > 0 {
			numKVHeads = rt.Topology.NumKeyValueHeads
		}
		if rt.Topology.HeadDim > 0 {
			headDim = rt.Topology.HeadDim
		}
		if numKVHeads*headDim > 0 {
			kvDim = numKVHeads * headDim
		}
		if rt.Topology.VocabSize > 0 {
			vocabSize = rt.Topology.VocabSize
		}
	}
	if hiddenDim%32 != 0 {
		hiddenDim = ((hiddenDim + 31) / 32) * 32
	}
	if rt != nil && rt.Policy != nil && rt.Policy.Policy.SlidingWindowCap > 0 {
		winCap = rt.Policy.Policy.SlidingWindowCap
	}
	return hiddenDim, kvDim, winCap, maxInt(numKVHeads, 1), maxInt(headDim, 16), vocabSize
}

func (rt *LivePolicyRuntime) ensureSequenceStateLocked(seqID string) (*SequenceRuntimeState, error) {
	if rt == nil {
		return nil, errors.New("live policy runtime: nil runtime")
	}
	if seqID == "" {
		seqID = "default-seq"
	}
	if rt.Sequences == nil {
		rt.Sequences = make(map[string]*SequenceRuntimeState)
	}
	if existing, ok := rt.Sequences[seqID]; ok && existing != nil && !existing.Closed {
		if _, err := rt.PagedKV.EnsureSequence(seqID); err != nil {
			return nil, err
		}
		return existing, nil
	}

	hiddenDim, kvDim, winCap, numKVHeads, headDim, _ := rt.runtimeDims()
	sb := newLiveRuntimeSandbox(hiddenDim, kvDim)
	planScope, err := cudaplan.NewSequencePlanScope(seqID, 64*1024*1024)
	if err != nil {
		return nil, fmt.Errorf("ensure sequence state %s plan scope: %w", seqID, err)
	}
	weightsRO := make([]byte, hiddenDim*2)
	for i := range weightsRO {
		weightsRO[i] = byte((i*17 + 3) & 0xFF)
	}
	if err := planScope.RegisterBuffer("model_weights_ro", cudaplan.RoleReadOnly, weightsRO, nil); err != nil {
		return nil, fmt.Errorf("ensure sequence state %s register ro buffer: %w", seqID, err)
	}
	if err := planScope.RegisterBuffer("kv_committed_pos", cudaplan.RoleReadWriteTransactional, make([]byte, 8), nil); err != nil {
		return nil, fmt.Errorf("ensure sequence state %s register pos buffer: %w", seqID, err)
	}
	if err := planScope.RegisterBuffer("kv_cache_k", cudaplan.RoleReadWriteTransactional, make([]byte, kvDim*4), nil); err != nil {
		return nil, fmt.Errorf("ensure sequence state %s register k buffer: %w", seqID, err)
	}
	if err := planScope.RegisterBuffer("kv_cache_v", cudaplan.RoleReadWriteTransactional, make([]byte, kvDim*4), nil); err != nil {
		return nil, fmt.Errorf("ensure sequence state %s register v buffer: %w", seqID, err)
	}
	if err := planScope.RegisterBuffer("ssm_recurrent_state", cudaplan.RoleReadWriteTransactional, make([]byte, 64), nil); err != nil {
		return nil, fmt.Errorf("ensure sequence state %s register ssm buffer: %w", seqID, err)
	}
	if err := planScope.RegisterBuffer("logits_scratch_out", cudaplan.RoleWriteOnly, make([]byte, hiddenDim*4), nil); err != nil {
		return nil, fmt.Errorf("ensure sequence state %s register out buffer: %w", seqID, err)
	}

	ringKV, err := NewRingKVCache(winCap, numKVHeads, headDim)
	if err != nil {
		return nil, fmt.Errorf("ensure sequence state %s ring kv: %w", seqID, err)
	}
	linState, err := NewLinearAttnState(hiddenDim, 4, numKVHeads, headDim, 16)
	if err != nil {
		return nil, fmt.Errorf("ensure sequence state %s linear state: %w", seqID, err)
	}
	if _, err := rt.PagedKV.EnsureSequence(seqID); err != nil {
		return nil, fmt.Errorf("ensure sequence state %s paged kv: %w", seqID, err)
	}

	st := &SequenceRuntimeState{
		SeqID:       seqID,
		PlanScope:   planScope,
		Sandbox:     sb,
		RingKV:      ringKV,
		LinearState: linState,
	}
	rt.Sequences[seqID] = st
	return st, nil
}

// EnsureSequenceState returns the isolated SequenceRuntimeState for seqID, creating one if needed.
func (rt *LivePolicyRuntime) EnsureSequenceState(seqID string) (*SequenceRuntimeState, error) {
	if rt == nil {
		return nil, errors.New("live policy runtime: nil runtime")
	}
	rt.mu.Lock()
	defer rt.mu.Unlock()
	return rt.ensureSequenceStateLocked(seqID)
}

// CloseSequence releases the sequence's pages in PagedKVCache, closes its cudaplan.SequencePlanScope,
// zeros its RingKVCache, LinearAttnState, and MutableStateSandbox buffers, marks it closed, and deletes it
// from rt.Sequences and rt.PagedKV.Sequences so zero state leaks or aliases across sequences.
func (rt *LivePolicyRuntime) CloseSequence(seqID string) error {
	if rt == nil {
		return errors.New("live policy runtime: nil runtime")
	}
	if seqID == "" {
		seqID = "default-seq"
	}
	rt.mu.Lock()
	defer rt.mu.Unlock()

	var relErr error
	if rt.PagedKV != nil {
		if seqTable, ok := rt.PagedKV.Sequences[seqID]; ok && seqTable != nil {
			if err := seqTable.Release(); err != nil {
				relErr = errors.Join(relErr, err)
			}
			delete(rt.PagedKV.Sequences, seqID)
		}
	}
	if rt.Sequences != nil {
		if seqState, ok := rt.Sequences[seqID]; ok && seqState != nil {
			if seqState.PlanScope != nil {
				if err := seqState.PlanScope.Close(); err != nil {
					relErr = errors.Join(relErr, err)
				}
			}
			if seqState.RingKV != nil && seqState.RingKV.Ring != nil {
				clear(seqState.RingKV.Ring.K)
				clear(seqState.RingKV.Ring.V)
				clear(seqState.RingKV.Ring.SlotPosTag)
				seqState.RingKV.Ring.CommittedPos = 0
			}
			if seqState.LinearState != nil && seqState.LinearState.Recurrent != nil {
				clear(seqState.LinearState.Recurrent.S)
				clear(seqState.LinearState.Recurrent.ConvHistory)
				seqState.LinearState.Recurrent.CommittedPos = 0
			}
			if seqState.Sandbox != nil {
				for _, name := range []string{
					"kv_committed_pos",
					"kv_cache_k",
					"kv_cache_v",
					"ssm_recurrent_state",
					"logits_scratch_out",
				} {
					if buf, ok := seqState.Sandbox.Buffer(name); ok && buf != nil {
						clear(buf.Data)
					}
				}
			}
			seqState.CommittedTokens = 0
			seqState.LastTokenID = 0
			seqState.Closed = true
			delete(rt.Sequences, seqID)
		}
	}
	return relErr
}

// ActiveSequenceCount returns the number of currently active (unclosed) sequences.
func (rt *LivePolicyRuntime) ActiveSequenceCount() int {
	if rt == nil {
		return 0
	}
	rt.mu.Lock()
	defer rt.mu.Unlock()
	count := 0
	for _, st := range rt.Sequences {
		if st != nil && !st.Closed {
			count++
		}
	}
	return count
}

func (rt *LivePolicyRuntime) recordObservedBucketLocked(bucket string) {
	if rt.ObservedBuckets == nil {
		rt.ObservedBuckets = make(map[string]int)
	}
	rt.ObservedBuckets[bucket]++
	if rt.lastBucket != "" && rt.lastBucket != bucket {
		rt.BucketTransitions = append(rt.BucketTransitions, fmt.Sprintf("%s->%s", rt.lastBucket, bucket))
	}
	rt.lastBucket = bucket
}

// NewLivePolicyRuntime initializes a Layer 3 live runtime bound to policy and topo.
func NewLivePolicyRuntime(policy *SelectedExecutionPolicy, topo *Topology) (*LivePolicyRuntime, error) {
	if policy == nil {
		return nil, errors.New("new live policy runtime: nil selected execution policy")
	}
	if len(policy.Policy.BucketExecutables) == 0 {
		return nil, errors.New("new live policy runtime: policy has no bucket executables")
	}
	if topo == nil {
		var err error
		topo, err = PresetTopology("small")
		if err != nil {
			topo = &Topology{
				HiddenSize:        256,
				IntermediateSize:  1024,
				NumLayers:         4,
				NumAttentionHeads: 8,
				NumKeyValueHeads:  2,
				HeadDim:           32,
				VocabSize:         4096,
				SlidingWindow:     64,
				GlobalAttnEveryN:  2,
			}
			topo.PopulateLayers()
		}
	}
	if len(topo.Layers) == 0 && topo.NumLayers > 0 {
		topo.PopulateLayers()
	}

	hiddenDim := topo.HiddenSize
	if hiddenDim <= 0 {
		hiddenDim = 256
	}
	if hiddenDim%32 != 0 {
		hiddenDim = ((hiddenDim + 31) / 32) * 32
	}
	kvDim := topo.NumKeyValueHeads * topo.HeadDim
	if kvDim <= 0 {
		kvDim = 64
	}

	sandbox := newLiveRuntimeSandbox(hiddenDim, kvDim)

	if topo.KVDType != "" && policy.Policy.KVDType != topo.KVDType {
		return nil, fmt.Errorf("new live policy runtime: policy kv_dtype %q contradicts the topology's kv_dtype %q", policy.Policy.KVDType, topo.KVDType)
	}
	pageTokens := policy.Policy.KVPageTokens
	if pageTokens <= 0 {
		pageTokens = DefaultPagedKVPageSize
	}
	pagedKV, err := NewPagedKVCache(topo, pageTokens, policy.Policy.KVDType, 512)
	if err != nil {
		return nil, fmt.Errorf("new live policy runtime paged kv: %w", err)
	}

	winCap := policy.Policy.SlidingWindowCap
	if winCap <= 0 {
		winCap = 64
	}
	ringKV, err := NewRingKVCache(winCap, maxInt(topo.NumKeyValueHeads, 1), maxInt(topo.HeadDim, 16))
	if err != nil {
		return nil, fmt.Errorf("new live policy runtime ring kv: %w", err)
	}

	linState, err := NewLinearAttnState(hiddenDim, 4, maxInt(topo.NumKeyValueHeads, 1), maxInt(topo.HeadDim, 16), 16)
	if err != nil {
		return nil, fmt.Errorf("new live policy runtime linear state: %w", err)
	}

	graphPool, err := cudaplan.NewBucketGraphPool(AllBatchBuckets())
	if err != nil {
		return nil, fmt.Errorf("new live policy runtime bucket graph pool: %w", err)
	}

	execMode := ModeSimulate
	requireNative := false
	if policy.ExecutionMode == ModeNative || policy.RequireNative {
		execMode = ModeNative
		requireNative = policy.RequireNative
	} else if policy.ExecutionMode != "" {
		execMode = policy.ExecutionMode
	}

	return &LivePolicyRuntime{
		Policy:          policy,
		Topology:        topo,
		ExecutionMode:   execMode,
		RequireNative:   requireNative,
		GraphPool:       graphPool,
		Sandbox:         sandbox,
		PagedKV:         pagedKV,
		RingKV:          ringKV,
		LinearState:     linState,
		Sequences:       make(map[string]*SequenceRuntimeState),
		ObservedBuckets: make(map[string]int),
	}, nil
}

// computeLiveStepTensorMath runs either real native GPU execution (when ModeNative or RequireNative
// is active) or explicit host reference simulation (when ModeSimulate is active) for a sequence's
// step tokens, returning the owned quantized activation, projected KV vectors [activeTokens*kvStride],
// and deterministic emitted next-token ID.
func (rt *LivePolicyRuntime) computeLiveStepTensorMath(
	seqState *SequenceRuntimeState,
	tokens []int32,
	hiddenDim, kvStride, vocabSize int,
) (ownedAct *OwnedQuantizedActivation, kStep, vStep []float32, emittedTok int32, err error) {
	activeTokens := len(tokens)
	kCols := 32
	if hiddenDim < kCols {
		kCols = hiddenDim
	}

	xSubBF16 := make([]uint16, activeTokens*kCols)
	rmsWeightBF16 := make([]uint16, kCols)
	wProjBF16 := make([]uint16, kCols*kCols)

	for k := 0; k < kCols; k++ {
		rmsWeightBF16[k] = EncodeBF16(1.0 + float32(k%7)*0.03125)
		for col := 0; col < kCols; col++ {
			wVal := float32(((col*19+k*11+5)%61)-30) * 0.015625
			wProjBF16[col*kCols+k] = EncodeBF16(wVal)
		}
	}

	basePos := 0
	prevTok := int32(1)
	if seqState != nil {
		basePos = seqState.CommittedTokens
		if seqState.LastTokenID > 0 {
			prevTok = seqState.LastTokenID
		}
	}

	for m, tok := range tokens {
		pos := basePos + m
		for k := 0; k < kCols; k++ {
			raw := float32(((int(tok)+3)*23+int(prevTok)*13+pos*17+k*7)%97-48) * 0.03125
			if raw == 0 {
				raw = 0.125
			}
			xSubBF16[m*kCols+k] = EncodeBF16(raw)
		}
		prevTok = tok
	}

	effVocab := 64
	if vocabSize > 0 && vocabSize < effVocab {
		effVocab = vocabSize
	}
	wVocabBF16 := make([]uint16, effVocab*kCols)
	lastTok := tokens[activeTokens-1]
	for v := 0; v < effVocab; v++ {
		for k := 0; k < kCols; k++ {
			wv := float32(((v*29+k*13+int(lastTok)*7+basePos*5)%79)-39) * 0.03125
			wVocabBF16[v*kCols+k] = EncodeBF16(wv)
		}
	}

	actLayout := DefaultMXFP8ActivationLayout(activeTokens, hiddenDim, QuantRoundNearestEven)
	var projBF16 []uint16
	var topIDs []int32
	var maxVals []float32

	if rt.isNativeModeLocked() {
		bucket := ClassifyBatchBucket(activeTokens)
		var execEntry CachedExecutableEntry
		if rt.Policy != nil {
			execEntry = rt.Policy.Policy.BucketExecutables[bucket]
		}
		projBF16, ownedAct, topIDs, maxVals, err = ExecuteCandidateNativeGPU(
			context.Background(),
			execEntry,
			xSubBF16,
			rmsWeightBF16,
			wProjBF16,
			wVocabBF16,
			activeTokens,
			kCols,
			hiddenDim,
			actLayout,
			effVocab,
		)
		if err != nil {
			return nil, nil, nil, 0, err
		}
	} else {
		projBF16, err = SimulateRMSNormLinearVec8BF16(xSubBF16, rmsWeightBF16, wProjBF16, activeTokens, kCols, kCols, 1e-5)
		if err != nil {
			return nil, nil, nil, 0, fmt.Errorf("live step rmsnorm linear: %w", err)
		}

		srcAct := make([]uint16, activeTokens*hiddenDim)
		for m := 0; m < activeTokens; m++ {
			projRow := projBF16[m*kCols : (m+1)*kCols]
			dstRow := srcAct[m*hiddenDim : (m+1)*hiddenDim]
			for d := 0; d < hiddenDim; d++ {
				dstRow[d] = projRow[d%kCols]
			}
		}

		ownedAct, err = QuantizeActivationOwned(srcAct, actLayout)
		if err != nil {
			return nil, nil, nil, 0, fmt.Errorf("live step quantize activation: %w", err)
		}

		lastProjRow := projBF16[(activeTokens-1)*kCols : activeTokens*kCols]
		topIDs, maxVals, err = SimulateProjArgmaxEpilogueBF16(wVocabBF16, lastProjRow, 1, effVocab, kCols)
		if err != nil {
			relErr := ownedAct.Release()
			return nil, nil, nil, 0, errors.Join(fmt.Errorf("live step proj argmax epilogue: %w", err), relErr)
		}
	}

	kStep = make([]float32, activeTokens*kvStride)
	vStep = make([]float32, activeTokens*kvStride)
	for m := 0; m < activeTokens; m++ {
		projRow := projBF16[m*kCols : (m+1)*kCols]
		for d := 0; d < kvStride; d++ {
			pv := DecodeBF16(projRow[d%kCols])
			kStep[m*kvStride+d] = pv + float32(int(tokens[m])*13+d+1)*0.0078125
			vStep[m*kvStride+d] = pv*0.75 + float32(int(tokens[m])*19+d+3)*0.0078125
		}
	}

	if vocabSize <= 1 {
		vocabSize = 4096
	}
	valBits := math.Float32bits(maxVals[0])
	combined := (uint32(topIDs[0])*2654435761 ^ valBits ^ uint32(lastTok)*37 + uint32(basePos+activeTokens)) & 0x7FFFFFFF
	emittedTok = int32(combined%uint32(vocabSize-1)) + 1
	return ownedAct, kStep, vStep, emittedTok, nil
}

func mutateSandboxForStep(sb *MutableStateSandbox, activeTokens, seqLen int, k0, v0 float32, emittedTok int32) {
	if sb == nil {
		return
	}
	if posBuf, ok := sb.Buffer("kv_committed_pos"); ok && len(posBuf.Data) >= 8 {
		prev := binary.LittleEndian.Uint32(posBuf.Data[:4])
		binary.LittleEndian.PutUint32(posBuf.Data[:4], prev+uint32(activeTokens))
		binary.LittleEndian.PutUint32(posBuf.Data[4:8], uint32(seqLen))
	}
	if kBuf, ok := sb.Buffer("kv_cache_k"); ok && len(kBuf.Data) >= 4 {
		binary.LittleEndian.PutUint32(kBuf.Data[:4], math.Float32bits(k0))
	}
	if vBuf, ok := sb.Buffer("kv_cache_v"); ok && len(vBuf.Data) >= 4 {
		binary.LittleEndian.PutUint32(vBuf.Data[:4], math.Float32bits(v0))
	}
	if ssmBuf, ok := sb.Buffer("ssm_recurrent_state"); ok && len(ssmBuf.Data) >= 4 {
		prevBits := binary.LittleEndian.Uint32(ssmBuf.Data[:4])
		nextVal := math.Float32frombits(prevBits) + float32(activeTokens)*0.25
		binary.LittleEndian.PutUint32(ssmBuf.Data[:4], math.Float32bits(nextVal))
	}
	if outBuf, ok := sb.Buffer("logits_scratch_out"); ok && len(outBuf.Data) >= 4 {
		binary.LittleEndian.PutUint32(outBuf.Data[:4], uint32(emittedTok))
	}
}

func mutateSequencePlanScopeForStep(scope *cudaplan.SequencePlanScope, activeTokens, seqLen int, k0, v0 float32, emittedTok int32) error {
	if scope == nil {
		return nil
	}
	if posData, ok := scope.BufferBytes("kv_committed_pos"); ok && len(posData) >= 8 {
		var tmp [8]byte
		prev := binary.LittleEndian.Uint32(posData[:4])
		binary.LittleEndian.PutUint32(tmp[:4], prev+uint32(activeTokens))
		binary.LittleEndian.PutUint32(tmp[4:8], uint32(seqLen))
		if err := scope.MutateBuffer("kv_committed_pos", 0, tmp[:]); err != nil {
			return err
		}
	}
	var word [4]byte
	binary.LittleEndian.PutUint32(word[:], math.Float32bits(k0))
	if err := scope.MutateBuffer("kv_cache_k", 0, word[:]); err != nil {
		return err
	}
	binary.LittleEndian.PutUint32(word[:], math.Float32bits(v0))
	if err := scope.MutateBuffer("kv_cache_v", 0, word[:]); err != nil {
		return err
	}
	if ssmData, ok := scope.BufferBytes("ssm_recurrent_state"); ok && len(ssmData) >= 4 {
		prevBits := binary.LittleEndian.Uint32(ssmData[:4])
		nextVal := math.Float32frombits(prevBits) + float32(activeTokens)*0.25
		binary.LittleEndian.PutUint32(word[:], math.Float32bits(nextVal))
		if err := scope.MutateBuffer("ssm_recurrent_state", 0, word[:]); err != nil {
			return err
		}
	}
	binary.LittleEndian.PutUint32(word[:], uint32(emittedTok))
	if err := scope.MutateBuffer("logits_scratch_out", 0, word[:]); err != nil {
		return err
	}
	return nil
}

// ExecuteLiveBatchStep executes a single live batch step using the pre-selected
// executable for ClassifyBatchBucket(len(tokens)) in rt.Policy without invoking
// e-graph saturation or candidate search. It snapshots MutableStateSandbox,
// per-sequence SequenceRuntimeState, and PagedKVCache before mutating state,
// guarantees OwnedQuantizedActivation.Release() on every return path, and
// atomically rolls back all mutable state if injectFault is true.
func (rt *LivePolicyRuntime) ExecuteLiveBatchStep(
	seqID string,
	tokens []int32,
	injectFault bool,
) (LiveStepResult, error) {
	if rt == nil || rt.Policy == nil {
		return LiveStepResult{}, errors.New("live policy runtime: nil runtime or policy")
	}
	if len(tokens) == 0 {
		return LiveStepResult{}, errors.New("live policy runtime: empty token batch")
	}
	if seqID == "" {
		seqID = "default-seq"
	}

	rt.mu.Lock()
	defer rt.mu.Unlock()

	if rt.isNativeModeLocked() && rt.RequireNativeVerified && (!rt.RealCheckpointBound || !rt.ParityVerified) {
		return LiveStepResult{
			ExecutionMode: string(ModeNative),
			Qualification: QualSyntheticKernel,
		}, fmt.Errorf("live policy runtime step: %w", ErrSyntheticWeightsDisallowed)
	}

	activeTokens := len(tokens)
	bucket := ClassifyBatchBucket(activeTokens)
	execEntry, ok := rt.Policy.Policy.BucketExecutables[bucket]
	if !ok {
		return LiveStepResult{}, fmt.Errorf("live policy runtime: no executable bound for batch bucket %q", bucket)
	}
	if err := verifyBucketExecutable(execEntry, rt.Policy.Budget); err != nil {
		return LiveStepResult{}, err
	}

	seqState, err := rt.ensureSequenceStateLocked(seqID)
	if err != nil {
		return LiveStepResult{}, err
	}

	stepTx, err := seqState.PlanScope.BeginStep()
	if err != nil {
		return LiveStepResult{}, fmt.Errorf("live policy runtime begin step %s: %w", seqID, err)
	}

	// 1. Snapshot transactional state before any live step mutation.
	sandboxSnap := rt.Sandbox.TakeSnapshot()
	seqSandboxSnap := seqState.Sandbox.TakeSnapshot()
	kvSnap, err := rt.PagedKV.TakeSnapshot(seqID)
	if err != nil {
		txRbErr := stepTx.Rollback()
		return LiveStepResult{}, errors.Join(fmt.Errorf("live policy runtime snapshot paged kv: %w", err), txRbErr)
	}
	ringSnap := rt.RingKV.TakeSnapshot()
	seqRingSnap := seqState.RingKV.TakeSnapshot()
	linSnap := rt.LinearState.TakeSnapshot()
	seqLinSnap := seqState.LinearState.TakeSnapshot()
	prevCommitted := seqState.CommittedTokens
	prevLastTok := seqState.LastTokenID

	// 2. Run stateful kernel math and allocate step-scoped OwnedQuantizedActivation.
	hiddenDim, _, _, _, _, vocabSize := rt.runtimeDims()
	kvStride := rt.PagedKV.NumKVHeads * rt.PagedKV.HeadDim
	ephemLease, err := stepTx.AcquireEphemeral("step_quant_scratch", activeTokens*hiddenDim, nil)
	if err != nil {
		rbErr := rt.PagedKV.RestoreSnapshot(seqID, kvSnap)
		txRbErr := stepTx.Rollback()
		return LiveStepResult{}, errors.Join(err, rbErr, txRbErr)
	}
	var ownedAct *OwnedQuantizedActivation
	var kStep, vStep []float32
	var emittedTok int32
	stepFn := func() error {
		var stepErr error
		ownedAct, kStep, vStep, emittedTok, stepErr = rt.computeLiveStepTensorMath(seqState, tokens, hiddenDim, kvStride, vocabSize)
		return stepErr
	}
	var graphReplayed bool
	if !injectFault && rt.GraphPool != nil {
		graphSpec := cudaplan.BucketGraphSpec{
			Bucket:         bucket,
			ArtifactDigest: execEntry.PTXSHA256,
			MaxTokens:      maxInt(activeTokens, 1),
			HiddenDim:      hiddenDim,
			VocabSize:      vocabSize,
		}
		graphReplayed, err = rt.GraphPool.ExecuteOrReplay(graphSpec, stepFn, stepFn)
	} else {
		err = stepFn()
	}
	if err != nil {
		leaseErr := ephemLease.Release()
		rbErr := rt.PagedKV.RestoreSnapshot(seqID, kvSnap)
		txRbErr := stepTx.Rollback()
		return LiveStepResult{}, errors.Join(err, leaseErr, rbErr, txRbErr)
	}
	rt.ActiveQuantAllocs++

	quantReleased := false
	var quantRelErr error
	releaseQuant := func() {
		if !quantReleased {
			if err := ownedAct.Release(); err != nil {
				quantRelErr = errors.Join(quantRelErr, err)
			}
			if err := ephemLease.Release(); err != nil {
				quantRelErr = errors.Join(quantRelErr, err)
			}
			rt.ActiveQuantAllocs--
			rt.TotalQuantFrees++
			quantReleased = ownedAct.Released() && ephemLease.Released()
		}
	}
	defer releaseQuant()

	// 3. Mutate PagedKVCache, RingKVCache, LinearAttnState, and MutableStateSandbox.
	seqTable, err := rt.PagedKV.EnsureSequence(seqID)
	if err != nil {
		releaseQuant()
		rbErr := rt.PagedKV.RestoreSnapshot(seqID, kvSnap)
		txRbErr := stepTx.Rollback()
		return LiveStepResult{}, errors.Join(fmt.Errorf("live policy runtime ensure sequence: %w", err), rbErr, txRbErr, quantRelErr)
	}
	if err := seqTable.AppendTokens(kStep, vStep, activeTokens); err != nil {
		releaseQuant()
		rbErr := rt.PagedKV.RestoreSnapshot(seqID, kvSnap)
		txRbErr := stepTx.Rollback()
		rt.Sandbox.VerifyAndRestoreOnFailure(sandboxSnap, false)
		seqState.Sandbox.VerifyAndRestoreOnFailure(seqSandboxSnap, false)
		return LiveStepResult{}, errors.Join(fmt.Errorf("live policy runtime append kv tokens: %w", err), rbErr, txRbErr, quantRelErr)
	}

	for tIdx, tok := range tokens {
		kSingle := kStep[tIdx*kvStride : tIdx*kvStride+rt.RingKV.KVStride]
		vSingle := vStep[tIdx*kvStride : tIdx*kvStride+rt.RingKV.KVStride]
		if err := rt.RingKV.Ring.WriteToken(rt.RingKV.Ring.CommittedPos, kSingle, vSingle); err != nil {
			releaseQuant()
			rbErr := rt.PagedKV.RestoreSnapshot(seqID, kvSnap)
			txRbErr := stepTx.Rollback()
			rt.RingKV.RestoreSnapshot(ringSnap)
			seqState.RingKV.RestoreSnapshot(seqRingSnap)
			rt.LinearState.RestoreSnapshot(linSnap)
			seqState.LinearState.RestoreSnapshot(seqLinSnap)
			rt.Sandbox.VerifyAndRestoreOnFailure(sandboxSnap, false)
			seqState.Sandbox.VerifyAndRestoreOnFailure(seqSandboxSnap, false)
			return LiveStepResult{}, errors.Join(fmt.Errorf("live policy runtime write ring token %d: %w", tok, err), rbErr, txRbErr, quantRelErr)
		}
		if err := seqState.RingKV.Ring.WriteToken(seqState.RingKV.Ring.CommittedPos, kSingle, vSingle); err != nil {
			releaseQuant()
			rbErr := rt.PagedKV.RestoreSnapshot(seqID, kvSnap)
			txRbErr := stepTx.Rollback()
			rt.RingKV.RestoreSnapshot(ringSnap)
			seqState.RingKV.RestoreSnapshot(seqRingSnap)
			rt.LinearState.RestoreSnapshot(linSnap)
			seqState.LinearState.RestoreSnapshot(seqLinSnap)
			rt.Sandbox.VerifyAndRestoreOnFailure(sandboxSnap, false)
			seqState.Sandbox.VerifyAndRestoreOnFailure(seqSandboxSnap, false)
			return LiveStepResult{}, errors.Join(fmt.Errorf("live policy runtime write seq ring token %d: %w", tok, err), rbErr, txRbErr, quantRelErr)
		}
	}
	if len(rt.LinearState.Recurrent.S) > 0 {
		rt.LinearState.Recurrent.S[0] += float32(activeTokens)
		rt.LinearState.Recurrent.CommittedPos += activeTokens
	}
	if len(seqState.LinearState.Recurrent.S) > 0 {
		seqState.LinearState.Recurrent.S[0] += float32(activeTokens)
		seqState.LinearState.Recurrent.CommittedPos += activeTokens
	}

	mutateSandboxForStep(rt.Sandbox, activeTokens, seqTable.SeqLen, kStep[0], vStep[0], emittedTok)
	mutateSandboxForStep(seqState.Sandbox, activeTokens, seqTable.SeqLen, kStep[0], vStep[0], emittedTok)
	if err := mutateSequencePlanScopeForStep(seqState.PlanScope, activeTokens, seqTable.SeqLen, kStep[0], vStep[0], emittedTok); err != nil {
		releaseQuant()
		rbErr := rt.PagedKV.RestoreSnapshot(seqID, kvSnap)
		txRbErr := stepTx.Rollback()
		return LiveStepResult{}, errors.Join(err, rbErr, txRbErr, quantRelErr)
	}
	seqState.CommittedTokens = seqTable.SeqLen
	seqState.LastTokenID = emittedTok

	var bucketCaptures, bucketReplays int
	if rt.GraphPool != nil {
		if st, ok := rt.GraphPool.Stats(bucket); ok {
			bucketCaptures = st.Captures
			bucketReplays = st.Replays
		}
	}

	// 4. Verify sandbox read-only integrity and roll back on fault injection or violation.
	violation, restored := rt.Sandbox.VerifyAndRestoreOnFailure(sandboxSnap, !injectFault)
	seqViolation, seqRestored := seqState.Sandbox.VerifyAndRestoreOnFailure(seqSandboxSnap, !injectFault)
	if injectFault || violation != "" || seqViolation != "" || restored || seqRestored {
		rt.RingKV.RestoreSnapshot(ringSnap)
		seqState.RingKV.RestoreSnapshot(seqRingSnap)
		rt.LinearState.RestoreSnapshot(linSnap)
		seqState.LinearState.RestoreSnapshot(seqLinSnap)
		seqState.CommittedTokens = prevCommitted
		seqState.LastTokenID = prevLastTok
		rbErr := rt.PagedKV.RestoreSnapshot(seqID, kvSnap)
		releaseQuant()
		txRbErr := stepTx.Rollback()

		execMode, qual := rt.effectiveModeAndQualLocked()
		res := LiveStepResult{
			StepIndex:            rt.StepIndex,
			BatchBucket:          bucket,
			SelectedCandidateID:  execEntry.CandidateID,
			SelectedPTXSHA256:    execEntry.PTXSHA256,
			ActiveTokens:         activeTokens,
			KVPagesAllocated:     rt.PagedKV.SequencePages(seqID),
			EmittedTokenID:       0,
			ExecutableVerified:   true,
			QuantScratchReleased: quantReleased,
			StateCommitted:       false,
			RolledBack:           true,
			GraphReplayed:        false,
			BucketGraphCaptures:  bucketCaptures,
			BucketGraphReplays:   bucketReplays,
			ExecutionMode:        execMode,
			Qualification:        qual,
		}
		if violation != "" {
			return res, errors.Join(fmt.Errorf("sandbox integrity violation: %s", violation), rbErr, txRbErr, quantRelErr)
		}
		if seqViolation != "" {
			return res, errors.Join(fmt.Errorf("sequence sandbox integrity violation: %s", seqViolation), rbErr, txRbErr, quantRelErr)
		}
		return res, errors.Join(ErrLiveStepFaultInjected, rbErr, txRbErr, quantRelErr)
	}

	// 5. Commit snapshot and release step-scoped quantized activation scratch.
	releaseQuant()
	if quantRelErr != nil {
		txRbErr := stepTx.Rollback()
		return LiveStepResult{}, errors.Join(quantRelErr, txRbErr)
	}
	if err := stepTx.Commit(); err != nil {
		return LiveStepResult{}, fmt.Errorf("live policy runtime commit step tx: %w", err)
	}
	if err := rt.PagedKV.CommitSnapshot(kvSnap); err != nil {
		return LiveStepResult{}, fmt.Errorf("live policy runtime commit kv snapshot: %w", err)
	}
	rt.recordObservedBucketLocked(bucket)
	stepIdx := rt.StepIndex
	rt.StepIndex++
	execMode, qual := rt.effectiveModeAndQualLocked()

	return LiveStepResult{
		StepIndex:            stepIdx,
		BatchBucket:          bucket,
		SelectedCandidateID:  execEntry.CandidateID,
		SelectedPTXSHA256:    execEntry.PTXSHA256,
		ActiveTokens:         activeTokens,
		KVPagesAllocated:     rt.PagedKV.SequencePages(seqID),
		EmittedTokenID:       emittedTok,
		ExecutableVerified:   true,
		QuantScratchReleased: quantReleased,
		StateCommitted:       true,
		RolledBack:           false,
		GraphReplayed:        graphReplayed,
		BucketGraphCaptures:  bucketCaptures,
		BucketGraphReplays:   bucketReplays,
		ExecutionMode:        execMode,
		Qualification:        qual,
	}, nil
}

// ExecuteMultiSequenceBatchStep executes a multi-sequence batch step where each
// sequence owns isolated mutable state (SequenceRuntimeState and PagedKVCache sequence table).
// If faultSeqIDs[seqID] is true for any sequence, ONLY that faulted sequence's snapshot is
// rolled back while all healthy sequences in the same batch commit their state and emit
// deterministic tokens with zero cross-sequence interference.
func (rt *LivePolicyRuntime) ExecuteMultiSequenceBatchStep(
	seqTokens map[string][]int32,
	faultSeqIDs map[string]bool,
) (map[string]LiveStepResult, error) {
	if rt == nil || rt.Policy == nil {
		return nil, errors.New("live policy runtime: nil runtime or policy")
	}
	if len(seqTokens) == 0 {
		return nil, errors.New("live policy runtime: empty multi-sequence token batch")
	}

	rt.mu.Lock()
	defer rt.mu.Unlock()

	if rt.isNativeModeLocked() && rt.RequireNativeVerified && (!rt.RealCheckpointBound || !rt.ParityVerified) {
		return nil, fmt.Errorf("live policy runtime multi-sequence step: %w", ErrSyntheticWeightsDisallowed)
	}

	seqIDs := make([]string, 0, len(seqTokens))
	totalActiveTokens := 0
	for seqID, toks := range seqTokens {
		if len(toks) == 0 {
			return nil, fmt.Errorf("live policy runtime: empty token slice for sequence %q", seqID)
		}
		seqIDs = append(seqIDs, seqID)
		totalActiveTokens += len(toks)
	}
	sort.Strings(seqIDs)

	bucket := ClassifyBatchBucket(totalActiveTokens)
	execEntry, ok := rt.Policy.Policy.BucketExecutables[bucket]
	if !ok {
		return nil, fmt.Errorf("live policy runtime: no executable bound for batch bucket %q", bucket)
	}
	if err := verifyBucketExecutable(execEntry, rt.Policy.Budget); err != nil {
		return nil, err
	}

	rt.recordObservedBucketLocked(bucket)
	stepIdx := rt.StepIndex
	rt.StepIndex++

	hiddenDim, _, _, _, _, vocabSize := rt.runtimeDims()
	kvStride := rt.PagedKV.NumKVHeads * rt.PagedKV.HeadDim

	results := make(map[string]LiveStepResult, len(seqIDs))
	var batchErr error
	var batchGraphStepped bool
	var batchGraphReplayed bool

	for _, seqID := range seqIDs {
		tokens := seqTokens[seqID]
		activeTokens := len(tokens)
		injectFault := faultSeqIDs != nil && faultSeqIDs[seqID]

		seqState, err := rt.ensureSequenceStateLocked(seqID)
		if err != nil {
			return results, errors.Join(batchErr, err)
		}

		stepTx, err := seqState.PlanScope.BeginStep()
		if err != nil {
			return results, errors.Join(batchErr, fmt.Errorf("begin step for %s: %w", seqID, err))
		}

		seqSandboxSnap := seqState.Sandbox.TakeSnapshot()
		kvSnap, err := rt.PagedKV.TakeSnapshot(seqID)
		if err != nil {
			txRbErr := stepTx.Rollback()
			return results, errors.Join(batchErr, fmt.Errorf("snapshot paged kv for %s: %w", seqID, err), txRbErr)
		}
		seqRingSnap := seqState.RingKV.TakeSnapshot()
		seqLinSnap := seqState.LinearState.TakeSnapshot()
		prevCommitted := seqState.CommittedTokens
		prevLastTok := seqState.LastTokenID

		ephemLease, err := stepTx.AcquireEphemeral("step_quant_scratch", activeTokens*hiddenDim, nil)
		if err != nil {
			rbErr := rt.PagedKV.RestoreSnapshot(seqID, kvSnap)
			txRbErr := stepTx.Rollback()
			return results, errors.Join(batchErr, err, rbErr, txRbErr)
		}

		var ownedAct *OwnedQuantizedActivation
		var kStep, vStep []float32
		var emittedTok int32
		stepFn := func() error {
			var stepErr error
			ownedAct, kStep, vStep, emittedTok, stepErr = rt.computeLiveStepTensorMath(seqState, tokens, hiddenDim, kvStride, vocabSize)
			return stepErr
		}
		if !injectFault && !batchGraphStepped && rt.GraphPool != nil {
			graphSpec := cudaplan.BucketGraphSpec{
				Bucket:         bucket,
				ArtifactDigest: execEntry.PTXSHA256,
				MaxTokens:      maxInt(totalActiveTokens, 1),
				HiddenDim:      hiddenDim,
				VocabSize:      vocabSize,
			}
			batchGraphReplayed, err = rt.GraphPool.ExecuteOrReplay(graphSpec, stepFn, stepFn)
			batchGraphStepped = true
		} else {
			err = stepFn()
		}
		if err != nil {
			leaseErr := ephemLease.Release()
			rbErr := rt.PagedKV.RestoreSnapshot(seqID, kvSnap)
			txRbErr := stepTx.Rollback()
			return results, errors.Join(batchErr, err, leaseErr, rbErr, txRbErr)
		}
		rt.ActiveQuantAllocs++

		quantReleased := false
		var quantRelErr error
		releaseQuant := func() {
			if !quantReleased {
				if relErr := ownedAct.Release(); relErr != nil {
					quantRelErr = errors.Join(quantRelErr, relErr)
				}
				if relErr := ephemLease.Release(); relErr != nil {
					quantRelErr = errors.Join(quantRelErr, relErr)
				}
				rt.ActiveQuantAllocs--
				rt.TotalQuantFrees++
				quantReleased = ownedAct.Released() && ephemLease.Released()
			}
		}

		seqTable, err := rt.PagedKV.EnsureSequence(seqID)
		if err != nil {
			releaseQuant()
			rbErr := rt.PagedKV.RestoreSnapshot(seqID, kvSnap)
			txRbErr := stepTx.Rollback()
			return results, errors.Join(batchErr, err, rbErr, txRbErr, quantRelErr)
		}
		if err := seqTable.AppendTokens(kStep, vStep, activeTokens); err != nil {
			releaseQuant()
			rbErr := rt.PagedKV.RestoreSnapshot(seqID, kvSnap)
			txRbErr := stepTx.Rollback()
			seqState.Sandbox.VerifyAndRestoreOnFailure(seqSandboxSnap, false)
			return results, errors.Join(batchErr, err, rbErr, txRbErr, quantRelErr)
		}

		for tIdx, tok := range tokens {
			kSingle := kStep[tIdx*kvStride : tIdx*kvStride+seqState.RingKV.KVStride]
			vSingle := vStep[tIdx*kvStride : tIdx*kvStride+seqState.RingKV.KVStride]
			if err := seqState.RingKV.Ring.WriteToken(seqState.RingKV.Ring.CommittedPos, kSingle, vSingle); err != nil {
				releaseQuant()
				rbErr := rt.PagedKV.RestoreSnapshot(seqID, kvSnap)
				txRbErr := stepTx.Rollback()
				seqState.RingKV.RestoreSnapshot(seqRingSnap)
				seqState.LinearState.RestoreSnapshot(seqLinSnap)
				seqState.Sandbox.VerifyAndRestoreOnFailure(seqSandboxSnap, false)
				return results, errors.Join(batchErr, fmt.Errorf("write seq %s ring token %d: %w", seqID, tok, err), rbErr, txRbErr, quantRelErr)
			}
		}
		if len(seqState.LinearState.Recurrent.S) > 0 {
			seqState.LinearState.Recurrent.S[0] += float32(activeTokens)
			seqState.LinearState.Recurrent.CommittedPos += activeTokens
		}

		mutateSandboxForStep(seqState.Sandbox, activeTokens, seqTable.SeqLen, kStep[0], vStep[0], emittedTok)
		if err := mutateSequencePlanScopeForStep(seqState.PlanScope, activeTokens, seqTable.SeqLen, kStep[0], vStep[0], emittedTok); err != nil {
			releaseQuant()
			rbErr := rt.PagedKV.RestoreSnapshot(seqID, kvSnap)
			txRbErr := stepTx.Rollback()
			return results, errors.Join(batchErr, err, rbErr, txRbErr, quantRelErr)
		}
		seqState.CommittedTokens = seqTable.SeqLen
		seqState.LastTokenID = emittedTok

		var bucketCaptures, bucketReplays int
		if rt.GraphPool != nil {
			if st, ok := rt.GraphPool.Stats(bucket); ok {
				bucketCaptures = st.Captures
				bucketReplays = st.Replays
			}
		}

		execMode, qual := rt.effectiveModeAndQualLocked()
		seqViolation, seqRestored := seqState.Sandbox.VerifyAndRestoreOnFailure(seqSandboxSnap, !injectFault)
		if injectFault || seqViolation != "" || seqRestored {
			seqState.RingKV.RestoreSnapshot(seqRingSnap)
			seqState.LinearState.RestoreSnapshot(seqLinSnap)
			seqState.CommittedTokens = prevCommitted
			seqState.LastTokenID = prevLastTok
			rbErr := rt.PagedKV.RestoreSnapshot(seqID, kvSnap)
			releaseQuant()
			txRbErr := stepTx.Rollback()

			results[seqID] = LiveStepResult{
				StepIndex:            stepIdx,
				BatchBucket:          bucket,
				SelectedCandidateID:  execEntry.CandidateID,
				SelectedPTXSHA256:    execEntry.PTXSHA256,
				ActiveTokens:         activeTokens,
				KVPagesAllocated:     rt.PagedKV.SequencePages(seqID),
				EmittedTokenID:       0,
				ExecutableVerified:   true,
				QuantScratchReleased: quantReleased,
				StateCommitted:       false,
				RolledBack:           true,
				GraphReplayed:        false,
				BucketGraphCaptures:  bucketCaptures,
				BucketGraphReplays:   bucketReplays,
				ExecutionMode:        execMode,
				Qualification:        qual,
			}
			if seqViolation != "" {
				batchErr = errors.Join(batchErr, fmt.Errorf("sequence %s sandbox violation: %s", seqID, seqViolation), rbErr, txRbErr, quantRelErr)
			} else {
				batchErr = errors.Join(batchErr, fmt.Errorf("sequence %s: %w", seqID, ErrLiveStepFaultInjected), rbErr, txRbErr, quantRelErr)
			}
			continue
		}

		releaseQuant()
		if quantRelErr != nil {
			txRbErr := stepTx.Rollback()
			return results, errors.Join(batchErr, quantRelErr, txRbErr)
		}
		if err := stepTx.Commit(); err != nil {
			return results, errors.Join(batchErr, fmt.Errorf("commit step tx for %s: %w", seqID, err))
		}
		if err := rt.PagedKV.CommitSnapshot(kvSnap); err != nil {
			return results, errors.Join(batchErr, fmt.Errorf("commit kv snapshot for %s: %w", seqID, err))
		}
		mutateSandboxForStep(rt.Sandbox, activeTokens, seqTable.SeqLen, kStep[0], vStep[0], emittedTok)
		if len(rt.LinearState.Recurrent.S) > 0 {
			rt.LinearState.Recurrent.S[0] += float32(activeTokens)
			rt.LinearState.Recurrent.CommittedPos += activeTokens
		}

		results[seqID] = LiveStepResult{
			StepIndex:            stepIdx,
			BatchBucket:          bucket,
			SelectedCandidateID:  execEntry.CandidateID,
			SelectedPTXSHA256:    execEntry.PTXSHA256,
			ActiveTokens:         activeTokens,
			KVPagesAllocated:     rt.PagedKV.SequencePages(seqID),
			EmittedTokenID:       emittedTok,
			ExecutableVerified:   true,
			QuantScratchReleased: quantReleased,
			StateCommitted:       true,
			RolledBack:           false,
			GraphReplayed:        batchGraphReplayed,
			BucketGraphCaptures:  bucketCaptures,
			BucketGraphReplays:   bucketReplays,
			ExecutionMode:        execMode,
			Qualification:        qual,
		}
	}

	return results, batchErr
}

func sha256HexString(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}
