package plan

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	autotune "github.com/tmc/lib/nvidia/x/ir/rank"
	nnspec "github.com/tmc/lib/nvidia/x/nn/spec"
)

const (
	// RegimeSkinnyGEMV aliases [nnspec.RegimeSkinnyDecode] for M in {1, 2} skinny GEMV
	// decode schedules.
	RegimeSkinnyGEMV nnspec.BucketRegime = nnspec.RegimeSkinnyDecode

	// RegimeTensorCoreTile aliases [nnspec.RegimeMTPTreeVerify] for M in {4, 8}
	// speculative tree verification schedules.
	RegimeTensorCoreTile nnspec.BucketRegime = nnspec.RegimeMTPTreeVerify
)

// BucketPlanBuilder builds (or lowers) the cross-layer decode plan and
// persistent [cudalower.Megakernel] for a specific token batch bucket bucketM and
// [nnspec.BucketRegime].
type BucketPlanBuilder func(bucketM int, regime nnspec.BucketRegime) (*cudalower.Plan, cudalower.Megakernel, error)

// BucketHotSwapFunc is an optional callback invoked when
// [MultiBucketMegakernelTable.ObserveAndSelect] transitions to a new bucket so
// the caller ([cudahotswap.Service] or a decode graph) can hot-swap the active
// graph kernel node in place.
type BucketHotSwapFunc func(ctx context.Context, entry *BucketMegakernelEntry, transition nnspec.BucketTransition) error

// BucketMegakernelEntry holds the pre-warmed [nnspec.BucketSpec], cross-layer
// [cudalower.Plan], persistent [cudalower.Megakernel], emitted CUDA translation unit,
// and [autotune.VerifiedPGOCache] metadata for one shape bucket M.
type BucketMegakernelEntry struct {
	Spec       nnspec.BucketSpec
	Plan       *cudalower.Plan
	Megakernel cudalower.Megakernel
	CUDASource string
	CacheKey   autotune.PGOCacheKey
	CacheHit   bool
	Cubin      []byte
}

// MultiBucketTableConfig configures a [MultiBucketMegakernelTable].
type MultiBucketTableConfig struct {
	Arch          string
	DriverVersion string
	CUDAVersion   string
	WeightDigest  string
	PlanKeyPrefix string
	Cache         *autotune.VerifiedPGOCache
	Controller    *nnspec.AdaptiveBucketController
	Builder       BucketPlanBuilder
	OnTransition  BucketHotSwapFunc
}

type cachedBucketSchedulePayload struct {
	Plan       *cudalower.Plan      `json:"plan,omitempty"`
	Megakernel cudalower.Megakernel `json:"megakernel,omitempty"`
	CUDASource string               `json:"cuda_source,omitempty"`
}

// MultiBucketMegakernelTable manages a pre-warmed table of cross-layer plans
// and persistent [cudalower.Megakernel] instances across speculative verification
// shape buckets (e.g. M in {1, 2, 4, 8}), integrated with
// [nnspec.AdaptiveBucketController] and [autotune.VerifiedPGOCache].
type MultiBucketMegakernelTable struct {
	mu           sync.RWMutex
	cfg          MultiBucketTableConfig
	cache        *autotune.VerifiedPGOCache
	controller   *nnspec.AdaptiveBucketController
	builder      BucketPlanBuilder
	onTransition BucketHotSwapFunc
	entries      map[int]*BucketMegakernelEntry
	orderedM     []int
	hotSwaps     atomic.Int64
}

// defaultMultiBucketSpecs returns the canonical 4-bucket speculative
// verification table M in {1, 2, 4, 8}.
func defaultMultiBucketSpecs() ([]nnspec.BucketSpec, error) {
	all, err := nnspec.DefaultBucketSpecs()
	if err != nil {
		return nil, err
	}
	var out []nnspec.BucketSpec
	for _, b := range all {
		switch b.BucketM {
		case 1, 2, 4, 8:
			out = append(out, b)
		}
	}
	return out, nil
}

// NewMultiBucketMegakernelTable pre-warms all buckets configured on
// cfg.Controller (defaulting to M in {1, 2, 4, 8} via
// [nnspec.NewAdaptiveBucketController] when cfg.Controller is nil), restoring entries
// from cfg.Cache on verified PGO hits or building them via cfg.Builder.
func NewMultiBucketMegakernelTable(cfg MultiBucketTableConfig) (*MultiBucketMegakernelTable, error) {
	ctrl := cfg.Controller
	if ctrl == nil {
		specs, err := defaultMultiBucketSpecs()
		if err != nil {
			return nil, err
		}
		ctrl, err = nnspec.NewAdaptiveBucketController(nnspec.AdaptiveBucketConfig{
			Buckets:                 specs,
			EMAAlpha:                0.50,
			HysteresisSteps:         1,
			LowAcceptanceThreshold:  0.30,
			HighAcceptanceThreshold: 0.65,
			InitialBucketM:          1,
		})
		if err != nil {
			return nil, fmt.Errorf("multi-bucket megakernel table: default controller: %w", err)
		}
	}

	builder := cfg.Builder
	if builder == nil {
		arch := strings.TrimSpace(cfg.Arch)
		if arch == "" {
			arch = "sm_121a"
		}
		builder = DefaultCrossLayerBucketBuilder(256, 256, 512, 256, arch)
	}

	prefix := strings.TrimSpace(cfg.PlanKeyPrefix)
	if prefix == "" {
		prefix = "cross_layer_decode"
	}

	buckets := ctrl.Buckets()
	if len(buckets) == 0 {
		var err error
		buckets, err = defaultMultiBucketSpecs()
		if err != nil {
			return nil, err
		}
	}

	entries := make(map[int]*BucketMegakernelEntry, len(buckets))
	orderedM := make([]int, 0, len(buckets))

	for i := range buckets {
		spec := buckets[i]
		m := spec.BucketM
		key := autotune.PGOCacheKey{
			Arch:          cfg.Arch,
			DriverVersion: cfg.DriverVersion,
			CUDAVersion:   cfg.CUDAVersion,
			WeightDigest:  cfg.WeightDigest,
			PlanKey:       fmt.Sprintf("%s_m%d", prefix, m),
			ShapeBucket:   m,
		}

		var (
			plan     *cudalower.Plan
			mega     cudalower.Megakernel
			cudaSrc  string
			cubin    []byte
			cacheHit bool
		)

		if cfg.Cache != nil && key.Validate() == nil {
			proof, cachedCubin, err := cfg.Cache.LoadVerified(key)
			if err == nil {
				cacheHit = true
				cubin = slices.Clone(cachedCubin)
				if len(proof.ScheduleJSON) > 0 {
					var payload cachedBucketSchedulePayload
					if uErr := json.Unmarshal(proof.ScheduleJSON, &payload); uErr == nil && payload.Plan != nil && len(payload.Megakernel.Stages) > 0 {
						plan = payload.Plan
						mega = payload.Megakernel
						cudaSrc = payload.CUDASource
					} else if s := string(proof.ScheduleJSON); hotswap.HasKernelEntry(s) {
						cudaSrc = s
					}
				}
			} else if !errors.Is(err, os.ErrNotExist) {
				return nil, fmt.Errorf("multi-bucket megakernel table M=%d cache lookup: %w", m, err)
			}
		}

		if plan == nil || len(mega.Stages) == 0 {
			builtPlan, builtMega, err := builder(m, spec.Regime)
			if err != nil {
				return nil, fmt.Errorf("multi-bucket megakernel table M=%d build: %w", m, err)
			}
			if builtPlan == nil {
				return nil, fmt.Errorf("multi-bucket megakernel table M=%d: builder returned nil plan", m)
			}
			plan = builtPlan
			mega = builtMega
		}

		if cudaSrc == "" {
			src, err := mega.Source()
			if err != nil {
				return nil, fmt.Errorf("multi-bucket megakernel table M=%d source: %w", m, err)
			}
			cudaSrc = src
		}

		grid, block := mega.Grid()
		if grid[0] > 0 && block[0] > 0 {
			spec.Candidate.Grid = grid
			spec.Candidate.Block = block
			spec.Candidate.SharedBytes = mega.SharedBytes()
		}
		if mega.Name != "" {
			spec.Candidate.Name = mega.Name
			spec.Candidate.Source = hotswap.Source{
				Code:     cudaSrc,
				Filename: mega.Name + ".cu",
				Entry:    mega.Name,
			}
		}
		ctrl.UpdateBucketSpec(i, spec)

		entries[m] = &BucketMegakernelEntry{
			Spec:       spec,
			Plan:       plan,
			Megakernel: mega,
			CUDASource: cudaSrc,
			CacheKey:   key,
			CacheHit:   cacheHit,
			Cubin:      cubin,
		}
		orderedM = append(orderedM, m)
	}

	slices.Sort(orderedM)

	return &MultiBucketMegakernelTable{
		cfg:          cfg,
		cache:        cfg.Cache,
		controller:   ctrl,
		builder:      builder,
		onTransition: cfg.OnTransition,
		entries:      entries,
		orderedM:     orderedM,
	}, nil
}

// Controller returns the underlying [nnspec.AdaptiveBucketController].
func (t *MultiBucketMegakernelTable) Controller() *nnspec.AdaptiveBucketController {
	if t == nil {
		return nil
	}
	return t.controller
}

// HotSwaps returns the total number of bucket hot-swap transitions triggered by
// [MultiBucketMegakernelTable.ObserveAndSelect].
func (t *MultiBucketMegakernelTable) HotSwaps() int {
	if t == nil {
		return 0
	}
	return int(t.hotSwaps.Load())
}

// Entry returns the pre-warmed [BucketMegakernelEntry] for bucketM.
func (t *MultiBucketMegakernelTable) Entry(bucketM int) (*BucketMegakernelEntry, bool) {
	if t == nil {
		return nil, false
	}
	t.mu.RLock()
	defer t.mu.RUnlock()
	e, ok := t.entries[bucketM]
	return e, ok
}

// Entries returns all pre-warmed [BucketMegakernelEntry] items in ascending
// BucketM order.
func (t *MultiBucketMegakernelTable) Entries() []*BucketMegakernelEntry {
	if t == nil {
		return nil
	}
	t.mu.RLock()
	defer t.mu.RUnlock()
	out := make([]*BucketMegakernelEntry, 0, len(t.orderedM))
	for _, m := range t.orderedM {
		if e, ok := t.entries[m]; ok {
			out = append(out, e)
		}
	}
	return out
}

// ObserveAndSelect observes a decode verification step with draftTokens
// speculative draft tokens and acceptanceRate in [0, 1], selects the target
// bucket via the underlying [nnspec.AdaptiveBucketController], and invokes
// OnTransition when a bucket transition occurs.
func (t *MultiBucketMegakernelTable) ObserveAndSelect(ctx context.Context, draftTokens int, acceptanceRate float64) (*BucketMegakernelEntry, nnspec.BucketTransition, error) {
	if t == nil {
		return nil, nnspec.BucketTransition{}, errors.New("observe and select: nil table")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	activeTokens := max(1, 1+draftTokens)

	t.mu.Lock()
	trans, err := t.controller.ObserveStep(ctx, activeTokens, acceptanceRate)
	if err != nil {
		t.mu.Unlock()
		return nil, trans, err
	}
	targetM := trans.NewBucket.BucketM
	entry, ok := t.entries[targetM]
	if !ok && len(t.orderedM) > 0 {
		// Pick smallest pre-warmed bucket >= targetM, or largest available.
		chosenM := t.orderedM[len(t.orderedM)-1]
		for _, m := range t.orderedM {
			if m >= targetM {
				chosenM = m
				break
			}
		}
		entry = t.entries[chosenM]
	}
	t.mu.Unlock()

	if entry == nil {
		return nil, trans, fmt.Errorf("observe and select: bucket M=%d not found in table", targetM)
	}

	if trans.Swapped {
		t.hotSwaps.Add(1)
		if t.onTransition != nil {
			if err := t.onTransition(ctx, entry, trans); err != nil {
				return entry, trans, err
			}
		}
	}
	return entry, trans, nil
}

// PersistEntry stores a hardware-qualified bucket entry and its compiled cubin
// into the table's [autotune.VerifiedPGOCache].
func (t *MultiBucketMegakernelTable) PersistEntry(bucketM int, cubin []byte, proof autotune.PGOPromotionProof) error {
	if t == nil {
		return errors.New("persist entry: nil table")
	}
	if t.cache == nil {
		return errors.New("persist entry: nil VerifiedPGOCache")
	}

	t.mu.Lock()
	defer t.mu.Unlock()

	entry, ok := t.entries[bucketM]
	if !ok || entry == nil {
		return fmt.Errorf("persist entry: bucket M=%d not found", bucketM)
	}
	if len(cubin) == 0 {
		return fmt.Errorf("persist entry M=%d: %w", bucketM, autotune.ErrPGODigestMismatch)
	}

	key := entry.CacheKey
	proof.Key = key
	if proof.CandidateName == "" {
		proof.CandidateName = entry.Megakernel.Name
		if proof.CandidateName == "" {
			proof.CandidateName = fmt.Sprintf("bucket_m%d", bucketM)
		}
	}
	if len(proof.ScheduleJSON) == 0 {
		payload, err := json.Marshal(cachedBucketSchedulePayload{
			Plan:       entry.Plan,
			Megakernel: entry.Megakernel,
			CUDASource: entry.CUDASource,
		})
		if err == nil {
			proof.ScheduleJSON = payload
		}
	}
	if proof.CubinSHA256 == ([32]byte{}) {
		proof.CubinSHA256 = sha256.Sum256(cubin)
	}
	if proof.SourceSHA256 == ([32]byte{}) {
		proof.SourceSHA256 = sha256.Sum256([]byte(entry.CUDASource))
	}
	if proof.PromotedAt.IsZero() {
		proof.PromotedAt = time.Now().UTC()
	}

	if err := t.cache.Store(key, proof, cubin); err != nil {
		return err
	}
	entry.Cubin = slices.Clone(cubin)
	return nil
}

// ObserveStep updates the controller's acceptance-rate EMA from activeTokens

// DefaultCrossLayerBucketBuilder returns a [BucketPlanBuilder] that constructs
// the cross-layer (post + nextAttnIn) [cudalower.Plan] and persistent
// [cudalower.Megakernel] for any bucketM in {1, 2, 4, 8} (or larger) using
// [cudalower.NewBuilder], [cudalower.Optimize], [cudalower.CompileFor], and
// [cudalower.BuildCrossLayerMegakernel].
//
// qDim is the attention output width, num_attention_heads*head_dim, which
// need not equal hiddenDim: o_proj maps [M, qDim] to [M, hiddenDim]. qkvDim
// is the fused q, k and v projection width.
func DefaultCrossLayerBucketBuilder(hiddenDim, qDim, interDim, qkvDim int, target string) BucketPlanBuilder {
	return func(bucketM int, regime nnspec.BucketRegime) (*cudalower.Plan, cudalower.Megakernel, error) {
		if bucketM < 1 {
			return nil, cudalower.Megakernel{}, fmt.Errorf("default cross-layer bucket builder: bucketM %d < 1", bucketM)
		}
		if hiddenDim <= 0 || qDim <= 0 || interDim <= 0 || qkvDim <= 0 {
			return nil, cudalower.Megakernel{}, fmt.Errorf("default cross-layer bucket builder: invalid dimensions hidden=%d q=%d inter=%d qkv=%d", hiddenDim, qDim, interDim, qkvDim)
		}
		const eps = 1e-5

		// Layer L post: o_proj -> residual_rmsnorm -> gate_up -> down -> post_residual_rmsnorm -> xn
		bPost := cudalower.NewBuilder()
		attn := bPost.Input("attn", cudalower.BF16, bucketM, qDim)
		x := bPost.Input("x", cudalower.F32, bucketM, hiddenDim)
		wo := bPost.Input("w_o", cudalower.BF16, hiddenDim, qDim)
		hid := bPost.Map(cudalower.MustLambda("(add $0 $1)"), bPost.MatMul(attn, wo), x)
		ffnNorm := bPost.Cast(cudalower.BF16, bPost.RMSNorm(hid, bPost.Input("ffn_norm", cudalower.F32, hiddenDim), hiddenDim, eps))
		act := bPost.SwiGLU(bPost.MatMul(ffnNorm, bPost.Input("w_gu", cudalower.BF16, 2*interDim, hiddenDim)))
		down := bPost.Map(cudalower.MustLambda("(add $0 $1)"), bPost.MatMul(act, bPost.Input("w_down", cudalower.BF16, hiddenDim, interDim)), hid)
		xnOut := bPost.Cast(cudalower.BF16, bPost.RMSNorm(down, bPost.Input("next_norm", cudalower.F32, hiddenDim), hiddenDim, eps))

		postExpr, err := cudalower.Optimize(bPost.G, xnOut)
		if err != nil {
			return nil, cudalower.Megakernel{}, fmt.Errorf("optimize post M=%d: %w", bucketM, err)
		}
		postName := fmt.Sprintf("l0_post_m%d", bucketM)
		postPlan, err := cudalower.CompileFor(postExpr, postName, cudalower.BF16, target)
		if err != nil {
			return nil, cudalower.Megakernel{}, fmt.Errorf("compile post M=%d: %w", bucketM, err)
		}

		// Layer L+1 nextAttnIn: qkv_proj over xn
		bAttn := cudalower.NewBuilder()
		xnIn := bAttn.Input("xn", cudalower.BF16, bucketM, hiddenDim)
		wqkv := bAttn.Input("w_qkv", cudalower.BF16, qkvDim, hiddenDim)
		qkv := bAttn.MatMul(xnIn, wqkv)

		attnExpr, err := cudalower.Optimize(bAttn.G, qkv)
		if err != nil {
			return nil, cudalower.Megakernel{}, fmt.Errorf("optimize nextAttnIn M=%d: %w", bucketM, err)
		}
		attnName := fmt.Sprintf("l1_attn_in_m%d", bucketM)
		nextAttnInPlan, err := cudalower.CompileFor(attnExpr, attnName, cudalower.F32, target)
		if err != nil {
			return nil, cudalower.Megakernel{}, fmt.Errorf("compile nextAttnIn M=%d: %w", bucketM, err)
		}

		// Ensure RowsPerBlock * bucketM <= 256 for all SkinnyGEMMs in the megakernel.
		for _, pl := range []*cudalower.Plan{postPlan, nextAttnInPlan} {
			for i := range pl.Kernels {
				if g := pl.Kernels[i].GEMM; g != nil {
					for _, r := range []int{32, 16, 8, 4, 2, 1} {
						if g.GLU && r%2 != 0 {
							continue
						}
						if g.N%r == 0 && r*max(bucketM, g.MaxM, 1) <= 256 {
							g.RowsPerBlock = r
							break
						}
					}
				}
			}
		}

		regimeSuffix := "skinny"
		if regime == RegimeTensorCoreTile || regime == nnspec.RegimeTilePrefill || bucketM >= 4 {
			regimeSuffix = "tc_verify"
		}
		glue := cudalower.CrossLayerGlue{
			Name:               fmt.Sprintf("cross_l0_l1_%s_m%d", regimeSuffix, bucketM),
			LayerLPrefix:       "l0_",
			LayerNextPrefix:    "l1_",
			BridgeInput:        "xn",
			RetainBridgeOutput: true,
		}
		return cudalower.BuildCrossLayerMegakernel(postPlan, nextAttnInPlan, glue)
	}
}

func sortEntriesByM(entries []*BucketMegakernelEntry) {
	slices.SortFunc(entries, func(a, b *BucketMegakernelEntry) int {
		return cmp.Compare(a.Spec.BucketM, b.Spec.BucketM)
	})
}
