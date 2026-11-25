package afmoe

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"strings"
	"sync"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

const (
	// AfmoeC2CPageAlignBytes is the 64 KiB Grace-Blackwell ARM64 page size
	// alignment used for pinned host staging buffers over NVLink-C2C.
	AfmoeC2CPageAlignBytes = 64 << 10

	// AfmoeDefaultStagingBufBytes is the default 4 MiB per-slot staging buffer
	// size when callers pass 0.
	AfmoeDefaultStagingBufBytes = 4 << 20

	// AfmoeNVLinkC2CBandwidthGBps is the nominal 900 GB/s Grace-Blackwell
	// NVLink-C2C coherent host-to-device bandwidth.
	AfmoeNVLinkC2CBandwidthGBps = 900.0
)

// AfmoeStagingSlot represents one 64 KiB page-aligned host staging buffer in an
// AfmoeStagingRing.
type AfmoeStagingSlot struct {
	Index       int
	Buf         []byte
	AlignedAddr uintptr
	uses        int64
}

// AfmoeStagingRing manages a fixed-capacity pool of 64 KiB page-aligned host
// staging buffers for bounded-memory NVLink-C2C shard streaming.
type AfmoeStagingRing struct {
	numBuffers       int
	bufSize          int
	totalPinnedBytes int64
	rawBacking       [][]byte
	allSlots         []*AfmoeStagingSlot

	mu       sync.Mutex
	cond     *sync.Cond
	free     []*AfmoeStagingSlot
	acquires int64
	reuses   int64
}

// NewAfmoeStagingRing allocates numBuffers page-aligned (64 KiB) host staging
// buffers of bufSize bytes each.
func NewAfmoeStagingRing(numBuffers, bufSize int) (*AfmoeStagingRing, error) {
	if numBuffers <= 0 {
		return nil, fmt.Errorf("afmoe staging ring: invalid buffer count %d", numBuffers)
	}
	if bufSize <= 0 {
		bufSize = AfmoeDefaultStagingBufBytes
	}
	if bufSize < 4 {
		return nil, fmt.Errorf("afmoe staging ring: buffer size %d must be at least 4 bytes", bufSize)
	}

	ring := &AfmoeStagingRing{
		numBuffers:       numBuffers,
		bufSize:          bufSize,
		totalPinnedBytes: int64(numBuffers) * int64(bufSize),
		rawBacking:       make([][]byte, numBuffers),
		allSlots:         make([]*AfmoeStagingSlot, numBuffers),
		free:             make([]*AfmoeStagingSlot, 0, numBuffers),
	}
	ring.cond = sync.NewCond(&ring.mu)

	const align = uintptr(AfmoeC2CPageAlignBytes)
	for i := range numBuffers {
		raw := make([]byte, bufSize+AfmoeC2CPageAlignBytes)
		base := uintptr(unsafe.Pointer(&raw[0]))
		rem := base % align
		off := 0
		if rem != 0 {
			off = int(align - rem)
		}
		aligned := raw[off : off+bufSize : off+bufSize]
		alignedAddr := uintptr(unsafe.Pointer(&aligned[0]))
		slot := &AfmoeStagingSlot{
			Index:       i,
			Buf:         aligned,
			AlignedAddr: alignedAddr,
		}
		ring.rawBacking[i] = raw
		ring.allSlots[i] = slot
		ring.free = append(ring.free, slot)
	}
	return ring, nil
}

// NumBuffers returns the fixed number of staging buffers in r.
func (r *AfmoeStagingRing) NumBuffers() int {
	if r == nil {
		return 0
	}
	return r.numBuffers
}

// BufSize returns the usable byte capacity of each staging buffer in r.
func (r *AfmoeStagingRing) BufSize() int {
	if r == nil {
		return 0
	}
	return r.bufSize
}

// TotalPinnedBytes returns the total usable bytes across all staging buffers in r.
func (r *AfmoeStagingRing) TotalPinnedBytes() int64 {
	if r == nil {
		return 0
	}
	return r.totalPinnedBytes
}

// Slots returns a snapshot of all staging slots in r for alignment inspection.
func (r *AfmoeStagingRing) Slots() []*AfmoeStagingSlot {
	if r == nil {
		return nil
	}
	return slices.Clone(r.allSlots)
}

// Acquire checks out the next FIFO staging slot from r, blocking until a slot
// is available.
func (r *AfmoeStagingRing) Acquire() (*AfmoeStagingSlot, error) {
	if r == nil {
		return nil, errors.New("afmoe staging ring: nil ring")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for len(r.free) == 0 {
		r.cond.Wait()
	}
	slot := r.free[0]
	r.free = r.free[1:]
	r.acquires++
	if slot.uses > 0 {
		r.reuses++
	}
	slot.uses++
	return slot, nil
}

// Release returns slot to the back of r's FIFO free queue.
func (r *AfmoeStagingRing) Release(slot *AfmoeStagingSlot) {
	if r == nil || slot == nil {
		return
	}
	r.mu.Lock()
	r.free = append(r.free, slot)
	r.mu.Unlock()
	r.cond.Signal()
}

// AcquireCount returns the total number of staging buffer acquisitions on r.
func (r *AfmoeStagingRing) AcquireCount() int64 {
	if r == nil {
		return 0
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.acquires
}

// ReuseCount returns the number of times a previously used staging buffer in r
// was recycled for another tensor operation.
func (r *AfmoeStagingRing) ReuseCount() int64 {
	if r == nil {
		return 0
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.reuses
}

// AfmoeRankTensorSpec describes one physical tensor scheduled to be streamed
// onto an expert-parallel rank.
type AfmoeRankTensorSpec struct {
	Name       string
	Shape      []int
	Dtype      safetensors.Dtype
	DeviceType weightDType
	IsRouted   bool
	IsScale    bool
	IsDSpark   bool
	ExpertID   int
	ScaleFor   string
}

// AfmoeRankTensorPlan holds the rank-filtered tensor streaming schedule for an
// AFMoE checkpoint under optional MXFP8 quantization and D-Spark speculative
// drafting.
type AfmoeRankTensorPlan struct {
	EPRank                 int
	EPDegree               int
	ExpertStart            int
	ExpertEnd              int
	QuantMethod            string
	IncludeDSpark          bool
	LogicalSpecs           []afmoeTensor
	ReplicatedSpecs        []afmoeTensor
	RoutedSpecs            []afmoeTensor
	ScaleSpecs             []afmoeTensor
	DSparkSpecs            []afmoeTensor
	Tensors                []AfmoeRankTensorSpec
	TotalRoutedExperts     int
	RankRoutedExperts      int
	SkippedRoutedTensors   int
	SkippedPeerExpertBytes int64
	PlannedUploadBytes     int64
}

// AfmoeDSparkTensorSpecs returns the logical tensor specifications for the
// D-Spark speculative drafter block (`dspark.fusion_proj.weight`,
// `dspark.layers.0.*`, and `dspark.norm.weight`) parameterized by cfg.
func AfmoeDSparkTensorSpecs(cfg *afmoeConfig) []afmoeTensor {
	if cfg == nil {
		return nil
	}
	h := cfg.HiddenSize
	headDim := cfg.HeadDim()
	q := cfg.NumAttentionHeads * headDim
	kv := cfg.NumKeyValueHeads * headDim
	inter := cfg.IntermediateSize

	specs := []afmoeTensor{
		{Name: "dspark.fusion_proj.weight", Shape: []int{h, 3 * h}},
		{Name: "dspark.layers.0.input_layernorm.weight", Shape: []int{h}},
		{Name: "dspark.layers.0.mlp.down_proj.weight", Shape: []int{h, inter}},
		{Name: "dspark.layers.0.mlp.gate_proj.weight", Shape: []int{inter, h}},
		{Name: "dspark.layers.0.mlp.up_proj.weight", Shape: []int{inter, h}},
		{Name: "dspark.layers.0.post_attention_layernorm.weight", Shape: []int{h}},
		{Name: "dspark.layers.0.post_mlp_layernorm.weight", Shape: []int{h}},
		{Name: "dspark.layers.0.pre_mlp_layernorm.weight", Shape: []int{h}},
		{Name: "dspark.layers.0.self_attn.gate_proj.weight", Shape: []int{q, h}},
		{Name: "dspark.layers.0.self_attn.k_norm.weight", Shape: []int{headDim}},
		{Name: "dspark.layers.0.self_attn.k_proj.weight", Shape: []int{kv, h}},
		{Name: "dspark.layers.0.self_attn.o_proj.weight", Shape: []int{h, q}},
		{Name: "dspark.layers.0.self_attn.q_norm.weight", Shape: []int{headDim}},
		{Name: "dspark.layers.0.self_attn.q_proj.weight", Shape: []int{q, h}},
		{Name: "dspark.layers.0.self_attn.v_proj.weight", Shape: []int{kv, h}},
		{Name: "dspark.layers.0.tap_norm.0.weight", Shape: []int{h}},
		{Name: "dspark.layers.0.tap_norm.1.weight", Shape: []int{h}},
		{Name: "dspark.layers.0.tap_norm.2.weight", Shape: []int{h}},
		{Name: "dspark.norm.weight", Shape: []int{h}},
	}
	sortAfmoeTensors(specs)
	return specs
}

func normalizeAfmoeFastQuantMethod(cfg *afmoeConfig, qcfg *AfmoeQuantConfig) (string, error) {
	raw := ""
	if qcfg != nil && qcfg.QuantMethod != "" {
		raw = qcfg.QuantMethod
		if strings.EqualFold(raw, "mxfp8") && qcfg.BlockSize != 0 && qcfg.BlockSize != mxfp8BlockSize {
			return "", fmt.Errorf("afmoe fastload plan: mxfp8 requires block_size %d, got %d", mxfp8BlockSize, qcfg.BlockSize)
		}
	} else if cfg != nil && cfg.DType != "" {
		raw = cfg.DType
	}
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "bf16", "bfloat16":
		return "bfloat16", nil
	case "fp32", "float32", "f32":
		return "float32", nil
	case "mxfp8", "fp8_e4m3", "f8_e4m3":
		return "mxfp8", nil
	default:
		return "", fmt.Errorf("afmoe fastload plan: unsupported quant/dtype %q", raw)
	}
}

// PlanAfmoeRankTensorSpecs builds the rank-filtered tensor streaming plan for
// epRank in [0, epDegree) where epDegree is 1 or 4:
//   - All replicated tensors (embeddings, norms, self-attention projections,
//     dense MLP layers, router gates, expert biases, shared experts) are
//     included on every rank.
//   - Routed experts are filtered to [epRank*(NumExperts/epDegree),
//     (epRank+1)*(NumExperts/epDegree)), skipping peer-rank routed experts.
//   - When quant is "mxfp8", companion ".weight_scale" (U8 E8M0 block-32 scale
//     with shape [N, K/32]) specs are included for every 2D matrix.
//   - When includeDSpark is true, D-Spark drafter tensor specs are included.
func PlanAfmoeRankTensorSpecs(cfg *afmoeConfig, qcfg *AfmoeQuantConfig, epRank, epDegree int, includeDSpark bool) (*AfmoeRankTensorPlan, error) {
	if cfg == nil {
		return nil, errors.New("afmoe fastload plan: nil config")
	}
	if cfg.HiddenSize <= 0 || cfg.IntermediateSize <= 0 || cfg.NumHiddenLayers <= 0 || cfg.NumAttentionHeads <= 0 || cfg.NumKeyValueHeads <= 0 || cfg.VocabSize <= 0 {
		return nil, fmt.Errorf("afmoe fastload plan: invalid model dimensions")
	}
	if cfg.NumDenseLayers < 0 || cfg.NumDenseLayers > cfg.NumHiddenLayers {
		return nil, fmt.Errorf("afmoe fastload plan: invalid num_dense_layers %d for %d layers", cfg.NumDenseLayers, cfg.NumHiddenLayers)
	}
	if epDegree != 1 && epDegree != afmoeEP4Degree {
		return nil, fmt.Errorf("afmoe fastload plan: epDegree must be 1 or %d, got %d", afmoeEP4Degree, epDegree)
	}
	if epRank < 0 || epRank >= epDegree {
		return nil, fmt.Errorf("afmoe fastload plan: epRank %d out of range [0, %d)", epRank, epDegree)
	}
	if cfg.NumDenseLayers < cfg.NumHiddenLayers {
		if cfg.NumExperts <= 0 || cfg.NumExperts%epDegree != 0 || cfg.MoEIntermediateSize <= 0 || cfg.NumSharedExperts <= 0 {
			return nil, fmt.Errorf("afmoe fastload plan: NumExperts (%d) must be positive and divisible by epDegree (%d)", cfg.NumExperts, epDegree)
		}
	}

	quant, err := normalizeAfmoeFastQuantMethod(cfg, qcfg)
	if err != nil {
		return nil, err
	}

	expertsPerRank := 0
	if cfg.NumExperts > 0 {
		expertsPerRank = cfg.NumExperts / epDegree
	}
	expertStart := epRank * expertsPerRank
	expertEnd := (epRank + 1) * expertsPerRank

	h := cfg.HiddenSize
	headDim := cfg.HeadDim()
	q := cfg.NumAttentionHeads * headDim
	kv := cfg.NumKeyValueHeads * headDim

	var replicated []afmoeTensor
	addRep := func(name string, shape ...int) {
		replicated = append(replicated, afmoeTensor{Name: name, Shape: shape})
	}
	addRep("model.embed_tokens.weight", cfg.VocabSize, h)
	addRep("lm_head.weight", cfg.VocabSize, h)
	addRep("model.norm.weight", h)

	var routed []afmoeTensor
	routedOwner := make(map[string]int)
	skippedRoutedLogical := 0
	var skippedPeerBytes int64

	for layer := range cfg.NumHiddenLayers {
		pre := fmt.Sprintf("model.layers.%d.", layer)
		for _, norm := range []string{"input_layernorm", "post_attention_layernorm", "pre_mlp_layernorm", "post_mlp_layernorm"} {
			addRep(pre+norm+".weight", h)
		}
		for _, p := range []struct {
			name string
			n, k int
		}{{"q_proj", q, h}, {"k_proj", kv, h}, {"v_proj", kv, h}, {"o_proj", h, q}, {"gate_proj", q, h}} {
			addRep(pre+"self_attn."+p.name+".weight", p.n, p.k)
		}
		addRep(pre+"self_attn.q_norm.weight", headDim)
		addRep(pre+"self_attn.k_norm.weight", headDim)

		if layer < cfg.NumDenseLayers {
			addRep(pre+"mlp.gate_proj.weight", cfg.IntermediateSize, h)
			addRep(pre+"mlp.up_proj.weight", cfg.IntermediateSize, h)
			addRep(pre+"mlp.down_proj.weight", h, cfg.IntermediateSize)
			continue
		}

		addRep(pre+"mlp.router.gate.weight", cfg.NumExperts, h)
		addRep(pre+"mlp.expert_bias", cfg.NumExperts)
		sharedW := cfg.NumSharedExperts * cfg.MoEIntermediateSize
		addRep(pre+"mlp.shared_experts.gate_proj.weight", sharedW, h)
		addRep(pre+"mlp.shared_experts.up_proj.weight", sharedW, h)
		addRep(pre+"mlp.shared_experts.down_proj.weight", h, sharedW)

		expertMatElems := int64(cfg.MoEIntermediateSize) * int64(h)
		var singleExpertBytes int64
		switch quant {
		case "mxfp8":
			singleExpertBytes = 3 * (expertMatElems + expertMatElems/mxfp8BlockSize)
		case "float32":
			singleExpertBytes = 3 * expertMatElems * 4
		default:
			singleExpertBytes = 3 * expertMatElems * 2
		}

		for expert := range cfg.NumExperts {
			if expert < expertStart || expert >= expertEnd {
				skippedRoutedLogical += 3
				skippedPeerBytes += singleExpertBytes
				continue
			}
			ep := fmt.Sprintf("%smlp.experts.%d.", pre, expert)
			gName := ep + "gate_proj.weight"
			uName := ep + "up_proj.weight"
			dName := ep + "down_proj.weight"
			routed = append(routed,
				afmoeTensor{Name: gName, Shape: []int{cfg.MoEIntermediateSize, h}},
				afmoeTensor{Name: uName, Shape: []int{cfg.MoEIntermediateSize, h}},
				afmoeTensor{Name: dName, Shape: []int{h, cfg.MoEIntermediateSize}},
			)
			routedOwner[gName] = expert
			routedOwner[uName] = expert
			routedOwner[dName] = expert
		}
	}

	sortAfmoeTensors(replicated)
	sortAfmoeTensors(routed)

	var dsparkSpecs []afmoeTensor
	dsparkSet := make(map[string]bool)
	if includeDSpark {
		dsparkSpecs = AfmoeDSparkTensorSpecs(cfg)
		for _, ds := range dsparkSpecs {
			dsparkSet[ds.Name] = true
		}
	}

	logical := make([]afmoeTensor, 0, len(replicated)+len(routed)+len(dsparkSpecs))
	logical = append(logical, replicated...)
	logical = append(logical, routed...)
	logical = append(logical, dsparkSpecs...)
	sortAfmoeTensors(logical)

	var physical []AfmoeRankTensorSpec
	var scaleSpecs []afmoeTensor
	var plannedUploadBytes int64

	for _, spec := range logical {
		elems, err := afmoeShapeElements64(spec.Name, spec.Shape)
		if err != nil {
			return nil, err
		}
		expID, isRouted := routedOwner[spec.Name]
		if !isRouted {
			expID = -1
		}
		isDSpark := dsparkSet[spec.Name]

		switch len(spec.Shape) {
		case 1:
			ckDtype := safetensors.BF16
			if quant == "float32" || quant == "mxfp8" {
				ckDtype = safetensors.F32
			}
			physical = append(physical, AfmoeRankTensorSpec{
				Name:       spec.Name,
				Shape:      slices.Clone(spec.Shape),
				Dtype:      ckDtype,
				DeviceType: weightF32,
				IsRouted:   isRouted,
				IsDSpark:   isDSpark,
				ExpertID:   expID,
			})
			plannedUploadBytes += elems * 4

		case 2:
			rows, cols := spec.Shape[0], spec.Shape[1]
			switch quant {
			case "mxfp8":
				if cols%mxfp8BlockSize != 0 {
					return nil, fmt.Errorf("afmoe fastload plan: tensor %s cols %d not divisible by %d", spec.Name, cols, mxfp8BlockSize)
				}
				physical = append(physical, AfmoeRankTensorSpec{
					Name:       spec.Name,
					Shape:      slices.Clone(spec.Shape),
					Dtype:      safetensors.F8E4M3,
					DeviceType: weightMXFP8,
					IsRouted:   isRouted,
					IsDSpark:   isDSpark,
					ExpertID:   expID,
				})
				plannedUploadBytes += elems

				scaleName := afmoeScaleTensorName(spec.Name)
				scaleShape := []int{rows, cols / mxfp8BlockSize}
				scaleSpecs = append(scaleSpecs, afmoeTensor{
					Name:  scaleName,
					Shape: scaleShape,
				})
				physical = append(physical, AfmoeRankTensorSpec{
					Name:       scaleName,
					Shape:      scaleShape,
					Dtype:      safetensors.U8,
					DeviceType: weightMXFP8Scale,
					IsRouted:   isRouted,
					IsScale:    true,
					IsDSpark:   isDSpark,
					ExpertID:   expID,
					ScaleFor:   spec.Name,
				})
				plannedUploadBytes += elems / mxfp8BlockSize

			case "float32":
				physical = append(physical, AfmoeRankTensorSpec{
					Name:       spec.Name,
					Shape:      slices.Clone(spec.Shape),
					Dtype:      safetensors.F32,
					DeviceType: weightF32,
					IsRouted:   isRouted,
					IsDSpark:   isDSpark,
					ExpertID:   expID,
				})
				plannedUploadBytes += elems * 4

			default: // "bfloat16"
				physical = append(physical, AfmoeRankTensorSpec{
					Name:       spec.Name,
					Shape:      slices.Clone(spec.Shape),
					Dtype:      safetensors.BF16,
					DeviceType: weightBF16,
					IsRouted:   isRouted,
					IsDSpark:   isDSpark,
					ExpertID:   expID,
				})
				plannedUploadBytes += elems * 2
			}

		default:
			return nil, fmt.Errorf("afmoe fastload plan: tensor %s has unsupported rank %d", spec.Name, len(spec.Shape))
		}
	}

	return &AfmoeRankTensorPlan{
		EPRank:                 epRank,
		EPDegree:               epDegree,
		ExpertStart:            expertStart,
		ExpertEnd:              expertEnd,
		QuantMethod:            quant,
		IncludeDSpark:          includeDSpark,
		LogicalSpecs:           logical,
		ReplicatedSpecs:        replicated,
		RoutedSpecs:            routed,
		ScaleSpecs:             scaleSpecs,
		DSparkSpecs:            dsparkSpecs,
		Tensors:                physical,
		TotalRoutedExperts:     cfg.NumExperts,
		RankRoutedExperts:      expertsPerRank,
		SkippedRoutedTensors:   skippedRoutedLogical,
		SkippedPeerExpertBytes: skippedPeerBytes,
		PlannedUploadBytes:     plannedUploadBytes,
	}, nil
}

// AfmoeRankWeights owns the device buffers uploaded for a single EP rank.
type AfmoeRankWeights struct {
	EPRank   int
	EPDegree int
	Tensors  map[string]deviceWeight
}

// Free releases every device weight owned by w in deterministic sorted order.
// Any buffer whose Free fails remains in w.Tensors so the caller can retry Free.
func (w *AfmoeRankWeights) Free() error {
	if w == nil {
		return nil
	}
	var names []string
	for name := range w.Tensors {
		names = append(names, name)
	}
	slices.Sort(names)
	var err error
	for _, name := range names {
		tensor := w.Tensors[name]
		if e := tensor.release(); e != nil {
			err = errors.Join(err, fmt.Errorf("free afmoe rank tensor %s: %w", name, e))
			continue
		}
		delete(w.Tensors, name)
	}
	return err
}

// AfmoeFastLoadStats reports deterministic telemetry for a parallel shard
// streaming pass.
type AfmoeFastLoadStats struct {
	EPRank                 int
	EPDegree               int
	NumWorkers             int
	TensorsStreamed        int
	ScaleTensorsStreamed   int
	DSparkTensorsStreamed  int
	SkippedRoutedTensors   int
	TotalBytesStreamed     int64
	TotalBytesUploaded     int64
	SkippedPeerExpertBytes int64
	StagingBuffers         int
	StagingBufSize         int
	StagingPageAlignBytes  int
	StagingAcquireCount    int64
	StagingReuseCount      int64
	Elapsed                time.Duration
	ThroughputGBps         float64
	C2CLinkUtilization     float64
}

type checkedRankTensor struct {
	spec         AfmoeRankTensorSpec
	info         safetensors.TensorInfo
	elems        int
	wantSrcBytes int64
	wantDstBytes int
}

func checkAfmoeRankTensorHeader(ck checkpoint, quantMethod string, spec AfmoeRankTensorSpec) (checkedRankTensor, error) {
	if spec.Name == "" || len(spec.Shape) == 0 {
		return checkedRankTensor{}, fmt.Errorf("afmoe fastload: empty tensor name or shape %q", spec.Name)
	}
	elems64, err := afmoeShapeElements64(spec.Name, spec.Shape)
	if err != nil {
		return checkedRankTensor{}, err
	}
	if elems64 > int64(math.MaxInt/4) {
		return checkedRankTensor{}, fmt.Errorf("afmoe fastload tensor %s: element count %d overflows", spec.Name, elems64)
	}
	elems := int(elems64)

	info, ok := ck.Info(spec.Name)
	if !ok {
		return checkedRankTensor{}, fmt.Errorf("afmoe fastload: missing tensor %s", spec.Name)
	}
	if !slices.Equal(info.Shape, spec.Shape) {
		return checkedRankTensor{}, fmt.Errorf("afmoe fastload tensor %s: shape %v, want %v", spec.Name, info.Shape, spec.Shape)
	}

	var wantDstBytes int
	switch {
	case spec.IsScale || spec.DeviceType == weightMXFP8Scale:
		if len(spec.Shape) != 2 {
			return checkedRankTensor{}, fmt.Errorf("afmoe fastload scale %s: rank %d, want 2", spec.Name, len(spec.Shape))
		}
		if info.Dtype != safetensors.U8 {
			return checkedRankTensor{}, fmt.Errorf("afmoe fastload scale %s: dtype %s, want U8", spec.Name, info.Dtype)
		}
		spec.DeviceType = weightMXFP8Scale
		spec.IsScale = true
		wantDstBytes = elems

	case len(spec.Shape) == 1:
		switch info.Dtype {
		case safetensors.BF16, safetensors.F32:
		default:
			return checkedRankTensor{}, fmt.Errorf("afmoe fastload 1D tensor %s: dtype %s, want BF16 or F32", spec.Name, info.Dtype)
		}
		if quantMethod == "bfloat16" && spec.Dtype == safetensors.BF16 && info.Dtype != safetensors.BF16 {
			return checkedRankTensor{}, fmt.Errorf("afmoe fastload 1D tensor %s: dtype %s, want BF16", spec.Name, info.Dtype)
		}
		if spec.Dtype != "" && spec.Dtype != safetensors.BF16 && spec.Dtype != safetensors.F32 && info.Dtype != spec.Dtype {
			return checkedRankTensor{}, fmt.Errorf("afmoe fastload 1D tensor %s: dtype %s, want %s", spec.Name, info.Dtype, spec.Dtype)
		}
		spec.DeviceType = weightF32
		wantDstBytes = elems * 4

	case len(spec.Shape) == 2:
		switch {
		case spec.DeviceType == weightMXFP8 || quantMethod == "mxfp8":
			if spec.Shape[1]%mxfp8BlockSize != 0 {
				return checkedRankTensor{}, fmt.Errorf("afmoe fastload mxfp8 tensor %s: cols %d not divisible by %d", spec.Name, spec.Shape[1], mxfp8BlockSize)
			}
			if info.Dtype != safetensors.F8E4M3 {
				return checkedRankTensor{}, fmt.Errorf("afmoe fastload mxfp8 tensor %s: dtype %s, want F8_E4M3", spec.Name, info.Dtype)
			}
			scaleName := afmoeScaleTensorName(spec.Name)
			sinfo, sok := ck.Info(scaleName)
			if !sok {
				return checkedRankTensor{}, fmt.Errorf("afmoe fastload mxfp8 tensor %s: missing companion scale %s", spec.Name, scaleName)
			}
			wantScaleShape := []int{spec.Shape[0], spec.Shape[1] / mxfp8BlockSize}
			if sinfo.Dtype != safetensors.U8 || !slices.Equal(sinfo.Shape, wantScaleShape) {
				return checkedRankTensor{}, fmt.Errorf("afmoe fastload mxfp8 scale %s: shape %v dtype %s, want %v U8", scaleName, sinfo.Shape, sinfo.Dtype, wantScaleShape)
			}
			spec.DeviceType = weightMXFP8
			wantDstBytes = elems

		case spec.DeviceType == weightF32 || quantMethod == "float32":
			if info.Dtype != safetensors.F32 {
				return checkedRankTensor{}, fmt.Errorf("afmoe fastload tensor %s: dtype %s, want F32", spec.Name, info.Dtype)
			}
			spec.DeviceType = weightF32
			wantDstBytes = elems * 4

		default: // BF16 2D matrix
			if info.Dtype != safetensors.BF16 {
				return checkedRankTensor{}, fmt.Errorf("afmoe fastload tensor %s: dtype %s, want BF16", spec.Name, info.Dtype)
			}
			spec.DeviceType = weightBF16
			wantDstBytes = elems * 2
		}

	default:
		return checkedRankTensor{}, fmt.Errorf("afmoe fastload tensor %s: unsupported rank %d", spec.Name, len(spec.Shape))
	}

	esize := info.Dtype.Size()
	if esize <= 0 {
		return checkedRankTensor{}, fmt.Errorf("afmoe fastload tensor %s: unsupported dtype %s", spec.Name, info.Dtype)
	}
	wantSrcBytes := elems64 * int64(esize)
	if info.Size > 0 && info.Size != wantSrcBytes {
		return checkedRankTensor{}, fmt.Errorf("afmoe fastload tensor %s: header size %d, want %d", spec.Name, info.Size, wantSrcBytes)
	}

	return checkedRankTensor{
		spec:         spec,
		info:         info,
		elems:        elems,
		wantSrcBytes: wantSrcBytes,
		wantDstBytes: wantDstBytes,
	}, nil
}

// StreamAfmoeRankWeightsParallel validates all planned tensor headers upfront
// (preflight gate) and streams the rank-filtered tensors in parallel across
// numWorkers goroutines using the 64 KiB page-aligned AfmoeStagingRing:
//   - 1D BF16 norms and expert biases are widened to weightF32 in-place inside
//     the staging buffer; 1D F32 norms/biases are verified finite and uploaded
//     as weightF32.
//   - 2D BF16 matrices are verified finite and uploaded as weightBF16.
//   - 2D F8_E4M3 matrices and companion U8 E8M0 scale tensors are verified
//     against NaN codes (0x7f/0xff for E4M3, 0xff for E8M0) and uploaded raw
//     as weightMXFP8 and weightMXFP8Scale.
//   - Fail-stop ownership: if any allocation, read, or write fails, workers
//     halt immediately and all cleanly freed buffers are released. Any buffer
//     whose Free() fails is retained in the returned *AfmoeRankWeights owner
//     so the caller can retry Free() without leaking device memory.
func StreamAfmoeRankWeightsParallel(
	ck checkpoint,
	plan *AfmoeRankTensorPlan,
	ring *AfmoeStagingRing,
	numWorkers int,
	allocFn func(int, weightDType) (deviceWeight, error),
	writeFn func(deviceBuffer, int, []byte) error,
) (res *AfmoeRankWeights, stats AfmoeFastLoadStats, err error) {
	startTime := time.Now()
	if ck == nil || plan == nil || len(plan.Tensors) == 0 || ring == nil || allocFn == nil || writeFn == nil {
		return nil, AfmoeFastLoadStats{}, fmt.Errorf("afmoe fastload: missing checkpoint, plan, staging ring, or device operation")
	}
	if ring.BufSize() < 4 {
		return nil, AfmoeFastLoadStats{}, fmt.Errorf("afmoe fastload: staging buffer size %d too small", ring.BufSize())
	}
	if numWorkers <= 0 {
		numWorkers = 1
	}

	// Preflight header gate: inspect every tensor before any device allocation.
	seen := make(map[string]bool, len(plan.Tensors))
	checked := make([]checkedRankTensor, 0, len(plan.Tensors))
	for _, spec := range plan.Tensors {
		if spec.Name == "" || seen[spec.Name] {
			return nil, AfmoeFastLoadStats{}, fmt.Errorf("afmoe fastload: empty or duplicate tensor specification %q", spec.Name)
		}
		seen[spec.Name] = true
		ct, cerr := checkAfmoeRankTensorHeader(ck, plan.QuantMethod, spec)
		if cerr != nil {
			return nil, AfmoeFastLoadStats{}, cerr
		}
		checked = append(checked, ct)
	}

	w := &AfmoeRankWeights{
		EPRank:   plan.EPRank,
		EPDegree: plan.EPDegree,
		Tensors:  make(map[string]deviceWeight, len(checked)),
	}
	defer func() {
		if err != nil {
			if cerr := w.Free(); cerr != nil {
				res = w
				err = errors.Join(err, cerr)
			}
		}
	}()

	var (
		stateMu       sync.Mutex
		failed        bool
		firstErr      error
		bytesStreamed int64
		bytesUploaded int64
		scaleCount    int
		dsparkCount   int
	)

	isStopped := func() bool {
		stateMu.Lock()
		stopped := failed
		stateMu.Unlock()
		return stopped
	}
	recordError := func(e error) {
		if e == nil {
			return
		}
		stateMu.Lock()
		failed = true
		if firstErr == nil {
			firstErr = e
		}
		stateMu.Unlock()
	}

	streamOne := func(ct checkedRankTensor) error {
		if isStopped() {
			return nil
		}
		slot, aerr := ring.Acquire()
		if aerr != nil {
			return aerr
		}
		defer ring.Release(slot)

		if isStopped() {
			return nil
		}

		// Allocate device buffer under stateMu so ownership is immediately
		// registered in w.Tensors and fail-stop is strictly serialized.
		stateMu.Lock()
		if failed {
			stateMu.Unlock()
			return nil
		}
		tensor, allocErr := allocFn(ct.elems, ct.spec.DeviceType)
		w.Tensors[ct.spec.Name] = tensor // Retain ownership even on partial allocation failure.
		if allocErr != nil {
			failed = true
			if firstErr == nil {
				firstErr = fmt.Errorf("allocate afmoe tensor %s: %w", ct.spec.Name, allocErr)
			}
			stateMu.Unlock()
			return firstErr
		}
		if tensor.Ptr() == 0 || tensor.dtype != ct.spec.DeviceType {
			failed = true
			if firstErr == nil {
				firstErr = fmt.Errorf("allocate afmoe tensor %s: invalid owner or dtype", ct.spec.Name)
			}
			stateMu.Unlock()
			return firstErr
		}
		stateMu.Unlock()

		r, rerr := ck.TensorReader(ct.spec.Name)
		if rerr != nil {
			return fmt.Errorf("read afmoe tensor %s: %w", ct.spec.Name, rerr)
		}
		if r.Size() != ct.wantSrcBytes {
			return fmt.Errorf("afmoe tensor %s: source length %d, want %d", ct.spec.Name, r.Size(), ct.wantSrcBytes)
		}

		source := &afmoeReadCount{Reader: r}
		buf := slot.Buf
		written := 0

		switch {
		case len(ct.spec.Shape) == 1 && ct.info.Dtype == safetensors.BF16:
			// Widen 1D BF16 -> weightF32 in-place inside the 64 KiB aligned staging slot.
			maxElems := len(buf) / 4
			if maxElems <= 0 {
				return fmt.Errorf("afmoe tensor %s: staging buffer %d bytes too small for F32 widening", ct.spec.Name, len(buf))
			}
			readLimit := maxElems * 2
			for {
				if isStopped() {
					return nil
				}
				nr, errRead := io.ReadFull(source, buf[:readLimit])
				if nr > 0 {
					if nr%2 != 0 {
						return fmt.Errorf("afmoe tensor %s: partial BF16 element read (%d bytes)", ct.spec.Name, nr)
					}
					cnt := nr / 2
					for i := range cnt {
						u := binary.LittleEndian.Uint16(buf[2*i : 2*i+2])
						v := safetensors.BFloat16ToFloat32(u)
						if !afmoeFinite(v) {
							return fmt.Errorf("afmoe tensor %s: non-finite BF16 norm/bias value at element %d", ct.spec.Name, (written/4)+i)
						}
					}
					for i := cnt - 1; i >= 0; i-- {
						u := binary.LittleEndian.Uint16(buf[2*i : 2*i+2])
						v := safetensors.BFloat16ToFloat32(u)
						binary.LittleEndian.PutUint32(buf[4*i:4*i+4], math.Float32bits(v))
					}
					outBytes := cnt * 4
					if written+outBytes > ct.wantDstBytes {
						return fmt.Errorf("afmoe tensor %s: excess output at %d (%d > %d)", ct.spec.Name, written, written+outBytes, ct.wantDstBytes)
					}
					stateMu.Lock()
					if failed {
						stateMu.Unlock()
						return nil
					}
					werr := writeFn(tensor.buf, written, buf[:outBytes])
					if werr != nil {
						failed = true
						if firstErr == nil {
							firstErr = fmt.Errorf("upload afmoe tensor %s: %w", ct.spec.Name, werr)
						}
						stateMu.Unlock()
						return firstErr
					}
					stateMu.Unlock()
					written += outBytes
				}
				if errRead == io.EOF || errRead == io.ErrUnexpectedEOF {
					break
				}
				if errRead != nil {
					return fmt.Errorf("read afmoe tensor %s: %w", ct.spec.Name, errRead)
				}
			}

		default:
			// Direct streaming for 2D BF16, 1D/2D F32, 2D F8_E4M3 data, and 2D U8 E8M0 scales.
			esize := ct.info.Dtype.Size()
			chunkLen := (len(buf) / esize) * esize
			if chunkLen <= 0 {
				return fmt.Errorf("afmoe tensor %s: staging buffer %d bytes holds no %s element", ct.spec.Name, len(buf), ct.info.Dtype)
			}
			chunk := buf[:chunkLen]
			for {
				if isStopped() {
					return nil
				}
				nr, errRead := io.ReadFull(source, chunk)
				if nr > 0 {
					if nr%esize != 0 {
						return fmt.Errorf("afmoe tensor %s: partial %s element read (%d bytes)", ct.spec.Name, ct.info.Dtype, nr)
					}
					switch ct.info.Dtype {
					case safetensors.BF16:
						for i := 0; i < nr; i += 2 {
							v := safetensors.BFloat16ToFloat32(binary.LittleEndian.Uint16(chunk[i : i+2]))
							if !afmoeFinite(v) {
								return fmt.Errorf("afmoe tensor %s: non-finite BF16 value at byte %d", ct.spec.Name, written+i)
							}
						}
					case safetensors.F32:
						for i := 0; i < nr; i += 4 {
							v := math.Float32frombits(binary.LittleEndian.Uint32(chunk[i : i+4]))
							if !afmoeFinite(v) {
								return fmt.Errorf("afmoe tensor %s: non-finite F32 value at byte %d", ct.spec.Name, written+i)
							}
						}
					case safetensors.F8E4M3:
						for i := range nr {
							if (chunk[i] & 0x7F) == 0x7F {
								return fmt.Errorf("afmoe tensor %s: NaN E4M3 code %#02x at byte %d", ct.spec.Name, chunk[i], written+i)
							}
						}
					case safetensors.U8:
						for i := range nr {
							if chunk[i] == 0xFF {
								return fmt.Errorf("afmoe scale %s: NaN E8M0 scale 0xff at byte %d", ct.spec.Name, written+i)
							}
						}
					}
					if written+nr > ct.wantDstBytes {
						return fmt.Errorf("afmoe tensor %s: excess output at %d (%d > %d)", ct.spec.Name, written, written+nr, ct.wantDstBytes)
					}
					stateMu.Lock()
					if failed {
						stateMu.Unlock()
						return nil
					}
					werr := writeFn(tensor.buf, written, chunk[:nr])
					if werr != nil {
						failed = true
						if firstErr == nil {
							firstErr = fmt.Errorf("upload afmoe tensor %s: %w", ct.spec.Name, werr)
						}
						stateMu.Unlock()
						return firstErr
					}
					stateMu.Unlock()
					written += nr
				}
				if errRead == io.EOF || errRead == io.ErrUnexpectedEOF {
					break
				}
				if errRead != nil {
					return fmt.Errorf("read afmoe tensor %s: %w", ct.spec.Name, errRead)
				}
			}
		}

		if source.n != ct.wantSrcBytes || written != ct.wantDstBytes {
			return fmt.Errorf("afmoe tensor %s: short upload (read %d/%d, wrote %d/%d bytes)", ct.spec.Name, source.n, ct.wantSrcBytes, written, ct.wantDstBytes)
		}

		stateMu.Lock()
		bytesStreamed += source.n
		bytesUploaded += int64(written)
		if ct.spec.IsScale {
			scaleCount++
		}
		if ct.spec.IsDSpark {
			dsparkCount++
		}
		stateMu.Unlock()
		return nil
	}

	actualWorkers := min(numWorkers, len(checked))
	jobs := make(chan checkedRankTensor, len(checked))
	for _, ct := range checked {
		jobs <- ct
	}
	close(jobs)

	var wg sync.WaitGroup
	wg.Add(actualWorkers)
	for range actualWorkers {
		go func() {
			defer wg.Done()
			for ct := range jobs {
				if isStopped() {
					return
				}
				if serr := streamOne(ct); serr != nil {
					recordError(serr)
					return
				}
			}
		}()
	}
	wg.Wait()

	if firstErr != nil {
		return nil, AfmoeFastLoadStats{}, firstErr
	}

	elapsed := max(time.Since(startTime), time.Nanosecond)
	seconds := elapsed.Seconds()
	var throughputGBps float64
	if seconds > 0 {
		throughputGBps = (float64(bytesUploaded) / 1e9) / seconds
	}

	stats = AfmoeFastLoadStats{
		EPRank:                 plan.EPRank,
		EPDegree:               plan.EPDegree,
		NumWorkers:             actualWorkers,
		TensorsStreamed:        len(checked),
		ScaleTensorsStreamed:   scaleCount,
		DSparkTensorsStreamed:  dsparkCount,
		SkippedRoutedTensors:   plan.SkippedRoutedTensors,
		TotalBytesStreamed:     bytesStreamed,
		TotalBytesUploaded:     bytesUploaded,
		SkippedPeerExpertBytes: plan.SkippedPeerExpertBytes,
		StagingBuffers:         ring.NumBuffers(),
		StagingBufSize:         ring.BufSize(),
		StagingPageAlignBytes:  AfmoeC2CPageAlignBytes,
		StagingAcquireCount:    ring.AcquireCount(),
		StagingReuseCount:      ring.ReuseCount(),
		Elapsed:                elapsed,
		ThroughputGBps:         throughputGBps,
		C2CLinkUtilization:     min(1.0, throughputGBps/AfmoeNVLinkC2CBandwidthGBps),
	}
	return w, stats, nil
}
