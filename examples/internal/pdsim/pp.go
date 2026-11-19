package pdsim

import (
	"encoding/hex"
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/tmc/lib/examples/internal/pdcost"
)

// PPBasis labels the evidentiary basis of each output row in a
// pipeline-parallel cost report.
type PPBasis string

const (
	// PPBasisMeasured marks a value read directly from a recorded capture,
	// backed by a provenance receipt.
	PPBasisMeasured PPBasis = "[measured]"

	// PPBasisDerived marks a value produced by applying a model or rule to
	// measured inputs (for example, a layer-proportional stage split or a
	// pdcost fit). Every [derived] row must carry the receipt citation of
	// its inputs and name the derivation rule.
	PPBasisDerived PPBasis = "[derived]"

	// PPBasisModel marks an analytical quantity determined by model geometry
	// or pipeline schedule structure (bubble fraction, hand-off bytes,
	// per-stage KV and weight memory).
	PPBasisModel PPBasis = "[model]"

	// PPBasisUnverified marks a quantity that depends on unmeasured
	// interconnect parameters (link bandwidth, P2P latency, or overlap).
	PPBasisUnverified PPBasis = "[unverified]"
)

// Valid reports whether b is one of the four defined basis tags.
func (b PPBasis) Valid() bool {
	return b == PPBasisMeasured || b == PPBasisDerived || b == PPBasisModel || b == PPBasisUnverified
}

// DefaultPPActivationBytes is the per-element byte width of the hidden-state
// activation buffer s.x in examples/llama-infer/serve_cuda.go (float32).
const DefaultPPActivationBytes = 4

// PPReceipt binds a measured single-GPU per-op profile to a recorded capture.
type PPReceipt struct {
	GPU           string `json:"gpu"`
	Driver        string `json:"driver"`
	CUDA          string `json:"cuda,omitempty"`
	Commit        string `json:"commit"`
	Model         string `json:"model"`
	DType         string `json:"dtype"`
	SourcePath    string `json:"source_path"`
	SHA256        string `json:"sha256"`
	DecodeRows    int    `json:"decode_rows"`
	PromptRows    int    `json:"prompt_rows"`
	ContextTokens int    `json:"context_tokens"`
}

// Validate checks that r carries complete provenance for a measured claim.
// Missing or malformed provenance returns an error wrapping ErrOwed.
func (r PPReceipt) Validate() error {
	if r.GPU == "" || r.Driver == "" || r.Commit == "" || r.Model == "" || r.DType == "" || r.SourcePath == "" {
		return fmt.Errorf("pdsim: pp receipt incomplete: %w", ErrOwed)
	}
	sum, err := hex.DecodeString(r.SHA256)
	if err != nil || len(sum) != 32 {
		return fmt.Errorf("pdsim: pp receipt requires 64-hex-char sha256: %w", ErrOwed)
	}
	if r.DecodeRows < 0 || r.PromptRows < 0 || (r.DecodeRows == 0 && r.PromptRows == 0) || r.ContextTokens < 0 {
		return fmt.Errorf("pdsim: pp receipt invalid composition d=%d p=%d ctx=%d", r.DecodeRows, r.PromptRows, r.ContextTokens)
	}
	return nil
}

// Summary returns a concise single-line provenance citation for output rows.
func (r PPReceipt) Summary() string {
	shortSHA := r.SHA256
	if len(shortSHA) > 12 {
		shortSHA = shortSHA[:12]
	}
	return fmt.Sprintf("gpu=%s commit=%s sha256=%s src=%s", r.GPU, r.Commit, shortSHA, r.SourcePath)
}

// PPOpProfile holds single-GPU per-op step times (in milliseconds) backed by
// a provenance receipt. Op names match examples/llama-infer/serve_cuda.go and
// carry no layer index; per-layer ops are split proportionally by layer count
// across pipeline stages.
//
// When Fitted is false, OpMS values were read directly from the capture named
// in Receipt. When Fitted is true (as returned by PPOpProfileFromPDCost), OpMS
// values come from a fitted model over measured inputs, so all rows produced
// from them are tagged [derived] rather than [measured].
type PPOpProfile struct {
	Receipt PPReceipt          `json:"receipt"`
	OpMS    map[string]float64 `json:"op_ms"`
	HostMS  float64            `json:"host_ms,omitempty"`
	Fitted  bool               `json:"fitted,omitempty"`
}

// Validate checks that p has a valid receipt and positive finite op times.
func (p PPOpProfile) Validate() error {
	if err := p.Receipt.Validate(); err != nil {
		return err
	}
	if len(p.OpMS) == 0 {
		return fmt.Errorf("pdsim: pp op profile has no ops: %w", ErrOwed)
	}
	if math.IsNaN(p.HostMS) || math.IsInf(p.HostMS, 0) || p.HostMS < 0 {
		return fmt.Errorf("pdsim: pp op profile invalid host_ms %v", p.HostMS)
	}
	for name, ms := range p.OpMS {
		if name == "" || math.IsNaN(ms) || math.IsInf(ms, 0) || ms < 0 {
			return fmt.Errorf("pdsim: pp op profile invalid op %q=%v", name, ms)
		}
	}
	return nil
}

// PPOpProfileFromPDCost extracts a fitted per-op profile at comp from a
// native pdcost.Model. Synthetic or extrapolated predictions are rejected
// with ErrOwed. Because pdcost.Predict returns a fitted value even inside
// the measured envelope, the returned profile sets Fitted: true so EvaluatePP
// tags its outputs [derived] rather than [measured].
func PPOpProfileFromPDCost(m *pdcost.Model, comp pdcost.Composition) (PPOpProfile, error) {
	if m == nil {
		return PPOpProfile{}, fmt.Errorf("pdsim: nil pdcost model: %w", ErrOwed)
	}
	if m.Provenance.Kind != pdcost.MeasurementNative {
		return PPOpProfile{}, fmt.Errorf("pdsim: pp profile requires native pdcost model, got %q: %w", m.Provenance.Kind, ErrOwed)
	}
	if len(m.Provenance.Sources) == 0 {
		return PPOpProfile{}, fmt.Errorf("pdsim: pdcost model has no source receipt: %w", ErrOwed)
	}
	pred, err := m.Predict(comp)
	if err != nil {
		return PPOpProfile{}, err
	}
	if pred.Extrapolated {
		return PPOpProfile{}, fmt.Errorf("pdsim: composition d=%d p=%d ctx=%d outside measured envelope: %w", comp.DecodeRows, comp.PromptRows, comp.ContextTokens, ErrOwed)
	}
	ops := make(map[string]float64, len(pred.OpMS))
	for k, v := range pred.OpMS {
		ops[k] = v
	}
	src := m.Provenance.Sources[0]
	prof := PPOpProfile{
		Receipt: PPReceipt{
			GPU:           m.Provenance.GPU,
			Driver:        m.Provenance.Driver,
			Commit:        m.Provenance.Commit,
			Model:         m.Provenance.Shape.Model,
			DType:         m.Provenance.Shape.DType,
			SourcePath:    src.Path,
			SHA256:        src.SHA256,
			DecodeRows:    comp.DecodeRows,
			PromptRows:    comp.PromptRows,
			ContextTokens: comp.ContextTokens,
		},
		OpMS:   ops,
		HostMS: pred.HostMS,
		Fitted: true,
	}
	if err := prof.Validate(); err != nil {
		return PPOpProfile{}, err
	}
	return prof, nil
}

// PPModelShape describes the Llama-family transformer geometry used to compute
// activation hand-off bytes and per-stage KV and weight memory.
type PPModelShape struct {
	Layers            int `json:"layers"`
	HiddenSize        int `json:"hidden_size"`
	IntermediateSize  int `json:"intermediate_size"`
	QHeads            int `json:"q_heads"`
	KVHeads           int `json:"kv_heads"`
	HeadDim           int `json:"head_dim"`
	VocabSize         int `json:"vocab_size"`
	WeightBytes       int `json:"weight_bytes"`                  // e.g. 2 for bf16, 1 for fp8
	EmbedBytes        int `json:"embed_bytes,omitempty"`         // defaults to WeightBytes when 0
	KVElementBytes    int `json:"kv_element_bytes"`              // e.g. 2 for bf16, 1 for fp8
	ActivationBytes   int `json:"activation_bytes,omitempty"`    // defaults to DefaultPPActivationBytes (4) when 0
	TiedEmbeddings    bool `json:"tied_embeddings,omitempty"`    // only saves memory when Stages == 1
}

// Validate checks that all required geometry dimensions are positive.
func (s PPModelShape) Validate() error {
	if s.Layers < 1 || s.HiddenSize < 1 || s.IntermediateSize < 1 ||
		s.QHeads < 1 || s.KVHeads < 1 || s.HeadDim < 1 || s.VocabSize < 1 ||
		s.WeightBytes < 1 || s.KVElementBytes < 1 {
		return fmt.Errorf("pdsim: invalid pp model shape: all dimensions and element sizes must be positive")
	}
	if s.EmbedBytes < 0 || s.ActivationBytes < 0 {
		return fmt.Errorf("pdsim: invalid pp model shape: negative element size")
	}
	return nil
}

func (s PPModelShape) activationBytes() int {
	if s.ActivationBytes == 0 {
		return DefaultPPActivationBytes
	}
	return s.ActivationBytes
}

func (s PPModelShape) embedBytes() int {
	if s.EmbedBytes == 0 {
		return s.WeightBytes
	}
	return s.EmbedBytes
}

// PPStageRange is a half-open layer interval [Lo, Hi) owned by one pipeline stage.
type PPStageRange struct {
	Lo int `json:"lo"`
	Hi int `json:"hi"`
}

// Layers returns the number of transformer layers in r.
func (r PPStageRange) Layers() int { return r.Hi - r.Lo }

// PartitionLayers splits layers across stages into contiguous, balanced
// half-open ranges [lo, hi). Earlier stages take the remainder layers when
// layers is not divisible by stages.
func PartitionLayers(layers, stages int) ([]PPStageRange, error) {
	if layers < 1 || stages < 1 {
		return nil, fmt.Errorf("pdsim: layers (%d) and stages (%d) must be >= 1", layers, stages)
	}
	if stages > layers {
		return nil, fmt.Errorf("pdsim: stages (%d) exceeds layers (%d)", stages, layers)
	}
	base := layers / stages
	rem := layers % stages
	out := make([]PPStageRange, stages)
	lo := 0
	for i := range stages {
		n := base
		if i < rem {
			n++
		}
		out[i] = PPStageRange{Lo: lo, Hi: lo + n}
		lo += n
	}
	return out, nil
}

// PPLinkSpec is an optional, unverified interconnect model for activation
// hand-off between adjacent stages. Every row derived from PPLinkSpec is
// tagged [unverified] because multi-GPU link bandwidth and latency are not
// measured on a single GB10.
type PPLinkSpec struct {
	Name          string  `json:"name"`
	BandwidthGBps float64 `json:"bandwidth_gbps"`
	LatencyMS     float64 `json:"latency_ms"`
}

// Validate checks that l has positive finite bandwidth and non-negative finite latency.
func (l PPLinkSpec) Validate() error {
	if l.Name == "" || math.IsNaN(l.BandwidthGBps) || math.IsInf(l.BandwidthGBps, 0) || l.BandwidthGBps <= 0 ||
		math.IsNaN(l.LatencyMS) || math.IsInf(l.LatencyMS, 0) || l.LatencyMS < 0 {
		return fmt.Errorf("pdsim: invalid pp link spec %+v", l)
	}
	return nil
}

// PPConfig parameterizes a host-only pipeline-parallel cost evaluation.
type PPConfig struct {
	Shape         PPModelShape   `json:"shape"`
	Stages        int            `json:"stages"`
	StageRanges   []PPStageRange `json:"stage_ranges,omitempty"` // optional; defaults to PartitionLayers
	Microbatches  int            `json:"microbatches"`           // M >= 1
	StepRows      int            `json:"step_rows"`              // active rows per microbatch step
	ContextTokens int            `json:"context_tokens"`         // total cached KV tokens per stage
	OpProfile     PPOpProfile    `json:"op_profile"`             // measured GB10 per-op times with receipt
	Link          *PPLinkSpec    `json:"link,omitempty"`         // optional; always tagged [unverified]
}

// PPBubbleFraction returns the pipeline bubble fraction (S-1)/(M+S-1) for S
// stages and M microbatches.
func PPBubbleFraction(stages, microbatches int) (float64, error) {
	if stages < 1 || microbatches < 1 {
		return 0, fmt.Errorf("pdsim: stages (%d) and microbatches (%d) must be >= 1", stages, microbatches)
	}
	return float64(stages-1) / float64(microbatches+stages-1), nil
}

// PPHandoffBytes returns the activation payload in bytes moved across one
// stage boundary for rows token rows: rows * HiddenSize * activationBytes.
func PPHandoffBytes(shape PPModelShape, rows int) (int64, error) {
	if err := shape.Validate(); err != nil {
		return 0, err
	}
	if rows < 1 {
		return 0, fmt.Errorf("pdsim: step rows (%d) must be >= 1", rows)
	}
	return int64(rows) * int64(shape.HiddenSize) * int64(shape.activationBytes()), nil
}

// PPStageKVBytesPerToken returns the KV cache footprint per token (in bytes)
// for a stage owning stageLayers layers: stageLayers * 2 * KVHeads * HeadDim * KVElementBytes.
func PPStageKVBytesPerToken(shape PPModelShape, stageLayers int) (int64, error) {
	if err := shape.Validate(); err != nil {
		return 0, err
	}
	if stageLayers < 1 || stageLayers > shape.Layers {
		return 0, fmt.Errorf("pdsim: stage layers (%d) out of range [1, %d]", stageLayers, shape.Layers)
	}
	return int64(stageLayers) * 2 * int64(shape.KVHeads) * int64(shape.HeadDim) * int64(shape.KVElementBytes), nil
}

// PPStageWeightBytes returns the weight memory (in bytes) allocated by a stage
// owning r within shape across totalStages pipeline stages.
//
// Stage 0 (Lo == 0) holds the token embedding table; the final stage
// (Hi == shape.Layers) holds the final RMSNorm and lm-head weights. When
// totalStages == 1 and shape.TiedEmbeddings is true, lm-head shares storage
// with embed and is counted once; for totalStages >= 2, stage 0 and the last
// stage reside on separate devices so both tables are counted.
func PPStageWeightBytes(shape PPModelShape, r PPStageRange, totalStages int) (int64, error) {
	if err := shape.Validate(); err != nil {
		return 0, err
	}
	if totalStages < 1 || r.Lo < 0 || r.Hi > shape.Layers || r.Lo >= r.Hi {
		return 0, fmt.Errorf("pdsim: invalid stage range [%d,%d) for %d layers / %d stages", r.Lo, r.Hi, shape.Layers, totalStages)
	}
	qDim := int64(shape.QHeads) * int64(shape.HeadDim)
	kvDim := int64(shape.KVHeads) * int64(shape.HeadDim)
	h := int64(shape.HiddenSize)
	inter := int64(shape.IntermediateSize)
	wBytes := int64(shape.WeightBytes)
	eBytes := int64(shape.embedBytes())

	// Per-layer projections: qkv (qDim+2*kvDim)*h + o (qDim*h) + gate_up (2*inter*h) + down (inter*h)
	// plus two RMSNorm vectors (2*h, stored in bf16/2B in serve_cuda.go, priced at max(wBytes, 2) or wBytes).
	// Using wBytes for projections and 2 bytes (bf16) for RMSNorm vectors matches serve_cuda.go.
	perLayerProjBytes := (2*qDim + 2*kvDim + 3*inter) * h * wBytes
	perLayerNormBytes := 2 * h * 2
	total := int64(r.Layers()) * (perLayerProjBytes + perLayerNormBytes)

	hasEmbed := r.Lo == 0
	hasHead := r.Hi == shape.Layers
	vocabBytes := int64(shape.VocabSize) * h * eBytes
	if hasEmbed {
		total += vocabBytes
	}
	if hasHead {
		total += h * 2 // final RMSNorm (bf16)
		if !(shape.TiedEmbeddings && totalStages == 1 && hasEmbed) {
			total += vocabBytes
		}
	}
	return total, nil
}

// isFirstStageOp reports ops executed only when stage lo == 0 (serve_cuda.go:1773).
func isFirstStageOp(name string) bool {
	return name == "embed"
}

// isLastStageOp reports ops executed only when stage hi == L (serve_cuda.go:1870-1895).
func isLastStageOp(name string) bool {
	switch name {
	case "final-norm", "lm-head", "argmax", "sample", "top-p", "temperature":
		return true
	default:
		return false
	}
}

// PPStageReport holds the per-stage breakdown for one pipeline stage.
type PPStageReport struct {
	Stage           int     `json:"stage"`
	Lo              int     `json:"lo"`
	Hi              int     `json:"hi"`
	Layers          int     `json:"layers"`
	HasEmbed        bool    `json:"has_embed"`
	HasHead         bool    `json:"has_head"`
	ComputeMS       float64 `json:"compute_ms"`
	KVBytesPerToken int64   `json:"kv_bytes_per_token"`
	KVBytes         int64   `json:"kv_bytes"`
	WeightBytes     int64   `json:"weight_bytes"`
}

// PPRow is one labeled row in a pipeline-parallel cost report. Every row
// carries a mandatory Basis tag ([measured], [derived], [model], or
// [unverified]).
type PPRow struct {
	Metric  string  `json:"metric"`
	Stage   int     `json:"stage"` // -1 for pipeline-wide metrics, 0..S-1 for stage metrics
	Value   string  `json:"value"`
	Unit    string  `json:"unit,omitempty"`
	Basis   PPBasis `json:"basis"`
	Receipt string  `json:"receipt,omitempty"`
	Rule    string  `json:"rule,omitempty"`
	Note    string  `json:"note,omitempty"`
}

// PPReport is the host-only pipeline-parallel cost breakdown. It deliberately
// omits any TP-vs-PP crossover because TP cost terms remain owed (ErrOwed).
type PPReport struct {
	Stages            int             `json:"stages"`
	Microbatches      int             `json:"microbatches"`
	StepRows          int             `json:"step_rows"`
	ContextTokens     int             `json:"context_tokens"`
	BubbleFraction    float64         `json:"bubble_fraction"`
	HandoffBytes      int64           `json:"handoff_bytes"`
	HandoffsPerMicro  int             `json:"handoffs_per_microbatch"`
	TotalOpMS         float64         `json:"total_op_ms"`
	BottleneckStageMS float64         `json:"bottleneck_stage_ms"`
	HandoffTimeMS     *float64        `json:"handoff_time_ms,omitempty"`
	Receipt           PPReceipt       `json:"receipt"`
	StageReports      []PPStageReport `json:"stages_detail"`
	Rows              []PPRow         `json:"rows"`
}

// EvaluatePP computes the host-only pipeline-parallel cost breakdown for cfg.
// It returns an error wrapping ErrOwed if the GB10 per-op receipt is missing
// or incomplete. It never computes or prints a TP-vs-PP crossover.
func EvaluatePP(cfg PPConfig) (*PPReport, error) {
	if err := cfg.Shape.Validate(); err != nil {
		return nil, err
	}
	if err := cfg.OpProfile.Validate(); err != nil {
		return nil, err
	}
	if cfg.Stages < 1 {
		return nil, fmt.Errorf("pdsim: stages (%d) must be >= 1", cfg.Stages)
	}
	if cfg.Microbatches < 1 {
		return nil, fmt.Errorf("pdsim: microbatches (%d) must be >= 1", cfg.Microbatches)
	}
	if cfg.StepRows < 1 {
		return nil, fmt.Errorf("pdsim: step rows (%d) must be >= 1", cfg.StepRows)
	}
	if cfg.ContextTokens < 0 {
		return nil, fmt.Errorf("pdsim: context tokens (%d) must be >= 0", cfg.ContextTokens)
	}
	if cfg.Link != nil {
		if err := cfg.Link.Validate(); err != nil {
			return nil, err
		}
	}

	ranges := cfg.StageRanges
	if len(ranges) == 0 {
		var err error
		ranges, err = PartitionLayers(cfg.Shape.Layers, cfg.Stages)
		if err != nil {
			return nil, err
		}
	} else {
		if err := validateStageRanges(ranges, cfg.Shape.Layers, cfg.Stages); err != nil {
			return nil, err
		}
	}

	bubble, err := PPBubbleFraction(cfg.Stages, cfg.Microbatches)
	if err != nil {
		return nil, err
	}
	handoffBytes, err := PPHandoffBytes(cfg.Shape, cfg.StepRows)
	if err != nil {
		return nil, err
	}

	// Partition measured per-op times into first-stage, per-layer, and last-stage sums.
	var firstOpMS, layerOpMS, lastOpMS float64
	opNames := make([]string, 0, len(cfg.OpProfile.OpMS))
	for name := range cfg.OpProfile.OpMS {
		opNames = append(opNames, name)
	}
	sort.Strings(opNames)
	for _, name := range opNames {
		ms := cfg.OpProfile.OpMS[name]
		switch {
		case isFirstStageOp(name):
			firstOpMS += ms
		case isLastStageOp(name):
			lastOpMS += ms
		default:
			layerOpMS += ms
		}
	}
	totalOpMS := firstOpMS + layerOpMS + lastOpMS
	receiptSummary := cfg.OpProfile.Receipt.Summary()

	stageReports := make([]PPStageReport, cfg.Stages)
	var bottleneckMS float64
	for i, r := range ranges {
		hasEmbed := r.Lo == 0
		hasHead := r.Hi == cfg.Shape.Layers
		computeMS := layerOpMS * float64(r.Layers()) / float64(cfg.Shape.Layers)
		if hasEmbed {
			computeMS += firstOpMS
		}
		if hasHead {
			computeMS += lastOpMS
		}
		if computeMS > bottleneckMS {
			bottleneckMS = computeMS
		}
		kvPerTok, err := PPStageKVBytesPerToken(cfg.Shape, r.Layers())
		if err != nil {
			return nil, err
		}
		weightBytes, err := PPStageWeightBytes(cfg.Shape, r, cfg.Stages)
		if err != nil {
			return nil, err
		}
		stageReports[i] = PPStageReport{
			Stage:           i,
			Lo:              r.Lo,
			Hi:              r.Hi,
			Layers:          r.Layers(),
			HasEmbed:        hasEmbed,
			HasHead:         hasHead,
			ComputeMS:       computeMS,
			KVBytesPerToken: kvPerTok,
			KVBytes:         kvPerTok * int64(cfg.ContextTokens),
			WeightBytes:     weightBytes,
		}
	}

	report := &PPReport{
		Stages:            cfg.Stages,
		Microbatches:      cfg.Microbatches,
		StepRows:          cfg.StepRows,
		ContextTokens:     cfg.ContextTokens,
		BubbleFraction:    bubble,
		HandoffBytes:      handoffBytes,
		HandoffsPerMicro:  cfg.Stages - 1,
		TotalOpMS:         totalOpMS,
		BottleneckStageMS: bottleneckMS,
		Receipt:           cfg.OpProfile.Receipt,
		StageReports:      stageReports,
	}

	totalRow := PPRow{
		Metric:  "total_step_compute_ms",
		Stage:   -1,
		Value:   fmt.Sprintf("%.4f", totalOpMS),
		Unit:    "ms",
		Basis:   PPBasisMeasured,
		Receipt: receiptSummary,
	}
	splitRule := "layer-proportional split of captured op times"
	if cfg.OpProfile.Fitted {
		totalRow.Basis = PPBasisDerived
		totalRow.Rule = "pdcost fit"
		splitRule = "layer-proportional split of pdcost fit"
	}

	var rows []PPRow
	rows = append(rows,
		PPRow{
			Metric: "pipeline_bubble",
			Stage:  -1,
			Value:  fmt.Sprintf("%.6f", bubble),
			Unit:   "fraction",
			Basis:  PPBasisModel,
			Note:   fmt.Sprintf("(S-1)/(M+S-1) for S=%d M=%d", cfg.Stages, cfg.Microbatches),
		},
		PPRow{
			Metric: "handoff_bytes_per_boundary",
			Stage:  -1,
			Value:  fmt.Sprintf("%d", handoffBytes),
			Unit:   "bytes",
			Basis:  PPBasisModel,
			Note:   fmt.Sprintf("rows=%d * hidden=%d * %dB", cfg.StepRows, cfg.Shape.HiddenSize, cfg.Shape.activationBytes()),
		},
		PPRow{
			Metric: "handoffs_per_microbatch",
			Stage:  -1,
			Value:  fmt.Sprintf("%d", cfg.Stages-1),
			Unit:   "count",
			Basis:  PPBasisModel,
		},
		totalRow,
		PPRow{
			Metric:  "bottleneck_stage_compute_ms",
			Stage:   -1,
			Value:   fmt.Sprintf("%.4f", bottleneckMS),
			Unit:    "ms",
			Basis:   PPBasisDerived,
			Receipt: receiptSummary,
			Rule:    "max over stages of " + splitRule,
		},
	)

	if cfg.Link != nil {
		// BandwidthGBps in GB/s = 1e9 bytes/s = 1e6 bytes/ms.
		t := cfg.Link.LatencyMS + float64(handoffBytes)/(cfg.Link.BandwidthGBps*1e6)
		report.HandoffTimeMS = &t
		rows = append(rows, PPRow{
			Metric: "handoff_link_time_ms",
			Stage:  -1,
			Value:  fmt.Sprintf("%.4f", t),
			Unit:   "ms",
			Basis:  PPBasisUnverified,
			Note:   fmt.Sprintf("link=%s bw=%.2fGB/s lat=%.4fms (unmeasured on single GB10)", cfg.Link.Name, cfg.Link.BandwidthGBps, cfg.Link.LatencyMS),
		})
	} else {
		rows = append(rows, PPRow{
			Metric: "handoff_link_time_ms",
			Stage:  -1,
			Value:  "owed",
			Unit:   "ms",
			Basis:  PPBasisUnverified,
			Note:   "multi-GPU link bandwidth and latency unmeasured on single GB10",
		})
	}

	for _, sr := range stageReports {
		rows = append(rows,
			PPRow{
				Metric: "stage_layers",
				Stage:  sr.Stage,
				Value:  fmt.Sprintf("[%d,%d)", sr.Lo, sr.Hi),
				Unit:   fmt.Sprintf("%d layers", sr.Layers),
				Basis:  PPBasisModel,
			},
			PPRow{
				Metric:  "stage_compute_ms",
				Stage:   sr.Stage,
				Value:   fmt.Sprintf("%.4f", sr.ComputeMS),
				Unit:    "ms",
				Basis:   PPBasisDerived,
				Receipt: receiptSummary,
				Rule:    splitRule,
			},
			PPRow{
				Metric: "stage_kv_bytes_per_token",
				Stage:  sr.Stage,
				Value:  fmt.Sprintf("%d", sr.KVBytesPerToken),
				Unit:   "bytes/token",
				Basis:  PPBasisModel,
			},
			PPRow{
				Metric: "stage_kv_bytes",
				Stage:  sr.Stage,
				Value:  fmt.Sprintf("%d", sr.KVBytes),
				Unit:   "bytes",
				Basis:  PPBasisModel,
				Note:   fmt.Sprintf("context_tokens=%d", cfg.ContextTokens),
			},
			PPRow{
				Metric: "stage_weight_bytes",
				Stage:  sr.Stage,
				Value:  fmt.Sprintf("%d", sr.WeightBytes),
				Unit:   "bytes",
				Basis:  PPBasisModel,
				Note:   fmt.Sprintf("embed=%v head=%v", sr.HasEmbed, sr.HasHead),
			},
		)
	}

	report.Rows = rows
	return report, nil
}

func validateStageRanges(ranges []PPStageRange, layers, stages int) error {
	if len(ranges) != stages {
		return fmt.Errorf("pdsim: got %d stage ranges, want %d", len(ranges), stages)
	}
	if ranges[0].Lo != 0 {
		return fmt.Errorf("pdsim: stage 0 must start at layer 0, got %d", ranges[0].Lo)
	}
	for i, r := range ranges {
		if r.Lo >= r.Hi {
			return fmt.Errorf("pdsim: stage %d has empty or inverted range [%d,%d)", i, r.Lo, r.Hi)
		}
		if i > 0 && r.Lo != ranges[i-1].Hi {
			return fmt.Errorf("pdsim: stage %d starts at %d, expected contiguous %d", i, r.Lo, ranges[i-1].Hi)
		}
	}
	if ranges[len(ranges)-1].Hi != layers {
		return fmt.Errorf("pdsim: last stage ends at %d, want %d", ranges[len(ranges)-1].Hi, layers)
	}
	return nil
}

func isSplitComputeMetric(metric string) bool {
	return metric == "stage_compute_ms" || metric == "bottleneck_stage_compute_ms"
}

// FormatPPReport formats r as a markdown table in which every output row
// carries its basis tag ([measured], [derived], [model], or [unverified]).
// It rejects any row with a missing/invalid basis tag, a [measured] row
// lacking a receipt or applied to a layer-split compute row, or a [derived]
// row lacking an input receipt or derivation rule.
func FormatPPReport(r *PPReport) (string, error) {
	if r == nil {
		return "", fmt.Errorf("pdsim: nil pp report")
	}
	var b strings.Builder
	b.WriteString("| Stage | Metric | Value | Unit | Basis | Receipt / Rule / Note |\n")
	b.WriteString("|---|---|---:|---|---|---|\n")
	for _, row := range r.Rows {
		if !row.Basis.Valid() {
			return "", fmt.Errorf("pdsim: row %q has invalid basis tag %q", row.Metric, row.Basis)
		}
		if row.Basis == PPBasisMeasured {
			if strings.TrimSpace(row.Receipt) == "" {
				return "", fmt.Errorf("pdsim: measured row %q lacks provenance receipt", row.Metric)
			}
			if isSplitComputeMetric(row.Metric) {
				return "", fmt.Errorf("pdsim: split row %q cannot be tagged %s; must be %s with rule", row.Metric, PPBasisMeasured, PPBasisDerived)
			}
		}
		if row.Basis == PPBasisDerived {
			if strings.TrimSpace(row.Receipt) == "" {
				return "", fmt.Errorf("pdsim: derived row %q lacks input provenance receipt", row.Metric)
			}
			if strings.TrimSpace(row.Rule) == "" {
				return "", fmt.Errorf("pdsim: derived row %q lacks derivation rule", row.Metric)
			}
		}
		stage := "all"
		if row.Stage >= 0 {
			stage = fmt.Sprintf("s%d", row.Stage)
		}
		var parts []string
		if row.Receipt != "" {
			parts = append(parts, row.Receipt)
		}
		if row.Rule != "" {
			parts = append(parts, "rule="+row.Rule)
		}
		if row.Note != "" {
			parts = append(parts, row.Note)
		}
		detail := strings.Join(parts, "; ")
		fmt.Fprintf(&b, "| %s | %s | %s | %s | %s | %s |\n",
			stage, row.Metric, row.Value, row.Unit, row.Basis, detail)
	}
	return b.String(), nil
}
