package afmoe

import (
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/nn/quant"
)

// AfmoeResidencyPlan says how much of an AFMoE model fits in one device's
// memory when only some routed experts per layer stay resident and the rest
// are paged in from host memory as they are routed.
type AfmoeResidencyPlan struct {
	TotalParameters          int64
	ActiveParametersPerToken int64
	QuantMethod              string
	KVContext                int
	ResidentExpertsPerLayer  int
	PagedExpertsPerLayer     int
	ResidentWeightBytes      int64
	PagedExpertBytes         int64
	KVCacheBytes             int64
	StagingBytes             int64 // one staging buffer per routed expert of a token
	ResidentBytes            int64 // resident weights + KV cache + staging
	CapacityBytes            int64
	FitsAllResident          bool // every weight and the KV cache fit
	FitsWithPaging           bool // ResidentBytes fit

	// DecodeTokPerSecCeiling is memoryGBps divided by the weight bytes one
	// decode token reads: the replicated weights plus top-k routed experts.
	// It is a bandwidth ceiling, not a measurement, and ignores KV reads.
	DecodeTokPerSecCeiling float64
}

// PlanAfmoeResidency plans cfg under quantMethod ("bfloat16", "fp8", "mxfp8"
// or "mxfp4") on a device with capacityBytes of memory and memoryGBps of
// bandwidth, for kvContext positions of BF16 KV cache on every layer and
// residentExperts routed experts per layer (all of them when zero).
//
// The KV estimate charges every layer for the full context, so it
// overcounts sliding-window layers.
func PlanAfmoeResidency(cfg *afmoeConfig, quantMethod string, kvContext, residentExperts int, capacityBytes int64, memoryGBps float64) (AfmoeResidencyPlan, error) {
	if cfg == nil {
		return AfmoeResidencyPlan{}, errors.New("afmoe residency: nil config")
	}
	if cfg.NumExperts <= 0 || kvContext <= 0 || capacityBytes <= 0 || memoryGBps <= 0 {
		return AfmoeResidencyPlan{}, fmt.Errorf("afmoe residency: invalid experts %d, context %d, capacity %d or bandwidth %g",
			cfg.NumExperts, kvContext, capacityBytes, memoryGBps)
	}
	if residentExperts == 0 {
		residentExperts = cfg.NumExperts
	}
	if residentExperts < 0 || residentExperts > cfg.NumExperts {
		return AfmoeResidencyPlan{}, fmt.Errorf("afmoe residency: %d resident experts of %d", residentExperts, cfg.NumExperts)
	}
	fp := EstimateAfmoeFootprint(cfg, quantMethod, 1)
	experts := int64(cfg.NumExperts)
	topK := int64(max(cfg.NumExpertsPerTok, 1))

	routed := fp.WeightTotalBytes - fp.ReplicatedBytes
	resident := routed * int64(residentExperts) / experts
	kvBytes := int64(cfg.NumHiddenLayers) * 2 * int64(kvContext) * int64(cfg.NumKeyValueHeads*cfg.HeadDim()) * 2
	var staging int64
	if residentExperts < cfg.NumExperts {
		staging = topK * AfmoeDefaultStagingBufBytes
	}
	p := AfmoeResidencyPlan{
		TotalParameters:          fp.TotalParameters,
		ActiveParametersPerToken: fp.ReplicatedParameters + fp.RoutedParameters*topK/experts,
		QuantMethod:              fp.QuantMethod,
		KVContext:                kvContext,
		ResidentExpertsPerLayer:  residentExperts,
		PagedExpertsPerLayer:     cfg.NumExperts - residentExperts,
		ResidentWeightBytes:      fp.ReplicatedBytes + resident,
		PagedExpertBytes:         routed - resident,
		KVCacheBytes:             kvBytes,
		StagingBytes:             staging,
		CapacityBytes:            capacityBytes,
	}
	p.ResidentBytes = p.ResidentWeightBytes + kvBytes + staging
	p.FitsAllResident = fp.WeightTotalBytes+kvBytes <= capacityBytes
	p.FitsWithPaging = p.ResidentBytes <= capacityBytes
	if perTok := fp.ReplicatedBytes + routed*topK/experts; perTok > 0 {
		p.DecodeTokPerSecCeiling = memoryGBps * 1e9 / float64(perTok)
	}
	return p, nil
}

// afmoeMXFP4Expert is one SwiGLU expert with its gate, up and down
// projections in OCP MXFP4 blocks ([mxfp4.PackOCPBlocks]): gate and up are
// [inter, hidden], down is [hidden, inter], all row-major.
type afmoeMXFP4Expert struct {
	Gate, Up, Down []byte
	Hidden, Inter  int
}

func quantizeAfmoeExpertMXFP4(e afmoeExpertFullF32) (afmoeMXFP4Expert, error) {
	n := e.Hidden * e.Inter
	if e.Hidden <= 0 || e.Inter <= 0 || e.Hidden%quant.DefaultGroupSize != 0 || e.Inter%quant.DefaultGroupSize != 0 {
		return afmoeMXFP4Expert{}, fmt.Errorf("afmoe mxfp4 expert: hidden %d and inter %d must be positive multiples of %d", e.Hidden, e.Inter, quant.DefaultGroupSize)
	}
	if len(e.GateProj) != n || len(e.UpProj) != n || len(e.DownProj) != n {
		return afmoeMXFP4Expert{}, fmt.Errorf("afmoe mxfp4 expert: projection lengths %d, %d, %d, want %d", len(e.GateProj), len(e.UpProj), len(e.DownProj), n)
	}
	q := afmoeMXFP4Expert{Hidden: e.Hidden, Inter: e.Inter}
	var err error
	if q.Gate, err = quant.PackOCPBlocks(e.GateProj); err != nil {
		return afmoeMXFP4Expert{}, fmt.Errorf("afmoe mxfp4 expert gate: %w", err)
	}
	if q.Up, err = quant.PackOCPBlocks(e.UpProj); err != nil {
		return afmoeMXFP4Expert{}, fmt.Errorf("afmoe mxfp4 expert up: %w", err)
	}
	if q.Down, err = quant.PackOCPBlocks(e.DownProj); err != nil {
		return afmoeMXFP4Expert{}, fmt.Errorf("afmoe mxfp4 expert down: %w", err)
	}
	return q, nil
}

// afmoeMXFP4Linear returns W x in BF16 for an [rows, cols] OCP MXFP4 matrix,
// rounding x, each dequantized weight and each sum to BF16 as the BF16
// expert reference does.
func afmoeMXFP4Linear(x []float32, w []byte, rows, cols int) ([]float32, error) {
	if len(x) != cols {
		return nil, fmt.Errorf("afmoe mxfp4 linear: input length %d, want %d", len(x), cols)
	}
	deq, err := quant.UnpackOCPBlocks(w, rows*cols)
	if err != nil {
		return nil, fmt.Errorf("afmoe mxfp4 linear: %w", err)
	}
	out := make([]float32, rows)
	for r := range rows {
		var sum float32
		for c, v := range deq[r*cols : (r+1)*cols] {
			sum += afmoeRoundBF16(v) * afmoeRoundBF16(x[c])
		}
		out[r] = afmoeRoundBF16(sum)
	}
	return out, nil
}

func (e afmoeMXFP4Expert) forward(x []float32) ([]float32, error) {
	gate, err := afmoeMXFP4Linear(x, e.Gate, e.Inter, e.Hidden)
	if err != nil {
		return nil, fmt.Errorf("gate: %w", err)
	}
	up, err := afmoeMXFP4Linear(x, e.Up, e.Inter, e.Hidden)
	if err != nil {
		return nil, fmt.Errorf("up: %w", err)
	}
	act := make([]float32, e.Inter)
	for i, g := range gate {
		silu := afmoeRoundBF16(g / float32(1+math.Exp(-float64(g))))
		act[i] = afmoeRoundBF16(silu * up[i])
	}
	down, err := afmoeMXFP4Linear(act, e.Down, e.Hidden, e.Inter)
	if err != nil {
		return nil, fmt.Errorf("down: %w", err)
	}
	return down, nil
}

// afmoeMXFP4MoE is a host reference for one AFMoE MoE layer whose shared
// and routed experts are stored in OCP MXFP4. The router stays BF16.
type afmoeMXFP4MoE struct {
	Hidden     int
	TopK       int
	RouteNorm  bool
	RouteEps   float32
	RouteScale float32
	RouterGate []float32 // [len(Experts), Hidden]
	ExpertBias []float32 // len(Experts), or nil
	Shared     afmoeMXFP4Expert
	Experts    []afmoeMXFP4Expert
}

// forward routes x to TopK experts and returns the combined output and the
// selected expert IDs.
func (m *afmoeMXFP4MoE) forward(x []float32) ([]float32, []int, error) {
	h, n := m.Hidden, len(m.Experts)
	if h <= 0 || len(x) != h {
		return nil, nil, fmt.Errorf("afmoe mxfp4 moe: input length %d, hidden %d", len(x), h)
	}
	if n == 0 || len(m.RouterGate) != n*h || (m.ExpertBias != nil && len(m.ExpertBias) != n) {
		return nil, nil, fmt.Errorf("afmoe mxfp4 moe: %d experts with router length %d and bias length %d", n, len(m.RouterGate), len(m.ExpertBias))
	}
	xb := make([]float32, h)
	for i, v := range x {
		if !afmoeFinite(v) {
			return nil, nil, fmt.Errorf("afmoe mxfp4 moe: non-finite input at %d", i)
		}
		xb[i] = afmoeRoundBF16(v)
	}
	logits := make([]float32, n)
	for e := range n {
		var sum float32
		for c, w := range m.RouterGate[e*h : (e+1)*h] {
			sum += afmoeRoundBF16(w) * xb[c]
		}
		logits[e] = afmoeRoundBF16(sum)
	}
	ids, weights, err := afmoeRoute(logits, m.ExpertBias, m.TopK, m.RouteNorm, m.RouteEps, m.RouteScale)
	if err != nil {
		return nil, nil, fmt.Errorf("afmoe mxfp4 moe: %w", err)
	}
	shared, err := m.Shared.forward(xb)
	if err != nil {
		return nil, nil, fmt.Errorf("afmoe mxfp4 moe shared expert: %w", err)
	}
	outs := make([][]float32, len(ids))
	for i, id := range ids {
		if outs[i], err = m.Experts[id].forward(xb); err != nil {
			return nil, nil, fmt.Errorf("afmoe mxfp4 moe expert %d: %w", id, err)
		}
	}
	weighted, err := afmoeWeightedExperts(outs, weights)
	if err != nil {
		return nil, nil, fmt.Errorf("afmoe mxfp4 moe: %w", err)
	}
	out, err := afmoeCombineExperts(shared, weighted, ids, false)
	if err != nil {
		return nil, nil, fmt.Errorf("afmoe mxfp4 moe: %w", err)
	}
	return out, ids, nil
}
