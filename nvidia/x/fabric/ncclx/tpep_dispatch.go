package ncclx

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/ir/graph"
)

// TPEPMode selects between Tensor-Parallel row-sharded GEMM reduction and
// Expert-Parallel routed MoE dispatch/combine.
type TPEPMode int

const (
	// ModeTensorParallel shards K across TPDegree ranks and sums partial
	// M x N GEMM outputs via AllReduce (or fused NVSwitch multimem reduction).
	ModeTensorParallel TPEPMode = iota + 1

	// ModeExpertParallel partitions NumExperts across EPDegree ranks and
	// combines top-k routed expert outputs into the token output buffer.
	ModeExpertParallel
)

func (m TPEPMode) String() string {
	switch m {
	case ModeTensorParallel:
		return "TP"
	case ModeExpertParallel:
		return "EP"
	default:
		return fmt.Sprintf("TPEPMode(%d)", int(m))
	}
}

// TPEPPath identifies the selected collective execution path for a TP/EP plan.
type TPEPPath int

const (
	// PathMultimemFused uses NVSwitch multicast hardware reduction directly
	// from the UMMA epilogue and/or Tile IR multimem epilogue.
	PathMultimemFused TPEPPath = iota + 1

	// PathGINOneSided uses NCCL 2.31 one-sided GIN PutSignal/WaitSignal steps.
	PathGINOneSided

	// PathDeviceAllReduce uses P2P/LSA DeviceAllReduce with host fallback.
	PathDeviceAllReduce
)

func (p TPEPPath) String() string {
	switch p {
	case PathMultimemFused:
		return "multimem_fused"
	case PathGINOneSided:
		return "gin_onesided"
	case PathDeviceAllReduce:
		return "device_allreduce"
	default:
		return fmt.Sprintf("TPEPPath(%d)", int(p))
	}
}

// TPEPConfig configures [PlanTPEPDispatch].
type TPEPConfig struct {
	Mode       TPEPMode
	TPDegree   int // defaults to WorldSize for TP, 1 for EP
	EPDegree   int // defaults to WorldSize for EP, 1 for TP
	NumExperts int // required for EP; must be divisible by EPDegree
	M, N, K    int // global GEMM dimensions
	KAlign     int // per-rank K alignment (defaults to 128)
	NAlign     int // N alignment (defaults to 64)
	DataType   graph.DataType
	// Hardware capabilities reported by the fabric / communicator.
	MultimemSupported bool
	GINSupported      bool
	GINContexts       int // defaults to 1 when GINSupported
	Residual          bool
}

// TPEPPlan is a validated multi-GPU TP/EP dispatch plan pairing UMMA shard
// geometry with NCCL 2.31 requirements and collective descriptors.
type TPEPPlan struct {
	Config         TPEPConfig
	WorldSize      int
	Path           TPEPPath
	LocalK         int
	ExpertsPerRank int
	OutputElements int
	Requirements   Requirements
	Op             OperationDescriptor
	GINPlan        *GINPlan
}

// PlanTPEPDispatch validates the TP/EP sharding geometry against membership m
// and selects the collective transport path (NVSwitch multimem > GIN >
// DeviceAllReduce).
func PlanTPEPDispatch(m Membership, cfg TPEPConfig) (*TPEPPlan, error) {
	world := m.WorldSize()
	if world <= 0 {
		return nil, ErrInvalidWorldSize
	}
	if cfg.M <= 0 || cfg.N <= 0 || cfg.K <= 0 {
		return nil, fmt.Errorf("ncclx: tpep invalid GEMM shape M=%d N=%d K=%d", cfg.M, cfg.N, cfg.K)
	}
	if cfg.KAlign <= 0 {
		cfg.KAlign = 128
	}
	if cfg.NAlign <= 0 {
		cfg.NAlign = 64
	}
	if cfg.N%cfg.NAlign != 0 {
		return nil, fmt.Errorf("ncclx: tpep N=%d not divisible by NAlign=%d", cfg.N, cfg.NAlign)
	}
	if cfg.DataType == 0 {
		cfg.DataType = graph.Float32
	}

	var localK, expertsPerRank int
	switch cfg.Mode {
	case ModeTensorParallel:
		if cfg.TPDegree <= 0 {
			cfg.TPDegree = world
		}
		if cfg.EPDegree <= 0 {
			cfg.EPDegree = 1
		}
		if cfg.TPDegree*cfg.EPDegree != world {
			return nil, fmt.Errorf("ncclx: tpep TP=%d * EP=%d != world=%d", cfg.TPDegree, cfg.EPDegree, world)
		}
		if cfg.K%cfg.TPDegree != 0 {
			return nil, fmt.Errorf("ncclx: tpep K=%d not divisible by TP=%d", cfg.K, cfg.TPDegree)
		}
		localK = cfg.K / cfg.TPDegree
		if localK%cfg.KAlign != 0 {
			return nil, fmt.Errorf("ncclx: tpep local K=%d not divisible by KAlign=%d", localK, cfg.KAlign)
		}
	case ModeExpertParallel:
		if cfg.EPDegree <= 0 {
			cfg.EPDegree = world
		}
		if cfg.TPDegree <= 0 {
			cfg.TPDegree = 1
		}
		if cfg.TPDegree*cfg.EPDegree != world {
			return nil, fmt.Errorf("ncclx: tpep TP=%d * EP=%d != world=%d", cfg.TPDegree, cfg.EPDegree, world)
		}
		if cfg.NumExperts <= 0 || cfg.NumExperts%cfg.EPDegree != 0 {
			return nil, fmt.Errorf("ncclx: tpep NumExperts=%d not divisible by EP=%d", cfg.NumExperts, cfg.EPDegree)
		}
		expertsPerRank = cfg.NumExperts / cfg.EPDegree
		if cfg.K%cfg.TPDegree != 0 {
			return nil, fmt.Errorf("ncclx: tpep K=%d not divisible by TP=%d", cfg.K, cfg.TPDegree)
		}
		localK = cfg.K / cfg.TPDegree
		if localK%cfg.KAlign != 0 {
			return nil, fmt.Errorf("ncclx: tpep local K=%d not divisible by KAlign=%d", localK, cfg.KAlign)
		}
	default:
		return nil, fmt.Errorf("ncclx: unknown tpep mode %d", cfg.Mode)
	}

	outElems := cfg.M * cfg.N
	op := OperationDescriptor{
		Kind:      KindAllReduce,
		DataType:  cfg.DataType,
		Count:     outElems,
		Reduction: ReductionSum,
		Topology:  TopologyAny,
	}

	plan := &TPEPPlan{
		Config:         cfg,
		WorldSize:      world,
		LocalK:         localK,
		ExpertsPerRank: expertsPerRank,
		OutputElements: outElems,
	}

	switch {
	case cfg.MultimemSupported:
		plan.Path = PathMultimemFused
		op.Topology = TopologyNVSwitchMulticast
		plan.Requirements = Requirements{
			Multimem:    true,
			LsaBarriers: 1,
		}
	case cfg.GINSupported:
		plan.Path = PathGINOneSided
		op.Topology = TopologyRDMA
		contexts := cfg.GINContexts
		if contexts <= 0 {
			contexts = 1
		}
		ginPlan, err := PlanGINCollective(m, op, contexts)
		if err != nil {
			return nil, err
		}
		plan.GINPlan = ginPlan
		plan.Requirements = ginPlan.Requirements
	default:
		plan.Path = PathDeviceAllReduce
		op.Topology = TopologyAny
		plan.Requirements = Requirements{
			LsaBarriers: 1,
		}
	}

	if err := op.Validate(world); err != nil {
		return nil, err
	}
	plan.Op = op
	return plan, nil
}

// BuildCollectivePlan constructs a validated [Plan] bound to comm with the
// collective step for p.
func (p *TPEPPlan) BuildCollectivePlan(comm *Communicator, send, recv driver.DevicePtr) (*Plan, error) {
	if p == nil {
		return nil, errors.New("ncclx: nil tpep plan")
	}
	pl, err := NewPlan(comm, nil)
	if err != nil {
		return nil, err
	}
	stepName := fmt.Sprintf("tpep_%s_%s", p.Config.Mode, p.Path)
	if err := pl.AddCollectiveStep(stepName, p.Op, send, recv); err != nil {
		return nil, err
	}
	return pl, nil
}

// ReduceTPPartialsF32 sums equal-length float32 TP partial outputs across ranks
// in rank order, optionally adding residual once.
func ReduceTPPartialsF32(partials [][]float32, residual []float32) ([]float32, error) {
	if len(partials) == 0 {
		return nil, errors.New("ncclx: empty TP partials")
	}
	n := len(partials[0])
	for r, p := range partials {
		if len(p) != n {
			return nil, fmt.Errorf("ncclx: rank %d partial length %d != %d", r, len(p), n)
		}
	}
	if len(residual) > 0 {
		if len(residual) != n {
			return nil, fmt.Errorf("ncclx: residual length %d != %d", len(residual), n)
		}
		return AllReduceF32ResidualHost(residual, partials)
	}
	out := make([]float32, n)
	for i := range n {
		var s float32
		for _, p := range partials {
			s += p[i]
		}
		out[i] = s
	}
	return out, nil
}

// EPRoute maps a token index to a global expert index and scalar routing weight.
type EPRoute struct {
	Token  int
	Expert int
	Weight float32
}

// CombineEPPartialsF32 combines per-expert float32 GEMM outputs across EP ranks
// according to routes into a [m, n] row-major output slice. expertOutputs[e]
// holds the [m, n] output of global expert e.
func CombineEPPartialsF32(expertOutputs [][]float32, routes []EPRoute, m, n int) ([]float32, error) {
	if m <= 0 || n <= 0 {
		return nil, fmt.Errorf("ncclx: invalid EP combine shape m=%d n=%d", m, n)
	}
	out := make([]float32, m*n)
	for i, rt := range routes {
		if rt.Token < 0 || rt.Token >= m {
			return nil, fmt.Errorf("ncclx: route %d token %d out of [0, %d)", i, rt.Token, m)
		}
		if rt.Expert < 0 || rt.Expert >= len(expertOutputs) {
			return nil, fmt.Errorf("ncclx: route %d expert %d out of [0, %d)", i, rt.Expert, len(expertOutputs))
		}
		exp := expertOutputs[rt.Expert]
		if len(exp) != m*n {
			return nil, fmt.Errorf("ncclx: expert %d output length %d != %d", rt.Expert, len(exp), m*n)
		}
		base := rt.Token * n
		for col := range n {
			out[base+col] += rt.Weight * exp[base+col]
		}
	}
	return out, nil
}
