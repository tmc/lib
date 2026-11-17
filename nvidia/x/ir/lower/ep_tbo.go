package lower

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/nn/moe"
)

// TBOWarpgroupRole aliases [moe.TBOWarpgroupRole] for expert-parallel TBO plans.
type TBOWarpgroupRole = moe.TBOWarpgroupRole

const (
	WarpgroupRoleCompute        = moe.WarpgroupRoleCompute
	WarpgroupRoleFabricDispatch = moe.WarpgroupRoleFabricDispatch
	WarpgroupRoleFabricCombine  = moe.WarpgroupRoleFabricCombine
	WarpgroupRoleC2CDoorbell    = moe.WarpgroupRoleC2CDoorbell
)

// PartitionTBOCTAs partitions totalCTAs across Compute, FabricDispatch, and
// FabricCombine warpgroup CTAs.
func PartitionTBOCTAs(totalCTAs int, computeUs, dispatchUs, combineUs float64, enableC2C bool) (computeCTAs, dispatchCTAs, combineCTAs int) {
	return moe.PartitionTBOCTAs(totalCTAs, computeUs, dispatchUs, combineUs, enableC2C)
}

// TBOMegakernelSpec configures a Two-Batch Overlap (TBO) persistent MoE
// megakernel for an expert-parallel MoE layer.
type TBOMegakernelSpec struct {
	EPConfig
	Name               string  // C identifier prefix (defaults to "tbo_moe")
	TotalCTAs          int     // persistent grid size per rank (defaults to 148)
	ThreadsPerCTA      int     // threads per CTA, multiple of 128 (defaults to 256)
	Microbatches       int     // number of double-buffered microbatches >= 2 (defaults to 2)
	ComputeUs          float64 // per-microbatch expert+shared GEMM time in microseconds
	DispatchUs         float64 // per-microbatch route+layout+dispatch time in microseconds
	CombineUs          float64 // per-microbatch combine time in microseconds
	EnableC2CDoorbell  bool    // enable Grace/Vera C2C cold-expert doorbell signaling
	ColdTokenCrossover int     // max routed tokens (1..ColdTokenCrossover) triggering C2C doorbell (defaults to 8)
	DoorbellTimeoutNs  uint64  // .sys doorbell completion timeout in nanoseconds (defaults to 2_000_000_000)
}

// TBOMegakernelPlan is a compiled Two-Batch Overlap (TBO) persistent MoE
// megakernel plan.
type TBOMegakernelPlan struct {
	Spec                TBOMegakernelSpec
	Name                string
	BasePlan            *EPPlan
	TotalCTAs           int
	ThreadsPerCTA       int
	Microbatches        int
	ComputeCTAs         int
	DispatchCTAs        int
	CombineCTAs         int
	C2CDoorbellCTAs     int
	ColdTokenCrossover  int
	RoleAssignments     []TBOWarpgroupRole
	SequentialLatencyUs float64
	OverlappedLatencyUs float64
	TBOSpeedup          float64
	Source              string
}

// RoleForCTA returns the TBOWarpgroupRole assigned to blockIdx.x in [0, TotalCTAs).
func (p *TBOMegakernelPlan) RoleForCTA(blockIdx int) TBOWarpgroupRole {
	if p == nil || blockIdx < 0 || blockIdx >= len(p.RoleAssignments) {
		return WarpgroupRoleCompute
	}
	return p.RoleAssignments[blockIdx]
}

// WorkspaceBytes returns the device workspace bytes required to execute two
// double-buffered microbatch slots plus system-scope TBO synchronization flags
// and the Grace/Vera C2C doorbell descriptor.
func (p *TBOMegakernelPlan) WorkspaceBytes() int {
	if p == nil || p.BasePlan == nil {
		return 0
	}
	return 2*p.BasePlan.WorkspaceBytes() + 4096
}

// Reference evaluates each microbatch in batches through the underlying
// expert-parallel CPU reference and returns the BF16-rounded outputs per
// microbatch.
func (p *TBOMegakernelPlan) Reference(batches []map[string]Value) ([][]float32, error) {
	if p == nil || p.BasePlan == nil {
		return nil, fmt.Errorf("expertparallel: nil TBO megakernel plan")
	}
	if len(batches) < 2 {
		return nil, fmt.Errorf("expertparallel: TBO reference requires at least 2 microbatches, got %d", len(batches))
	}
	outs := make([][]float32, len(batches))
	for i, env := range batches {
		out, err := p.BasePlan.Reference(env)
		if err != nil {
			return nil, fmt.Errorf("expertparallel: TBO microbatch %d: %w", i, err)
		}
		outs[i] = out
	}
	return outs, nil
}

// BuildTBOMegakernel validates spec, compiles the underlying NVFP4 Expert and
// Shared stage plans, partitions CTAs across Compute, FabricDispatch,
// FabricCombine, and optional C2CDoorbell warpgroup roles, and emits the
// unified persistent CUDA C++ megakernel in [TBOMegakernelPlan.Source].
func BuildTBOMegakernel(spec TBOMegakernelSpec) (*TBOMegakernelPlan, error) {
	if spec.Name == "" {
		spec.Name = "tbo_moe"
	}
	if !epCIdent(spec.Name) {
		return nil, fmt.Errorf("expertparallel: bad TBO megakernel name %q", spec.Name)
	}
	if spec.TotalCTAs == 0 {
		spec.TotalCTAs = 148
	}
	if spec.TotalCTAs < 3 {
		return nil, fmt.Errorf("expertparallel: totalCTAs %d must be >= 3", spec.TotalCTAs)
	}
	if spec.ThreadsPerCTA == 0 {
		spec.ThreadsPerCTA = 256
	}
	if spec.ThreadsPerCTA < 128 || spec.ThreadsPerCTA > 1024 || spec.ThreadsPerCTA%128 != 0 {
		return nil, fmt.Errorf("expertparallel: threadsPerCTA %d must be a multiple of 128 in 128..1024", spec.ThreadsPerCTA)
	}
	if spec.Microbatches == 0 {
		spec.Microbatches = 2
	}
	if spec.Microbatches < 2 {
		return nil, fmt.Errorf("expertparallel: microbatches %d must be >= 2", spec.Microbatches)
	}
	if spec.ColdTokenCrossover < 0 {
		return nil, fmt.Errorf("expertparallel: coldTokenCrossover %d must be >= 0", spec.ColdTokenCrossover)
	}
	if spec.EnableC2CDoorbell && spec.ColdTokenCrossover == 0 {
		spec.ColdTokenCrossover = 8
	}
	if spec.DoorbellTimeoutNs == 0 {
		spec.DoorbellTimeoutNs = 2_000_000_000
	}

	basePlan, err := NewEPPlan(spec.EPConfig, spec.Name)
	if err != nil {
		return nil, err
	}

	routesPerRank := float64(spec.TokensPerRank() * spec.TopK)
	if spec.ComputeUs <= 0 {
		flops := 6.0 * routesPerRank * float64(spec.Hidden*spec.Inter)
		if spec.SharedInter > 0 {
			flops += 6.0 * float64(spec.TokensPerRank()*spec.Hidden*spec.SharedInter)
		}
		spec.ComputeUs = math.Max(12.0, flops/2.25e9)
	}
	if spec.DispatchUs <= 0 {
		bytes := routesPerRank * float64(spec.Hidden*2+16)
		spec.DispatchUs = math.Max(4.0, bytes/(900.0*1e3))
	}
	if spec.CombineUs <= 0 {
		bytes := routesPerRank * float64(spec.Hidden*2)
		spec.CombineUs = math.Max(4.0, bytes/(900.0*1e3))
	}

	computeCTAs, dispatchCTAs, combineCTAs := PartitionTBOCTAs(
		spec.TotalCTAs, spec.ComputeUs, spec.DispatchUs, spec.CombineUs, spec.EnableC2CDoorbell,
	)

	roles := make([]TBOWarpgroupRole, spec.TotalCTAs)
	for i := 0; i < computeCTAs; i++ {
		roles[i] = WarpgroupRoleCompute
	}
	for i := computeCTAs; i < computeCTAs+dispatchCTAs; i++ {
		roles[i] = WarpgroupRoleFabricDispatch
	}
	c2cCTAs := 0
	if spec.EnableC2CDoorbell && dispatchCTAs >= 1 {
		c2cCTAs = 1
		roles[computeCTAs+dispatchCTAs-1] = WarpgroupRoleC2CDoorbell
	}
	for i := computeCTAs + dispatchCTAs; i < spec.TotalCTAs; i++ {
		roles[i] = WarpgroupRoleFabricCombine
	}

	singleBatchUs := spec.DispatchUs + spec.ComputeUs + spec.CombineUs
	seqUs := float64(spec.Microbatches) * singleBatchUs
	overlappedUs := spec.DispatchUs +
		math.Max(spec.ComputeUs, spec.DispatchUs) +
		float64(spec.Microbatches-2)*math.Max(spec.ComputeUs, math.Max(spec.DispatchUs, spec.CombineUs)) +
		math.Max(spec.ComputeUs, spec.CombineUs) +
		spec.CombineUs
	speedup := 1.0
	if overlappedUs > 0 {
		speedup = seqUs / overlappedUs
	}

	plan := &TBOMegakernelPlan{
		Spec:                spec,
		Name:                spec.Name,
		BasePlan:            basePlan,
		TotalCTAs:           spec.TotalCTAs,
		ThreadsPerCTA:       spec.ThreadsPerCTA,
		Microbatches:        spec.Microbatches,
		ComputeCTAs:         computeCTAs,
		DispatchCTAs:        dispatchCTAs,
		CombineCTAs:         combineCTAs,
		C2CDoorbellCTAs:     c2cCTAs,
		ColdTokenCrossover:  spec.ColdTokenCrossover,
		RoleAssignments:     roles,
		SequentialLatencyUs: seqUs,
		OverlappedLatencyUs: overlappedUs,
		TBOSpeedup:          speedup,
	}

	src, err := plan.emitSource()
	if err != nil {
		return nil, err
	}
	plan.Source = src
	return plan, nil
}

func (p *TBOMegakernelPlan) emitSource() (string, error) {
	baseSrc, err := p.BasePlan.Source()
	if err != nil {
		return "", err
	}
	return moe.EmitTBOMegakernelCUDA(
		baseSrc, p.Name,
		p.TotalCTAs, p.ComputeCTAs, p.DispatchCTAs, p.CombineCTAs, p.C2CDoorbellCTAs, p.ThreadsPerCTA,
		p.Spec.Ranks, p.Spec.TokensPerRank(), p.Spec.TopK, p.Spec.LocalExperts(), p.Spec.Experts, p.Spec.Capacity(), p.Spec.Hidden,
		p.Spec.EnableC2CDoorbell,
		p.Spec.ColdTokenCrossover,
		p.Spec.DoorbellTimeoutNs,
	), nil
}
