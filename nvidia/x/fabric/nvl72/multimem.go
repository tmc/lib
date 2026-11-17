package nvl72

import (
	"fmt"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// ReduceOp identifies the elementwise collective reduction operation.
type ReduceOp string

const (
	// OpAdd computes the elementwise sum across all ranks in the clique.
	OpAdd ReduceOp = "add"
	// OpMin computes the elementwise minimum across all ranks in the clique.
	OpMin ReduceOp = "min"
	// OpMax computes the elementwise maximum across all ranks in the clique.
	OpMax ReduceOp = "max"
)

// Precision identifies the vector element precision for device-initiated
// reductions.
type Precision string

const (
	// PrecFP32 selects 128-bit 4-element FP32 vector reductions (.v4.f32).
	PrecFP32 Precision = "f32"
	// PrecBF16x2 selects 128-bit packed BF16x2 vector reductions (.v4.bf16x2).
	PrecBF16x2 Precision = "bf16x2"
)

// Topology describes the physical interconnect topology connecting ranks.
type MultimemTopology string

const (
	// TopoNVSwitchMulticast indicates an NVSwitch fabric supporting hardware
	// multicast virtual address aliasing (multimem.ld_reduce / multimem.st).
	TopoNVSwitchMulticast MultimemTopology = "nvswitch_multicast"
	// TopoP2PDirect indicates peer-to-peer direct global memory access without
	// hardware NVSwitch multicast.
	TopoP2PDirect MultimemTopology = "p2p_direct"
	// TopoSingleSocket indicates a single-socket or non-multicast target (such as
	// single-socket GB10 sm_121a) with no NVSwitch fabric.
	TopoSingleSocket MultimemTopology = "single_socket"
)

// ThroughputState reports whether collective device throughput has been
// measured on physical multi-rank hardware.
type ThroughputState string

const (
	// StateUnmeasured indicates that the plan has not been executed on a
	// physical multi-rank clique.
	StateUnmeasured ThroughputState = "unmeasured"
	// StateMeasured indicates that throughput was measured on hardware.
	StateMeasured ThroughputState = "measured"
)

// PlanConfig configures a device-initiated multi-GPU reduction plan.
type MultimemPlanConfig struct {
	// WorldSize is the number of participating ranks in the reduction clique.
	// Must be in [2, 64].
	WorldSize int

	// Rank is the local rank index within [0, WorldSize-1].
	Rank int

	// Bytes is the reduction buffer size in bytes. Must be > 0 and a multiple of
	// 16 for 128-bit vector alignment.
	Bytes int

	// Op is the reduction operator (OpAdd, OpMin, or OpMax). Defaults to OpAdd
	// when empty.
	Op ReduceOp

	// Prec is the reduction vector precision (PrecFP32 or PrecBF16x2). Defaults
	// to PrecFP32 when empty.
	Prec Precision

	// Topology is the interconnect topology across ranks.
	Topology MultimemTopology

	// TargetArch is the target SM architecture ("sm_90a", "sm_100a", or
	// "sm_121a").
	TargetArch string

	// AllowP2PFallback permits lowering to a peer-mapped direct global load-reduce
	// loop when Topology is TopoP2PDirect and hardware NVSwitch multicast is
	// unavailable.
	AllowP2PFallback bool
}

// Plan represents a validated device-initiated collective reduction lowering
// for a persistent CUDA megakernel.
type MultimemPlan struct {
	cfg                  MultimemPlanConfig
	usesHardwareMultimem bool
	ldReduceInst         string
	redInst              string
	stInst               string
	throughputState      ThroughputState
}

// NewPlan validates cfg and constructs a device-initiated reduction [MultimemPlan].
//
// Targets with NVSwitch fabric support ("sm_90a", "sm_100a") and
// [TopoNVSwitchMulticast] lower to one-instruction
// multimem.ld_reduce.relaxed.sys.global.<op>.v4.<prec> and
// multimem.st.relaxed.sys.global.v4.f32 instructions.
//
// Targets without NVSwitch fabric multicast (such as [TopoSingleSocket] or
// "sm_121a" with [TopoNVSwitchMulticast]) refuse hardware multimem instructions
// with [cudaerrors.ErrUnsupported] unless AllowP2PFallback is true and
// Topology is [TopoP2PDirect].
func NewMultimemPlan(cfg MultimemPlanConfig) (*MultimemPlan, error) {
	if cfg.Op == "" {
		cfg.Op = OpAdd
	}
	if cfg.Prec == "" {
		cfg.Prec = PrecFP32
	}

	if cfg.WorldSize < 2 || cfg.WorldSize > 64 {
		return nil, fmt.Errorf("cudamultimem: world size %d must be in [2, 64]", cfg.WorldSize)
	}
	if cfg.Rank < 0 || cfg.Rank >= cfg.WorldSize {
		return nil, fmt.Errorf("cudamultimem: rank %d out of range [0, %d)", cfg.Rank, cfg.WorldSize)
	}
	if cfg.Bytes <= 0 || cfg.Bytes%16 != 0 {
		return nil, fmt.Errorf("cudamultimem: bytes %d must be > 0 and a multiple of 16", cfg.Bytes)
	}

	switch cfg.Op {
	case OpAdd, OpMin, OpMax:
	default:
		return nil, fmt.Errorf("cudamultimem: unsupported reduce op %q: %w", cfg.Op, cuda.ErrUnsupported)
	}

	switch cfg.Prec {
	case PrecFP32, PrecBF16x2:
	default:
		return nil, fmt.Errorf("cudamultimem: unsupported precision %q: %w", cfg.Prec, cuda.ErrUnsupported)
	}

	switch cfg.TargetArch {
	case "sm_90a", "sm_100a", "sm_121a":
	default:
		return nil, fmt.Errorf("cudamultimem: unsupported target arch %q: %w", cfg.TargetArch, cuda.ErrUnsupported)
	}

	switch cfg.Topology {
	case TopoSingleSocket:
		return nil, fmt.Errorf("cudamultimem: topology %q on %s has no NVSwitch multicast fabric: %w",
			cfg.Topology, cfg.TargetArch, cuda.ErrUnsupported)

	case TopoNVSwitchMulticast:
		if cfg.TargetArch == "sm_121a" {
			return nil, fmt.Errorf("cudamultimem: hardware multimem multicast on single-socket %s: %w",
				cfg.TargetArch, cuda.ErrUnsupported)
		}
		ldInst := fmt.Sprintf("multimem.ld_reduce.relaxed.sys.global.%s.v4.%s", cfg.Op, cfg.Prec)
		redInst := fmt.Sprintf("multimem.red.relaxed.sys.global.%s.v4.%s", cfg.Op, cfg.Prec)
		stInst := "multimem.st.relaxed.sys.global.v4.f32"
		return &MultimemPlan{
			cfg:                  cfg,
			usesHardwareMultimem: true,
			ldReduceInst:         ldInst,
			redInst:              redInst,
			stInst:               stInst,
			throughputState:      StateUnmeasured,
		}, nil

	case TopoP2PDirect:
		if !cfg.AllowP2PFallback {
			return nil, fmt.Errorf("cudamultimem: topology %q on %s requires AllowP2PFallback: %w",
				cfg.Topology, cfg.TargetArch, cuda.ErrUnsupported)
		}
		return &MultimemPlan{
			cfg:                  cfg,
			usesHardwareMultimem: false,
			throughputState:      StateUnmeasured,
		}, nil

	default:
		return nil, fmt.Errorf("cudamultimem: unknown topology %q: %w", cfg.Topology, cuda.ErrUnsupported)
	}
}

// Config returns the validated [MultimemPlanConfig] used to construct p.
func (p *MultimemPlan) Config() MultimemPlanConfig {
	if p == nil {
		return MultimemPlanConfig{}
	}
	return p.cfg
}

// UsesHardwareMultimem reports whether p lowers reductions to hardware
// NVSwitch multicast PTX instructions (multimem.ld_reduce and multimem.st)
// rather than a peer-mapped direct load-reduce loop.
func (p *MultimemPlan) UsesHardwareMultimem() bool {
	if p == nil {
		return false
	}
	return p.usesHardwareMultimem
}

// Vectors returns the number of 128-bit (16-byte) vectors in the reduction
// payload.
func (p *MultimemPlan) Vectors() int {
	if p == nil {
		return 0
	}
	return p.cfg.Bytes / 16
}

// LDReduceInstruction returns the PTX multimem.ld_reduce instruction mnemonic
// when p uses hardware NVSwitch multicast, or the empty string when p uses a
// P2P direct fallback.
func (p *MultimemPlan) LDReduceInstruction() string {
	if p == nil {
		return ""
	}
	return p.ldReduceInst
}

// RedInstruction returns the PTX multimem.red instruction mnemonic when p uses
// hardware NVSwitch multicast, or the empty string when p uses a P2P direct
// fallback.
func (p *MultimemPlan) RedInstruction() string {
	if p == nil {
		return ""
	}
	return p.redInst
}

// StoreInstruction returns the PTX multimem.st instruction mnemonic when p
// uses hardware NVSwitch multicast, or the empty string when p uses a P2P
// direct fallback.
func (p *MultimemPlan) StoreInstruction() string {
	if p == nil {
		return ""
	}
	return p.stInst
}

// ThroughputState returns the measurement state of the plan's collective
// throughput ([StateUnmeasured] until observed on a physical multi-rank
// clique).
func (p *MultimemPlan) ThroughputState() ThroughputState {
	if p == nil || p.throughputState == "" {
		return StateUnmeasured
	}
	return p.throughputState
}

// VerifyHardwareClique checks whether symmetric multicast virtual address
// aliasing and fabric admission have been verified on physical multi-rank
// hardware. Because host-side plan construction establishes PTX syntax and
// alignment contracts only, it wraps [cudaerrors.ErrHardwarePending].
func (p *MultimemPlan) VerifyHardwareClique() error {
	if p == nil {
		return fmt.Errorf("cudamultimem: verify clique on nil plan: %w", cuda.ErrHardwarePending)
	}
	return fmt.Errorf("cudamultimem: verify clique on %s: %w", p.cfg.TargetArch, cuda.ErrHardwarePending)
}

// SimulateAllReduce executes a deterministic host-side reference reduction
// across WorldSize rank input slices using the plan's configured [ReduceOp].
func (p *MultimemPlan) SimulateAllReduce(rankInputs [][]float32) ([]float32, error) {
	if p == nil {
		return nil, fmt.Errorf("cudamultimem: simulate all-reduce on nil plan")
	}
	if len(rankInputs) != p.cfg.WorldSize {
		return nil, fmt.Errorf("cudamultimem: simulate all-reduce got %d ranks, want %d", len(rankInputs), p.cfg.WorldSize)
	}
	elems := len(rankInputs[0])
	if elems == 0 {
		return nil, fmt.Errorf("cudamultimem: simulate all-reduce rank input slice must not be empty")
	}
	for r, in := range rankInputs {
		if len(in) != elems {
			return nil, fmt.Errorf("cudamultimem: simulate all-reduce rank %d length %d != rank 0 length %d", r, len(in), elems)
		}
		for i, v := range in {
			if math.IsNaN(float64(v)) {
				return nil, fmt.Errorf("cudamultimem: simulate all-reduce rank %d element %d is NaN", r, i)
			}
		}
	}

	out := make([]float32, elems)
	copy(out, rankInputs[0])

	for r := 1; r < p.cfg.WorldSize; r++ {
		in := rankInputs[r]
		switch p.cfg.Op {
		case OpAdd:
			for i := 0; i < elems; i++ {
				out[i] += in[i]
			}
		case OpMin:
			for i := 0; i < elems; i++ {
				if in[i] < out[i] {
					out[i] = in[i]
				}
			}
		case OpMax:
			for i := 0; i < elems; i++ {
				if in[i] > out[i] {
					out[i] = in[i]
				}
			}
		default:
			return nil, fmt.Errorf("cudamultimem: unsupported reduce op %q: %w", p.cfg.Op, cuda.ErrUnsupported)
		}
	}
	return out, nil
}

// EmitCUDA generates a standalone, NVRTC-clean CUDA C++ __device__ function
// named funcName implementing the planned device-initiated all-reduce.
//
// When [MultimemPlan.UsesHardwareMultimem] is true, the emitted function lowers each
// 16-byte vector to inline PTX using multimem.ld_reduce.relaxed.sys.global and
// multimem.st.relaxed.sys.global. When using the P2P direct fallback, the
// emitted function executes an unrolled peer-pointer direct load-reduce loop.
func (p *MultimemPlan) EmitCUDA(funcName string) (string, error) {
	if p == nil {
		return "", fmt.Errorf("cudamultimem: emit CUDA on nil plan")
	}
	funcName = strings.TrimSpace(funcName)
	if !isValidCIdent(funcName) {
		return "", fmt.Errorf("cudamultimem: invalid CUDA function name %q", funcName)
	}

	vectors := p.Vectors()
	var b strings.Builder

	fmt.Fprintf(&b, "// Target: %s | Topology: %s | WorldSize: %d | Rank: %d | Bytes: %d (%d vectors) | Op: %s | Prec: %s\n",
		p.cfg.TargetArch,
		p.cfg.Topology,
		p.cfg.WorldSize,
		p.cfg.Rank,
		p.cfg.Bytes,
		vectors,
		p.cfg.Op,
		p.cfg.Prec,
	)

	if p.usesHardwareMultimem {
		fmt.Fprintf(&b, "__device__ __forceinline__ void %s(\n", funcName)
		fmt.Fprintf(&b, "    float4* __restrict__ mc_sym_ptr,\n")
		fmt.Fprintf(&b, "    int num_vectors) {\n")
		fmt.Fprintf(&b, "  constexpr int kWorldSize = %d;\n", p.cfg.WorldSize)
		fmt.Fprintf(&b, "  constexpr int kDefaultVectors = %d;\n", vectors)
		fmt.Fprintf(&b, "  (void)kWorldSize;\n")
		fmt.Fprintf(&b, "  const int limit = (num_vectors > 0) ? num_vectors : kDefaultVectors;\n")
		fmt.Fprintf(&b, "  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n")
		fmt.Fprintf(&b, "  const int stride = static_cast<int>(gridDim.x * blockDim.x);\n")
		fmt.Fprintf(&b, "  for (int v = tid; v < limit; v += stride) {\n")
		fmt.Fprintf(&b, "    float4* addr = mc_sym_ptr + v;\n")
		if p.cfg.Prec == PrecBF16x2 {
			fmt.Fprintf(&b, "    unsigned int r0, r1, r2, r3;\n")
			fmt.Fprintf(&b, "    asm volatile(\n")
			fmt.Fprintf(&b, "        \"%s {%%0, %%1, %%2, %%3}, [%%4];\\n\"\n", p.ldReduceInst)
			fmt.Fprintf(&b, "        : \"=r\"(r0), \"=r\"(r1), \"=r\"(r2), \"=r\"(r3)\n")
			fmt.Fprintf(&b, "        : \"l\"(addr)\n")
			fmt.Fprintf(&b, "        : \"memory\");\n")
			fmt.Fprintf(&b, "    asm volatile(\n")
			fmt.Fprintf(&b, "        \"%s [%%0], {%%1, %%2, %%3, %%4};\\n\"\n", p.stInst)
			fmt.Fprintf(&b, "        :\n")
			fmt.Fprintf(&b, "        : \"l\"(addr), \"f\"(__uint_as_float(r0)), \"f\"(__uint_as_float(r1)), \"f\"(__uint_as_float(r2)), \"f\"(__uint_as_float(r3))\n")
			fmt.Fprintf(&b, "        : \"memory\");\n")
		} else {
			fmt.Fprintf(&b, "    float x, y, z, w;\n")
			fmt.Fprintf(&b, "    asm volatile(\n")
			fmt.Fprintf(&b, "        \"%s {%%0, %%1, %%2, %%3}, [%%4];\\n\"\n", p.ldReduceInst)
			fmt.Fprintf(&b, "        : \"=f\"(x), \"=f\"(y), \"=f\"(z), \"=f\"(w)\n")
			fmt.Fprintf(&b, "        : \"l\"(addr)\n")
			fmt.Fprintf(&b, "        : \"memory\");\n")
			fmt.Fprintf(&b, "    asm volatile(\n")
			fmt.Fprintf(&b, "        \"%s [%%0], {%%1, %%2, %%3, %%4};\\n\"\n", p.stInst)
			fmt.Fprintf(&b, "        :\n")
			fmt.Fprintf(&b, "        : \"l\"(addr), \"f\"(x), \"f\"(y), \"f\"(z), \"f\"(w)\n")
			fmt.Fprintf(&b, "        : \"memory\");\n")
		}
		fmt.Fprintf(&b, "  }\n")
		fmt.Fprintf(&b, "}\n")
		return b.String(), nil
	}

	// P2P direct load-reduce fallback loop.
	fmt.Fprintf(&b, "__device__ __forceinline__ void %s(\n", funcName)
	fmt.Fprintf(&b, "    float4* __restrict__ dst_out,\n")
	fmt.Fprintf(&b, "    const float4* const* __restrict__ peer_ptrs,\n")
	fmt.Fprintf(&b, "    int num_vectors) {\n")
	fmt.Fprintf(&b, "  constexpr int kWorldSize = %d;\n", p.cfg.WorldSize)
	fmt.Fprintf(&b, "  constexpr int kDefaultVectors = %d;\n", vectors)
	fmt.Fprintf(&b, "  const int limit = (num_vectors > 0) ? num_vectors : kDefaultVectors;\n")
	fmt.Fprintf(&b, "  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n")
	fmt.Fprintf(&b, "  const int stride = static_cast<int>(gridDim.x * blockDim.x);\n")
	fmt.Fprintf(&b, "  for (int v = tid; v < limit; v += stride) {\n")
	fmt.Fprintf(&b, "    float4 acc = peer_ptrs[0][v];\n")
	fmt.Fprintf(&b, "    #pragma unroll\n")
	fmt.Fprintf(&b, "    for (int r = 1; r < kWorldSize; ++r) {\n")
	fmt.Fprintf(&b, "      float4 val = peer_ptrs[r][v];\n")
	switch p.cfg.Op {
	case OpAdd:
		fmt.Fprintf(&b, "      acc.x += val.x;\n")
		fmt.Fprintf(&b, "      acc.y += val.y;\n")
		fmt.Fprintf(&b, "      acc.z += val.z;\n")
		fmt.Fprintf(&b, "      acc.w += val.w;\n")
	case OpMin:
		fmt.Fprintf(&b, "      acc.x = (val.x < acc.x) ? val.x : acc.x;\n")
		fmt.Fprintf(&b, "      acc.y = (val.y < acc.y) ? val.y : acc.y;\n")
		fmt.Fprintf(&b, "      acc.z = (val.z < acc.z) ? val.z : acc.z;\n")
		fmt.Fprintf(&b, "      acc.w = (val.w < acc.w) ? val.w : acc.w;\n")
	case OpMax:
		fmt.Fprintf(&b, "      acc.x = (val.x > acc.x) ? val.x : acc.x;\n")
		fmt.Fprintf(&b, "      acc.y = (val.y > acc.y) ? val.y : acc.y;\n")
		fmt.Fprintf(&b, "      acc.z = (val.z > acc.z) ? val.z : acc.z;\n")
		fmt.Fprintf(&b, "      acc.w = (val.w > acc.w) ? val.w : acc.w;\n")
	}
	fmt.Fprintf(&b, "    }\n")
	fmt.Fprintf(&b, "    dst_out[v] = acc;\n")
	fmt.Fprintf(&b, "  }\n")
	fmt.Fprintf(&b, "}\n")
	return b.String(), nil
}

func isValidCIdent(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		isAlpha := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
		isDigit := c >= '0' && c <= '9'
		if i == 0 && !isAlpha {
			return false
		}
		if !isAlpha && !isDigit {
			return false
		}
	}
	return true
}
