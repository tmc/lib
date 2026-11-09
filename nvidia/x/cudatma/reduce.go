package cudatma

import (
	"fmt"
	"strings"
)

// TMAReduceOp names the element-wise reduction a TMA reduce store applies to
// global memory.
type TMAReduceOp string

// The reductions cp.reduce.async.bulk.tensor admits (PTX ISA 9.5 Section
// 9.7.10.28.5.4). Gluon exposes add, min, max, and, or and xor as
// tma.async_atomic_add and its siblings.
const (
	TMAReduceAdd TMAReduceOp = "add"
	TMAReduceMin TMAReduceOp = "min"
	TMAReduceMax TMAReduceOp = "max"
	TMAReduceInc TMAReduceOp = "inc"
	TMAReduceDec TMAReduceOp = "dec"
	TMAReduceAnd TMAReduceOp = "and"
	TMAReduceOr  TMAReduceOp = "or"
	TMAReduceXor TMAReduceOp = "xor"
)

// TMAReduceType names the element type of the tensor a TMA reduce store
// updates. The instruction takes its element type from the tensor map, so the
// type does not appear in the emitted PTX; it is carried here only so that
// [TMAReduceSpec.Validate] can refuse a reduction the hardware does not define.
type TMAReduceType string

// The element types the PTX reduction table names.
const (
	TMAReduceU32  TMAReduceType = "u32"
	TMAReduceS32  TMAReduceType = "s32"
	TMAReduceU64  TMAReduceType = "u64"
	TMAReduceS64  TMAReduceType = "s64"
	TMAReduceF32  TMAReduceType = "f32"
	TMAReduceF16  TMAReduceType = "f16"
	TMAReduceBF16 TMAReduceType = "bf16"
	TMAReduceB32  TMAReduceType = "b32"
	TMAReduceB64  TMAReduceType = "b64"
)

// tmaReduceTypes is the PTX ISA 9.5 table of valid .redOp and element type
// combinations for cp.reduce.async.bulk.tensor.
var tmaReduceTypes = map[TMAReduceOp][]TMAReduceType{
	TMAReduceAdd: {TMAReduceU32, TMAReduceS32, TMAReduceU64, TMAReduceF32, TMAReduceF16, TMAReduceBF16},
	TMAReduceMin: {TMAReduceU32, TMAReduceS32, TMAReduceU64, TMAReduceS64, TMAReduceF16, TMAReduceBF16},
	TMAReduceMax: {TMAReduceU32, TMAReduceS32, TMAReduceU64, TMAReduceS64, TMAReduceF16, TMAReduceBF16},
	TMAReduceInc: {TMAReduceU32},
	TMAReduceDec: {TMAReduceU32},
	TMAReduceAnd: {TMAReduceB32, TMAReduceB64},
	TMAReduceOr:  {TMAReduceB32, TMAReduceB64},
	TMAReduceXor: {TMAReduceB32, TMAReduceB64},
}

// TMAReduceSpec describes a tiled TMA reduce store from shared::cta into
// global memory:
//
//	cp.reduce.async.bulk.tensor.<rank>d.global.shared::cta.<op>.tile.bulk_group [tmap, {c0, ...}], [smem];
//
// Each element update is atomic with .relaxed.gpu ordering. Completion is
// tracked by the bulk async-group: follow the reduce with
// cp.async.bulk.commit_group and cp.async.bulk.wait_group (or
// [EmitWaitGroupAsyncProxy]) before reusing the shared source.
//
// It is the counterpart of Gluon's tma.async_atomic_add, async_atomic_min,
// async_atomic_max, async_atomic_and, async_atomic_or and async_atomic_xor.
type TMAReduceSpec struct {
	Target   string
	Rank     int
	Op       TMAReduceOp
	Type     TMAReduceType
	L2Policy *L2CachePolicySpec
}

// validTMAReduceTarget reports whether target supports
// cp.reduce.async.bulk.tensor within this package's arch-conditional TMA
// target set (sm_90a, sm_100a/f, sm_103a/f, sm_107a/f, sm_120a, sm_121a).
// ptxas also accepts sm_110a and unsuffixed sm_120, which this package omits.
func validTMAReduceTarget(target string) bool {
	return target == TargetSM90a || target == TargetSM120a || isAdmittedTMATarget(target)
}

// Validate checks the target, the rank, and the reduction and element type
// against the PTX ISA 9.5 table of valid combinations. Because
// cp.reduce.async.bulk.tensor takes its element type from the tensor map
// rather than the PTX instruction text, Type is checked against the ISA table
// here only; ptxas does not see it.
func (s TMAReduceSpec) Validate() error {
	if !validTMAReduceTarget(s.Target) {
		return fmt.Errorf("unsupported tma reduce target %q", s.Target)
	}
	if s.Rank < 1 || s.Rank > MaxRank {
		return fmt.Errorf("rank %d must be between 1 and %d", s.Rank, MaxRank)
	}
	types, ok := tmaReduceTypes[s.Op]
	if !ok {
		return fmt.Errorf("unsupported tma reduce op %q", s.Op)
	}
	found := false
	for _, t := range types {
		if t == s.Type {
			found = true
			break
		}
	}
	if !found {
		return fmt.Errorf("tma reduce %s does not admit element type %q", s.Op, s.Type)
	}
	if s.L2Policy != nil {
		if err := s.L2Policy.Validate(); err != nil {
			return fmt.Errorf("L2 policy: %w", err)
		}
	}
	return nil
}

// FormatPTX returns the instruction as an inline-asm template. Operand %0 is
// the 64-bit tensor-map address, %1 through %rank are the s32 coordinates
// (innermost first), the next operand is the 32-bit shared::cta source
// address, and, when L2Policy is set, the last is the 64-bit cache policy
// built by [L2CachePolicySpec.FormatPTX].
func (s TMAReduceSpec) FormatPTX() (string, error) {
	if err := s.Validate(); err != nil {
		return "", err
	}
	coords := make([]string, s.Rank)
	for i := range coords {
		coords[i] = fmt.Sprintf("%%%d", i+1)
	}
	src := s.Rank + 1
	var b strings.Builder
	fmt.Fprintf(&b, "cp.reduce.async.bulk.tensor.%dd.global.shared::cta.%s.tile.bulk_group", s.Rank, s.Op)
	if s.L2Policy != nil {
		b.WriteString(".L2::cache_hint")
	}
	fmt.Fprintf(&b, " [%%0, {%s}], [%%%d]", strings.Join(coords, ", "), src)
	if s.L2Policy != nil {
		fmt.Fprintf(&b, ", %%%d", src+1)
	}
	b.WriteString(";")
	return b.String(), nil
}
