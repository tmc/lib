package mega

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

// FiniteWorkerNode describes one topologically ordered FP32 operation for
// [EmitFiniteMegaWorkerPTX].
type FiniteWorkerNode struct {
	IsInput      bool
	IsReduce     bool
	Op           string
	NumElements  int
	Input0Idx    int
	Input1Idx    int
	ReduceStride int
	ReduceExtent int
}

// EmitFiniteMegaWorkerPTX emits the PTX 9.0 kernel source and parameter list
// for a single-CTA finite or multi-CTA counted FP32 plan worker.
func EmitFiniteMegaWorkerPTX(target string, ctas uint32, steps []FiniteWorkerNode) (string, string, []kernel.Param, error) {
	var params []kernel.Param
	var source strings.Builder
	entry := "finite_plan"
	if ctas != 0 {
		entry = "counted_plan"
	}
	fmt.Fprintf(&source, ".version 9.0\n.target %s\n.address_size 64\n.visible .entry %s(\n", target, entry)
	for i := range steps {
		params = append(params, kernel.Param{Name: fmt.Sprintf("p%d", i), Type: "ptr", IsPointer: true})
		if i != 0 {
			source.WriteString(",\n")
		}
		fmt.Fprintf(&source, ".param .u64 p%d", i)
	}
	if ctas != 0 {
		params = append(params, kernel.Param{Name: "state", Type: "ptr", IsPointer: true})
		source.WriteString(",\n.param .u64 state")
	}
	source.WriteString("\n) {\n.reg .pred pred;\n.reg .u32 i, k, base, outer, inner;\n.reg .u64 offset, a, b, out;\n.reg .f32 x, y, z;\n.reg .f64 total, widened;\n")
	if ctas != 0 {
		source.WriteString(FiniteWorkerCountedEntry(ctas))
	}
	stride := FiniteWorkerStride(ctas)
	for j, n := range steps {
		if n.IsInput {
			continue
		}
		source.WriteString(FiniteWorkerIndex(ctas))
		fmt.Fprintf(&source, "step%d:\nsetp.ge.u32 pred, i, %d;\n@pred bra done%d;\nld.param.u64 out, [p%d];\nmul.wide.u32 offset, i, 4;\nadd.u64 out, out, offset;\n", j, n.NumElements, j, j)
		fmt.Fprintf(&source, "ld.param.u64 a, [p%d];\n", n.Input0Idx)
		if n.IsReduce {
			rs, re := n.ReduceStride, n.ReduceExtent
			fmt.Fprintf(&source, "div.u32 outer, i, %d;\nrem.u32 inner, i, %d;\nmul.lo.u32 base, outer, %d;\nadd.u32 base, base, inner;\nmul.wide.u32 offset, base, 4;\nadd.u64 a, a, offset;\nmov.f64 total, 0d0000000000000000;\nmov.u32 k, 0;\nreduce%d:\nld.global.f32 x, [a];\ncvt.f64.f32 widened, x;\nadd.rn.f64 total, total, widened;\nadd.u64 a, a, %d;\nadd.u32 k, k, 1;\nsetp.lt.u32 pred, k, %d;\n@pred bra reduce%d;\ncvt.rn.f32.f64 z, total;\n", rs, rs, rs*re, j, rs*4, re, j)
		} else {
			source.WriteString("add.u64 a, a, offset;\nld.global.f32 x, [a];\n")
			switch n.Op {
			case "neg":
				source.WriteString("neg.f32 z, x;\n")
			case "relu":
				source.WriteString("max.NaN.f32 z, x, 0f00000000;\n")
			default:
				fmt.Fprintf(&source, "ld.param.u64 b, [p%d];\nadd.u64 b, b, offset;\nld.global.f32 y, [b];\n", n.Input1Idx)
				op := "mul"
				if n.Op == "add" {
					op = "add"
				}
				fmt.Fprintf(&source, "%s.rn.f32 z, x, y;\n", op)
			}
		}
		fmt.Fprintf(&source, "st.global.f32 [out], z;\nadd.u32 i, i, %d;\nbra step%d;\ndone%d:\nbar.sync 0;\n", stride, j, j)
		if ctas != 0 {
			source.WriteString(FiniteWorkerCountedBarrier(j, ctas))
		}
	}
	source.WriteString("membar.sys;\nret;\n")
	if ctas != 0 {
		source.WriteString(FiniteWorkerCountedBadLaunch())
	}
	source.WriteString("}\n")
	return source.String(), entry, params, nil
}

// FiniteWorkerStride returns the per-iteration thread stride across the grid.
func FiniteWorkerStride(ctas uint32) uint32 {
	if ctas == 0 {
		return 256
	}
	return 256 * ctas
}

// FiniteWorkerIndex returns the PTX prologue initializing register i.
func FiniteWorkerIndex(ctas uint32) string {
	if ctas == 0 {
		return "mov.u32 i, %tid.x;\n"
	}
	return "mov.u32 i, %ctaid.x;\nmul.lo.u32 i, i, 256;\nmov.u32 thread, %tid.x;\nadd.u32 i, i, thread;\n"
}

// FiniteWorkerCountedEntry emits the multi-CTA geometry guard prologue.
func FiniteWorkerCountedEntry(ctas uint32) string {
	return fmt.Sprintf(`.reg .u64 state_ptr, counter;
.reg .u32 thread, count, spins, old, phase, phase_address;
.shared .align 4 .b8 phase_word[4];
ld.param.u64 state_ptr, [state];
mov.u32 phase_address, phase_word;
mov.u32 thread, %%nctaid.x;
setp.ne.u32 pred, thread, %d;
@pred bra counted_bad_launch;
mov.u32 thread, %%ntid.x;
setp.ne.u32 pred, thread, 256;
@pred bra counted_bad_launch;
mov.u32 thread, %%nctaid.y;
setp.ne.u32 pred, thread, 1;
@pred bra counted_bad_launch;
mov.u32 thread, %%nctaid.z;
setp.ne.u32 pred, thread, 1;
@pred bra counted_bad_launch;
mov.u32 thread, %%ntid.y;
setp.ne.u32 pred, thread, 1;
@pred bra counted_bad_launch;
mov.u32 thread, %%ntid.z;
setp.ne.u32 pred, thread, 1;
@pred bra counted_bad_launch;
`, ctas)
}

// FiniteWorkerCountedBarrier emits the inter-CTA barrier and completion check for step.
func FiniteWorkerCountedBarrier(step int, ctas uint32) string {
	return fmt.Sprintf(`membar.gl;
bar.sync 0;
mov.u32 thread, %%tid.x;
setp.ne.u32 pred, thread, 0;
@pred bra counted_wait_%[1]d;
add.u64 counter, state_ptr, %[2]d;
atom.global.add.u32 old, [counter], 1;
mov.u32 spins, 0;
counted_poll_%[1]d:
ld.acquire.gpu.u32 phase, [state_ptr];
setp.ne.u32 pred, phase, 0;
@pred bra counted_publish_%[1]d;
ld.acquire.gpu.u32 count, [counter];
setp.gt.u32 pred, count, %[3]d;
@pred bra counted_poison_%[1]d;
setp.eq.u32 pred, count, %[3]d;
@pred bra counted_publish_%[1]d;
add.u32 spins, spins, 1;
setp.ge.u32 pred, spins, %[4]d;
@pred bra counted_timeout_%[1]d;
bra counted_poll_%[1]d;
counted_poison_%[1]d:
atom.global.cas.b32 old, [state_ptr], 0, %[5]d;
mov.u32 phase, 1;
bra counted_publish_%[1]d;
counted_timeout_%[1]d:
atom.global.cas.b32 old, [state_ptr], 0, %[6]d;
mov.u32 phase, 1;
counted_publish_%[1]d:
st.shared.u32 [phase_address], phase;
counted_wait_%[1]d:
bar.sync 0;
ld.shared.u32 phase, [phase_address];
setp.ne.u32 pred, phase, 0;
@pred bra counted_return;
membar.gl;
`, step, 4*(step+1), ctas, DefaultSpinLimit, AbortBadCompletion, AbortSpinExhausted)
}

// FiniteWorkerCountedBadLaunch emits the bad-launch abort epilogue.
func FiniteWorkerCountedBadLaunch() string {
	return fmt.Sprintf(`counted_bad_launch:
mov.u32 thread, %%tid.x;
setp.ne.u32 pred, thread, 0;
@pred bra counted_return;
atom.global.cas.b32 old, [state_ptr], 0, %d;
counted_return:
ret;
`, AbortBadLaunch)
}
