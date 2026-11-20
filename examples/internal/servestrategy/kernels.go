package servestrategy

import (
	"fmt"
	"strings"
)

// An Engine is the llama-infer serving path a strategy runs on.
type Engine string

const (
	// ServeStep is the bfloat16 serving backend's batched step
	// (serve_cuda.go serveStep): -precision bf16, or fp8, which loads
	// fp8 weights into it (engine_other.go:664-710).
	ServeStep Engine = "serve-step"
	// GenericForward is the generic CUDA backend (serving_backend.go
	// checkGenericServing): -precision f32 or f16.
	GenericForward Engine = "generic-forward"
)

// A Kernel is the kernel family one phase runs for one operation.
type Kernel struct {
	Phase string // prefill or decode
	Op    string // gemm, attention, kv or context
	Impl  string
	// Invariant reports whether the kernel fixes its tiling and
	// reduction order per output row whatever shares the step. No
	// llama-infer kernel does.
	Invariant bool
}

func (k Kernel) String() string { return k.Phase + "/" + k.Op + "=" + k.Impl }

// A KernelPlan is the kernels a strategy's serving steps call, by phase.
type KernelPlan struct {
	Engine  Engine
	Kernels []Kernel // prefill first, then decode; ops in a fixed order
}

// Kernels returns the kernels s calls in each phase. It is restated
// from the serving code (ARGUED, not recorded): the logprob-parity lane
// records the kernels each phase actually ran, and those records are
// what this plan is to be checked against. Legality and the form part
// of a tolerance are decided on the plan, not on backend names:
//
//   - The engine is chosen by -precision, as the server chooses it.
//   - On ServeStep, prefill attention attends runs of one sequence's
//     consecutive rows a tile at a time and every other row one at a
//     time (serve_cuda.go:1147-1166); serve.untiled_prefill_attn turns
//     tiles off, so prompt rows are attended by the decode rows'
//     single-row kernel. Decode is always single-row.
//   - The green split puts decode and prefill on green contexts only on
//     ServeStep: openServeGreen is called from serve_backend_cuda.go
//     alone. GenericForward runs both phases on the whole device.
func Kernels(s Strategy) KernelPlan {
	p := KernelPlan{Engine: GenericForward}
	if s.Precision == "bf16" || s.Precision == "fp8" {
		p.Engine = ServeStep
	}
	gemm := s.Precision
	if p.Engine == ServeStep && (s.Precision == "fp8" || s.WeightDType == "fp8") {
		gemm = "fp8"
	}
	for _, phase := range []string{"prefill", "decode"} {
		attn := "generic"
		if p.Engine == ServeStep {
			attn = "single-row"
			if phase == "prefill" && !s.UntiledAttention {
				attn = "tiled"
			}
		}
		ctx := "device"
		if p.Engine == ServeStep && s.GreenDecodeSMs != "" {
			ctx = "green-" + phase
		}
		p.Kernels = append(p.Kernels,
			Kernel{Phase: phase, Op: "gemm", Impl: gemm},
			Kernel{Phase: phase, Op: "attention", Impl: attn},
			Kernel{Phase: phase, Op: "kv", Impl: s.KV},
			Kernel{Phase: phase, Op: "context", Impl: ctx},
		)
	}
	return p
}

// Kernel returns the plan's kernel for phase and op.
func (p KernelPlan) Kernel(phase, op string) Kernel {
	for _, k := range p.Kernels {
		if k.Phase == phase && k.Op == op {
			return k
		}
	}
	return Kernel{Phase: phase, Op: op}
}

// variant returns the plan's kernels that are not batch-invariant.
func (p KernelPlan) variant() []string {
	var v []string
	for _, k := range p.Kernels {
		if !k.Invariant {
			v = append(v, k.String())
		}
	}
	return v
}

// formTol returns the form changes between plans a and b: for each
// attention kernel a phase swaps for one that computes the same
// function in a different form (a tile at a time against one row at a
// time, as prefill and decode legitimately differ), a Form naming the
// phase. A form change is never exact. GEMM changes are precision
// changes, which the numerics table already marks lossy.
func formTol(a, b KernelPlan) Tol {
	t := Exact
	for _, phase := range []string{"prefill", "decode"} {
		ka, kb := a.Kernel(phase, "attention"), b.Kernel(phase, "attention")
		if a.Engine == b.Engine && ka.Impl != kb.Impl {
			t = t.Join(Form(phase + "-attention"))
		}
	}
	return t
}

func (p KernelPlan) String() string {
	k := make([]string, len(p.Kernels))
	for i, x := range p.Kernels {
		k[i] = x.String()
	}
	return fmt.Sprintf("%s{%s}", p.Engine, strings.Join(k, " "))
}
