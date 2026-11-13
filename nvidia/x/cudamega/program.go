package cudamega

import (
	_ "embed"
	"fmt"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudataskgraph"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// Operation is a finite task. Add and Multiply compute input plus or times
// Scalar using uint32 arithmetic. Typed MoE constructors seal expert and
// routing operations with their checked configuration.
type Operation struct {
	Kind   Opcode
	Scalar uint32
	// Body replaces Kind and Scalar when non-nil. Kind and Scalar must then
	// be zero. The caller retains the immutable body through every invocation.
	Body Body
	// TensorBody replaces Kind, Scalar, and Body when non-nil. Its task's
	// extent is the body's output extent, and each data operand must have
	// exactly the extent the body declares for it.
	TensorBody TensorBody
	moe        *MoEWeightConfig
	typedMoE   *MoEOperation
}

type Opcode uint8

const (
	Add Opcode = iota + 1
	Multiply
	// MoEGateUp identifies an expert gate/up operation. Use
	// MoEGateUpOperation to construct a portable typed operation; an
	// unsealed Kind value is refused.
	MoEGateUp

	// MoECombine routes one or two expert intermediate activations.
	MoECombine
)

// DefaultSpinLimit is the poll-iteration bound a dependency wait uses when
// [Grid.SpinLimit] is zero.
//
// It is a safety bound, not a deadline: it is far above any legitimate wait
// for the fixtures in this package and is here so that a grid which would
// otherwise spin forever exits instead. Nothing calibrates it against a
// measured poll rate, so it is not a timeout in seconds and must not be
// reported as one.
const DefaultSpinLimit = 1 << 24

// ProgramSource emits the persistent worker and the ordinary-launch reference
// for the same tasks, as CUDA C++ for target.
//
// It is [NewProgram] followed by rendering on the CUDA backend, and exists
// because emitting the source is what most callers want from the pair. The
// task loop is unrolled: one block of code per task, in rank order, each
// carrying the synchronization its own scope declares. That is what makes the
// six contracts visible in the artifact rather than only in this comment.
//
// The caller supplies grid, which comes from [CTAGrid] and therefore from the
// compiled worker's measured residency. The emitted worker refuses at runtime
// to run under any other geometry: a persistent grid whose CTA count differs
// from the one the code was generated for has a different static task-to-CTA
// mapping, and the abort buffer is how it says so.
//
// Buffers: scratch has Program.Invocation(n).ScratchWords uint32 elements,
// laid out as Program.Storage(n) records; completed has len(tasks)
// words, zeroed by the host before each epoch, and counts arriving CTAs;
// start_order has [StartOrderWords] freshly zeroed uint64 words for entry and
// task-start tickets; abort_code is one volatile word. The caller retains every
// buffer until stream completion.
//
// Epoch must be nonzero, and the parameter is 64 bits wide because the host's
// epoch counter is: a 32-bit parameter takes epoch 2³² to zero, which the
// worker refuses as the unpublished value, and takes 2³²+k to k, which it
// accepts as a different epoch. Neither is caught by anything narrower.
//
// See [NewProgram] for what the pair refuses.
func ProgramSource(g cudataskgraph.Graph, operations map[string]Operation, grid Grid, target Target) (string, error) {
	p, err := NewProgram(g, operations, grid, target)
	if err != nil {
		return "", err
	}
	return p.Source()
}

// Source renders the program as CUDA C++ for its target.
//
// The text is what the CUDA backend writes when the driver walks the program,
// so it cannot drift from what that backend does: there is no second emitter.
func (p *Program) Source() (string, error) {
	if p != nil && p.hasTypedMoE() {
		return p.moeMixtureSource()
	}
	c := &cudaSource{p: p}
	r, err := NewRunner(p, c)
	if err != nil {
		return "", err
	}
	if err := r.Run(); err != nil {
		return "", err
	}
	return c.source(), nil
}

// acquireFence returns the acquire side for a scope. ScopeCTA's is the
// mbarrier wait, which is also what makes the CTA's own prior stores visible
// to the threads that resume after it.
//
// The device and system fences are redundant for ordering: the worker reads
// the producer's completed counter with ld.acquire in thread 0 before this
// fence (cudaSource.Ready), and the __syncthreads after that read carries
// the order to every thread; a fence in threads that made no read of their
// own pairs with nothing. On sm_121a fence.sc.gpu lowers to MEMBAR.SC.GPU
// and CCTL.IVALL; fence.acquire.gpu (sm_90 and later only) lowers to
// CCTL.IVALL alone. The fences stay because nothing times this worker: it
// runs only in correctness fixtures.
func acquireFence(s cudataskgraph.Scope) (string, error) {
	switch s {
	case cudataskgraph.ScopeCTA:
		return ctaBarrierWait, nil
	case cudataskgraph.ScopeDevice:
		// fence.sc, not fence.acquire, by the PTX memory model. Every
		// producer thread runs releaseFence before the barrier, and tid0's
		// atomicAdd follows it, so no thread other than tid0 has a fence
		// followed by its own strong write: those threads' stores reach
		// this worker only because both fences are fence.sc, and Fence-SC
		// order makes the producer's synchronize with this one. With
		// fence.acquire.gpu the GB10 runs still read 0 wrong words
		// (TestNativePersistentReference; 2.4e10 words in a litmus of this
		// edge), and it was faster: 2384 to 2185 ns/epoch in the litmus
		// (30 of 30 ABBA reps) and 8.38 to 7.30 µs for skew-4cta at n=512
		// (p=0.005), at the A/A floor at n=1048576. The valid form moves
		// the release after the barrier (__syncthreads, then tid0
		// fence.sc.gpu and atomicAdd, as schedule_worker does); with it
		// fence.acquire.gpu suffices and measured the same (2167 ns/epoch;
		// 7.38 µs, 27 of 30). That is a change to the release side.
		return `asm volatile("fence.sc.gpu;" ::: "memory");`, nil
	case cudataskgraph.ScopeSystem:
		return `asm volatile("fence.sc.sys;" ::: "memory");`, nil
	}
	return "", fmt.Errorf("no acquire is defined for scope %s", scopeName(s))
}

// releaseFence returns the release side for a scope.
func releaseFence(s cudataskgraph.Scope) (string, error) {
	switch s {
	case cudataskgraph.ScopeCTA:
		return ctaBarrierArrive, nil
	case cudataskgraph.ScopeDevice:
		return `asm volatile("fence.sc.gpu;" ::: "memory");`, nil
	case cudataskgraph.ScopeSystem:
		return `asm volatile("fence.sc.sys;" ::: "memory");`, nil
	}
	return "", fmt.Errorf("no release is defined for scope %s", scopeName(s))
}

func scopeName(s cudataskgraph.Scope) string {
	switch s {
	case cudataskgraph.ScopeCTA:
		return "cta"
	case cudataskgraph.ScopeCluster:
		return "cluster"
	case cudataskgraph.ScopeDevice:
		return "device"
	case cudataskgraph.ScopeSystem:
		return "system"
	}
	return "unknown"
}

// ctaBarrierArrive is the CTA-scope release: every thread arrives at the
// shared mbarrier with release semantics, which orders its stores before the
// arrival token other threads observe. It is the optional sixth primitive:
// a backend without an mbarrier serves CTA scope with its workgroup barrier.
const ctaBarrierArrive = `asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(cta_barrier_addr) : "memory");`

// ctaBarrierWait is the CTA-scope acquire. The phase parity alternates across
// arrivals so the barrier is never reset, which is contract 5.
const ctaBarrierWait = `{ asm volatile("{ .reg .pred p; L_wait_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1; @!p bra L_wait_%=; }" :: "r"(cta_barrier_addr), "r"(cta_phase) : "memory"); cta_phase ^= 1u; }`

// The fixed CUDA of the generated program, held as CUDA rather than as Go
// string literals so that it can be read, diffed and syntax-highlighted as
// what it is. Each file is a fragment of one translation unit, not a
// standalone one: the entry refers to constants the emitter writes above it,
// and the reference kernel calls the dispatch table it writes. The only
// substitutions are the abort codes, which are %-verbs so that the Go
// constants stay the single authority for their values.
//
//go:embed cudasrc/prologue.cu
var programPrologue string

//go:embed cudasrc/worker_entry.cu
var workerEntry string

//go:embed cudasrc/cta_barrier.cu
var ctaBarrierInit string

//go:embed cudasrc/ordinary_task.cu
var ordinaryKernel string

// workerPrologue is the generated worker's entry: the geometry and extent
// refusals of contract 6, then the shared mbarrier. The barrier and its phase
// are declared only when some task needs them, so that a graph with no CTA
// synchronization does not carry a barrier nothing arrives at.
func workerPrologue(barrier, phase bool, maxElements uint32) string {
	var b strings.Builder
	fmt.Fprintf(&b, workerEntry, stepdesc.AbortBadLaunch, stepdesc.AbortBadExtent)
	fmt.Fprintf(&b, "  if (n > %du) {\n    if (threadIdx.x == 0) atomicCAS((unsigned *)abort_code, 0u, %du);\n    return;\n  }\n", maxElements, stepdesc.AbortBadExtent)
	if barrier {
		b.WriteString(ctaBarrierInit)
	}
	if phase {
		b.WriteString("  unsigned cta_phase = 0u;\n")
	}
	return b.String()
}

const workerEpilogue = `
}
`

// StartOrderWords is the length of the start-order buffer, in uint64 words,
// for a program of the given shape.
//
// The buffer combines overlap instrumentation and startup state.
// Word zero is the ticket counter; word
// 1 + cta*tasks + task is the ticket that CTA held when it took that task,
// one-based so that zero means the CTA never took it. Tickets come from a
// single device-scope atomic, so they order task starts across CTAs and not
// only within one, which is the whole question the instrument exists to
// answer: whether the workers are in the same task at the same time.
// The final two words are startup arrivals and release state. Both must be
// freshly zeroed, together with the ticket counter and tickets, before each
// invocation. All initially zero completion words are checked before release.
func StartOrderWords(tasks, ctas uint64) (uint64, error) {
	if tasks == 0 || tasks > 1024 || ctas == 0 || ctas > math.MaxUint32 {
		return 0, fmt.Errorf("invalid start-order extent")
	}
	return 3 + tasks*ctas, nil
}

// ProgramScratchBytes checks the finite worker's scratch extent and returns
// its size in bytes. It does not check a program's declared bounds; use
// [Program.Invocation] before allocating storage for a scalar invocation.
func ProgramScratchBytes(tasks, elements uint64) (uint64, error) {
	if tasks == 0 || tasks > 1024 || elements == 0 || elements > math.MaxUint32 || elements > math.MaxUint64/4/tasks {
		return 0, fmt.Errorf("invalid finite program extent")
	}
	return tasks * elements * 4, nil
}
