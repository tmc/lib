package cudamega

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// StepLoopSource returns CUDA C++ for cudamega_step_loop, a persistent
// kernel that runs the device side of an [InstructionRing].
//
// The kernel's parameters are
//
//	const unsigned *instr, unsigned *done, unsigned *abort_code,
//	unsigned slots, unsigned long long base, unsigned long long poll_budget_ns
//
// instr and done are the rings, laid out as [NewInstructionRing] lays them
// out, in memory both sides can reach (mapped host memory or, on a
// coherent part, ordinary memory); abort_code is the abort word. It is
// launched as one CTA. Thread 0 waits for each step's tag with an acquire
// load at system scope, checking the abort word and %globaltimer on every
// poll, and checks the record the way [DecodeInstruction] does; the
// exits are those of cudamegacpu's StepLoop, which is the model this
// source must agree with: the abort word's cause, [stepdesc.AbortDeadline]
// for a poll or step past its budget, [stepdesc.AbortBadInstruction] for a
// third tag or a malformed record, the instruction's own cause, or a clean
// return at a stop instruction.
//
// The caller appends the step body, a definition of
//
//	__device__ unsigned cudamega_step(const unsigned *instr, int *tokens);
//
// which every thread of the CTA calls with the step's slot and a
// shared-memory array of [InstructionMaxRows] tokens, writes one token per
// output row, and returns 0 or a cause code. Thread 0 then writes the
// step's completion and stores its tag with a release store.
//
// The step's own waits are the body's to bound; the loop only times the
// whole step against the instruction's budget once the body returns.
func StepLoopSource() string {
	var b strings.Builder
	def := func(name string, v int) { fmt.Fprintf(&b, "#define CUDAMEGA_%s %du\n", name, v) }
	def("INSTR_WORDS", InstructionWords)
	def("DONE_WORDS", CompletionWords)
	def("MAX_ROWS", InstructionMaxRows)
	def("INSTR_VERSION", InstructionVersion)
	def("INSTR_STOP", InstructionStop)
	for _, w := range []struct {
		name string
		v    int
	}{
		{"I_TAG", InstrTag}, {"I_VERSION", InstrVersion}, {"I_STEP_LO", InstrStepLo}, {"I_STEP_HI", InstrStepHi},
		{"I_BUDGET_LO", InstrBudgetLo}, {"I_BUDGET_HI", InstrBudgetHi}, {"I_ROWS", InstrRows},
		{"I_OUTPUTS", InstrOutputs}, {"I_FLAGS", InstrFlags}, {"I_ABORT", InstrAbort}, {"I_CONTROL", InstrControl},
		{"I_ROW_BASE", InstrRowBase}, {"I_OUT_BASE", InstrOutBase},
		{"D_TAG", DoneTag}, {"D_CAUSE", DoneCause}, {"D_STEP_LO", DoneStepLo}, {"D_STEP_HI", DoneStepHi},
		{"D_TOKENS", DoneTokens}, {"D_TOKEN_BASE", DoneTokenBase},
	} {
		def(w.name, w.v)
	}
	def("ABORT_DEADLINE", stepdesc.AbortDeadline)
	def("ABORT_BAD_INSTRUCTION", stepdesc.AbortBadInstruction)
	b.WriteString(stepLoopBody)
	return b.String()
}

const stepLoopBody = `
__device__ unsigned cudamega_step(const unsigned *instr, int *tokens);

__device__ __forceinline__ unsigned long long cudamega_now_ns() {
#if defined(CUDAHOSTEMU)
    return (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

__device__ __forceinline__ unsigned cudamega_load_acquire(const unsigned *p) {
#if defined(CUDAHOSTEMU)
    return std::atomic_ref<unsigned>(*const_cast<unsigned *>(p)).load(std::memory_order_acquire);
#else
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#endif
}

__device__ __forceinline__ void cudamega_store_release(unsigned *p, unsigned v) {
#if defined(CUDAHOSTEMU)
    std::atomic_ref<unsigned>(*p).store(v, std::memory_order_release);
#else
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ unsigned cudamega_load_abort(unsigned *abort_code) {
#if defined(CUDAHOSTEMU)
    return std::atomic_ref<unsigned>(*abort_code).load(std::memory_order_acquire);
#else
    return *(volatile unsigned *)abort_code;
#endif
}

// cudamega_check_instruction returns 0 for a well-formed record of step s,
// and CUDAMEGA_ABORT_BAD_INSTRUCTION otherwise. It is DecodeInstruction.
__device__ __forceinline__ unsigned cudamega_check_instruction(const unsigned *in, unsigned long long s) {
    if (in[CUDAMEGA_I_VERSION] != CUDAMEGA_INSTR_VERSION) return CUDAMEGA_ABORT_BAD_INSTRUCTION;
    if (in[CUDAMEGA_I_STEP_LO] != (unsigned)s || in[CUDAMEGA_I_STEP_HI] != (unsigned)(s >> 32)) return CUDAMEGA_ABORT_BAD_INSTRUCTION;
    const unsigned control = in[CUDAMEGA_I_CONTROL];
    if (control != 0u && control != CUDAMEGA_INSTR_STOP) return CUDAMEGA_ABORT_BAD_INSTRUCTION;
    for (unsigned w = CUDAMEGA_I_CONTROL + 1u; w < CUDAMEGA_I_ROW_BASE; ++w)
        if (in[w] != 0u) return CUDAMEGA_ABORT_BAD_INSTRUCTION;
    const unsigned rows = in[CUDAMEGA_I_ROWS], outs = in[CUDAMEGA_I_OUTPUTS];
    if (rows > CUDAMEGA_MAX_ROWS || outs > rows) return CUDAMEGA_ABORT_BAD_INSTRUCTION;
    for (unsigned i = 0; i < outs; ++i)
        if (in[CUDAMEGA_I_OUT_BASE + i] >= rows) return CUDAMEGA_ABORT_BAD_INSTRUCTION;
    if (control == CUDAMEGA_INSTR_STOP && rows != 0u) return CUDAMEGA_ABORT_BAD_INSTRUCTION;
    return 0u;
}

extern "C" __global__ void cudamega_step_loop(
    const unsigned *instr,
    unsigned *done,
    unsigned *abort_code,
    unsigned slots,
    unsigned long long base,
    unsigned long long poll_budget_ns
) {
    __shared__ int tokens[CUDAMEGA_MAX_ROWS];
    __shared__ unsigned s_stop, s_exit;
    __shared__ unsigned long long s_budget, s_t0;
    for (unsigned long long s = base;; ++s) {
        const unsigned i = (unsigned)(s % slots);
        const unsigned *slot = instr + (unsigned long long)i * CUDAMEGA_INSTR_WORDS;
        if (threadIdx.x == 0u) {
            const unsigned want = (unsigned)(s + 1ull), prev = (unsigned)(s - slots + 1ull);
            const unsigned long long t0 = cudamega_now_ns();
            unsigned stop = 0u, fin = 0u;
            for (;;) {
                if ((stop = cudamega_load_abort(abort_code)) != 0u) break;
                const unsigned tag = cudamega_load_acquire(slot + CUDAMEGA_I_TAG);
                if (tag == want) break;
                if (tag != prev) {
                    atomicCAS(abort_code, 0u, CUDAMEGA_ABORT_BAD_INSTRUCTION);
                    stop = cudamega_load_abort(abort_code);
                    break;
                }
                if (cudamega_now_ns() - t0 > poll_budget_ns) {
                    atomicCAS(abort_code, 0u, CUDAMEGA_ABORT_DEADLINE);
                    stop = cudamega_load_abort(abort_code);
                    break;
                }
                __nanosleep(64);
            }
            if (stop == 0u) {
                unsigned cause = cudamega_check_instruction(slot, s);
                if (cause == 0u) cause = slot[CUDAMEGA_I_ABORT];
                if (cause != 0u) {
                    atomicCAS(abort_code, 0u, cause);
                    stop = cudamega_load_abort(abort_code);
                } else if (slot[CUDAMEGA_I_CONTROL] == CUDAMEGA_INSTR_STOP) {
                    fin = 1u;
                }
            }
            unsigned long long budget = (unsigned long long)slot[CUDAMEGA_I_BUDGET_LO] |
                ((unsigned long long)slot[CUDAMEGA_I_BUDGET_HI] << 32);
            s_budget = budget != 0ull ? budget : poll_budget_ns;
            s_stop = stop;
            s_exit = fin;
            s_t0 = cudamega_now_ns();
        }
        __syncthreads();
        if (s_stop != 0u || s_exit != 0u) return;
        const unsigned cause = cudamega_step(slot, tokens);
        __syncthreads();
        __shared__ unsigned s_cause;
        if (threadIdx.x == 0u) {
            unsigned c = cause;
            if (c == 0u && cudamega_now_ns() - s_t0 > s_budget) c = CUDAMEGA_ABORT_DEADLINE;
            unsigned *d = done + (unsigned long long)i * CUDAMEGA_DONE_WORDS;
            for (unsigned w = 1u; w < CUDAMEGA_DONE_WORDS; ++w) d[w] = 0u;
            d[CUDAMEGA_D_CAUSE] = c;
            d[CUDAMEGA_D_STEP_LO] = (unsigned)s;
            d[CUDAMEGA_D_STEP_HI] = (unsigned)(s >> 32);
            if (c == 0u) {
                const unsigned outs = slot[CUDAMEGA_I_OUTPUTS];
                d[CUDAMEGA_D_TOKENS] = outs;
                for (unsigned k = 0; k < outs; ++k) d[CUDAMEGA_D_TOKEN_BASE + k] = (unsigned)tokens[k];
            }
            cudamega_store_release(d + CUDAMEGA_D_TAG, (unsigned)(s + 1ull));
            if (c != 0u) atomicCAS(abort_code, 0u, c);
            s_cause = c;
        }
        __syncthreads();
        if (s_cause != 0u) return;
    }
}
`
