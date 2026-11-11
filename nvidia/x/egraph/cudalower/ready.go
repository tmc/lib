package cudalower

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/stepwait"
)

// ReadyPrelude holds the device and host-emulated primitives for epoch-tagged
// ready counters inside persistent multi-stage megakernels, following
// nvidia/x/cudaready/ready.cuh.
//
// Each counter slot in global memory is a 64-bit word holding
// (uint64_t(epoch) << 32) | count, allocated and zeroed once at initialization
// and never reset between launches or CUDA graph replays. A producer stage
// publishes its global memory writes with __syncthreads(), then calls
// eg_ready_signal(&ready[slot], epoch, 1) from thread 0 (which issues
// __threadfence(), advances the slot to epoch << 32 via atomicMax, and adds
// units via atomicAdd). A consumer stage calls
// eg_ready_wait(&ready[slot], epoch, need, abort) from thread 0 (which polls with
// acquire loads, then issues fence.acq_rel.gpu), and the CTA passes the
// cause through eg_ready_gate before reading the intermediate buffer.
//
// Every wait is bounded: it ends after EG_READY_BUDGET_NS nanoseconds
// (10 s unless defined first) with stepdesc.AbortDeadline, or as soon as
// the abort word holds a cause, and a CTA that gets a cause from
// eg_ready_gate returns without running or signaling its stage. The waits
// are [stepwait]'s, which ReadyPrelude begins with.
var ReadyPrelude = stepwait.Header() + readyPrelude

const readyPrelude = `#ifndef EG_READY_PRELUDE
#define EG_READY_PRELUDE

#ifndef EG_READY_BUDGET_NS
#define EG_READY_BUDGET_NS 10000000000ull
#endif

#if defined(EG_HOST_EMU)
#define EG_READY_STAGE(slot, epoch, expected, ptr, bytes) \
    eg_emu_ready_stage(slot, epoch, expected, ptr, bytes)
inline void eg_emu_asm_bar_sync(const char* s) {
    int id = 0, count = 0;
    if (std::sscanf(s, "bar.sync %d, %d;", &id, &count) == 2) {
        eg_emu_bar_sync(id, count);
    }
}
#define asm
#define volatile(...) eg_emu_asm_bar_sync(__VA_ARGS__)
#else
#define EG_READY_STAGE(slot, epoch, expected, ptr, bytes) ((void)0)
#endif

// eg_ready_resolve_epoch resolves the 1-based launch epoch for a persistent
// megakernel of total_blocks CTAs. When epoch > 0, it returns epoch directly.
// When epoch == 0 (e.g. inside an instantiated CUDA graph replayed without
// host parameter updates), thread 0 of each CTA atomically claims one ticket
// from *epoch_slot; since each launch dispatches total_blocks CTAs and
// completes before the next launch begins, 1 + (ticket / total_blocks)
// yields the identical 1-based epoch across all CTAs of the launch.
EG_DEV unsigned int eg_ready_resolve_epoch(unsigned long long* epoch_slot, unsigned int epoch, unsigned int total_blocks) {
    if (epoch != 0) return epoch;
    __shared__ unsigned int eg_s_epoch;
    if (threadIdx.x == 0) {
        unsigned long long t = atomicAdd(epoch_slot, 1ULL);
        eg_s_epoch = 1u + (unsigned int)(t / (unsigned long long)(total_blocks > 0 ? total_blocks : 1u));
    }
    __syncthreads();
    return eg_s_epoch;
}

// eg_ready_signal publishes units of producer work for epoch on *slot.
// atomicMax advances a word left by an earlier epoch to (epoch << 32) and
// leaves a current-epoch word unchanged; atomicAdd then increments the count
// within this epoch without a CAS retry loop.
EG_DEV void eg_ready_signal(unsigned long long* slot, unsigned int epoch, unsigned int units = 1) {
#if defined(EG_HOST_EMU)
    eg_emu_ready_signal(slot, epoch, units);
#else
    __threadfence();
    atomicMax(slot, (unsigned long long)epoch << 32);
    atomicAdd(slot, (unsigned long long)units);
#endif
}

// eg_ready_wait waits, for at most EG_READY_BUDGET_NS, until *slot holds
// at least need units in epoch, then orders subsequent reads after the
// producers' global stores. It returns zero, or the cause it ended with,
// which *abort then holds: one already there, or STEPDESC_ABORT_DEADLINE.
EG_DEV unsigned eg_ready_wait(unsigned long long* slot, unsigned int epoch, unsigned int need, unsigned* abort) {
#if defined(EG_NO_READY_WAIT)
    (void)slot;
    (void)epoch;
    (void)need;
    (void)abort;
    return 0u;
#else
    if (need == 0) return 0u;
    const unsigned long long want = ((unsigned long long)epoch << 32) | need;
    const unsigned c = eg_wait_ge(slot, want, eg_now_ns() + EG_READY_BUDGET_NS, abort, 0ull);
    if (c != 0u) return c;
#if defined(EG_HOST_EMU)
    eg_emu_ready_wait(slot, epoch, need);
#else
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#endif
    return 0u;
#endif
}

// eg_ready_gate returns, alike in every thread of the CTA, the cause
// thread 0 passes it; the other threads' arguments are ignored. Every
// thread of the CTA must call it.
EG_DEV unsigned eg_ready_gate(unsigned cause) {
    STEPWAIT_SHARED(unsigned, eg_ready_gate_cause);
    if (threadIdx.x == 0) eg_ready_gate_cause[0] = cause;
    __syncthreads();
    const unsigned c = eg_ready_gate_cause[0];
    __syncthreads();
    return c;
}

// eg_ready_abort returns the abort word of a ready counter array: the low
// half of ready[slot].
EG_DEV unsigned* eg_ready_abort(unsigned long long* ready, unsigned int slot) {
    return reinterpret_cast<unsigned*>(ready + slot);
}

#endif // EG_READY_PRELUDE
`

// PackReadyWord encodes an (epoch, count) pair into a 64-bit ready counter word
// as uint64(epoch)<<32 | uint64(count).
func PackReadyWord(epoch, count uint32) uint64 {
	return uint64(epoch)<<32 | uint64(count)
}

// UnpackReadyWord decodes a 64-bit ready counter word into its (epoch, count)
// components.
func UnpackReadyWord(word uint64) (epoch, count uint32) {
	return uint32(word >> 32), uint32(word)
}

// A readyWait is a wait for need units on ready slot Slot.
type readyWait struct {
	Slot, Need int
	Sys        bool // a system-scope wait, eg_ready_wait_sys
}

// readyWaitCUDA returns the statements, indented by ind, by which a CTA
// waits on each of waits in turn: thread 0 waits until one ends with a
// cause, and then every thread returns if one did. The code reads the
// abort word from eg_abort.
func readyWaitCUDA(ind string, waits []readyWait) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%s{\n%s    unsigned eg_cause = 0u;\n%s    if (threadIdx.x == 0) {\n", ind, ind, ind)
	for _, w := range waits {
		fn := "eg_ready_wait"
		if w.Sys {
			fn = "eg_ready_wait_sys"
		}
		fmt.Fprintf(&b, "%s        if (eg_cause == 0u) eg_cause = %s(&ready[%d], epoch, %d, eg_abort);\n", ind, fn, w.Slot, w.Need)
	}
	fmt.Fprintf(&b, "%s    }\n%s    if (eg_ready_gate(eg_cause) != 0u) return;\n%s}\n", ind, ind, ind)
	return b.String()
}
