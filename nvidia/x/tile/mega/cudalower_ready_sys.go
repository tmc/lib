package mega

import (
	"fmt"
	"strings"
)

func clCIdent(s string) bool {
	if s == "" || len(s) > 64 || strings.HasPrefix(s, "eg_") || strings.HasPrefix(s, "__") {
		return false
	}
	for i, r := range s {
		if !(r == '_' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || i > 0 && r >= '0' && r <= '9') {
			return false
		}
	}
	return true
}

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
var ReadyPrelude = StepWaitHeader() + readyPrelude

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
    if (std::sscanf(s, "\"bar.sync %d, %d;", &id, &count) == 2 ||
        std::sscanf(s, "bar.sync %d, %d;", &id, &count) == 2) {
        eg_emu_bar_sync(id, count);
    }
}
#define asm
#define volatile(...) eg_emu_asm_bar_sync(#__VA_ARGS__)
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
type ReadyWait struct {
	Slot, Need int
	Sys        bool // a system-scope wait, eg_ready_wait_sys
}

// readyWaitCUDA returns the statements, indented by ind, by which a CTA
// waits on each of waits in turn: thread 0 waits until one ends with a
// cause, and then every thread returns if one did. The code reads the
// abort word from eg_abort.
func ReadyWaitCUDA(ind string, waits []ReadyWait) string {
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

// SysBarrierMode selects the system-scope (.sys) ready-counter synchronization
// mechanism across peer GPUs or NVSwitch fabric domains.
type SysBarrierMode uint8

const (
	// SysBarrierPeerAtomic synchronizes across peer-mapped HBM using
	// system-scope acquire/release fences (fence.acq_rel.sys) and
	// system-scope global atomics (atomicAdd_system).
	SysBarrierPeerAtomic SysBarrierMode = iota

	// SysBarrierMultimem synchronizes across an NVSwitch NVLS multicast team
	// using inline PTX multimem.red.release.sys.global.add.u64 on sm_90+ and
	// system-scope acquire loads (ld.acquire.sys.global.u64).
	SysBarrierMultimem
)

func (m SysBarrierMode) String() string {
	switch m {
	case SysBarrierPeerAtomic:
		return "peer_atomic"
	case SysBarrierMultimem:
		return "multimem"
	default:
		return fmt.Sprintf("SysBarrierMode(%d)", uint8(m))
	}
}

// ReadySysPreludePeer holds the device and host-emulated primitives for
// system-scope (.sys) epoch-tagged ready counters over peer-mapped global
// memory using fence.acq_rel.sys, atomicAdd_system, and
// ld.acquire.sys.global.u64.
var ReadySysPreludePeer = ReadyPrelude + `
#ifndef EG_READY_SYS_PRELUDE
#define EG_READY_SYS_PRELUDE

// eg_ready_signal_sys publishes units of producer work for epoch on *slot
// at system scope (.sys) across peer GPUs using fence.acq_rel.sys and
// system-scope atomics.
EG_DEV void eg_ready_signal_sys(unsigned long long* slot, unsigned int epoch, unsigned int units = 1) {
#if defined(EG_HOST_EMU)
    eg_emu_ready_signal(slot, epoch, units);
#else
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    atomicMax(slot, (unsigned long long)epoch << 32);
    atomicAdd_system(slot, (unsigned long long)units);
#endif
}

// eg_ready_wait_sys is eg_ready_wait with system-scope acquire loads
// (ld.acquire.sys.global.u64), ending with fence.acq_rel.sys: it waits,
// for at most EG_READY_BUDGET_NS, until *slot holds at least need units
// in epoch, and returns zero or the cause it ended with, which *abort
// then holds.
EG_DEV unsigned eg_ready_wait_sys(unsigned long long* slot, unsigned int epoch, unsigned int need, unsigned* abort) {
#if defined(EG_NO_READY_WAIT)
    (void)slot;
    (void)epoch;
    (void)need;
    (void)abort;
    return 0u;
#else
    if (need == 0) return 0u;
    const unsigned long long want = ((unsigned long long)epoch << 32) | need;
    const unsigned c = eg_wait_ge<true>(slot, want, eg_now_ns() + EG_READY_BUDGET_NS, abort, 0ull);
    if (c != 0u) return c;
#if defined(EG_HOST_EMU)
    eg_emu_ready_wait(slot, epoch, need);
#else
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#endif
    return 0u;
#endif
}

#endif // EG_READY_SYS_PRELUDE
`

// ReadySysPreludeMultimem holds the device and host-emulated primitives for
// system-scope (.sys) epoch-tagged ready counters over NVSwitch NVLS multicast
// addresses using multimem.red.release.sys.global.add.u64 and
// ld.acquire.sys.global.u64.
var ReadySysPreludeMultimem = ReadyPrelude + `
#ifndef EG_READY_SYS_PRELUDE
#define EG_READY_SYS_PRELUDE

// eg_ready_signal_sys publishes units of producer work for epoch on *slot
// at system scope (.sys) across an NVSwitch multicast team using
// fence.acq_rel.sys, atomicMax, and multimem.red.release.sys.global.add.u64.
EG_DEV void eg_ready_signal_sys(unsigned long long* slot, unsigned int epoch, unsigned int units = 1) {
#if defined(EG_HOST_EMU)
    eg_emu_ready_signal(slot, epoch, units);
#else
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    atomicMax(slot, (unsigned long long)epoch << 32);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(EG_HOST_EMU)
    asm volatile("multimem.red.release.sys.global.add.u64 [%0], %1;" :: "l"(slot), "l"((unsigned long long)units) : "memory");
#else
    atomicAdd_system(slot, (unsigned long long)units);
#endif
#endif
}

// eg_ready_wait_sys is eg_ready_wait with system-scope acquire loads
// (ld.acquire.sys.global.u64), ending with fence.acq_rel.sys: it waits,
// for at most EG_READY_BUDGET_NS, until *slot holds at least need units
// in epoch, and returns zero or the cause it ended with, which *abort
// then holds.
EG_DEV unsigned eg_ready_wait_sys(unsigned long long* slot, unsigned int epoch, unsigned int need, unsigned* abort) {
#if defined(EG_NO_READY_WAIT)
    (void)slot;
    (void)epoch;
    (void)need;
    (void)abort;
    return 0u;
#else
    if (need == 0) return 0u;
    const unsigned long long want = ((unsigned long long)epoch << 32) | need;
    const unsigned c = eg_wait_ge<true>(slot, want, eg_now_ns() + EG_READY_BUDGET_NS, abort, 0ull);
    if (c != 0u) return c;
#if defined(EG_HOST_EMU)
    eg_emu_ready_wait(slot, epoch, need);
#else
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#endif
    return 0u;
#endif
}

#endif // EG_READY_SYS_PRELUDE
`

// ReadySysPrelude returns the system-scope ready-counter prelude for mode.
func ReadySysPrelude(mode SysBarrierMode) string {
	if mode == SysBarrierMultimem {
		return ReadySysPreludeMultimem
	}
	return ReadySysPreludePeer
}

// SysEpochBarrierConfig configures an in-megakernel system-scope (.sys) epoch
// barrier across WorldSize tensor-parallel ranks.
type SysEpochBarrierConfig struct {
	// Name is the emitted barrier kernel and device helper base name.
	// When empty, it defaults to "sys_epoch_barrier".
	Name string

	// WorldSize is the number of tensor-parallel ranks participating in the
	// barrier (must be >= 1).
	WorldSize int

	// BlocksPerRank is the number of CTAs per rank signaling the barrier slot.
	// When 0, it defaults to 1.
	BlocksPerRank int

	// Slot is the index into the 64-bit ready counter array used by the barrier.
	Slot int

	// Mode selects peer-mapped system atomics or NVSwitch multimem reductions.
	Mode SysBarrierMode
}

func (c SysEpochBarrierConfig) norm() (SysEpochBarrierConfig, error) {
	c.Name = strings.TrimSpace(c.Name)
	if c.Name == "" {
		c.Name = "sys_epoch_barrier"
	}
	if !clCIdent(c.Name) {
		return c, fmt.Errorf("ready sys barrier: bad name %q", c.Name)
	}
	if c.WorldSize < 1 {
		return c, fmt.Errorf("ready sys barrier %s: WorldSize %d < 1", c.Name, c.WorldSize)
	}
	if c.BlocksPerRank < 0 {
		return c, fmt.Errorf("ready sys barrier %s: BlocksPerRank %d < 0", c.Name, c.BlocksPerRank)
	}
	if c.BlocksPerRank == 0 {
		c.BlocksPerRank = 1
	}
	if c.Slot < 0 {
		return c, fmt.Errorf("ready sys barrier %s: Slot %d < 0", c.Name, c.Slot)
	}
	if c.Mode > SysBarrierMultimem {
		return c, fmt.Errorf("ready sys barrier %s: bad mode %v", c.Name, c.Mode)
	}
	return c, nil
}

// TotalNeed returns the total number of producer units across all ranks
// (WorldSize * BlocksPerRank) that each waiting CTA expects in the barrier slot.
func (c SysEpochBarrierConfig) TotalNeed() int {
	blocks := c.BlocksPerRank
	if blocks <= 0 {
		blocks = 1
	}
	if c.WorldSize <= 0 {
		return 0
	}
	return c.WorldSize * blocks
}

// EmitSysEpochBarrierSource emits a CUDA C++ translation unit containing the
// system-scope ready prelude for cfg.Mode, a device helper Name_sync, a
// standalone barrier kernel Name, and host launchers Name_launch / Name_run.
// Name_sync(ready, epoch, abort) returns zero, or alike in every thread of
// the CTA the cause the barrier ended with, which *abort then holds.
func EmitSysEpochBarrierSource(cfg SysEpochBarrierConfig) (string, error) {
	cfg, err := cfg.norm()
	if err != nil {
		return "", err
	}
	need := cfg.TotalNeed()
	totalBlocks := cfg.WorldSize * cfg.BlocksPerRank

	var b strings.Builder
	b.WriteString(ReadySysPrelude(cfg.Mode))
	fmt.Fprintf(&b, "\n// %s: system-scope (%s) epoch barrier across %d ranks (%d blocks/rank, slot %d, need %d).\n",
		cfg.Name, cfg.Mode, cfg.WorldSize, cfg.BlocksPerRank, cfg.Slot, need)
	fmt.Fprintf(&b, "EG_DEV unsigned %s_sync(unsigned long long* ready, unsigned int epoch, unsigned* eg_abort) {\n", cfg.Name)
	b.WriteString("    __syncthreads();\n")
	b.WriteString("    unsigned eg_cause = 0u;\n")
	b.WriteString("    if (threadIdx.x == 0) {\n")
	fmt.Fprintf(&b, "        eg_ready_signal_sys(&ready[%d], epoch, 1);\n", cfg.Slot)
	fmt.Fprintf(&b, "        eg_cause = eg_ready_wait_sys(&ready[%d], epoch, %d, eg_abort);\n", cfg.Slot, need)
	b.WriteString("    }\n")
	b.WriteString("    return eg_ready_gate(eg_cause);\n")
	b.WriteString("}\n\n")

	fmt.Fprintf(&b, "__global__ void __launch_bounds__(256) %s(\n    unsigned long long* __restrict__ ready,\n    unsigned int epoch,\n    unsigned* __restrict__ abort) {\n", cfg.Name)
	fmt.Fprintf(&b, "    (void)%s_sync(ready, epoch, abort);\n", cfg.Name)
	b.WriteString("}\n\n")

	fmt.Fprintf(&b, "inline void %s_launch(unsigned long long* __restrict__ ready, unsigned int epoch, unsigned* __restrict__ abort, cudaStream_t stream) {\n", cfg.Name)
	fmt.Fprintf(&b, "    const dim3 grid(%d), block(256);\n", totalBlocks)
	fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, 0, stream, ready, epoch, abort);\n", cfg.Name)
	b.WriteString("}\n\n")
	fmt.Fprintf(&b, "inline void %s_run(unsigned long long* __restrict__ ready, unsigned int epoch, unsigned* __restrict__ abort, cudaStream_t stream) {\n", cfg.Name)
	fmt.Fprintf(&b, "    %s_launch(ready, epoch, abort, stream);\n", cfg.Name)
	b.WriteString("}\n")
	return b.String(), nil
}
