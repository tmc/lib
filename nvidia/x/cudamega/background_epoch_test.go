package cudamega

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// epochLogWords is the length of one bg_epoch controller's log: a word for
// the first wait, nine for each of up to three pauses, and one for the
// leave.
const epochLogWords = 32

// The epoch kernels. bg_epoch is launched as one cluster of three CTAs, so
// that they run at once: CTA 0's thread 0 is a foreground controller, CTAs
// 1 and 2 run the role with ack words acks[0] and acks[1]. The controller
// waits for two blocks, then pauses and resumes the role pauses times,
// logging for each pause
//
//	pause wait result, both acks, progress after the acks, progress
//	later, resume wait result, both acks, progress after two more blocks
//
// where later is 2 ms. A block run while paused is caught by
// epochEmuHooks as the CTA runs it; the 2 ms only adds a second witness.
//
// and, if leave is set, raises the leave bit and logs the wait for both
// CTAs to leave. Every wait is bounded, the waits for progress by time; a
// failed one sets the abort word so that no CTA is left waiting, and ends
// the pauses.
//
// bg_acked runs the role in every CTA, with ack word acks[blockIdx.x].
const bgEpochKernels = `
// bg_wait_progress waits up to 30 s for progress to reach n and returns
// it. If acks is not null, it also stops once both role CTAs have left,
// their acks holding the leave bit, since no block can follow. The bound
// is time, not polls: a poll on the host emulator yields its thread, which
// a loaded host can stretch to a millisecond.
__device__ unsigned int bg_wait_progress(const unsigned int* progress, unsigned int n, const unsigned int* acks) {
    const unsigned long long until = cudamega_now_ns() + 30000000000ull;
    for (;;) {
        // Read the acks first: a CTA counts its last block before it
        // acknowledges leaving.
        const bool left = acks != nullptr &&
            (cudamega_load_acquire_yield(acks + 0) & cudamega_load_acquire_yield(acks + 1) & CUDAMEGA_YIELD_LEAVE) != 0u;
        const unsigned int p = cudamega_load_acquire_yield(progress);
        if (p >= n || left || cudamega_now_ns() >= until) return p;
        __nanosleep(100);
    }
}

__global__ void bg_epoch(const unsigned int* pad, unsigned int* progress, unsigned int* yield, unsigned int* abort,
                         unsigned int* acks, unsigned int* log, float* out, unsigned long long budget,
                         unsigned int pauses, unsigned int leave) {
    CUDAHOSTEMU_SHARED(unsigned int, stop, [1]);
    if (blockIdx.x == 0u) {
        if (threadIdx.x != 0u) return;
        constexpr unsigned long long SPINS = 1ull << 22;
        log[0] = bg_wait_progress(progress, 2u, nullptr);
        unsigned int* l = log + 1;
        for (unsigned int k = 0u; k < pauses; ++k, l += 9) {
            const unsigned long long window = 2000000ull;
            unsigned int w = cudamega_pause(yield);
            l[0] = cudamega_wait_acks(acks, 2u, w, abort, SPINS);
            l[1] = cudamega_load_acquire_yield(acks + 0);
            l[2] = cudamega_load_acquire_yield(acks + 1);
            l[3] = cudamega_load_acquire_yield(progress);
            const unsigned long long until = cudamega_now_ns() + window;
            while (cudamega_now_ns() < until) __nanosleep(1000);
            l[4] = cudamega_load_acquire_yield(progress);
            w = cudamega_resume(yield);
            l[5] = cudamega_wait_acks(acks, 2u, w, abort, SPINS);
            l[6] = cudamega_load_acquire_yield(acks + 0);
            l[7] = cudamega_load_acquire_yield(acks + 1);
            l[8] = bg_wait_progress(progress, l[4] + 2u, acks);
            if (l[0] != 0u || l[5] != 0u || l[8] < l[4] + 2u) {
                atomicExch(abort, 7u);
                break;
            }
        }
        if (leave) cudamega_raise_yield(yield);
        log[epochLogWords - 1] = cudamega_wait_acks(acks, 2u, CUDAMEGA_YIELD_LEAVE, abort, SPINS);
        return;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    cudamega_background_role(pad, progress, yield, nullptr, abort, acks + (blockIdx.x - 1u), budget, 8u, 2000000000ull, acc, stop);
    const unsigned int t = (blockIdx.x - 1u) * blockDim.x + threadIdx.x;
    for (int i = 0; i < 4; ++i) out[4 * t + i] = acc[i];
}

__global__ void bg_acked(const unsigned int* pad, unsigned int* progress, unsigned int* yield, unsigned int* abort,
                         unsigned int* acks, unsigned long long budget, unsigned long long max_pause_ns) {
    CUDAHOSTEMU_SHARED(unsigned int, stop, [1]);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    cudamega_background_role(pad, progress, yield, nullptr, abort, acks + blockIdx.x, budget, 8u, max_pause_ns, acc, stop);
}
`

// epochRun is one launch's words after bg_epoch or bg_acked.
type epochRun struct {
	progress, yield, abort uint32
	acks                   []uint32
	log                    []uint32
	out                    []float32 // per background thread, 4 accumulators
	pausedBlocks           uint32    // blocks counted while the CTA's ack held a pause epoch
}

// epochEmuHooks has each role CTA record, as it counts a block, whether
// its own ack holds a pause epoch: a block run after a pause ack is then
// seen however the emulator's threads are scheduled, where a controller
// that samples progress sees it only if the block lands in its window.
// atomicAdd on a launch's progress word is the block count; the launch
// registers that word, its acks and the first role CTA's index.
//
// A launch may also register its yield word as a gate: each CTA then
// counts its second block only once the controller has raised its first
// pause. The budget launch does, so that its CTAs run at most two blocks
// each before the pause, whatever the schedule, and a starved controller
// cannot find their six-block budget already spent.
const epochEmuHooks = `
struct cudamega_emu_launch { unsigned int* progress; unsigned int* acks; unsigned int first; const unsigned int* gate; };
static cudamega_emu_launch cudamega_emu_launches[3];
static unsigned int cudamega_emu_paused_blocks[3];
static unsigned int cudamega_emu_blocks[3][2];
template <typename T, typename U> T cudamega_emu_add(T* p, U v) {
    for (int i = 0; i < 3; ++i) {
        const cudamega_emu_launch& l = cudamega_emu_launches[i];
        if ((void*)p != (void*)l.progress) continue;
        const unsigned int cta = blockIdx.x - l.first;
        const unsigned int a = __atomic_load_n(&l.acks[cta], __ATOMIC_RELAXED);
        if ((a & 3u) == 2u) { // a pause epoch: CUDAMEGA_YIELD_EPOCH set, CUDAMEGA_YIELD_LEAVE clear
            __atomic_add_fetch(&cudamega_emu_paused_blocks[i], 1u, __ATOMIC_RELAXED);
        }
        if (l.gate != nullptr && ++cudamega_emu_blocks[i][cta] == 2u) {
            while (__atomic_load_n(l.gate, __ATOMIC_ACQUIRE) == 0u) std::this_thread::yield();
        }
    }
    return atomicAdd(p, v);
}
#define atomicAdd(p, v) cudamega_emu_add(p, v)
`

// runEpochHostEmu runs three launches under cudahostemu with src as the
// background source:
//
//	0: bg_epoch, budget 1<<12, three pauses, then leave
//	1: bg_epoch, budget 6, one pause, then the budget runs out
//	2: bg_acked, two CTAs, the word paused before launch, max pause 5 ms
func runEpochHostEmu(t *testing.T, src string) [3]epochRun {
	t.Helper()
	const launch = `
    cudamega_emu_launches[0] = {&progress[0], &acks[0], 1u, nullptr};
    cudamega_emu_launches[1] = {&progress[1], &acks[2], 1u, &yield[1]};
    cudamega_emu_launches[2] = {&progress[2], &acks[4], 0u, nullptr};
    eg_emu_launch_cluster(dim3(3), dim3(64), 0, 3, bg_epoch, pad, &progress[0], &yield[0], &abort[0], &acks[0],
                          &elog[0], &out[0], 1ull << 12, 3u, 1u);
    eg_emu_launch_cluster(dim3(3), dim3(64), 0, 3, bg_epoch, pad, &progress[1], &yield[1], &abort[1], &acks[2],
                          &elog[EPOCH_LOG], &out[2 * 64 * 4], 6ull, 1u, 0u);
    eg_emu_launch(dim3(2), dim3(64), 0, bg_acked, pad, &progress[2], &yield[2], &abort[2], &acks[4], 5ull, 5000000ull);
    for (int i = 0; i < 3; ++i) paused_blocks[i] = cudamega_emu_paused_blocks[i]`
	pad := make([]uint32, BackgroundPadWords)
	for i := range pad {
		pad[i] = 0x3f803f80
	}
	ctx := testdeadline.Context(t)
	res, err := cudahostemu.Run(ctx, t.TempDir(), cudahostemu.Program{
		Source: fmt.Sprintf("constexpr unsigned int epochLogWords = %d;\n#define EPOCH_LOG %d\n", epochLogWords, epochLogWords) +
			epochEmuHooks + src + bgEpochKernels,
		Launch: launch,
		Buffers: []cudahostemu.Buffer{
			{Name: "pad", CType: "unsigned int", Data: u32le(pad...)},
			{Name: "progress", CType: "unsigned int", Data: u32le(0, 0, 0)},
			{Name: "yield", CType: "unsigned int", Data: u32le(0, 0, YieldEpoch)},
			{Name: "abort", CType: "unsigned int", Data: u32le(0, 0, 0)},
			{Name: "acks", CType: "unsigned int", Data: cudahostemu.Poison(4 * 6)},
			{Name: "elog", CType: "unsigned int", Data: cudahostemu.Poison(4 * 2 * epochLogWords)},
			{Name: "out", CType: "float", Data: cudahostemu.Poison(4 * 4 * 2 * 2 * 64)},
			{Name: "paused_blocks", CType: "unsigned int", Data: make([]byte, 4*3)},
		},
	})
	if err != nil {
		t.Fatal(testdeadline.Err(ctx, err))
	}
	var runs [3]epochRun
	progress, yield, abort := leU32(res["progress"]), leU32(res["yield"]), leU32(res["abort"])
	acks, log, out := leU32(res["acks"]), leU32(res["elog"]), leF32(res["out"])
	paused := leU32(res["paused_blocks"])
	for i := range runs {
		runs[i] = epochRun{progress: progress[i], yield: yield[i], abort: abort[i], acks: acks[2*i : 2*i+2], pausedBlocks: paused[i]}
		if i < 2 {
			runs[i].log = log[i*epochLogWords : (i+1)*epochLogWords]
			runs[i].out = out[i*2*64*4 : (i+1)*2*64*4]
		}
	}
	return runs
}

// epochProblems returns what is wrong with runs.
func epochProblems(runs [3]epochRun) []string {
	var bad []string
	add := func(format string, args ...any) { bad = append(bad, fmt.Sprintf(format, args...)) }
	const iters = 8

	// blocks returns each background CTA's block count from its
	// accumulators, which every thread of the CTA must agree on.
	blocks := func(name string, r epochRun) []uint32 {
		var n []uint32
		for cta := range 2 {
			v := r.out[cta*64*4]
			b := uint32(v) / (16 * iters)
			if float32(16*iters*b) != v {
				add("%s: CTA %d accumulator %g is not a whole number of blocks", name, cta, v)
			}
			for i, x := range r.out[cta*64*4 : (cta+1)*64*4] {
				if x != v {
					add("%s: CTA %d thread %d accumulator %g, thread 0 has %g", name, cta, i/4, x, v)
					break
				}
			}
			n = append(n, b)
		}
		return n
	}

	for i, r := range runs {
		if r.pausedBlocks != 0 {
			add("launch %d: %d blocks finished while the CTA's ack held a pause epoch", i, r.pausedBlocks)
		}
	}

	// Launch 0: three pauses, each seen in order by both CTAs, with no
	// block between the last ack and the resume.
	r := runs[0]
	if r.log[0] < 2 {
		add("pauses: role ran %d blocks before the first pause, want 2", r.log[0])
	}
	for k := range 3 {
		l := r.log[1+9*k : 1+9*(k+1)]
		pw, rw := uint32(YieldEpoch*(2*k+1)), uint32(YieldEpoch*(2*k+2))
		if l[0] != 0 || l[1] != pw || l[2] != pw {
			add("pause %d: wait %#x, acks %d %d; want 0, acks %d", k+1, l[0], l[1], l[2], pw)
		}
		if l[3] != l[4] {
			add("pause %d: progress %d after both acks, %d later: a block started while paused", k+1, l[3], l[4])
		}
		if l[5] != 0 || l[6] != rw || l[7] != rw {
			add("resume %d: wait %#x, acks %d %d; want 0, acks %d", k+1, l[5], l[6], l[7], rw)
		}
		if l[8] < l[4]+2 {
			add("resume %d: progress %d, want at least %d: blocks did not restart", k+1, l[8], l[4]+2)
		}
	}
	if w := uint32(YieldEpoch*6 | YieldLeave); r.log[epochLogWords-1] != 0 || r.acks[0] != w || r.acks[1] != w {
		add("leave: wait %#x, acks %d %d; want 0, acks %d", r.log[epochLogWords-1], r.acks[0], r.acks[1], w)
	}
	if r.abort != 0 {
		add("pauses: abort word %d", r.abort)
	}
	if n := blocks("pauses", r); n[0]+n[1] != r.progress || r.progress >= 2<<12 {
		add("pauses: progress %d, CTA blocks %v: want them equal and short of the budget", r.progress, n)
	}

	// Launch 1: the budget is kept across a pause.
	r = runs[1]
	if l := r.log[1:10]; l[0] != 0 || l[1] != YieldEpoch || l[2] != YieldEpoch || l[3] != l[4] || l[5] != 0 {
		add("budget: pause log %v, want both CTAs paused and no block while paused", l)
	}
	if n := blocks("budget", r); r.progress != 12 || n[0] != 6 || n[1] != 6 {
		add("budget: progress %d, CTA blocks %v; want 12, 6 each: a resume must continue the budget", r.progress, n)
	}
	if w := uint32(2*YieldEpoch | YieldLeave); r.acks[0] != w || r.acks[1] != w {
		add("budget: acks %d %d after the budget ran out, want %d", r.acks[0], r.acks[1], w)
	}

	// Launch 2: paused before launch, so no block starts, and each CTA
	// leaves after the max pause.
	r = runs[2]
	if w := uint32(YieldEpoch | YieldLeave); r.progress != 0 || r.acks[0] != w || r.acks[1] != w {
		add("paused at launch: progress %d, acks %d %d; want 0 and %d", r.progress, r.acks[0], r.acks[1], w)
	}
	return bad
}

// TestBackgroundEpochHostEmu checks the pause and resume protocol under
// cudahostemu: each CTA acknowledges every pause and resume in order, no
// block starts between a pause's last ack and its resume, a resumed CTA
// continues its budget, the leave bit and a running-out budget are both
// acknowledged, and a word paused before launch starts no block.
func TestBackgroundEpochHostEmu(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	for _, p := range epochProblems(runEpochHostEmu(t, backgroundSource)) {
		t.Error(p)
	}
}

type epochMutant struct {
	name, old, new string
	host           bool
}

// epochMutants are faults the epoch tests must catch. Each replaces one
// string of backgroundSource. host says whether the host test must catch
// it; the others need a device.
var epochMutants = []epochMutant{
	{
		name: "never resume",
		old:  "            if (!cudamega_yield_paused(w)) {\n                return 0u;\n            }\n        }\n    }",
		new:  "        }\n    }",
		host: true,
	},
	{
		name: "ack before stopping",
		old:  "        cudamega_store_release_ack(ack, w);\n    }\n    *acked = w;\n",
		new: "        cudamega_store_release_ack(ack, w);\n    }\n" +
			"    if (cudamega_yield_paused(w) && *acked != (w | 0x80000000u)) {\n        *acked = w | 0x80000000u;\n        return 0u;\n    }\n" +
			"    *acked = w;\n",
		host: true,
	},
	{
		name: "skip one epoch",
		old:  "return (w & (CUDAMEGA_YIELD_LEAVE | CUDAMEGA_YIELD_EPOCH)) == CUDAMEGA_YIELD_EPOCH;",
		new:  "return (w & (CUDAMEGA_YIELD_LEAVE | 2u * CUDAMEGA_YIELD_EPOCH | CUDAMEGA_YIELD_EPOCH)) == CUDAMEGA_YIELD_EPOCH;",
		host: true,
	},
	{
		name: "drop the acquire",
		old:  `asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(yield) : "memory");`,
		new:  `v = *yield;`,
	},
}

// mutateBackground returns backgroundSource with mutant m applied, or
// fails if m's old string is not there exactly once.
func mutateBackground(t *testing.T, name, old, new string) string {
	t.Helper()
	if n := strings.Count(backgroundSource, old); n != 1 {
		t.Fatalf("mutant %q: old string occurs %d times, want 1", name, n)
	}
	return strings.Replace(backgroundSource, old, new, 1)
}

// epochEmuCatches names, for each host mutant, the problem that catches it
// on every schedule of the emulator's threads.
var epochEmuCatches = map[string]string{
	"never resume":        "blocks did not restart",
	"ack before stopping": "while the CTA's ack held a pause epoch",
	"skip one epoch":      "while the CTA's ack held a pause epoch",
}

// TestBackgroundEpochMutantsHostEmu checks that the host test fails for
// each host mutant.
func TestBackgroundEpochMutantsHostEmu(t *testing.T) {
	if testing.Short() {
		t.Skip("each mutant compiles and runs the emulator")
	}
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	for _, m := range epochMutants {
		src := mutateBackground(t, m.name, m.old, m.new)
		if !m.host {
			continue
		}
		want, ok := epochEmuCatches[m.name]
		if !ok {
			t.Fatalf("mutant %q has no entry in epochEmuCatches", m.name)
		}
		t.Run(m.name, func(t *testing.T) {
			t.Parallel()
			runs := runEpochHostEmu(t, src)
			bad := epochProblems(runs)
			if !slices.ContainsFunc(bad, func(p string) bool { return strings.Contains(p, want) }) {
				t.Fatalf("mutant %q: no problem containing %q, the check that catches it whatever the schedule; found %q", m.name, want, bad)
			}
			t.Logf("caught: %s", want)
		})
	}
}
