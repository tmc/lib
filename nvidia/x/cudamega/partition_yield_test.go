package cudamega

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// TestPartitionedKernelYieldHostEmu runs the yield protocol on the
// partitioned kernel itself, whose foreground leaves when its work is
// done. This test runs it on a kernel whose foreground leaves on command,
// so it can make the foreground leave while the role is paused.
// bg_partitioned has foreground CTAs 0 and 1, which mark their acks left
// at the start, as the partitioned kernel does, wait for the go word and
// leave through cudamega_foreground_exit on a leave word, and background
// CTA 2, which runs the role with that leave word. A host thread plays
// [Yield]: it replaces the yield word with plain stores and reads the
// acks. It
//
//	waits for two background blocks, pauses, waits for the acks, holds
//	the pause for 20 ms, resumes, waits for the acks and two more blocks;
//	then, if late is set, pauses again, lets the foreground leave while
//	the role is paused, waits for the leave word, and resumes: a write
//	that, done to the leave bit of a shared word, would clear it;
//	otherwise lets the foreground leave
//
// and logs
//
//	0 1 if two blocks ran before the pause
//	1 the pause wait: 0, or 1 if it timed out
//	2, 3 background blocks after the acks and 20 ms later
//	4 the resume wait
//	5 background blocks once two more ran
//	6 the second pause wait, if late
//	7 the wait for every CTA to leave
const bgPartitionedKernel = `
__global__ void bg_partitioned(const unsigned int* pad, unsigned int* progress, unsigned int* yield,
                               unsigned int* leave, unsigned int* abort, unsigned int* acks,
                               unsigned int* fg_done, unsigned int* go, float* out) {
    CUDAHOSTEMU_SHARED(unsigned int, stop, [1]);
    if (blockIdx.x < 2u) {
        if (threadIdx.x == 0u) {
            cudamega_store_release_ack(acks + blockIdx.x, CUDAMEGA_YIELD_LEAVE);
            while (__atomic_load_n(go, __ATOMIC_ACQUIRE) == 0u) __nanosleep(100);
        }
        cudamega_foreground_exit(fg_done, 2u, leave);
        return;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    cudamega_background_role(pad, progress, yield, leave, abort, acks + blockIdx.x, 1ull << 20, 8u,
                             30000000000ull, acc, stop);
    for (int i = 0; i < 4; ++i) out[4 * threadIdx.x + i] = acc[i];
}
`

const bgPartitionedLaunch = `
    std::thread host([&] {
        auto load = [](unsigned int* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); };
        auto wait = [&](auto done) {
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
            while (!done()) {
                if (std::chrono::steady_clock::now() > end) return 1u;
                std::this_thread::yield();
            }
            return 0u;
        };
        auto acked = [&](unsigned int w) {
            return [&, w] {
                for (int i = 0; i < 3; ++i) {
                    const unsigned int a = load(&acks[i]);
                    if ((a & 1u) == 0u && a != w) return false;
                }
                return true;
            };
        };
        elog[0] = wait([&] { return load(progress) >= 2u; }) == 0u;
        __atomic_store_n(yield, 2u, __ATOMIC_RELEASE);
        elog[1] = wait(acked(2u));
        elog[2] = load(progress);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        elog[3] = load(progress);
        __atomic_store_n(yield, 4u, __ATOMIC_RELEASE);
        elog[4] = wait(acked(4u));
        wait([&] { return load(progress) >= elog[3] + 2u; });
        elog[5] = load(progress);
        if (LATE) {
            __atomic_store_n(yield, 6u, __ATOMIC_RELEASE);
            elog[6] = wait(acked(6u));
            __atomic_store_n(go, 1u, __ATOMIC_RELEASE);
            wait([&] { return load(leave) != 0u; });
            __atomic_store_n(yield, 8u, __ATOMIC_RELEASE);
        } else {
            __atomic_store_n(go, 1u, __ATOMIC_RELEASE);
        }
        elog[7] = wait(acked(1u));
        if (elog[7] != 0u) atomicExch(abort, 9u);
    });
    eg_emu_launch_cluster(dim3(3), dim3(64), 0, 3, bg_partitioned, pad, progress, yield, leave, abort, acks,
                          fg_done, go, out);
    host.join()`

// TestPartitionedYieldHostEmu checks the protocol the partitioned kernel
// uses with a host [Yield]: the background CTA acknowledges a host pause
// and resume and runs no block while paused, foreground CTAs count as
// acknowledged from the start, and the foreground's leave word ends the
// role even while it is paused and even after the host replaces the yield
// word.
func TestPartitionedYieldHostEmu(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	for _, late := range []bool{false, true} {
		t.Run(fmt.Sprintf("late=%v", late), func(t *testing.T) {
			t.Parallel()
			for _, p := range partitionedYieldProblems(t, backgroundSource, late) {
				t.Error(p)
			}
		})
	}
}

// partitionedYieldProblems runs bgPartitionedKernel with src as the
// background source and returns what is wrong.
func partitionedYieldProblems(t *testing.T, src string, late bool) []string {
	t.Helper()
	pad := make([]uint32, BackgroundPadWords)
	for i := range pad {
		pad[i] = 0x3f803f80
	}
	res, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{
		Source: fmt.Sprintf("#include <thread>\n#define LATE %v\n", late) + src + bgPartitionedKernel,
		Launch: bgPartitionedLaunch,
		Buffers: []cudahostemu.Buffer{
			{Name: "pad", CType: "unsigned int", Data: u32le(pad...)},
			{Name: "progress", CType: "unsigned int", Data: u32le(0)},
			{Name: "yield", CType: "unsigned int", Data: u32le(0)},
			{Name: "leave", CType: "unsigned int", Data: u32le(0)},
			{Name: "abort", CType: "unsigned int", Data: u32le(0)},
			{Name: "acks", CType: "unsigned int", Data: u32le(yieldAckUnset, yieldAckUnset, yieldAckUnset)},
			{Name: "fg_done", CType: "unsigned int", Data: u32le(0)},
			{Name: "go", CType: "unsigned int", Data: u32le(0)},
			{Name: "elog", CType: "unsigned int", Data: make([]byte, 4*8)},
			{Name: "out", CType: "float", Data: cudahostemu.Poison(4 * 4 * 64)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	var bad []string
	add := func(format string, args ...any) { bad = append(bad, fmt.Sprintf(format, args...)) }
	l, acks := leU32(res["elog"]), leU32(res["acks"])
	if l[0] != 1 {
		add("fewer than two background blocks ran before the pause")
	}
	if l[1] != 0 {
		add("pause: the acks did not reach 2")
	}
	if l[2] != l[3] {
		add("pause: background blocks %d after the acks, %d 20 ms later: a block ran while paused", l[2], l[3])
	}
	if l[4] != 0 || l[5] < l[3]+2 {
		add("resume: wait %d, background blocks %d; want 0 and at least %d", l[4], l[5], l[3]+2)
	}
	if late && l[6] != 0 {
		add("second pause: the acks did not reach 6")
	}
	if l[7] != 0 {
		add("leave: not every CTA left; acks %#x", acks)
	}
	for i, a := range acks {
		if a&YieldLeave == 0 {
			add("CTA %d ack %#x has no leave bit", i, a)
		}
	}
	if got := leU32(res["abort"])[0]; got != 0 {
		add("abort word %d", got)
	}
	if v, p := leF32(res["out"])[0], leU32(res["progress"])[0]; v != float32(16*8*p) {
		add("background accumulator %g, progress %d blocks", v, p)
	}
	return bad
}

// TestPartitionedYieldLeaveWordMutant checks that the test fails when the
// role ignores the leave word, as it would if the foreground set the
// leave bit of the yield word that the host replaces.
func TestPartitionedYieldLeaveWordMutant(t *testing.T) {
	if testing.Short() {
		t.Skip("compiles and runs the emulator")
	}
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	const old = "return leave != nullptr && cudamega_load_relaxed_ack(leave) != 0u ? CUDAMEGA_YIELD_LEAVE : 0u;"
	if strings.Count(backgroundSource, old) != 1 {
		t.Fatal("mutant does not apply")
	}
	src := strings.Replace(backgroundSource, old, "return 0u;", 1)
	bad := partitionedYieldProblems(t, src, true)
	if len(bad) == 0 {
		t.Fatal("the test passed a role that ignores the leave word")
	}
	t.Logf("caught: %s", bad[0])
}
