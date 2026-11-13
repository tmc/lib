package cudamega

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// runPartitionedHostEmu runs prog's kernel under cudahostemu with launch
// as the C++ launch statement and returns the bound buffers.
func runPartitionedHostEmu(t *testing.T, prog *PartitionedProgram, launch string, extra []cudahostemu.Buffer) (map[string][]byte, []float32, []int32, []int32) {
	t.Helper()
	src, entry, err := prog.KernelSource()
	if err != nil {
		t.Fatal(err)
	}
	weights := make([]float32, 64)
	for i := range weights {
		weights[i] = float32(math.Sin(float64(i+1)*0.23)) * 0.4
	}
	data := make([]int32, 32)
	for i := range data {
		data[i] = int32((i*7 + 5) % 31)
	}
	prompt := []int32{3, 11, 7, 19, 23, 5, 13, 29}
	f32 := func(v []float32) []byte {
		u := make([]uint32, len(v))
		for i, x := range v {
			u[i] = math.Float32bits(x)
		}
		return u32le(u...)
	}
	i32 := func(v []int32) []byte {
		u := make([]uint32, len(v))
		for i, x := range v {
			u[i] = uint32(x)
		}
		return u32le(u...)
	}
	n := len(weights)
	b16 := make([]uint16, n)
	for i, w := range weights {
		b16[i] = encodeBF16RNE(w)
	}
	bf16 := make([]byte, 2*n)
	for i, v := range b16 {
		bf16[2*i], bf16[2*i+1] = byte(v), byte(v>>8)
	}
	slots := int(prog.TrainSteps)*len(prog.TrainPhases) + int(prog.ServeTokens)*len(prog.ServePhases) + int(prog.SimFrames)*len(prog.SimPhases)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	res, err := cudahostemu.Run(ctx, t.TempDir(), cudahostemu.Program{
		Source: src,
		Launch: fmt.Sprintf(launch, entry),
		Flags:  []string{"-O1"},
		Buffers: append([]cudahostemu.Buffer{
			{Name: "w32", CType: "float", Data: f32(weights)},
			{Name: "m", CType: "float", Data: make([]byte, 4*n)},
			{Name: "v", CType: "float", Data: make([]byte, 4*n)},
			{Name: "grad", CType: "float", Data: make([]byte, 4*n)},
			{Name: "w_bf16", CType: "unsigned short", Data: bf16},
			{Name: "data_tokens", CType: "int", Data: i32(data)},
			{Name: "prompt_tokens", CType: "int", Data: i32(prompt)},
			{Name: "loss_hist", CType: "float", Data: make([]byte, 4*prog.TrainSteps)},
			{Name: "served_tokens", CType: "int", Data: make([]byte, 4*prog.ServeTokens)},
			{Name: "frame_checksums", CType: "unsigned int", Data: make([]byte, 4*prog.SimFrames)},
			{Name: "frame_rgb", CType: "unsigned char", Data: make([]byte, partitionFrameBytes)},
			{Name: "counters", CType: "unsigned int", Data: make([]byte, 4*16)},
			{Name: "phase_done", CType: "int", Data: make([]byte, 4*slots)},
		}, extra...),
	})
	if err != nil {
		t.Fatal(err)
	}
	return res, weights, data, prompt
}

// partitionedEmuArgs are the partitioned kernel's arguments as the
// buffers runPartitionedHostEmu binds, with acks as the yield acks.
const partitionedEmuArgs = `w32, m, v, grad, w_bf16, data_tokens, prompt_tokens, loss_hist, served_tokens,
    frame_checksums, frame_rgb, counters, phase_done, %s, 64u, 32u, 8u`

// TestPartitionedKernelHostEmu runs the partitioned kernel with every CTA
// at once, with and without a background role, and checks its train,
// serve and sim work against [PartitionedProgram.SimulateCPU] bit for bit,
// except served tokens, which depend on timing: the serve role reads the
// BF16 weights while the train role updates them.
func TestPartitionedKernelHostEmu(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	for _, bg := range []uint32{0, 1} {
		t.Run(fmt.Sprintf("background=%d", bg), func(t *testing.T) {
			t.Parallel()
			split := RoleSplit{TrainSMs: 2, ServeSMs: 1, SimSMs: 1, BackgroundSMs: bg, BlocksPerSM: 1, ThreadsPerCTA: 64}
			prog, err := DefaultPartitionedProgram(split, 3, 3, 2)
			if err != nil {
				t.Fatal(err)
			}
			prog.Background = BackgroundTile{Iters: 4, Budget: 1 << 20}
			n := split.TotalCTAs()
			launch := fmt.Sprintf("eg_emu_launch_cluster(dim3(%d), dim3(64), 0, %d, %%s, "+partitionedEmuArgs+")", n, n, "(unsigned int*)nullptr")
			res, w, d, p := runPartitionedHostEmu(t, prog, launch, nil)
			want, err := prog.SimulateCPU(w, d, p)
			if err != nil {
				t.Fatal(err)
			}
			c := leU32(res["counters"])
			if c[7] != 0 {
				t.Fatalf("abort code %d; counters %v", c[7], c)
			}
			if int(c[3]) != want.TrainStepsDone || int(c[5]) != want.ServeTasksDone || int(c[6]) != want.SimFramesDone {
				t.Errorf("train steps %d, serve tasks %d, sim frames %d; want %d, %d, %d",
					c[3], c[5], c[6], want.TrainStepsDone, want.ServeTasksDone, want.SimFramesDone)
			}
			if got := leU32(res["frame_checksums"]); !slices.Equal(got, want.FrameChecksums) {
				t.Errorf("frame checksums %v, want %v", got, want.FrameChecksums)
			}
			if got := leF32(res["w32"]); !slices.Equal(got, want.UpdatedWeights) {
				t.Errorf("updated weights differ from SimulateCPU: %v, want %v", got[:4], want.UpdatedWeights[:4])
			}
			if got := leF32(res["loss_hist"]); !slices.Equal(got, want.LossHistory) {
				t.Errorf("loss history %v, want %v", got, want.LossHistory)
			}
			if got := leU16(res["w_bf16"]); !slices.Equal(got, want.WorkingBF16) {
				t.Error("BF16 weights differ from SimulateCPU")
			}
			if bg != 0 && c[9] == 0 {
				t.Error("the background role ran no block")
			}
		})
	}
}

// partitionedYieldEmuLaunch runs the partitioned kernel with every CTA at
// once beside a host thread that plays [Yield] on its yield word,
// counters[8], and acks, while the foreground runs. It logs
//
//	0 1 if two background blocks ran before the pause
//	1 the pause wait: 0, or 1 if it timed out
//	2, 3 background blocks (counters[9]) after the acks and after the hold
//	4 foreground CTAs done (counters[10]) when the acks arrived
//	5 the resume wait
//	6 the wait for every CTA to leave
//	7 the wait for two more blocks after the resume
//	8 the second pause wait, at epoch 6
//	9, 10 background blocks after its acks and after the hold
//	11 the second resume wait, and 12 foreground CTAs done by then
//	13, 14 the two holds: 0, or 1 if they timed out
//	15 blocks the background CTA counted while its ack held a pause
//	   epoch (yieldEmuHooks)
//
// A hold ends when the background CTA has napped twice in its pause loop
// (yieldEmuNaps) or has run a block, not after a fixed time, so a role
// that does not pause is caught however the host schedules the CTA's
// threads: it runs a block, or it neither naps nor runs and the hold
// times out.
const partitionedYieldEmuLaunch = `
    cudamega_emu_progress = counters + 9;
    cudamega_emu_acks = acks;
    std::thread host([&] {
        unsigned int* const yield = counters + 8;
        unsigned int* const progress = counters + 9;
        auto load = [](unsigned int* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); };
        auto wait = [&](auto done) {
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            while (!done()) {
                if (std::chrono::steady_clock::now() > end) return 1u;
                std::this_thread::yield();
            }
            return 0u;
        };
        auto acked = [&](unsigned int w) {
            return [&, w] {
                for (int i = 0; i < CTAS; ++i) {
                    const unsigned int a = load(&acks[i]);
                    if ((a & 1u) == 0u && a != w) return false;
                }
                return true;
            };
        };
        elog[0] = wait([&] { return load(progress) >= 2u; }) == 0u;
        __atomic_store_n(yield, 2u, __ATOMIC_RELEASE);
        elog[1] = wait(acked(2u));
        elog[4] = load(counters + 10);
        auto hold = [&](unsigned int p) {
            const unsigned int n = load(&cudamega_emu_naps[BG_CTA]);
            return wait([&] { return load(progress) != p || load(&cudamega_emu_naps[BG_CTA]) >= n + 2u; });
        };
        elog[2] = load(progress);
        elog[13] = hold(elog[2]);
        elog[3] = load(progress);
        __atomic_store_n(yield, 4u, __ATOMIC_RELEASE);
        elog[5] = wait(acked(4u));
        elog[7] = wait([&] { return load(progress) >= elog[3] + 2u; });
        __atomic_store_n(yield, 6u, __ATOMIC_RELEASE);
        elog[8] = wait(acked(6u));
        elog[9] = load(progress);
        elog[14] = hold(elog[9]);
        elog[10] = load(progress);
        __atomic_store_n(yield, 8u, __ATOMIC_RELEASE);
        elog[11] = wait(acked(8u));
        elog[12] = load(counters + 10);
        elog[6] = wait(acked(1u));
        elog[15] = __atomic_load_n(&cudamega_emu_paused_blocks, __ATOMIC_RELAXED);
    });
    eg_emu_launch_cluster(dim3(CTAS), dim3(64), 0, CTAS, %s, ` + partitionedEmuArgsAcks + `);
    host.join()`

const partitionedEmuArgsAcks = `w32, m, v, grad, w_bf16, data_tokens, prompt_tokens, loss_hist, served_tokens,
    frame_checksums, frame_rgb, counters, phase_done, acks, 64u, 32u, 8u`

// TestPartitionedKernelYieldHostEmu pauses and resumes the partitioned
// kernel's own background role from a host thread while its foreground
// runs, and checks that the role acknowledges both, runs no block while
// paused, and leaves when the foreground does; and that the foreground's
// work still matches [PartitionedProgram.SimulateCPU].
func TestPartitionedKernelYieldHostEmu(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	for _, p := range partitionedKernelYieldProblems(t, backgroundSource) {
		t.Error(p)
	}
}

// TestPartitionedKernelYieldHostEmuMutants checks that
// TestPartitionedKernelYieldHostEmu fails for each host mutant of the role.
func TestPartitionedKernelYieldHostEmuMutants(t *testing.T) {
	if testing.Short() {
		t.Skip("each mutant compiles and runs the emulator")
	}
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	for _, m := range epochMutants {
		if !m.host {
			continue
		}
		t.Run(m.name, func(t *testing.T) {
			t.Parallel()
			want, ok := yieldEmuCatches[m.name]
			if !ok {
				t.Fatalf("mutant %q has no entry in yieldEmuCatches", m.name)
			}
			bad := partitionedKernelYieldProblems(t, mutateBackground(t, m.name, m.old, m.new))
			if !slices.ContainsFunc(bad, func(p string) bool { return strings.Contains(p, want) }) {
				t.Fatalf("mutant %q: no problem containing %q, the check that catches it whatever the schedule; found %q", m.name, want, bad)
			}
			t.Logf("caught: %s", want)
		})
	}
}

// yieldEmuHooks instruments the role in the emulator by wrapping two
// calls it makes. __nanosleep, which the background role calls only in
// its pause loop, counts each CTA's naps, so the host can see that a
// paused CTA is in that loop. atomicAdd on the progress word, by which
// the background CTA counts a finished block, records in
// cudamega_emu_paused_blocks each block counted while the CTA's ack holds
// a pause epoch: the CTA itself records that it ran a block it had
// promised not to run, at the moment it ran it, so no schedule of the
// host's threads can hide it.
const yieldEmuHooks = `
static unsigned int cudamega_emu_naps[CTAS];
static unsigned int cudamega_emu_paused_blocks;
static unsigned int* cudamega_emu_progress;
static unsigned int* cudamega_emu_acks;
inline void cudamega_emu_nap(unsigned int ns) {
    if (threadIdx.x == 0u) __atomic_add_fetch(&cudamega_emu_naps[blockIdx.x], 1u, __ATOMIC_RELEASE);
    __nanosleep(ns);
}
template <typename T, typename U> T cudamega_emu_add(T* p, U v) {
    if ((void*)p == (void*)cudamega_emu_progress && cudamega_emu_acks != nullptr) {
        const unsigned int a = __atomic_load_n(&cudamega_emu_acks[blockIdx.x], __ATOMIC_RELAXED);
        if ((a & 3u) == 2u) { // a pause epoch: CUDAMEGA_YIELD_EPOCH set, CUDAMEGA_YIELD_LEAVE clear
            __atomic_add_fetch(&cudamega_emu_paused_blocks, 1u, __ATOMIC_RELAXED);
        }
    }
    return atomicAdd(p, v);
}
#define __nanosleep(ns) cudamega_emu_nap(ns)
#define atomicAdd(p, v) cudamega_emu_add(p, v)
`

// yieldEmuCatches names, for each host mutant, the problem that catches
// it on every schedule of the emulator's threads. A block run after a
// pause ack is recorded by the CTA as it runs; a role that never resumes
// runs no block, and the wait for one times out.
var yieldEmuCatches = map[string]string{
	"never resume":        "resume: no two background blocks ran after it",
	"ack before stopping": "while the CTA's ack held a pause epoch",
	"skip one epoch":      "while the CTA's ack held a pause epoch",
}

// partitionedKernelYieldProblems runs partitionedYieldEmuLaunch with src as
// the role source and returns what is wrong.
func partitionedKernelYieldProblems(t *testing.T, src string) []string {
	t.Helper()
	split := RoleSplit{TrainSMs: 2, ServeSMs: 1, SimSMs: 1, BackgroundSMs: 1, BlocksPerSM: 1, ThreadsPerCTA: 64}
	prog, err := DefaultPartitionedProgram(split, 64, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	prog.Background = BackgroundTile{Iters: 4, Budget: 1 << 20}
	n := split.TotalCTAs()
	acks := make([]uint32, n)
	for i := range acks {
		acks[i] = yieldAckUnset
	}
	bg := (split.ServeSMs + split.SimSMs) * split.BlocksPerSM
	prog.roleSource = "#include <thread>\n" + fmt.Sprintf("#define CTAS %d\n#define BG_CTA %d\n", n, bg) + yieldEmuHooks + src
	res, w, d, p := runPartitionedHostEmu(t, prog, partitionedYieldEmuLaunch, []cudahostemu.Buffer{
		{Name: "acks", CType: "unsigned int", Data: u32le(acks...)},
		{Name: "elog", CType: "unsigned int", Data: make([]byte, 4*16)},
	})
	want, err := prog.SimulateCPU(w, d, p)
	if err != nil {
		t.Fatal(err)
	}
	l, c := leU32(res["elog"]), leU32(res["counters"])
	t.Logf("elog %v, counters %v", l, c)
	var bad []string
	add := func(format string, args ...any) { bad = append(bad, fmt.Sprintf(format, args...)) }
	if c[7] != 0 {
		add("abort code %d", c[7])
	}
	if l[0] != 1 || l[1] != 0 {
		add("pause: two blocks before it %d, wait %d; want 1, 0", l[0], l[1])
	}
	if l[2] != l[3] {
		add("pause: background blocks %d after the acks, %d after the hold: a block ran while paused", l[2], l[3])
	}
	if l[15] != 0 {
		add("%d background blocks finished while the CTA's ack held a pause epoch", l[15])
	}
	if l[13] != 0 || l[14] != 0 {
		add("holds timed out (%d, %d): the background CTA neither napped in its pause loop nor ran a block", l[13], l[14])
	}
	if fg := n - split.BackgroundSMs; l[4] >= fg {
		add("all %d foreground CTAs were done when the pause was acknowledged; raise the train steps", fg)
	}
	if l[7] != 0 {
		add("resume: no two background blocks ran after it")
	}
	if l[8] != 0 || l[9] != l[10] || l[11] != 0 {
		add("second pause: wait %d, background blocks %d then %d, resume wait %d; want 0, equal, 0", l[8], l[9], l[10], l[11])
	}
	if fg := n - split.BackgroundSMs; l[12] >= fg {
		add("all %d foreground CTAs were done by the second resume; raise the train steps", fg)
	}
	if l[5] != 0 || l[6] != 0 {
		add("resume wait %d, leave wait %d; want 0, 0", l[5], l[6])
	}
	for i, a := range leU32(res["acks"]) {
		if a&YieldLeave == 0 {
			add("CTA %d ack %#x has no leave bit", i, a)
		}
	}
	if int(c[3]) != want.TrainStepsDone || int(c[6]) != want.SimFramesDone {
		add("train steps %d, sim frames %d; want %d, %d", c[3], c[6], want.TrainStepsDone, want.SimFramesDone)
	}
	if got := leF32(res["w32"]); !slices.Equal(got, want.UpdatedWeights) {
		add("updated weights differ from SimulateCPU")
	}
	return bad
}

func leU16(b []byte) []uint16 {
	v := make([]uint16, len(b)/2)
	for i := range v {
		v[i] = uint16(b[2*i]) | uint16(b[2*i+1])<<8
	}
	return v
}
