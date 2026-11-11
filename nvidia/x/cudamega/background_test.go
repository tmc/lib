package cudamega

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

func TestBackgroundTileNorm(t *testing.T) {
	for _, bt := range []BackgroundTile{
		{Iters: 1<<20 + 1},
		{Budget: 1<<20 + 1},
		{MaxPause: -1},
	} {
		if _, err := bt.norm(); err == nil {
			t.Errorf("%+v: norm returned no error", bt)
		}
	}
	bt, err := BackgroundTile{}.norm()
	if err != nil || bt.Iters != 64 || bt.Budget != 1<<16 || bt.MaxPause != time.Second {
		t.Errorf("zero BackgroundTile normalizes to %+v, %v; want iters 64, budget %d, max pause 1s", bt, err, 1<<16)
	}
	if got, want := (BackgroundTile{Iters: 64}).BlockFLOPs(128), int64(4*64*4096); got != want {
		t.Errorf("BlockFLOPs %d, want %d", got, want)
	}
}

func TestRoleForSMBackground(t *testing.T) {
	split := RoleSplit{TrainSMs: 2, ServeSMs: 2, SimSMs: 1, BackgroundSMs: 2, BlocksPerSM: 1, ThreadsPerCTA: 64}
	if err := split.Validate(); err != nil {
		t.Fatal(err)
	}
	if got := split.TotalSMs(); got != 7 {
		t.Fatalf("TotalSMs %d, want 7", got)
	}
	want := []Role{RoleServe, RoleServe, RoleSim, RoleBackground, RoleBackground, RoleTrain, RoleTrain, RoleServe}
	for sm, w := range want {
		if got := split.RoleForSM(uint32(sm)); got != w {
			t.Errorf("RoleForSM(%d) = %v, want %v", sm, got, w)
		}
	}
	if s := RoleBackground.String(); s != "background" {
		t.Errorf("RoleBackground.String() = %q", s)
	}
}

// The test kernels run the role in two ways. bg_preset runs it with its
// words set before launch. bg_corun is launched as one cluster, so that
// its CTAs run at once: CTAs 0 and 1 are foreground and leave through
// cudamega_foreground_exit, CTA 1 only once the background CTAs have done
// four blocks between them; CTAs 2 and 3 run the role until the yield
// word that the last foreground CTA raises.
const bgEmuKernels = `
__global__ void bg_preset(const unsigned int* pad, unsigned int* progress, unsigned int* yield,
                          unsigned int* abort, unsigned long long budget, float* out) {
    CUDAHOSTEMU_SHARED(unsigned int, stop, [1]);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    cudamega_background_role(pad, progress, yield, nullptr, abort, nullptr, budget, 8u, 1000000000ull, acc, stop);
    const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = 0; i < 4; ++i) out[4 * t + i] = acc[i];
}

__global__ void bg_corun(const unsigned int* pad, unsigned int* progress, unsigned int* yield,
                         unsigned int* abort, unsigned int* fg_done, float* out,
                         unsigned int* cause, unsigned int* starved) {
    CUDAHOSTEMU_SHARED(unsigned int, stop, [1]);
    const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x < 2u) {
        if (blockIdx.x == 1u && threadIdx.x == 0u) {
            long n = 0;
            while (__atomic_load_n(progress, __ATOMIC_ACQUIRE) < 4u && ++n < (1l << 26)) __nanosleep(100);
            starved[0] = __atomic_load_n(progress, __ATOMIC_ACQUIRE) < 4u;
        }
        cudamega_foreground_exit(fg_done, 2u, yield);
        return;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned int c = cudamega_background_role(pad, progress, yield, nullptr, abort, nullptr, 1ull << 12, 8u, 1000000000ull, acc, stop);
    if (threadIdx.x == 0u) cause[blockIdx.x] = c;
    for (int i = 0; i < 4; ++i) out[4 * t + i] = acc[i];
}
`

const bgEmuLaunch = `
    for (int c = 0; c < 3; ++c) {
        eg_emu_launch(dim3(2), dim3(64), 0, bg_preset, pad, &progress[c], &yield[c], &abort[c], budget[c], &out[c * 2 * 64 * 4]);
    }
    eg_emu_launch_cluster(dim3(4), dim3(64), 0, 4, bg_corun, pad, &progress[3], &yield[3], &abort[3], fg_done,
                          &out[3 * 2 * 64 * 4], cause, starved)
`

// TestBackgroundRoleHostEmu runs the role under cudahostemu with a pad of
// BF16 ones, so that each block adds 16·8 to every accumulator:
//
//   - with no yield and a budget of 3, each CTA does 3 blocks;
//   - with the yield word set before launch, no CTA starts any of its 5;
//   - with an abort cause set before launch, no CTA starts any of its 5;
//   - beside two foreground CTAs, the role runs until the second one
//     leaves, and its CTAs' blocks sum to what progress counts.
func TestBackgroundRoleHostEmu(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	const iters = 8
	pad := make([]uint32, BackgroundPadWords)
	for i := range pad {
		pad[i] = 0x3f803f80 // two BF16 ones
	}
	const threads = 2 * 64
	res, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{
		Source: backgroundSource + bgEmuKernels,
		Launch: bgEmuLaunch,
		Buffers: []cudahostemu.Buffer{
			{Name: "pad", CType: "unsigned int", Data: u32le(pad...)},
			{Name: "progress", CType: "unsigned int", Data: u32le(0, 0, 0, 0)},
			{Name: "yield", CType: "unsigned int", Data: u32le(0, 1, 0, 0)},
			{Name: "abort", CType: "unsigned int", Data: u32le(0, 0, 42, 0)},
			{Name: "budget", CType: "unsigned long long", Data: u64le(3, 5, 5)},
			{Name: "fg_done", CType: "unsigned int", Data: u32le(0)},
			{Name: "out", CType: "float", Data: cudahostemu.Poison(4 * 4 * (3*threads + 4*64))},
			{Name: "cause", CType: "unsigned int", Data: cudahostemu.Poison(4 * 4)},
			{Name: "starved", CType: "unsigned int", Data: cudahostemu.Poison(4)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	progress, out := leU32(res["progress"]), leF32(res["out"])
	for c, tt := range []struct {
		name   string
		blocks uint32 // per CTA
	}{
		{"budget 3", 3},
		{"yield before launch", 0},
		{"abort before launch", 0},
	} {
		if got := progress[c]; got != 2*tt.blocks {
			t.Errorf("%s: progress %d, want %d", tt.name, got, 2*tt.blocks)
		}
		want := float32(16 * iters * tt.blocks)
		for i, v := range out[c*threads*4 : (c+1)*threads*4] {
			if v != want {
				t.Errorf("%s: thread %d accumulator %d is %g, want %g", tt.name, i/4, i%4, v, want)
				break
			}
		}
	}
	if got := leU32(res["abort"])[2]; got != 42 {
		t.Errorf("abort word %d after the role, want 42 unchanged", got)
	}

	if leU32(res["starved"])[0] != 0 {
		t.Fatal("corun: the role stopped before the last foreground CTA left")
	}
	if got := leU32(res["yield"])[3]; got != 1 {
		t.Errorf("corun: yield word %d after both foreground CTAs left, want 1", got)
	}
	var sum uint32
	corun := out[3*threads*4:]
	for cta := 2; cta < 4; cta++ {
		if c := leU32(res["cause"])[cta]; c != 0 {
			t.Errorf("corun: CTA %d role returned %d, want 0: a yield is not a cause", cta, c)
		}
		v := corun[cta*64*4]
		n := uint32(v) / (16 * iters)
		if float32(16*iters*n) != v {
			t.Fatalf("corun: CTA %d accumulator %g is not a whole number of blocks", cta, v)
		}
		sum += n
	}
	if got := progress[3]; got < 4 || got != sum || got >= 2<<12 {
		t.Errorf("corun: progress %d, CTA blocks sum to %d; want them equal, at least 4 and short of the budget", got, sum)
	}
}

// TestBackgroundRoleReadsOnce checks that the role reads each word once,
// inside its block loop, and that the partitioned kernel runs it as the
// background role, raising the yield word from the foreground's exit.
func TestBackgroundRoleReadsOnce(t *testing.T) {
	role := backgroundSource[strings.Index(backgroundSource, "__device__ unsigned int cudamega_background_role("):]
	loop := role[strings.Index(role, "while (blocks < budget)"):]
	for _, read := range []string{"atomicAdd(abort, 0u)", "cudamega_load_acquire_yield(yield)"} {
		if strings.Count(role, read) != 1 || !strings.Contains(loop, read) {
			t.Errorf("role reads %s other than once in its block loop", read)
		}
	}

	split := RoleSplit{TrainSMs: 2, ServeSMs: 1, SimSMs: 1, BackgroundSMs: 1, BlocksPerSM: 1, ThreadsPerCTA: 64}
	prog, err := DefaultPartitionedProgram(split, 2, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	prog.Background = BackgroundTile{Iters: 32, Budget: 1000}
	src, _, err := prog.KernelSource()
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"constexpr unsigned int BACKGROUND_SMS = 1u;",
		"constexpr unsigned int BG_ITERS = 32u;",
		"constexpr unsigned long long BG_BUDGET = 1000ull;",
		"if (sm_mod < SERVE_SMS + SIM_SMS + BACKGROUND_SMS) return ROLE_BACKGROUND;",
		"} else if (role == ROLE_BACKGROUND) {\n        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n        cudamega_background_role(cudamega_bg_pad, background_blocks, yield_word, leave_word, abort_code, yield_ack,",
		"constexpr unsigned long long BG_MAX_PAUSE_NS = 1000000000ull;",
		"cudamega_foreground_exit(foreground_done, TOTAL_CTAS - BACKGROUND_SMS * BLOCKS_PER_SM, leave_word);",
		"atomicAdd(background_sum, (unsigned int)acc[0]);",
	} {
		if !strings.Contains(src, want) {
			t.Errorf("KernelSource missing %q", want)
		}
	}
	prog.Background.Iters = 1<<20 + 1
	if _, _, err := prog.KernelSource(); err == nil {
		t.Error("KernelSource accepted iters over 1<<20")
	}
}

func u32le(v ...uint32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], x)
	}
	return b
}

func u64le(v ...uint64) []byte {
	b := make([]byte, 8*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint64(b[8*i:], x)
	}
	return b
}

func leU32(b []byte) []uint32 {
	v := make([]uint32, len(b)/4)
	for i := range v {
		v[i] = binary.LittleEndian.Uint32(b[4*i:])
	}
	return v
}

func leF32(b []byte) []float32 {
	v := leU32(b)
	f := make([]float32, len(v))
	for i, x := range v {
		f[i] = math.Float32frombits(x)
	}
	return f
}

// TestBackgroundKernelHostEmu runs [BackgroundKernelSource] under
// cudahostemu: two CTAs, a budget of 3 blocks of 8 iterations, with no
// yield and then with the yield word set before launch.
func TestBackgroundKernelHostEmu(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	res, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{
		Source: BackgroundKernelSource(),
		Launch: "eg_emu_launch(dim3(2), dim3(64), 0, " + BackgroundKernelEntry + ", words, nullptr, 3ull, 8u, 1000000000ull);\n" +
			"    eg_emu_launch(dim3(2), dim3(64), 0, " + BackgroundKernelEntry + ", &words[4], nullptr, 3ull, 8u, 1000000000ull)",
		Buffers: []cudahostemu.Buffer{{Name: "words", CType: "unsigned int", Data: u32le(0, 0, 0, 0, 0, 1, 0, 0)}},
	})
	if err != nil {
		t.Fatal(err)
	}
	w := leU32(res["words"])
	if w[0] != 6 || w[3] != 2*16*8*3 {
		t.Errorf("words %v: want progress 6 and accumulator sum %d", w[:4], 2*16*8*3)
	}
	if w[4] != 0 || w[7] != 0 {
		t.Errorf("yield before launch: words %v, want no blocks run", w[4:])
	}
}

func TestBackgroundTrafficNorm(t *testing.T) {
	for _, tt := range []struct {
		name string
		tile BackgroundTile
		ok   bool
	}{
		{"none", BackgroundTile{}, true},
		{"none with footprint", BackgroundTile{Footprint: 4096}, false},
		{"none with read bytes", BackgroundTile{ReadBytes: 2048}, false},
		{"none with sleep", BackgroundTile{SleepNs: 1000}, false},
		{"sleep", BackgroundTile{Traffic: TrafficSleep, SleepNs: 1000}, true},
		{"sleep of zero", BackgroundTile{Traffic: TrafficSleep}, false},
		{"sleep too long", BackgroundTile{Traffic: TrafficSleep, SleepNs: maxSleepNs + 1}, false},
		{"sleep with iters", BackgroundTile{Traffic: TrafficSleep, SleepNs: 1000, Iters: 8}, false},
		{"sleep with reads", BackgroundTile{Traffic: TrafficSleep, SleepNs: 1000, Footprint: 4096, ReadBytes: 2048}, false},
		{"l2", BackgroundTile{Traffic: TrafficL2, Footprint: 4096, ReadBytes: 2048}, true},
		{"l2 footprint equal to reads", BackgroundTile{Traffic: TrafficL2, Footprint: 2048, ReadBytes: 2048}, true},
		{"l2 no reads", BackgroundTile{Traffic: TrafficL2, Footprint: 4096}, false},
		{"l2 reads not a multiple of 2048", BackgroundTile{Traffic: TrafficL2, Footprint: 4096, ReadBytes: 1024}, false},
		{"l2 reads too many", BackgroundTile{Traffic: TrafficL2, Footprint: 1 << 30, ReadBytes: maxReadBytes + 2048}, false},
		{"l2 footprint under reads", BackgroundTile{Traffic: TrafficL2, Footprint: 2032, ReadBytes: 2048}, false},
		{"l2 footprint not a multiple of 16", BackgroundTile{Traffic: TrafficL2, Footprint: 4100, ReadBytes: 2048}, false},
		{"l2 footprint too large", BackgroundTile{Traffic: TrafficL2, Footprint: maxFootprint + 16, ReadBytes: 2048}, false},
		{"l2 with sleep", BackgroundTile{Traffic: TrafficL2, Footprint: 4096, ReadBytes: 2048, SleepNs: 1}, false},
		{"dram", BackgroundTile{Traffic: TrafficDRAM, Footprint: 1 << 30, ReadBytes: 4096}, true},
		{"dram no footprint", BackgroundTile{Traffic: TrafficDRAM, ReadBytes: 4096}, false},
		{"unknown traffic", BackgroundTile{Traffic: TrafficDRAM + 1}, false},
	} {
		got, err := tt.tile.norm()
		if (err == nil) != tt.ok {
			t.Errorf("%s: norm(%+v) error %v, want ok %v", tt.name, tt.tile, err, tt.ok)
		}
		if err == nil && tt.tile.Traffic == TrafficSleep && got.Iters != 0 {
			t.Errorf("%s: norm set iters %d, want a sleep tile to keep 0", tt.name, got.Iters)
		}
	}
	if bt, err := (BackgroundTile{Traffic: TrafficL2, Footprint: 4096, ReadBytes: 2048}).norm(); err != nil || bt.Iters != 64 {
		t.Errorf("l2 tile with iters 0 normalizes to %+v, %v; want iters 64", bt, err)
	}
	if _, err := (BackgroundTile{Traffic: TrafficL2, Footprint: 4096, ReadBytes: 2048}).normCompute(); err == nil {
		t.Error("normCompute accepted an l2 tile: the partitioned role runs no traffic")
	}

	dram := BackgroundTile{Traffic: TrafficDRAM, Footprint: 48 * 4096, ReadBytes: 4096}
	for _, tt := range []struct {
		tile BackgroundTile
		ctas int
		ok   bool
	}{
		{dram, 48, true},
		{dram, 24, true},
		{dram, 47, false}, // footprint does not divide
		{dram, 96, false}, // a slice of 2048 bytes is under ReadBytes
		{dram, 0, false},
		{BackgroundTile{Traffic: TrafficDRAM, Footprint: 2*2048 + 16, ReadBytes: 2048}, 2, false}, // 2056-byte slices
		{BackgroundTile{Traffic: TrafficDRAM, Footprint: 3 * 2048, ReadBytes: 2048}, 2, true},     // a slice need not hold whole blocks
		{BackgroundTile{Traffic: TrafficL2, Footprint: 4096, ReadBytes: 2048}, 47, true},
	} {
		if err := tt.tile.checkGrid(tt.ctas); (err == nil) != tt.ok {
			t.Errorf("checkGrid(%+v, %d) error %v, want ok %v", tt.tile, tt.ctas, err, tt.ok)
		}
	}
}

// TestBackgroundTrafficKernelHostEmu runs [BackgroundTrafficKernelSource]
// under cudahostemu, two CTAs of 128 threads reading 2048 bytes a block
// from buffers whose 16-byte vector v holds four words of v+1, so that
// the sum in the fourth word shows which vectors each CTA read. The
// footprints are not multiples of the reads, so blocks wrap mid-read:
//
//   - l2, 2560 bytes, budget 3: both CTAs walk the one buffer from
//     their own starts, wrapping;
//   - dram, 6144 bytes, budget 3: each CTA walks and wraps its half;
//   - l2 with the yield word, and then an abort cause, set before launch:
//     no block runs and nothing is read;
//   - sleep, budget 3: no mma.sync and no reads, and by the host's clock
//     a launch sleeping 40 ms a block takes at least 120 ms, three times
//     what one sleeping 1 ns a block takes under the emulator.
func TestBackgroundTrafficKernelHostEmu(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	const (
		iters   = 8
		readVec = 2048 / 16
		sleepNs = 40_000_000
	)
	vectors := func(n int) []uint32 {
		w := make([]uint32, 4*n)
		for i := range w {
			w[i] = uint32(i/4 + 1)
		}
		return w
	}
	launch := func(words int, traffic BackgroundTraffic, buf string, footprint int, iters, sleep uint32) string {
		return fmt.Sprintf("eg_emu_launch(dim3(2), dim3(128), 0, %s, &words[%d], nullptr, 3ull, %du, 1000000000ull, %du, (const uint4*)%s, %dull, 2048u, %du);\n",
			BackgroundTrafficKernelEntry, 4*words, iters, uint32(traffic), buf, footprint, sleep)
	}
	timed := func(i int, sleep uint32) string {
		return "{ auto t0 = std::chrono::steady_clock::now();\n" +
			launch(4+i, TrafficSleep, "l2buf", 0, 0, sleep) +
			fmt.Sprintf("elapsed[%d] = (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(); }\n", i)
	}
	src := launch(0, TrafficL2, "l2buf", 2560, iters, 0) +
		launch(1, TrafficDRAM, "drambuf", 6144, iters, 0) +
		launch(2, TrafficL2, "l2buf", 2560, iters, 0) +
		launch(3, TrafficL2, "l2buf", 2560, iters, 0) +
		timed(0, 1) + timed(1, sleepNs)
	res, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{
		Source: BackgroundTrafficKernelSource(),
		Launch: src,
		Buffers: []cudahostemu.Buffer{
			{Name: "words", CType: "unsigned int", Data: u32le(0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 42, 0, 0, 0, 0, 0, 0, 0, 0, 0)},
			{Name: "l2buf", CType: "unsigned int", Data: u32le(vectors(2560 / 16)...)},
			{Name: "drambuf", CType: "unsigned int", Data: u32le(vectors(6144 / 16)...)},
			{Name: "elapsed", CType: "unsigned long long", Data: u64le(0, 0)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	// read returns the sum of the words CTA c of 2 reads in 3 blocks of a
	// buffer of span vectors, from base on, starting at cursor.
	read := func(base, span, cursor int) uint32 {
		var sum uint32
		for range 3 {
			for k := range readVec {
				sum += 4 * uint32(base+(cursor+k)%span+1)
			}
			cursor = (cursor + readVec) % span
		}
		return sum
	}
	const acc = 2 * 16 * iters * 3 // thread 0's accumulator in each CTA
	w := leU32(res["words"])
	for _, tt := range []struct {
		name           string
		progress, sum  uint32
		words          []uint32
		wantAbortCause uint32
	}{
		{"l2", 6, acc + read(0, 160, 0) + read(0, 160, readVec), w[0:4], 0},
		{"dram", 6, acc + read(0, 192, 0) + read(192, 192, 0), w[4:8], 0},
		{"yield before launch", 0, 0, w[8:12], 0},
		{"abort before launch", 0, 0, w[12:16], 42},
		{"sleep 1 ns", 6, 0, w[16:20], 0},
		{"sleep", 6, 0, w[20:24], 0},
	} {
		if tt.words[0] != tt.progress || tt.words[3] != tt.sum || tt.words[2] != tt.wantAbortCause {
			t.Errorf("%s: words %v, want progress %d, abort %d and sum %d", tt.name, tt.words, tt.progress, tt.wantAbortCause, tt.sum)
		}
	}
	if e := leU64(res["elapsed"]); e[1] < 3*sleepNs {
		t.Errorf("sleep: 3 blocks of %d ns took %d ns, 3 blocks of 1 ns %d ns", sleepNs, e[1], e[0])
	}
}

func leU64(b []byte) []uint64 {
	v := make([]uint64, len(b)/8)
	for i := range v {
		v[i] = binary.LittleEndian.Uint64(b[8*i:])
	}
	return v
}
