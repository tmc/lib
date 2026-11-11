package cudamega

import (
	"context"
	"encoding/binary"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

func TestBackgroundTileNorm(t *testing.T) {
	for _, bt := range []BackgroundTile{
		{Iters: 1<<20 + 1},
		{Budget: 1<<20 + 1},
	} {
		if _, err := bt.norm(); err == nil {
			t.Errorf("%+v: norm returned no error", bt)
		}
	}
	bt, err := BackgroundTile{}.norm()
	if err != nil || bt.Iters != 64 || bt.Budget != 1<<16 {
		t.Errorf("zero BackgroundTile normalizes to %+v, %v; want iters 64, budget %d", bt, err, 1<<16)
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
    cudamega_background_role(pad, progress, yield, abort, budget, 8u, acc, stop);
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
    const unsigned int c = cudamega_background_role(pad, progress, yield, abort, 1ull << 12, 8u, acc, stop);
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
	role := backgroundSource[strings.Index(backgroundSource, "cudamega_background_role("):]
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
		"} else if (role == ROLE_BACKGROUND) {\n        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n        cudamega_background_role(cudamega_bg_pad, background_blocks, yield_word, abort_code,",
		"cudamega_foreground_exit(foreground_done, gridDim.x - background_ctas(gridDim.x), yield_word);",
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
		Launch: "eg_emu_launch(dim3(2), dim3(64), 0, " + BackgroundKernelEntry + ", words, 3ull, 8u);\n" +
			"    eg_emu_launch(dim3(2), dim3(64), 0, " + BackgroundKernelEntry + ", &words[4], 3ull, 8u)",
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
