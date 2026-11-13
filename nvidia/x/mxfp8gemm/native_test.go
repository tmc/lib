package mxfp8gemm

import (
	"bytes"
	"cmp"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/internal/cudatool"
)

// The native test and benchmark run the kernel on a GPU, through a harness
// that nvcc builds from the kernel's source:
//
//	CUDATEST_NATIVE=1 go test -run GroupedGEMMNative -v ./x/mxfp8gemm
//	CUDATEST_NATIVE=1 go test -run '^$' -bench GroupedGEMMNative -benchtime 1x ./x/mxfp8gemm
//
// They need nvcc on PATH or in a toolkit install, and an sm_100a or sm_103a
// device (MXFP8GEMM_ARCH, default sm_103a), and they hold cudalock while
// they run. MXFP8GEMM_ITERS sets the benchmark's timed launches (50).

// harnessFill fills operands on the device from a seed; fillByte is its
// Go twin, so a check can rebuild any row without moving the operands.
const harnessFill = `
__host__ __device__ inline uint64_t mxg_mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// mxg_fill writes n bytes of tensor t (0 w, 1 w_sf, 2 x, 3 x_sf): E4M3
// bytes other than NaN, or for odd t E8M0 scales in 118..130.
__global__ void mxg_fill(uint8_t* p, size_t n, uint64_t seed, int t) {
    const uint64_t base = mxg_mix(seed * 4 + (uint64_t)t);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint64_t h = mxg_mix(base + i);
        uint8_t b = (uint8_t)h;
        if (t % 2) b = (uint8_t)(118 + (h >> 8) % 13);
        else if ((b & 0x7f) == 0x7f) b ^= 1;
        p[i] = b;
    }
}
`

// harnessMain is the harness's main, after the kernel's source and
// harnessFill. Its arguments are DIR X_ROWS GROUPS SEED ITERS MODE. It
// reads DIR/offsets.bin, and the operands from DIR/{w,w_sf,x,x_sf}.bin if
// SEED is 0 or else fills them from SEED; launches the kernel once; writes
// all of out to DIR/out.bin (MODE full) or the elements DIR/samples.bin
// indexes, int64 each, to DIR/samples.out (MODE samples); and then times
// ITERS launches after three more.
const harnessMain = `
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define MXG_CHECK(call)                                                                    \
    do {                                                                                   \
        const cudaError_t e_ = (call);                                                     \
        if (e_ != cudaSuccess) {                                                           \
            std::fprintf(stderr, "%%s: %%s\n", #call, cudaGetErrorString(e_));             \
            return 3;                                                                      \
        }                                                                                  \
    } while (0)

static bool mxg_read(const std::string& path, std::vector<unsigned char>& v, size_t want) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "open %%s failed\n", path.c_str());
        return false;
    }
    v.resize(want + 1);
    const size_t n = std::fread(v.data(), 1, want + 1, f);
    std::fclose(f);
    if (n != want) {
        std::fprintf(stderr, "%%s: %%zu bytes, want %%zu\n", path.c_str(), n, want);
        return false;
    }
    v.resize(want);
    return true;
}

static bool mxg_write(const std::string& path, const void* p, size_t n) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(p, 1, n, f) == n;
    return std::fclose(f) == 0 && ok;
}

int main(int argc, char** argv) {
    if (argc != 7) {
        std::fprintf(stderr, "usage: %%s DIR X_ROWS GROUPS SEED ITERS full|samples\n", argv[0]);
        return 2;
    }
    constexpr long long N = %[1]d, K = %[2]d, BT = %[3]d;
    constexpr int SMEM = %[4]d;
    typedef %[5]s Out;
    const std::string dir = argv[1], mode = argv[6];
    const long long x_rows = std::atoll(argv[2]), groups = std::atoll(argv[3]), iters = std::atoll(argv[5]);
    const uint64_t seed = std::strtoull(argv[4], nullptr, 0);
    if (x_rows <= 0 || groups <= 0) return 2;
    const size_t nw = (size_t)(groups * N * K), nx = (size_t)(x_rows * K), nout = (size_t)(x_rows * N);
    std::vector<unsigned char> offs;
    if (!mxg_read(dir + "/offsets.bin", offs, (size_t)(4 * (groups + 1)))) return 2;

    cudaDeviceProp prop;
    MXG_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("MXFP8GEMM_DEVICE name=\"%%s\" cc=%%d.%%d\n", prop.name, prop.major, prop.minor);
    if (prop.major != 10) {
        std::fprintf(stderr, "compute capability %%d.%%d has no tcgen05\n", prop.major, prop.minor);
        return 4;
    }
    uint8_t *w, *w_sf, *x, *x_sf;
    int* offsets;
    Out* out;
    MXG_CHECK(cudaMalloc(&w, nw));
    MXG_CHECK(cudaMalloc(&w_sf, nw / 32));
    MXG_CHECK(cudaMalloc(&x, nx));
    MXG_CHECK(cudaMalloc(&x_sf, nx / 32));
    MXG_CHECK(cudaMalloc(&offsets, offs.size()));
    MXG_CHECK(cudaMalloc(&out, nout * sizeof(Out)));
    uint8_t* const bufs[4] = {w, w_sf, x, x_sf};
    const size_t sizes[4] = {nw, nw / 32, nx, nx / 32};
    const char* const names[4] = {"w", "w_sf", "x", "x_sf"};
    for (int t = 0; t < 4; ++t) {
        if (seed == 0) {
            std::vector<unsigned char> v;
            if (!mxg_read(dir + "/" + names[t] + ".bin", v, sizes[t])) return 2;
            MXG_CHECK(cudaMemcpy(bufs[t], v.data(), sizes[t], cudaMemcpyHostToDevice));
        } else {
            mxg_fill<<<1024, 256>>>(bufs[t], sizes[t], seed, t);
            MXG_CHECK(cudaGetLastError());
        }
    }
    MXG_CHECK(cudaMemcpy(offsets, offs.data(), offs.size(), cudaMemcpyHostToDevice));
    MXG_CHECK(cudaMemset(out, 0xff, nout * sizeof(Out)));
    MXG_CHECK(cudaFuncSetAttribute(%[6]s, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    mxg_tmap tw, tx;
    MXG_CHECK(mxg_tmap_2d(&tw, w, K, (uint64_t)(groups * N), 128));
    MXG_CHECK(mxg_tmap_2d(&tx, x, K, (uint64_t)x_rows, BT));
    const dim3 grid((unsigned)(N / 128), (unsigned)((x_rows + groups * (BT - 1)) / BT)), block(128);
    %[6]s<<<grid, block, SMEM>>>(tw, tx, w_sf, x_sf, offsets, (int)groups, out);
    MXG_CHECK(cudaGetLastError());
    MXG_CHECK(cudaDeviceSynchronize());

    if (mode == "full") {
        std::vector<Out> h(nout);
        MXG_CHECK(cudaMemcpy(h.data(), out, nout * sizeof(Out), cudaMemcpyDeviceToHost));
        if (!mxg_write(dir + "/out.bin", h.data(), nout * sizeof(Out))) return 5;
    } else if (mode == "samples") {
        FILE* f = std::fopen((dir + "/samples.bin").c_str(), "rb");
        if (!f) return 2;
        std::vector<long long> idx;
        long long i;
        while (std::fread(&i, sizeof i, 1, f) == 1) idx.push_back(i);
        std::fclose(f);
        std::vector<Out> h(idx.size());
        for (size_t j = 0; j < idx.size(); ++j) {
            if (idx[j] < 0 || (size_t)idx[j] >= nout) return 2;
            MXG_CHECK(cudaMemcpy(&h[j], out + idx[j], sizeof(Out), cudaMemcpyDeviceToHost));
        }
        if (!mxg_write(dir + "/samples.out", h.data(), h.size() * sizeof(Out))) return 5;
    } else {
        return 2;
    }
    if (iters > 0) {
        cudaEvent_t start, stop;
        MXG_CHECK(cudaEventCreate(&start));
        MXG_CHECK(cudaEventCreate(&stop));
        for (int j = 0; j < 3; ++j) %[6]s<<<grid, block, SMEM>>>(tw, tx, w_sf, x_sf, offsets, (int)groups, out);
        MXG_CHECK(cudaEventRecord(start));
        for (long long j = 0; j < iters; ++j) %[6]s<<<grid, block, SMEM>>>(tw, tx, w_sf, x_sf, offsets, (int)groups, out);
        MXG_CHECK(cudaEventRecord(stop));
        MXG_CHECK(cudaEventSynchronize(stop));
        MXG_CHECK(cudaGetLastError());
        float ms = 0;
        MXG_CHECK(cudaEventElapsedTime(&ms, start, stop));
        std::printf("MXFP8GEMM_TIME iters=%%lld ns=%%.1f\n", iters, (double)ms * 1e6 / (double)iters);
    }
    std::printf("MXFP8GEMM_OK\n");
    return 0;
}
`

func mix(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ x>>30) * 0xbf58476d1ce4e5b9
	x = (x ^ x>>27) * 0x94d049bb133111eb
	return x ^ x>>31
}

// fillByte is byte i of tensor t as mxg_fill writes it.
func fillByte(seed uint64, t, i int) byte {
	h := mix(mix(seed*4+uint64(t)) + uint64(i))
	if t%2 == 1 {
		return byte(118 + (h>>8)%13)
	}
	b := byte(h)
	if b&0x7f == 0x7f {
		b ^= 1
	}
	return b
}

// fillRow returns row r of a filled K-column matrix, tensor t (0 w, 2 x),
// as a one-row Matrix.
func fillRow(seed uint64, t, r, k int) Matrix {
	m := Matrix{Rows: 1, Cols: k, Data: make([]byte, k), Scales: make([]byte, k/Block)}
	for i := range m.Data {
		m.Data[i] = fillByte(seed, t, r*k+i)
	}
	for i := range m.Scales {
		m.Scales[i] = fillByte(seed, t+1, r*k/Block+i)
	}
	return m
}

// TestFillTwin runs mxg_fill under cudahostemu and requires fillByte to
// give the same bytes.
func TestFillTwin(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	const n = 5000
	const seed = 77
	var bufs []cudahostemu.Buffer
	var launch bytes.Buffer
	for tt := range 4 {
		name := fmt.Sprintf("t%d", tt)
		bufs = append(bufs, cudahostemu.Buffer{Name: name, CType: "uint8_t", Data: make([]byte, n)})
		fmt.Fprintf(&launch, "eg_emu_launch(dim3(3), dim3(64), 0, mxg_fill, %s, (size_t)%d, (uint64_t)%d, %d);\n", name, n, seed, tt)
	}
	res, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{Source: harnessFill, Launch: launch.String(), Buffers: bufs})
	if err != nil {
		t.Fatal(err)
	}
	for tt := range 4 {
		got := res[fmt.Sprintf("t%d", tt)]
		for i := range n {
			if want := fillByte(seed, tt, i); got[i] != want {
				t.Fatalf("tensor %d byte %d = %#02x, want %#02x", tt, i, got[i], want)
			}
		}
	}
	x := fillRow(seed, 2, 3, 1024) // spans bytes 3072..4095 and scales 96..127
	if !bytes.Equal(x.Data, res["t2"][3072:4096]) || !bytes.Equal(x.Scales, res["t3"][96:128]) {
		t.Fatal("fillRow differs from the device's bytes")
	}
}

// nativeGate skips unless CUDATEST_NATIVE=1, and otherwise returns nvcc
// and the target.
func nativeGate(tb testing.TB) (nvcc, arch string) {
	tb.Helper()
	if os.Getenv("CUDATEST_NATIVE") != "1" {
		tb.Skip("CUDATEST_NATIVE=1 runs the kernel on an sm_100a or sm_103a GPU under cudalock")
	}
	nvcc, err := cudatool.LookTool("nvcc", "")
	if err != nil {
		tb.Fatalf("CUDATEST_NATIVE=1 needs nvcc: %v", err)
	}
	arch = cmp.Or(os.Getenv("MXFP8GEMM_ARCH"), "sm_103a")
	if arch != "sm_100a" && arch != "sm_103a" {
		tb.Fatalf("MXFP8GEMM_ARCH=%s, want sm_100a or sm_103a", arch)
	}
	return nvcc, arch
}

// holdGPU holds cudalock until tb ends.
func holdGPU(tb testing.TB) {
	tb.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	lease, err := cudalock.Acquire(ctx, cudalock.WithLabel(tb.Name()))
	if err != nil {
		tb.Fatalf("cudalock: %v", err)
	}
	tb.Cleanup(func() {
		if err := lease.Release(); err != nil {
			tb.Error(err)
		}
	})
}

// A harness is a native harness binary for one configuration.
type harness struct {
	g   GroupedGEMM
	bin string
}

// harnesses builds each configuration's harness once, in dir.
type harnesses struct {
	nvcc, arch, dir string
	mu              sync.Mutex
	built           map[GroupedGEMM]harness
}

func (hs *harnesses) get(tb testing.TB, g GroupedGEMM) harness {
	tb.Helper()
	h, err := hs.build(tb.Context(), g)
	if err != nil {
		tb.Fatal(err)
	}
	return h
}

func (hs *harnesses) build(ctx context.Context, g GroupedGEMM) (harness, error) {
	g, err := g.norm()
	if err != nil {
		return harness{}, err
	}
	hs.mu.Lock()
	h, ok := hs.built[g]
	hs.mu.Unlock()
	if ok {
		return h, nil
	}
	src, _ := g.Source()
	smem, _ := g.SharedBytes()
	src += harnessFill + fmt.Sprintf(harnessMain, g.N, g.K, g.Tile, smem, g.Out.ctype(), g.Name)
	cu, bin := filepath.Join(hs.dir, g.Name+".cu"), filepath.Join(hs.dir, g.Name)
	if err := os.WriteFile(cu, []byte(src), 0o644); err != nil {
		return harness{}, err
	}
	gencode := "arch=compute_" + hs.arch[len("sm_"):] + ",code=" + hs.arch
	if out, err := exec.CommandContext(ctx, hs.nvcc, "-std=c++17", "-O3", "-gencode", gencode, "-o", bin, cu).CombinedOutput(); err != nil {
		return harness{}, fmt.Errorf("nvcc %s: %v\n%s", g.Name, err, out)
	}
	h = harness{g, bin}
	hs.mu.Lock()
	defer hs.mu.Unlock()
	if hs.built == nil {
		hs.built = make(map[GroupedGEMM]harness)
	}
	hs.built[g] = h
	return h, nil
}

// buildAll builds the harnesses of gs at once, before the GPU is held.
func (hs *harnesses) buildAll(tb testing.TB, gs []GroupedGEMM) {
	tb.Helper()
	errs := make([]error, len(gs))
	var wg sync.WaitGroup
	for i, g := range gs {
		wg.Go(func() { _, errs[i] = hs.build(tb.Context(), g) })
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		tb.Fatal(err)
	}
}

var timeRE = regexp.MustCompile(`MXFP8GEMM_TIME iters=\d+ ns=([0-9.]+)`)

// exec runs the harness in dir and returns the time of one launch, or 0
// if iters is 0.
func (h harness) exec(tb testing.TB, dir string, xRows, groups int, seed uint64, iters int, mode string) (float64, error) {
	tb.Helper()
	ctx, cancel := context.WithTimeout(tb.Context(), 5*time.Minute)
	defer cancel()
	out, err := exec.CommandContext(ctx, h.bin, dir, strconv.Itoa(xRows), strconv.Itoa(groups),
		strconv.FormatUint(seed, 10), strconv.Itoa(iters), mode).CombinedOutput()
	if err != nil || !bytes.Contains(out, []byte("MXFP8GEMM_OK")) {
		return 0, fmt.Errorf("%s: %v\n%s", h.g.Name, err, out)
	}
	if m := timeRE.FindSubmatch(out); m != nil {
		return strconv.ParseFloat(string(m[1]), 64)
	}
	return 0, nil
}

func writeOffsets(dir string, offsets []int32) error {
	b := make([]byte, 0, 4*len(offsets))
	for _, o := range offsets {
		b = binary.LittleEndian.AppendUint32(b, uint32(o))
	}
	return os.WriteFile(filepath.Join(dir, "offsets.bin"), b, 0o644)
}

// native returns a runner that runs a problem on the device from files.
func (hs *harnesses) native() runner {
	return func(t *testing.T, p problem) ([]byte, error) {
		h := hs.get(t, p.g)
		dir := t.TempDir()
		files := map[string][]byte{"w.bin": p.w.Data, "w_sf.bin": p.w.Scales, "x.bin": p.x.Data, "x_sf.bin": p.x.Scales}
		for name, data := range files {
			if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
				return nil, err
			}
		}
		if err := writeOffsets(dir, p.offsets); err != nil {
			return nil, err
		}
		if _, err := h.exec(t, dir, p.x.Rows, len(p.offsets)-1, 0, 0, "full"); err != nil {
			return nil, err
		}
		return os.ReadFile(filepath.Join(dir, "out.bin"))
	}
}

// A shape is a production-sized product: tokens routed to topk of experts
// groups uniformly at random, or with one expert a dense product.
type shape struct {
	name                  string
	g                     GroupedGEMM
	tokens, topk, experts int
}

// shapes are a 512-expert MoE model's expert projections (gate and up together, N 3840,
// and down, N 1920, both of K 1920) at prefill chunks of 2K to 16K tokens
// and at a verification step of 8 sequences of 8 rows, and its shared
// expert and q projection as dense products.
var shapes = []shape{
	{"experts_gate_up_2k_t32", GroupedGEMM{Name: "mxg_gu_2k_t32", N: 3840, K: 1920, Tile: 32, Out: BF16}, 2048, 4, 512},
	{"experts_gate_up_8k_t64", GroupedGEMM{Name: "mxg_gu_8k_t64", N: 3840, K: 1920, Tile: 64, Out: BF16}, 8192, 4, 512},
	{"experts_gate_up_8k_t128", GroupedGEMM{Name: "mxg_gu_8k_t128", N: 3840, K: 1920, Tile: 128, Out: BF16}, 8192, 4, 512},
	{"experts_gate_up_16k_t128", GroupedGEMM{Name: "mxg_gu_16k_t128", N: 3840, K: 1920, Tile: 128, Out: BF16}, 16384, 4, 512},
	{"experts_down_8k_t64", GroupedGEMM{Name: "mxg_down_8k_t64", N: 1920, K: 1920, Tile: 64, Out: F32}, 8192, 4, 512},
	{"verify_8x8_gate_up_t16", GroupedGEMM{Name: "mxg_gu_v64_t16", N: 3840, K: 1920, Tile: 16, Out: BF16}, 64, 4, 512},
	{"shared_gate_up_8k_t256", GroupedGEMM{Name: "mxg_shared_8k_t256", N: 3840, K: 1920, Tile: 256, Out: BF16}, 8192, 1, 1},
	{"dense_q_8k_t256", GroupedGEMM{Name: "mxg_q_8k_t256", N: 4096, K: 1920, Tile: 256, Out: BF16}, 8192, 1, 1},
}

// offsets routes s's tokens and returns the group boundaries.
func (s shape) offsets() []int32 {
	r := rand.New(rand.NewPCG(uint64(s.tokens), uint64(s.experts)))
	counts := make([]int32, s.experts)
	for range s.tokens {
		for _, e := range r.Perm(s.experts)[:s.topk] {
			counts[e]++
		}
	}
	offs := []int32{0}
	for _, c := range counts {
		offs = append(offs, offs[len(offs)-1]+c)
	}
	return offs
}

// run runs s with operands filled on the device, checks 2048 sampled
// outputs against Dot, and returns the time of one launch over iters and
// the worst error as a fraction of the bound.
func (s shape) run(tb testing.TB, h harness, iters int) (ns, worst float64, err error) {
	tb.Helper()
	const seed = 20261113
	offs := s.offsets()
	rows, groups := int(offs[len(offs)-1]), len(offs)-1
	dir := tb.TempDir()
	if err := writeOffsets(dir, offs); err != nil {
		return 0, 0, err
	}
	r := rand.New(rand.NewPCG(seed, 1))
	idx := make([]int64, 2048)
	for i := range idx {
		idx[i] = int64(r.IntN(rows))*int64(s.g.N) + int64(r.IntN(s.g.N))
	}
	idx[0], idx[1] = 0, int64(rows*s.g.N-1)
	b := make([]byte, 0, 8*len(idx))
	for _, i := range idx {
		b = binary.LittleEndian.AppendUint64(b, uint64(i))
	}
	if err := os.WriteFile(filepath.Join(dir, "samples.bin"), b, 0o644); err != nil {
		return 0, 0, err
	}
	if ns, err = h.exec(tb, dir, rows, groups, seed, iters, "samples"); err != nil {
		return 0, 0, err
	}
	data, err := os.ReadFile(filepath.Join(dir, "samples.out"))
	if err != nil {
		return 0, 0, err
	}
	ref := &Result{Rows: 1, N: len(idx), K: s.g.K, Value: make([]float32, len(idx)), Mag: make([]float64, len(idx))}
	got := make([]float32, len(idx))
	for j, i := range idx {
		row, n := int(i)/s.g.N, int(i)%s.g.N
		g, _ := slices.BinarySearchFunc(offs[1:], int32(row), func(o, r int32) int { return cmp.Compare(o, r+1) })
		ref.Value[j], ref.Mag[j] = Dot(fillRow(seed, 2, row, s.g.K), fillRow(seed, 0, g*s.g.N+n, s.g.K), 0, 0)
		if s.g.Out == BF16 {
			got[j] = cudadtype.BF16frombits(binary.LittleEndian.Uint16(data[2*j:]))
		} else {
			got[j] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*j:]))
		}
	}
	worst, at := ref.Compare(got, s.g.Out == BF16)
	if worst > 1 {
		return ns, worst, fmt.Errorf("%s: out[%d] = %v, want %v (%.3g of the bound)", s.name, idx[at], got[at], ref.Value[at], worst)
	}
	return ns, worst, nil
}

// invariance are the configurations TestGroupedGEMMNative checks batch
// invariance with: the smallest and largest tiles.
var invariance = []GroupedGEMM{
	{Name: "mxg_inv16", N: 128, K: 256, Tile: 16, Out: BF16},
	{Name: "mxg_inv256", N: 256, K: 1920, Tile: 256},
}

func TestGroupedGEMMNative(t *testing.T) {
	nvcc, arch := nativeGate(t)
	hs := &harnesses{nvcc: nvcc, arch: arch, dir: t.TempDir()}
	gs := slices.Clone(invariance)
	for i := range cases {
		gs = append(gs, caseConfig(i))
	}
	for _, s := range shapes {
		gs = append(gs, s.g)
	}
	hs.buildAll(t, gs)
	holdGPU(t)
	run := hs.native()
	t.Run("cases", func(t *testing.T) { runCases(t, run, "NATIVE "+arch, false) })
	for _, g := range invariance {
		t.Run(fmt.Sprintf("invariance tile%d", g.Tile), func(t *testing.T) { checkInvariance(t, run, g) })
	}
	for _, s := range shapes {
		t.Run(s.name, func(t *testing.T) {
			_, worst, err := s.run(t, hs.get(t, s.g), 0)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("NATIVE %s %s: 2048 samples, worst %.3g of the bound", arch, s.name, worst)
		})
	}
}

// BenchmarkGroupedGEMMNative times each shape's kernel over
// MXFP8GEMM_ITERS launches with CUDA events and reports, besides ns/op
// for one launch, TFLOP/s over the routed rows, the expert weights read
// in GB/s (each weight byte and scale once), and the worst sampled error
// as a fraction of the bound.
func BenchmarkGroupedGEMMNative(b *testing.B) {
	nvcc, arch := nativeGate(b)
	iters, err := strconv.Atoi(cmp.Or(os.Getenv("MXFP8GEMM_ITERS"), "50"))
	if err != nil || iters < 1 {
		b.Fatalf("MXFP8GEMM_ITERS: %v", err)
	}
	hs := &harnesses{nvcc: nvcc, arch: arch, dir: b.TempDir()}
	var gs []GroupedGEMM
	for _, s := range shapes {
		gs = append(gs, s.g)
	}
	hs.buildAll(b, gs)
	holdGPU(b)
	for _, s := range shapes {
		b.Run(s.name, func(b *testing.B) {
			ns, worst, err := s.run(b, hs.get(b, s.g), iters)
			if err != nil {
				b.Fatal(err)
			}
			offs := s.offsets()
			rows := float64(offs[len(offs)-1])
			var used float64
			for g := range len(offs) - 1 {
				if offs[g+1] > offs[g] {
					used++
				}
			}
			n, k := float64(s.g.N), float64(s.g.K)
			b.ReportMetric(ns, "ns/op")
			b.ReportMetric(2*rows*n*k/ns/1e3, "TFLOP/s")
			b.ReportMetric(used*n*k*(1+1.0/Block)/ns, "wGB/s")
			b.ReportMetric(worst, "worst/bound")
		})
	}
}
