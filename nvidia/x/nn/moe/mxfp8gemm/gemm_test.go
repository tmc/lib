package mxfp8gemm

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// A problem is a grouped product and the kernel that computes it.
type problem struct {
	g       GroupedGEMM
	x, w    Matrix
	offsets []int32
}

func newProblem(seed uint64, g GroupedGEMM, xRows int, offsets []int32, lo, hi byte) problem {
	r := rand.New(rand.NewPCG(seed, 11))
	groups := len(offsets) - 1
	return problem{g, randMatrix(r, xRows, g.K, lo, hi), randMatrix(r, groups*g.N, g.K, lo, hi), offsets}
}

// emulate runs src, a mutation of p's kernel and launcher or the kernel
// itself if empty, under cudahostemu and returns out's bytes.
func (p problem) emulate(t *testing.T, src string) ([]byte, error) {
	return p.emulateFlags(t, src, nil)
}

func (p problem) emulateFlags(t *testing.T, src string, flags []string) ([]byte, error) {
	t.Helper()
	if _, err := hostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	if src == "" {
		src = p.source(t)
	}
	elem := 4
	if p.g.Out == BF16 {
		elem = 2
	}
	offs := make([]byte, 0, 4*len(p.offsets))
	for _, o := range p.offsets {
		offs = binary.LittleEndian.AppendUint32(offs, uint32(o))
	}
	launch := fmt.Sprintf(`if (cudaError_t e = %s_launch(%d, %d, w, w_sf, x, x_sf, offsets, out, 0); e != cudaSuccess) {
        std::fprintf(stderr, "launch: error %%d\n", (int)e);
        return 1;
    }`, p.g.Name, p.x.Rows, len(p.offsets)-1)
	res, err := hostemu.Run(context.Background(), t.TempDir(), hostemu.Program{
		Source: src,
		Launch: launch,
		Flags:  flags,
		Buffers: []hostemu.Buffer{
			{Name: "w", CType: "uint8_t", Data: p.w.Data},
			{Name: "w_sf", CType: "uint8_t", Data: p.w.Scales},
			{Name: "x", CType: "uint8_t", Data: p.x.Data},
			{Name: "x_sf", CType: "uint8_t", Data: p.x.Scales},
			{Name: "offsets", CType: "int", Data: offs},
			{Name: "out", CType: p.g.Out.ctype(), Data: hostemu.Poison(elem * p.x.Rows * p.g.N)},
		},
	})
	if err != nil {
		return nil, err
	}
	return res["out"], nil
}

func (p problem) source(t *testing.T) string {
	t.Helper()
	src, err := p.g.Source()
	if err != nil {
		t.Fatal(err)
	}
	l, err := p.g.Launcher()
	if err != nil {
		t.Fatal(err)
	}
	return src + l
}

// check compares out with the reference and requires every row outside
// the groups to be untouched. It returns the worst error as a fraction of
// the bound, or an error.
func (p problem) check(out []byte) (float64, error) {
	ref, err := Reference(p.x, p.w, p.offsets)
	if err != nil {
		return 0, err
	}
	n := p.g.N
	elem := 4
	if p.g.Out == BF16 {
		elem = 2
	}
	if len(out) != elem*p.x.Rows*n {
		return 0, fmt.Errorf("out has %d bytes, want %d", len(out), elem*p.x.Rows*n)
	}
	if tail := out[elem*ref.Rows*n:]; !bytes.Equal(tail, hostemu.Poison(len(tail))) {
		return 0, fmt.Errorf("rows %d..%d, outside every group, were written", ref.Rows, p.x.Rows-1)
	}
	got := make([]float32, ref.Rows*n)
	for i := range got {
		if p.g.Out == BF16 {
			got[i] = cuda.BF16frombits(binary.LittleEndian.Uint16(out[2*i:]))
		} else {
			got[i] = math.Float32frombits(binary.LittleEndian.Uint32(out[4*i:]))
		}
	}
	worst, at := ref.Compare(got, p.g.Out == BF16)
	if worst > 1 {
		return worst, fmt.Errorf("out[%d, %d] = %v, want %v ± %.3g (%.3g of the bound)",
			at/n, at%n, got[at], ref.Value[at], Tolerance(ref.K, ref.Mag[at]), worst)
	}
	return worst, nil
}

// cases are the configurations the emulated and native tests check
// against the reference.
var cases = []struct {
	name    string
	g       GroupedGEMM
	xRows   int
	offsets []int32
	lo, hi  byte // scale range
}{
	{"tile16 empty group and tail", GroupedGEMM{N: 128, K: 256, Tile: 16, Stages: 2}, 45, []int32{0, 13, 13, 40}, 110, 140},
	{"tile32 bf16 ring wraps", GroupedGEMM{N: 256, K: 384, Tile: 32, Stages: 2, Out: BF16}, 80, []int32{0, 70, 75}, 110, 140},
	// Scales up to 170 keep each block's scaled sum, up to 2^109, and the
	// running sum inside float32; wider ones overflow it as any float32
	// accumulator would.
	{"tile64 wide scales", GroupedGEMM{N: 128, K: 512, Tile: 64, Stages: 3}, 64, []int32{0, 1, 2, 64}, 60, 170},
	{"tile128 one group", GroupedGEMM{N: 128, K: 128, Tile: 128}, 130, []int32{0, 130}, 115, 135},
	{"tile256 two chunks of b scales", GroupedGEMM{N: 128, K: 256, Tile: 256}, 300, []int32{0, 260, 300}, 115, 135},
}

// caseConfig is case i's configuration, named.
func caseConfig(i int) GroupedGEMM {
	g := cases[i].g
	g.Name = fmt.Sprintf("mxg_case_%d", i)
	return g
}

// runCases runs every case with run, in parallel if parallel is set, and
// checks it against the reference.
func runCases(t *testing.T, run runner, label string, parallel bool) {
	for i, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			if parallel {
				t.Parallel()
			}
			p := newProblem(uint64(i), caseConfig(i), tt.xRows, tt.offsets, tt.lo, tt.hi)
			out, err := run(t, p)
			if err != nil {
				t.Fatal(err)
			}
			worst, err := p.check(out)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s: %d rows, %d groups, worst %.3g of the bound", label, tt.offsets[len(tt.offsets)-1], len(tt.offsets)-1, worst)
		})
	}
}

func TestGroupedGEMMEmulated(t *testing.T) {
	t.Parallel()
	runCases(t, emulated, "EMULATED", true)
}

// A runner runs p's kernel and returns out's bytes.
type runner func(t *testing.T, p problem) ([]byte, error)

func emulated(t *testing.T, p problem) ([]byte, error) { return p.emulate(t, "") }

// checkInvariance runs rows of x against one weight matrix three ways:
// all in one group; split into two groups with the same weights, so that
// row 37 starts a tile; and rows 37..44 alone. Each row's output must be
// the same bits every way, as batch invariance requires.
func checkInvariance(t *testing.T, run runner, g GroupedGEMM) {
	t.Helper()
	const rows, from, count = 100, 37, 8
	r := rand.New(rand.NewPCG(3, 3))
	w := randMatrix(r, g.N, g.K, 110, 140)
	x := randMatrix(r, rows, g.K, 110, 140)
	twice := Matrix{Rows: 2 * g.N, Cols: g.K, Data: append(slices.Clone(w.Data), w.Data...), Scales: append(slices.Clone(w.Scales), w.Scales...)}
	sub := Matrix{Rows: count, Cols: g.K, Data: x.Data[from*g.K : (from+count)*g.K], Scales: x.Scales[from*g.K/Block : (from+count)*g.K/Block]}
	whole := problem{g, x, w, []int32{0, rows}}
	one, err := run(t, whole)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := whole.check(one); err != nil {
		t.Fatal(err)
	}
	split, err := run(t, problem{g, x, twice, []int32{0, from, rows}})
	if err != nil {
		t.Fatal(err)
	}
	alone, err := run(t, problem{g, sub, w, []int32{0, count}})
	if err != nil {
		t.Fatal(err)
	}
	row := len(one) / rows
	for i := range rows {
		if !bytes.Equal(one[i*row:(i+1)*row], split[i*row:(i+1)*row]) {
			t.Errorf("row %d differs between one group and two", i)
		}
	}
	for i := range count {
		if !bytes.Equal(one[(from+i)*row:(from+i+1)*row], alone[i*row:(i+1)*row]) {
			t.Errorf("row %d differs between the batch and %d rows alone", from+i, count)
		}
	}
}

func TestGroupedGEMMEmulatedInvariance(t *testing.T) {
	checkInvariance(t, emulated, GroupedGEMM{Name: "mxg_inv", N: 128, K: 256, Tile: 16, Out: BF16})
}

// TestGroupedGEMMEmulatedMutations checks that the emulation is not
// vacuous: each mutation of the kernel's synchronization, scale layout,
// descriptors or tile bookkeeping must fail to run or give a wrong result.
func TestGroupedGEMMEmulatedMutations(t *testing.T) {
	g := GroupedGEMM{Name: "mxg_mut", N: 128, K: 256, Tile: 16, Stages: 2}
	p := newProblem(9, g, 45, []int32{0, 13, 13, 40}, 110, 140)
	src := p.source(t)
	tests := []struct{ name, old, new string }{
		{"no stage-full wait", "            mxg_bar_wait(&full[s], (kt / S) & 1);\n", ""},
		{"no scale arrival", "            if (lane == 0) mxg_bar_arrive(&full[s]);\n", ""},
		{"no accumulator wait", "    mxg_bar_wait(accum, 0);\n", ""},
		{"scale ids not set", "IDESC | kk << 29 | kk << 4", "IDESC"},
		{"b scale id not set", "IDESC | kk << 29 | kk << 4", "IDESC | kk << 29"},
		{"a scales row-major", "sfa + 16 * (i % 32) + 4 * (i / 32)", "sfa + 4 * i"},
		{"b scales not copied", "for (int c = 0; c < B_CHUNKS; ++c) mxg_cp_scales", "for (int c = 0; c < 0; ++c) mxg_cp_scales"},
		{"K step not advanced", "mxg_desc_sw128(st + kk * 32)", "mxg_desc_sw128(st)"},
		{"unswizzled descriptor", "(1ull << 46) | (2ull << 61)", "(1ull << 46)"},
		{"accumulate from first step", "(kt | kk) != 0", "1"},
		{"tile search off by one", "(int)blockIdx.y < first + n", "(int)blockIdx.y <= first + n"},
		{"stores past the group", "if (row < row_end) mxg_store", "mxg_store"},
		{"token scales from the tile's row", "x_sf + (size_t)r * KB", "x_sf + (size_t)i * KB"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			mut := strings.Replace(src, tt.old, tt.new, 1)
			if mut == src {
				t.Fatalf("mutation site %q not found", tt.old)
			}
			out, err := p.emulate(t, mut)
			if err != nil {
				t.Logf("emulation failed: %.200s", err)
				return
			}
			if _, err := p.check(out); err != nil {
				t.Logf("wrong result: %v", err)
				return
			}
			t.Errorf("mutation %q went undetected", tt.name)
		})
	}
}

func TestGroupedGEMMConfig(t *testing.T) {
	tests := []struct {
		g                  GroupedGEMM
		stages, smem, cols int
		idesc              uint32
		err                string
	}{
		{g: GroupedGEMM{Name: "a", N: 1920, K: 1920}, stages: 6, smem: 2048 + 6*33*1024, cols: 256, idesc: 0x08a00000},
		{g: GroupedGEMM{Name: "a", N: 1920, K: 1920, Tile: 256}, stages: 3, smem: 2048 + 3*50*1024, cols: 512, idesc: 0x08c00000},
		{g: GroupedGEMM{Name: "a", N: 3840, K: 1920, Tile: 16, Out: BF16}, stages: 8, smem: 2048 + 8*19*1024, cols: 128, idesc: 0x08840000},
		{g: GroupedGEMM{Name: "a", N: 128, K: 128, Tile: 64, Stages: 2}, stages: 2, smem: 2048 + 2*25*1024, cols: 128, idesc: 0x08900000},
		{g: GroupedGEMM{Name: "a", N: 100, K: 128}, err: "multiples of 128"},
		{g: GroupedGEMM{Name: "a", N: 128, K: 96}, err: "multiples of 128"},
		{g: GroupedGEMM{Name: "a", N: 128, K: 128, Tile: 48}, err: "tile 48"},
		{g: GroupedGEMM{Name: "a", N: 128, K: 128, Stages: 9}, err: "stages 9"},
		{g: GroupedGEMM{Name: "a", N: 128, K: 128, Tile: 256, Stages: 5}, err: "more than 227 KiB"},
		{g: GroupedGEMM{Name: "9a", N: 128, K: 128}, err: "bad kernel name"},
		{g: GroupedGEMM{Name: "a", N: 128, K: 128, Out: 7}, err: "bad output type"},
	}
	for _, tt := range tests {
		n, err := tt.g.norm()
		if tt.err != "" {
			if err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Errorf("%+v: error %v, want one containing %q", tt.g, err, tt.err)
			}
			continue
		}
		if err != nil {
			t.Errorf("%+v: %v", tt.g, err)
			continue
		}
		smem, _ := tt.g.SharedBytes()
		cols, _ := tt.g.TMEMColumns()
		idesc, _ := tt.g.InstrDesc()
		if n.Stages != tt.stages || smem != tt.smem || cols != tt.cols || idesc != tt.idesc {
			t.Errorf("%+v: stages %d, smem %d, cols %d, idesc %#x; want %d, %d, %d, %#x",
				tt.g, n.Stages, smem, cols, idesc, tt.stages, tt.smem, tt.cols, tt.idesc)
		}
	}

	g := GroupedGEMM{Name: "a", N: 3840, K: 1920, Tile: 64}
	grid, block, err := g.Grid(32768, 512)
	if err != nil || grid != [3]int{30, (32768 + 512*63) / 64, 1} || block != [3]int{128, 1, 1} {
		t.Errorf("Grid(32768, 512) = %v, %v, %v", grid, block, err)
	}
	w, x, err := g.TensorMaps(32768, 512)
	if err != nil || w != (TensorMap{1920, 512 * 3840, 1920, 128, 128}) || x != (TensorMap{1920, 32768, 1920, 128, 64}) {
		t.Errorf("TensorMaps(32768, 512) = %+v, %+v, %v", w, x, err)
	}
}
