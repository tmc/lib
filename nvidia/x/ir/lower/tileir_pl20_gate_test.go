package lower

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

const m3GPUGateEnv = "CUDATEST_RUN_M3_GATE"

var (
	pl20M2Ms  = []int{1, 32, 128, 2048}
	pl20M3Ms  = []int{1, 32, 128}
	pl20NKs   = []int{960, 1920, 3840}
	pl20Types = []string{"bf16", "mxfp8"}
)

func pl20Matmul(dtype string, m, n, k int) Matmul {
	mm := Matmul{
		Name:       fmt.Sprintf("pl20_%s_m%d_n%d_k%d", dtype, m, n, k),
		M:          m,
		N:          n,
		K:          k,
		RequireTMA: true,
	}
	switch dtype {
	case "bf16":
		// Pin BM >= 64 even for M=1 and M=32 so tileiras on sm_103 selects
		// tcgen05 UTCHMMA instead of falling back to SM80 HMMA.16816. TMA
		// load_view_tko zero-fills rows past M and store_view_tko clips OOB.
		spec := egraph.ScaleSpecBF16()
		mm.BM, mm.BN, mm.BK = 64, 64, 64
		mm.Scale = &spec
		mm.OutputDType = BF16
	case "mxfp8":
		// Pin BM >= 128, BN >= 64, BK >= 128 for sm_103 mmaf_scaled (UTC*MMA),
		// and use RuntimeK so tileiras does not statically unroll the K-loop
		// into register spills.
		spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)
		mm.BM, mm.BN, mm.BK = 128, 64, 128
		mm.RuntimeK = true
		mm.Scale = &spec
		mm.OutputDType = F32
	default:
		panic("unsupported PL20 dtype: " + dtype)
	}
	return mm
}

// evalBlocks interprets mod's encoded+decoded bytecode on the selected blocks
// of grid. When blocks is nil, it runs the full grid.
func evalBlocks(mod *tileir.Module, grid [3]int, blocks [][3]int, bufs map[string]any) error {
	stripped, err := stripComments(mod)
	if err != nil {
		return err
	}
	if len(stripped.Functions) == 0 {
		return fmt.Errorf("tileirlower: module has no functions")
	}
	params := stripped.Functions[0].Params
	data, err := stripped.EncodeBytecodeVersion(evalVersion(stripped))
	if err != nil {
		return fmt.Errorf("tileirlower: encode: %w", err)
	}
	bm, err := tileir.DecodeBytecodeBytes(data)
	if err != nil {
		return fmt.Errorf("tileirlower: decode: %w", err)
	}
	if len(bm.Functions) == 0 {
		return fmt.Errorf("tileirlower: decoded module has no functions")
	}
	fn := bm.Functions[0]
	if fn.BodyDecodeError != nil {
		return fmt.Errorf("tileirlower: decode body: %w", fn.BodyDecodeError)
	}
	sig, ok := fn.Signature.(*tileir.FunctionType)
	if !ok || len(sig.Inputs) != len(params) {
		return fmt.Errorf("tileirlower: decoded signature disagrees with parameters")
	}
	in := &interp{version: bm.Version, grid: grid}
	for i, p := range params {
		name := strings.TrimPrefix(p.Name, "%")
		raw, ok := bufs[name]
		if !ok {
			return fmt.Errorf("tileirlower: no buffer for parameter %s", p.Name)
		}
		tt, ok := sig.Inputs[i].(*tileir.TileType)
		if !ok || len(tt.Shape) != 0 {
			return fmt.Errorf("tileirlower: parameter %s is not a scalar", p.Name)
		}
		elem := tt.ElementType
		pt, pointer := elem.(*tileir.PointerType)
		if pointer {
			elem = pt.Pointee
		}
		buf, err := newBuffer(raw, elem.Kind())
		if err != nil {
			return fmt.Errorf("tileirlower: parameter %s: %w", p.Name, err)
		}
		in.bufs = append(in.bufs, buf)
		if pointer {
			in.params = append(in.params, &tileValue{typ: tt, ptr: []ptrRef{{buf: len(in.bufs) - 1}}})
			continue
		}
		if buf.len() != 1 {
			return fmt.Errorf("tileirlower: scalar parameter %s needs a one-element buffer, got %d", p.Name, buf.len())
		}
		v := newValue(tt)
		buf.load(v, 0, 0)
		in.params = append(in.params, v)
	}
	if err := in.addGlobals(bm.Globals); err != nil {
		return fmt.Errorf("tileirlower: %w", err)
	}
	if len(blocks) == 0 {
		for z := 0; z < grid[2]; z++ {
			for y := 0; y < grid[1]; y++ {
				for x := 0; x < grid[0]; x++ {
					if err := in.run(fn.Operations, [3]int{x, y, z}); err != nil {
						return fmt.Errorf("tileirlower: block (%d,%d,%d): %w", x, y, z, err)
					}
				}
			}
		}
		return nil
	}
	for _, blk := range blocks {
		if err := in.run(fn.Operations, blk); err != nil {
			return fmt.Errorf("tileirlower: block (%d,%d,%d): %w", blk[0], blk[1], blk[2], err)
		}
	}
	return nil
}

// selectEvalBlocks chooses all blocks for small grids and first/middle/last
// strided tile blocks for large grids so CPU evaluation covers start, interior,
// and boundary tiles across the full K reduction without blowing test budgets.
func selectEvalBlocks(grid [3]int, m, n, k int) ([][3]int, bool) {
	total := grid[0] * grid[1] * grid[2]
	if total <= 16 && int64(m)*int64(n)*int64(k) <= 1_000_000 {
		return nil, true
	}
	candidates := [][3]int{
		{0, 0, 0},
		{grid[0] / 2, grid[1] / 2, 0},
		{grid[0] - 1, grid[1] - 1, 0},
	}
	var out [][3]int
	for _, c := range candidates {
		if !slices.Contains(out, c) {
			out = append(out, c)
		}
	}
	return out, false
}

// pl20BF16Data generates deterministic BF16 inputs for a M x K and K x N matmul.
func pl20BF16Data(m, n, k int, seed uint64) (aBits, bBits []uint16) {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	aBits = make([]uint16, m*k)
	bBits = make([]uint16, k*n)
	for i := range aBits {
		aBits[i] = cuda.BF16bits((rng.Float32()*2 - 1) * 0.5)
	}
	for i := range bBits {
		bBits[i] = cuda.BF16bits((rng.Float32()*2 - 1) * 0.5)
	}
	return aBits, bBits
}

// pl20MXFP8Data generates deterministic MXFP8 (E4M3 data + UE8M0 block=32 scales)
// inputs for an M x K and K x N matmul. SA is stored transposed as
// [K/32, AlignScaleStride(M)] (matching SB's [K/32, AlignScaleStride(N)]) so
// TMA UTMALDG loads [4, 128] and [4, 64] tiles with 16-byte-aligned leading
// dimensions and non-inner strides.
func pl20MXFP8Data(m, n, k int, seed uint64) (a, b, sa, sb []uint8) {
	const blk = 32
	ks := k / blk
	mStride := AlignScaleStride(m)
	nStride := AlignScaleStride(n)
	rng := rand.New(rand.NewPCG(seed, seed^0xbf58476d1ce4e5b9))
	a = make([]uint8, m*k)
	b = make([]uint8, k*n)
	sa = make([]uint8, ks*mStride)
	sb = make([]uint8, ks*nStride)
	for i := range a {
		a[i] = cuda.E4M3bits((rng.Float32()*2 - 1) * 0.5)
	}
	for i := range b {
		b[i] = cuda.E4M3bits((rng.Float32()*2 - 1) * 0.5)
	}
	scales := [5]float32{0.25, 0.5, 1.0, 2.0, 4.0}
	for r := range m {
		for kb := range ks {
			sa[kb*mStride+r] = QuantizeUE8M0(scales[rng.IntN(len(scales))])
		}
	}
	for kb := range ks {
		for c := range n {
			sb[kb*nStride+c] = QuantizeUE8M0(scales[rng.IntN(len(scales))])
		}
	}
	return a, b, sa, sb
}

func bf16DotRef(aBits, bBits []uint16, n, k, row, col int) float64 {
	var sum float64
	aOff := row * k
	for l := range k {
		sum += float64(cuda.BF16frombits(aBits[aOff+l])) * float64(cuda.BF16frombits(bBits[l*n+col]))
	}
	return sum
}

func mxfp8DotRef(a, b, sa, sb []uint8, m, n, k, row, col int) float64 {
	const blk = 32
	mStride := AlignScaleStride(m)
	nStride := AlignScaleStride(n)
	var sum float64
	aOff := row * k
	for l := range k {
		kb := l / blk
		av := float64(cuda.E4M3frombits(a[aOff+l])) * float64(cuda.E8M0frombits(sa[kb*mStride+row]))
		bv := float64(cuda.E4M3frombits(b[l*n+col])) * float64(cuda.E8M0frombits(sb[kb*nStride+col]))
		sum += av * bv
	}
	return sum
}

type parityStats struct {
	dtype     string
	m, n, k   int
	evalBlks  int
	totalBlks int
	elems     int
	maxAbs    float64
	maxRel    float64
}

func updateErr(maxAbs, maxRel *float64, got, ref float64) (absErr, relErr float64) {
	absErr = math.Abs(got - ref)
	if absErr > *maxAbs {
		*maxAbs = absErr
	}
	denom := math.Abs(ref)
	if denom > 1e-6 {
		relErr = absErr / denom
		if relErr > *maxRel {
			*maxRel = relErr
		}
	}
	return absErr, relErr
}

// TestM2PL20CPUGate is the M2 CPU-evaluator parity gate at PL20 shapes
// (hidden=960, N,K in {960,1920,3840}, M in {1,32,128,2048}) for BF16 and MXFP8.
// It verifies LowerMatmul TMA legality, Tile IR op/shape validation, bytecode
// round-trip, and CPU-interpreter numerical parity against a float64 reference.
func TestM2PL20CPUGate(t *testing.T) {
	type gateCase struct {
		dtype   string
		m, n, k int
	}
	var cases []gateCase
	for _, dtype := range pl20Types {
		for _, mDim := range pl20M2Ms {
			for _, nDim := range pl20NKs {
				for _, kDim := range pl20NKs {
					cases = append(cases, gateCase{dtype, mDim, nDim, kDim})
				}
			}
		}
	}
	results := make([]parityStats, len(cases))

	t.Run("shapes", func(t *testing.T) {
		for idx, tc := range cases {
			dtype, mDim, nDim, kDim := tc.dtype, tc.m, tc.n, tc.k
			mm := pl20Matmul(dtype, mDim, nDim, kDim)
			t.Run(mm.Name, func(t *testing.T) {
				t.Parallel()
				if err := mm.CheckTMA(); err != nil {
					t.Fatalf("CheckTMA: %v", err)
				}
				mod, err := LowerMatmul(mm)
				if err != nil {
					t.Fatalf("LowerMatmul: %v", err)
				}
				if err := mod.CheckOpTable(); err != nil {
					t.Fatalf("CheckOpTable: %v", err)
				}
				if errs := mod.VerifyShapes(); len(errs) > 0 {
					t.Fatalf("VerifyShapes: %v", errs)
				}
				ops := mod.Functions[0].Operations
				if got := opCount(ops, "cuda_tile.make_tensor_view", true); got < 3 {
					t.Fatalf("make_tensor_view = %d, want >= 3", got)
				}
				if got := opCount(ops, "cuda_tile.load_view_tko", true); got < 2 {
					t.Fatalf("load_view_tko = %d, want >= 2", got)
				}
				if got := opCount(ops, "cuda_tile.store_view_tko", true); got != 1 {
					t.Fatalf("store_view_tko = %d, want 1", got)
				}
				if got := opCount(ops, "cuda_tile.for", false); got != 1 {
					t.Fatalf("cuda_tile.for = %d, want 1", got)
				}
				if dtype == "bf16" {
					if mm.BM < 64 {
						t.Fatalf("BF16 BM = %d, want >= 64", mm.BM)
					}
					if got := opCount(ops, "cuda_tile.mmaf", true); got != 1 {
						t.Fatalf("mmaf = %d, want 1", got)
					}
				} else {
					if mm.BM < 128 || mm.BK < 128 {
						t.Fatalf("MXFP8 tile %dx%dx%d, want BM >= 128 and BK >= 128", mm.BM, mm.BN, mm.BK)
					}
					if got := opCount(ops, "cuda_tile.make_tensor_view", true); got < 5 {
						t.Fatalf("MXFP8 make_tensor_view = %d, want >= 5 (A, B, C, SA, SB)", got)
					}
					if got := opCount(ops, "cuda_tile.load_view_tko", true); got < 4 {
						t.Fatalf("MXFP8 load_view_tko = %d, want >= 4 (A, B, SA, SB)", got)
					}
					if got := opCount(ops, "cuda_tile.mmaf_scaled", true); got != 1 {
						t.Fatalf("mmaf_scaled = %d, want 1", got)
					}
					if got := opCount(ops, "cuda_tile.permute", true); got < 1 {
						t.Fatalf("MXFP8 permute = %d, want >= 1 (transposed SA [4,128] -> [128,4])", got)
					}
					if !strings.Contains(mod.String(), "tile=(4x128)") {
						t.Fatalf("MXFP8 missing transposed SA partition tile=(4x128):\n%s", mod.String())
					}
					if mm.RuntimeK {
						if !strings.Contains(mod.String(), "%K: !cuda_tile.tile<i32>") {
							t.Fatalf("MXFP8 RuntimeK %%K is not tile<i32>:\n%s", mod.String())
						}
						if !strings.Contains(mod.String(), "bounded<0, 2147483647>") {
							t.Fatalf("MXFP8 RuntimeK missing assume bounded<0, 2147483647>")
						}
					}
				}
				if got := opCount(ops, "cuda_tile.load_ptr_tko", true); got != 0 {
					t.Fatalf("load_ptr_tko = %d, want 0", got)
				}
				if !strings.Contains(mod.String(), "div_by<16>") {
					t.Fatalf("missing assume div_by<16> in lowered Tile IR")
				}
				ver := evalVersion(mod)
				wantBC, err := mod.EncodeBytecodeVersion(ver)
				if err != nil {
					t.Fatalf("EncodeBytecodeVersion(%v): %v", ver, err)
				}
				parsed, err := tileir.ParseString(mod.String())
				if err != nil {
					t.Fatalf("ParseString: %v", err)
				}
				if gotBC, err := parsed.EncodeBytecodeVersion(ver); err != nil || !bytes.Equal(gotBC, wantBC) {
					t.Fatalf("bytecode round-trip mismatch: %v", err)
				}

				grid, err := mm.Grid()
				if err != nil {
					t.Fatalf("Grid: %v", err)
				}
				blocks, full := selectEvalBlocks(grid, mDim, nDim, kDim)
				totalBlks := grid[0] * grid[1] * grid[2]
				evalBlks := len(blocks)
				if full {
					evalBlks = totalBlks
				}

				seed := uint64(mDim*1000003 + nDim*1009 + kDim*37)
				if dtype == "mxfp8" {
					seed ^= 0x55aa55aa
				}

				var maxAbs, maxRel float64
				var checked int

				if dtype == "bf16" {
					aBits, bBits := pl20BF16Data(mDim, nDim, kDim, seed)
					const guard = 64
					const bf16Guard uint16 = 0xdead
					cBits := make([]uint16, mDim*nDim+guard)
					for i := mDim * nDim; i < len(cBits); i++ {
						cBits[i] = bf16Guard
					}
					bufs := map[string]any{"C": cBits, "A": aBits, "B": bBits}
					if mm.RuntimeK {
						bufs["K"] = []int32{int32(kDim)}
					}
					if err := evalBlocks(mod, grid, blocks, bufs); err != nil {
						t.Fatalf("evalBlocks: %v", err)
					}
					for i, v := range cBits[mDim*nDim:] {
						if v != bf16Guard {
							t.Fatalf("BF16 OOB write past M=%d at guard[%d]: got 0x%04x, want 0x%04x", mDim, i, v, bf16Guard)
						}
					}
					checkTile := func(bx, by int) {
						r0, c0 := bx*mm.BM, by*mm.BN
						r1 := min(r0+mm.BM, mDim)
						c1 := min(c0+mm.BN, nDim)
						for r := r0; r < r1; r++ {
							for c := c0; c < c1; c++ {
								ref := bf16DotRef(aBits, bBits, nDim, kDim, r, c)
								got := float64(cuda.BF16frombits(cBits[r*nDim+c]))
								absErr, _ := updateErr(&maxAbs, &maxRel, got, ref)
								wantBF := float64(cuda.BF16frombits(cuda.BF16bits(float32(ref))))
								tol := 0.02 + 0.02*math.Abs(wantBF)
								if math.IsNaN(got) || math.Abs(got-wantBF) > tol {
									t.Fatalf("BF16 C[%d,%d] = %v, want %v (ref=%v, absErr=%.3g, tol=%.3g)",
										r, c, got, wantBF, ref, absErr, tol)
								}
								checked++
							}
						}
					}
					if full {
						for bx := range grid[0] {
							for by := range grid[1] {
								checkTile(bx, by)
							}
						}
					} else {
						for _, blk := range blocks {
							checkTile(blk[0], blk[1])
						}
					}
				} else {
					a, b, sa, sb := pl20MXFP8Data(mDim, nDim, kDim, seed)
					const guard = 64
					cOut := make([]float32, mDim*nDim+guard)
					for i := mDim * nDim; i < len(cOut); i++ {
						cOut[i] = float32(math.NaN())
					}
					bufs := map[string]any{
						"C": cOut, "A": a, "B": b, "SA": sa, "SB": sb,
					}
					if mm.RuntimeK {
						bufs["K"] = []int32{int32(kDim)}
					}
					if err := evalBlocks(mod, grid, blocks, bufs); err != nil {
						t.Fatalf("evalBlocks: %v", err)
					}
					for i, v := range cOut[mDim*nDim:] {
						if !math.IsNaN(float64(v)) {
							t.Fatalf("MXFP8 OOB write past M=%d at guard[%d]: got %v, want NaN", mDim, i, v)
						}
					}
					checkTile := func(bx, by int) {
						r0, c0 := bx*mm.BM, by*mm.BN
						r1 := min(r0+mm.BM, mDim)
						c1 := min(c0+mm.BN, nDim)
						for r := r0; r < r1; r++ {
							for c := c0; c < c1; c++ {
								ref := mxfp8DotRef(a, b, sa, sb, mDim, nDim, kDim, r, c)
								got := float64(cOut[r*nDim+c])
								absErr, _ := updateErr(&maxAbs, &maxRel, got, ref)
								tol := 1e-3 + 1e-4*math.Abs(ref)
								if math.IsNaN(got) || absErr > tol {
									t.Fatalf("MXFP8 C[%d,%d] = %v, ref=%v, absErr=%.3g > tol=%.3g",
										r, c, got, ref, absErr, tol)
								}
								checked++
							}
						}
					}
					if full {
						for bx := range grid[0] {
							for by := range grid[1] {
								checkTile(bx, by)
							}
						}
					} else {
						for _, blk := range blocks {
							checkTile(blk[0], blk[1])
						}
					}
				}

				st := parityStats{
					dtype:     dtype,
					m:         mDim,
					n:         nDim,
					k:         kDim,
					evalBlks:  evalBlks,
					totalBlks: totalBlks,
					elems:     checked,
					maxAbs:    maxAbs,
					maxRel:    maxRel,
				}
				results[idx] = st
				t.Logf("dtype=%-5s M=%-4d N=%-4d K=%-4d blocks=%d/%d elems=%d max_abs=%.3e max_rel=%.3e",
					st.dtype, st.m, st.n, st.k, st.evalBlks, st.totalBlks, st.elems, st.maxAbs, st.maxRel)
			})
		}
	})

	var b strings.Builder
	b.WriteString("\nM2 PL20 CPU-Evaluator Parity Summary:\n")
	fmt.Fprintf(&b, "%-6s %5s %5s %5s %10s %8s %12s %12s\n",
		"DTYPE", "M", "N", "K", "BLOCKS", "ELEMS", "MAX_ABS_ERR", "MAX_REL_ERR")
	for _, r := range results {
		if r.elems == 0 {
			continue
		}
		fmt.Fprintf(&b, "%-6s %5d %5d %5d %4d/%-5d %8d %12.4e %12.4e\n",
			r.dtype, r.m, r.n, r.k, r.evalBlks, r.totalBlks, r.elems, r.maxAbs, r.maxRel)
	}
	t.Log(b.String())
}

type m3SASSCounts struct {
	UTMALDG int
	UTCMMA  int
	Narrow  int
	Spills  int
	Total   int
}

func countM3SASS(dis *sass.Disassembly) m3SASSCounts {
	var c m3SASSCounts
	if dis == nil {
		return c
	}
	for _, fn := range dis.Functions {
		for _, inst := range fn.Instructions {
			op := strings.ToUpper(strings.TrimSpace(inst.Opcode))
			if op == "" {
				continue
			}
			c.Total++
			parts := strings.Split(op, ".")
			base := parts[0]
			switch {
			case base == "UTMALDG":
				c.UTMALDG++
			case strings.HasPrefix(base, "UTC") && strings.Contains(base, "MMA"):
				c.UTCMMA++
			case base == "LDL" || base == "STL":
				c.Spills++
			case base == "LDG":
				for _, mod := range parts[1:] {
					if mod == "U8" || mod == "U16" || mod == "S8" || mod == "S16" {
						c.Narrow++
						break
					}
				}
			}
		}
	}
	return c
}

func TestM3SASSCountsClassifier(t *testing.T) {
	dis := &sass.Disassembly{
		Functions: []*sass.Function{{
			Name: "k",
			Instructions: []sass.Instruction{
				{Opcode: "UTMALDG.2D.CTA_GROUP::1"},
				{Opcode: "UTCHMMA.16832.BF16"},
				{Opcode: "UTCMMA.F32.E4M3"},
				{Opcode: "LDG.E.U8"},
				{Opcode: "LDG.E.U16"},
				{Opcode: "LDG.E.128"},
				{Opcode: "LDL.LU"},
				{Opcode: "STL"},
				{Opcode: "EXIT"},
			},
		}},
	}
	got := countM3SASS(dis)
	want := m3SASSCounts{UTMALDG: 1, UTCMMA: 2, Narrow: 2, Spills: 2, Total: 9}
	if got != want {
		t.Fatalf("countM3SASS = %+v, want %+v", got, want)
	}
}

// sampleCoords returns a deterministic set of (row, col) points to verify on
// host against the float64 reference after a full GPU launch.
func sampleCoords(m, n, k int) [][2]int {
	if int64(m)*int64(n)*int64(k) <= 4_000_000 {
		coords := make([][2]int, 0, m*n)
		for r := range m {
			for c := range n {
				coords = append(coords, [2]int{r, c})
			}
		}
		return coords
	}
	rows := []int{0, m / 2, m - 1}
	if m >= 4 {
		rows = append(rows, m/4, (3*m)/4)
	}
	cols := []int{0, 1, n / 4, n / 2, (3 * n) / 4, n - 2, n - 1}
	seen := make(map[[2]int]bool)
	var coords [][2]int
	for _, r := range rows {
		if r < 0 || r >= m {
			continue
		}
		for _, c := range cols {
			if c < 0 || c >= n {
				continue
			}
			pt := [2]int{r, c}
			if !seen[pt] {
				seen[pt] = true
				coords = append(coords, pt)
			}
		}
	}
	return coords
}

// TestM3PL20GPUGate is the one-command M3 GB300 (sm_103a) gate for PL20 BF16
// and MXFP8 GEMMs:
//
//	CUDATEST_RUN_M3_GATE=1 go test -C nvidia -v -run TestM3PL20GPUGate ./x/ir/lower
//
// When enabled, it lowers each PL20 shape, compiles to sm_103a CUBIN via
// tileiras, verifies .nv.host retention, disassembles with nvdisasm +
// nvidia/x/isa/sass to assert UTMALDG > 0, UTC*MMA > 0, narrow loads == 0,
// spills == 0, and (when a CUDA driver/device is available) launches on GPU
// and checks numerical parity against a float64 reference.
func TestM3PL20GPUGate(t *testing.T) {
	switch v := os.Getenv(m3GPUGateEnv); v {
	case "":
		t.Skipf("set %s=1 to run M3 GB300 GPU gate", m3GPUGateEnv)
	case "1":
	default:
		t.Fatalf("%s=%q, want 1", m3GPUGateEnv, v)
	}

	var (
		dev    *cuda.Device
		stream *cuda.Stream
		hasGPU bool
	)
	if d, err := cuda.NewDevice(0); err == nil {
		dev = d
		t.Cleanup(func() { dev.Close() })
		if s, err := dev.NewStream(); err == nil {
			stream = s
			t.Cleanup(func() { stream.Close() })
			hasGPU = true
			name, _ := dev.Name()
			major, minor, _ := dev.ComputeCapability()
			drvVer, _ := driver.DriverGetVersion()
			t.Logf("CUDA device 0: %s (sm_%d%d), driver=%d", name, major, minor, drvVer)
		} else {
			t.Logf("CUDA stream unavailable (%v); running compile + SASS gate without GPU launch", err)
		}
	} else {
		t.Logf("CUDA driver/device unavailable (%v); running compile + SASS gate without GPU launch", err)
	}

	nvdisasm := sass.NvdisasmSource{}

	for _, dtype := range pl20Types {
		for _, mDim := range pl20M3Ms {
			for _, nDim := range pl20NKs {
				for _, kDim := range pl20NKs {
					mm := pl20Matmul(dtype, mDim, nDim, kDim)
					t.Run(mm.Name, func(t *testing.T) {
						if err := mm.CheckTMA(); err != nil {
							t.Fatalf("CheckTMA: %v", err)
						}
						mod, err := LowerMatmul(mm)
						if err != nil {
							t.Fatalf("LowerMatmul: %v", err)
						}
						bc, err := mod.EncodeBytecodeVersion(evalVersion(mod))
						if err != nil {
							t.Fatalf("EncodeBytecodeVersion: %v", err)
						}

						ctx := testdeadline.Context(t)
						// tileiras --gpu-name rejects the 'a' suffix; sm_103 targets GB300 (sm_103a).
						res, err := tileir.Assemble(ctx, bc,
							tileir.WithGPUName("sm_103"),
							tileir.WithOptLevel(3),
							tileir.WithRemarks("all"),
						)
						if err != nil {
							t.Fatalf("tileiras(sm_103): %v", testdeadline.Err(ctx, err))
						}
						if logText := strings.TrimSpace(res.Log); logText != "" {
							t.Logf("tileiras log %s:\n%s", mm.Name, logText)
						}
						for _, rmk := range res.Remarks {
							t.Logf("tileiras remark %s: kind=%s pass=%s name=%s inst=%q shape=%q reason=%q msg=%q",
								mm.Name, rmk.Kind, rmk.Pass, rmk.Name, rmk.Instruction, rmk.Shape, rmk.Reason, rmk.Remark)
						}
						if err := CheckCubinRetainsNVHost(res.CUBIN); err != nil {
							t.Fatalf("CheckCubinRetainsNVHost: %v", err)
						}

						dis, err := nvdisasm.DisassembleCUBIN(res.CUBIN)
						if err != nil {
							t.Fatalf("nvdisasm: %v", err)
						}
						sc := countM3SASS(dis)
						t.Logf("SASS %s: total=%d UTMALDG=%d UTC*MMA=%d narrow=%d spills=%d",
							mm.Name, sc.Total, sc.UTMALDG, sc.UTCMMA, sc.Narrow, sc.Spills)
						if sc.UTMALDG == 0 {
							t.Errorf("UTMALDG count = 0, want > 0")
						}
						if sc.UTCMMA == 0 {
							t.Errorf("UTC*MMA count = 0, want > 0")
						}
						if sc.Narrow != 0 {
							t.Errorf("narrow load (LDG.E.U8/U16) count = %d, want 0", sc.Narrow)
						}
						if sc.Spills != 0 {
							t.Errorf("spill (LDL/STL) count = %d, want 0", sc.Spills)
						}

						if !hasGPU {
							return
						}

						reqBlk, err := requiredBlock(res.CUBIN, mm.Name)
						if err != nil {
							t.Fatalf("requiredBlock: %v", err)
						}
						grid, err := mm.Grid()
						if err != nil {
							t.Fatalf("Grid: %v", err)
						}
						cuMod, err := cuda.LoadModule(dev, res.CUBIN)
						if err != nil {
							t.Fatalf("cuda.LoadModule: %v", err)
						}
						defer cuMod.Close()
						kern, err := cuMod.Function(mm.Name)
						if err != nil {
							t.Fatalf("cuMod.Function(%s): %v", mm.Name, err)
						}

						seed := uint64(mDim*1000003 + nDim*1009 + kDim*37)
						if dtype == "mxfp8" {
							seed ^= 0x55aa55aa
						}
						coords := sampleCoords(mDim, nDim, kDim)
						var maxAbs, maxRel float64

						if dtype == "bf16" {
							aBits, bBits := pl20BF16Data(mDim, nDim, kDim, seed)
							cBits := make([]uint16, mDim*nDim)
							dC, err := cuda.Alloc[uint16](dev, len(cBits))
							if err != nil {
								t.Fatalf("cuda.Alloc C: %v", err)
							}
							defer dC.Close()
							dA, err := cuda.Alloc[uint16](dev, len(aBits))
							if err != nil {
								t.Fatalf("cuda.Alloc A: %v", err)
							}
							defer dA.Close()
							dB, err := cuda.Alloc[uint16](dev, len(bBits))
							if err != nil {
								t.Fatalf("cuda.Alloc B: %v", err)
							}
							defer dB.Close()
							if err := dev.WithContext(func() error {
								if err := dA.CopyFromHost(aBits); err != nil {
									return err
								}
								return dB.CopyFromHost(bBits)
							}); err != nil {
								t.Fatalf("CopyFromHost: %v", err)
							}
							launchArgs := []any{dC, dA, dB}
							if mm.RuntimeK {
								launchArgs = append(launchArgs, int32(kDim))
							}
							if err := cuda.RawKernel(kern.Raw()).
								Grid(uint32(grid[0]), uint32(grid[1]), uint32(grid[2])).
								Block(reqBlk[0], reqBlk[1], reqBlk[2]).
								On(stream).
								Launch(launchArgs...); err != nil {
								t.Fatalf("Launch: %v", err)
							}
							syncCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
							defer cancel()
							if err := stream.Synchronize(syncCtx); err != nil {
								t.Fatalf("Synchronize: %v", err)
							}
							if err := dev.WithContext(func() error { return dC.CopyToHost(cBits) }); err != nil {
								t.Fatalf("CopyToHost: %v", err)
							}
							for _, pt := range coords {
								r, c := pt[0], pt[1]
								ref := bf16DotRef(aBits, bBits, nDim, kDim, r, c)
								got := float64(cuda.BF16frombits(cBits[r*nDim+c]))
								absErr, _ := updateErr(&maxAbs, &maxRel, got, ref)
								wantBF := float64(cuda.BF16frombits(cuda.BF16bits(float32(ref))))
								tol := 0.02 + 0.02*math.Abs(wantBF)
								if math.IsNaN(got) || math.Abs(got-wantBF) > tol {
									t.Fatalf("GPU BF16 C[%d,%d] = %v, want %v (ref=%v, absErr=%.3g, tol=%.3g)",
										r, c, got, wantBF, ref, absErr, tol)
								}
							}
						} else {
							a, b, sa, sb := pl20MXFP8Data(mDim, nDim, kDim, seed)
							cOut := make([]float32, mDim*nDim)
							dC, err := cuda.Alloc[float32](dev, len(cOut))
							if err != nil {
								t.Fatalf("cuda.Alloc C: %v", err)
							}
							defer dC.Close()
							dA, err := cuda.Alloc[uint8](dev, len(a))
							if err != nil {
								t.Fatalf("cuda.Alloc A: %v", err)
							}
							defer dA.Close()
							dB, err := cuda.Alloc[uint8](dev, len(b))
							if err != nil {
								t.Fatalf("cuda.Alloc B: %v", err)
							}
							defer dB.Close()
							dSA, err := cuda.Alloc[uint8](dev, len(sa))
							if err != nil {
								t.Fatalf("cuda.Alloc SA: %v", err)
							}
							defer dSA.Close()
							dSB, err := cuda.Alloc[uint8](dev, len(sb))
							if err != nil {
								t.Fatalf("cuda.Alloc SB: %v", err)
							}
							defer dSB.Close()
							if err := dev.WithContext(func() error {
								if err := dA.CopyFromHost(a); err != nil {
									return err
								}
								if err := dB.CopyFromHost(b); err != nil {
									return err
								}
								if err := dSA.CopyFromHost(sa); err != nil {
									return err
								}
								return dSB.CopyFromHost(sb)
							}); err != nil {
								t.Fatalf("CopyFromHost: %v", err)
							}
							launchArgs := []any{dC, dA, dB, dSA, dSB}
							if mm.RuntimeK {
								launchArgs = append(launchArgs, int32(kDim))
							}
							if err := cuda.RawKernel(kern.Raw()).
								Grid(uint32(grid[0]), uint32(grid[1]), uint32(grid[2])).
								Block(reqBlk[0], reqBlk[1], reqBlk[2]).
								On(stream).
								Launch(launchArgs...); err != nil {
								t.Fatalf("Launch: %v", err)
							}
							syncCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
							defer cancel()
							if err := stream.Synchronize(syncCtx); err != nil {
								t.Fatalf("Synchronize: %v", err)
							}
							if err := dev.WithContext(func() error { return dC.CopyToHost(cOut) }); err != nil {
								t.Fatalf("CopyToHost: %v", err)
							}
							for _, pt := range coords {
								r, c := pt[0], pt[1]
								ref := mxfp8DotRef(a, b, sa, sb, mDim, nDim, kDim, r, c)
								got := float64(cOut[r*nDim+c])
								absErr, _ := updateErr(&maxAbs, &maxRel, got, ref)
								tol := 1e-2 + 1e-3*math.Abs(ref)
								if math.IsNaN(got) || absErr > tol {
									t.Fatalf("GPU MXFP8 C[%d,%d] = %v, ref=%v, absErr=%.3g > tol=%.3g",
										r, c, got, ref, absErr, tol)
								}
							}
						}
						t.Logf("GPU parity %s (checked=%d): max_abs=%.3e max_rel=%.3e",
							mm.Name, len(coords), maxAbs, maxRel)
					})
				}
			}
		}
	}

	t.Run("hints_probe", func(t *testing.T) {
		const mDim, nDim, kDim = 128, 960, 3840
		allowTrue := true

		makeBase := func(name string) Matmul {
			mm := pl20Matmul("bf16", mDim, nDim, kDim)
			mm.Name = name
			mm.TargetArch = "sm_103"
			return mm
		}

		// (a) load_view_tko {latency = 4, allow_tma = true}
		loadHintsMM := makeBase("probe_bf16_load_lat4_tma")
		loadHintsMM.LoadLatency = 4
		loadHintsMM.AllowTMA = &allowTrue

		// (b1) entry {occupancy = 2} (clamped to safe register budget)
		occMM := makeBase("probe_bf16_entry_occ2")
		occMM.OccupancyHint = ClampOccupancyHint(2, EstimateMatmulRegsPerCTA(occMM))

		// (c) SelectMatmulSchedule (single-launch deterministic SplitK + LoadLatency=4)
		schedMM := SelectMatmulSchedule("bf16", mDim, nDim, kDim, 0)
		schedMM.Name = "probe_bf16_sched_splitk_lat4"

		probes := []struct {
			name string
			mm   Matmul
		}{
			{"load_latency4_allow_tma", loadHintsMM},
			{"entry_occupancy_clamped", occMM},
			{"select_schedule_splitk_lat4", schedMM},
		}

		for _, tc := range probes {
			t.Run(tc.name, func(t *testing.T) {
				mm := tc.mm
				mod, err := LowerMatmul(mm)
				if err != nil {
					t.Fatalf("LowerMatmul: %v", err)
				}
				ver := evalVersion(mod)
				bc, err := mod.EncodeBytecodeVersion(ver)
				if err != nil {
					t.Fatalf("EncodeBytecodeVersion(%v): %v", ver, err)
				}

				ctx := testdeadline.Context(t)
				res, err := tileir.Assemble(ctx, bc,
					tileir.WithGPUName("sm_103"),
					tileir.WithOptLevel(3),
					tileir.WithRemarks("all"),
				)
				if err != nil {
					t.Logf("tileiras REJECT %s (entryHints=%q loadLatency=%d splitK=%d): %v",
						tc.name, mod.Functions[0].OptHints, mm.LoadLatency, mm.SplitK, testdeadline.Err(ctx, err))
					return
				}
				t.Logf("tileiras ACCEPT %s (entryHints=%q loadLatency=%d splitK=%d)",
					tc.name, mod.Functions[0].OptHints, mm.LoadLatency, mm.SplitK)
				if logText := strings.TrimSpace(res.Log); logText != "" {
					t.Logf("tileiras log %s:\n%s", tc.name, logText)
				}
				for _, rmk := range res.Remarks {
					t.Logf("tileiras remark %s: kind=%s pass=%s name=%s inst=%q shape=%q reason=%q msg=%q",
						tc.name, rmk.Kind, rmk.Pass, rmk.Name, rmk.Instruction, rmk.Shape, rmk.Reason, rmk.Remark)
				}
				if err := CheckCubinRetainsNVHost(res.CUBIN); err != nil {
					t.Errorf("CheckCubinRetainsNVHost: %v", err)
				}

				regs := -1
				if krs, err := sass.InspectCubin(res.CUBIN); err == nil {
					for _, kr := range krs {
						if kr.Name == mm.Name || len(krs) == 1 {
							regs = kr.Registers
							break
						}
					}
				}
				dis, err := nvdisasm.DisassembleCUBIN(res.CUBIN)
				if err != nil {
					t.Fatalf("nvdisasm: %v", err)
				}
				sc := countM3SASS(dis)
				t.Logf("SASS %s: total=%d UTMALDG=%d UTCHMMA/UTCMMA=%d narrow=%d spills=%d regs=%d",
					tc.name, sc.Total, sc.UTMALDG, sc.UTCMMA, sc.Narrow, sc.Spills, regs)

				if !hasGPU {
					return
				}
				reqBlk, err := requiredBlock(res.CUBIN, mm.Name)
				if err != nil {
					t.Fatalf("requiredBlock: %v", err)
				}
				grid, err := mm.Grid()
				if err != nil {
					t.Fatalf("Grid: %v", err)
				}
				cuMod, err := cuda.LoadModule(dev, res.CUBIN)
				if err != nil {
					t.Fatalf("cuda.LoadModule: %v", err)
				}
				defer cuMod.Close()
				kern, err := cuMod.Function(mm.Name)
				if err != nil {
					t.Fatalf("cuMod.Function(%s): %v", mm.Name, err)
				}
				if regs < 0 {
					if r, err := kern.Attribute(driver.FuncAttributeNumRegs); err == nil {
						regs = int(r)
					}
				}

				aBits, bBits := pl20BF16Data(mDim, nDim, kDim, 0x51a70001)
				cBits := make([]uint16, mDim*nDim)
				dC, err := cuda.Alloc[uint16](dev, len(cBits))
				if err != nil {
					t.Fatalf("cuda.Alloc C: %v", err)
				}
				defer dC.Close()
				dA, err := cuda.Alloc[uint16](dev, len(aBits))
				if err != nil {
					t.Fatalf("cuda.Alloc A: %v", err)
				}
				defer dA.Close()
				dB, err := cuda.Alloc[uint16](dev, len(bBits))
				if err != nil {
					t.Fatalf("cuda.Alloc B: %v", err)
				}
				defer dB.Close()
				if err := dev.WithContext(func() error {
					if err := dC.CopyFromHost(cBits); err != nil {
						return err
					}
					if err := dA.CopyFromHost(aBits); err != nil {
						return err
					}
					return dB.CopyFromHost(bBits)
				}); err != nil {
					t.Fatalf("CopyFromHost: %v", err)
				}
				launchArgs := []any{dC, dA, dB}
				if mm.UsesSingleLaunchSplitK() {
					dW, err := cuda.Alloc[float32](dev, mm.SplitKWorkspaceElements())
					if err != nil {
						t.Fatalf("cuda.Alloc W: %v", err)
					}
					defer dW.Close()
					dS, err := cuda.Alloc[int32](dev, mm.SplitKSemaphoreElements())
					if err != nil {
						t.Fatalf("cuda.Alloc S: %v", err)
					}
					defer dS.Close()
					zeros := make([]int32, mm.SplitKSemaphoreElements())
					if err := dev.WithContext(func() error { return dS.CopyFromHost(zeros) }); err != nil {
						t.Fatalf("CopyFromHost S: %v", err)
					}
					launchArgs = append(launchArgs, dW, dS)
				}
				if err := cuda.RawKernel(kern.Raw()).
					Grid(uint32(grid[0]), uint32(grid[1]), uint32(grid[2])).
					Block(reqBlk[0], reqBlk[1], reqBlk[2]).
					On(stream).
					Launch(launchArgs...); err != nil {
					t.Fatalf("Launch: %v", err)
				}
				syncCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
				defer cancel()
				if err := stream.Synchronize(syncCtx); err != nil {
					t.Fatalf("Synchronize: %v", err)
				}
				if err := dev.WithContext(func() error { return dC.CopyToHost(cBits) }); err != nil {
					t.Fatalf("CopyToHost: %v", err)
				}
				coords := sampleCoords(mDim, nDim, kDim)
				var maxAbs, maxRel float64
				tolScale := 0.02
				if mm.SplitK > 1 {
					tolScale = 0.05
				}
				for _, pt := range coords {
					r, c := pt[0], pt[1]
					ref := bf16DotRef(aBits, bBits, nDim, kDim, r, c)
					got := float64(cuda.BF16frombits(cBits[r*nDim+c]))
					absErr, _ := updateErr(&maxAbs, &maxRel, got, ref)
					wantBF := float64(cuda.BF16frombits(cuda.BF16bits(float32(ref))))
					tol := tolScale + tolScale*math.Abs(wantBF)
					if math.IsNaN(got) || math.Abs(got-wantBF) > tol {
						t.Fatalf("GPU probe %s C[%d,%d] = %v, want %v (ref=%v, absErr=%.3g, tol=%.3g)",
							tc.name, r, c, got, wantBF, ref, absErr, tol)
					}
				}
				t.Logf("GPU parity %s (checked=%d regs=%d): max_abs=%.3e max_rel=%.3e",
					tc.name, len(coords), regs, maxAbs, maxRel)
			})
		}
	})

	// Verify single-launch deterministic last-CTA Split-K (self-resetting
	// semaphores, zero per-launch memset) compiles cleanly on sm_103 and passes
	// consecutive-launch bit-exact GPU parity for both BF16 and MXFP8 small-M.
	t.Run("splitk_workspace", func(t *testing.T) {
		for _, dtype := range pl20Types {
			mm := SelectMatmulSchedule(dtype, 1, 960, 3840, 0)
			t.Run(mm.Name+"_single_launch", func(t *testing.T) {
				if mm.SplitK <= 1 || !mm.UsesSingleLaunchSplitK() {
					t.Fatalf("expected single-launch deterministic SplitK > 1 for %s, got SplitK=%d ws=%v atomic=%v",
						mm.Name, mm.SplitK, mm.SplitKWorkspace, mm.NondeterministicAtomics)
				}
				mod1, err := LowerMatmul(mm)
				if err != nil {
					t.Fatalf("LowerMatmul: %v", err)
				}
				bc1, err := mod1.EncodeBytecodeVersion(evalVersion(mod1))
				if err != nil {
					t.Fatalf("EncodeBytecodeVersion: %v", err)
				}
				ctx := testdeadline.Context(t)
				res1, err := tileir.Assemble(ctx, bc1, tileir.WithGPUName("sm_103"), tileir.WithOptLevel(3), tileir.WithRemarks("all"))
				if err != nil {
					t.Fatalf("tileiras: %v", testdeadline.Err(ctx, err))
				}
				if err := CheckCubinRetainsNVHost(res1.CUBIN); err != nil {
					t.Fatalf("CheckCubinRetainsNVHost: %v", err)
				}
				dis1, err := nvdisasm.DisassembleCUBIN(res1.CUBIN)
				if err != nil {
					t.Fatalf("nvdisasm: %v", err)
				}
				sc1 := countM3SASS(dis1)
				t.Logf("SASS %s single-launch SplitK=%d: UTMALDG=%d UTC*MMA=%d narrow=%d spills=%d",
					mm.Name, mm.SplitK, sc1.UTMALDG, sc1.UTCMMA, sc1.Narrow, sc1.Spills)
				if sc1.UTMALDG == 0 || sc1.UTCMMA == 0 || sc1.Narrow != 0 || sc1.Spills != 0 {
					t.Errorf("single-launch SplitK SASS gate failed: %+v", sc1)
				}
				if !hasGPU {
					return
				}

				reqBlk1, err := requiredBlock(res1.CUBIN, mm.Name)
				if err != nil {
					t.Fatalf("requiredBlock: %v", err)
				}
				grid1, err := mm.Grid()
				if err != nil {
					t.Fatalf("Grid: %v", err)
				}
				cuMod1, err := cuda.LoadModule(dev, res1.CUBIN)
				if err != nil {
					t.Fatalf("LoadModule: %v", err)
				}
				defer cuMod1.Close()
				kern1, err := cuMod1.Function(mm.Name)
				if err != nil {
					t.Fatalf("Function: %v", err)
				}

				dW, err := cuda.Alloc[float32](dev, mm.SplitKWorkspaceElements())
				if err != nil {
					t.Fatalf("cuda.Alloc W: %v", err)
				}
				defer dW.Close()
				dS, err := cuda.Alloc[int32](dev, mm.SplitKSemaphoreElements())
				if err != nil {
					t.Fatalf("cuda.Alloc S: %v", err)
				}
				defer dS.Close()
				// Zero semaphores ONCE at allocation; never memset dW, dC, or dS between launches.
				semZeros := make([]int32, mm.SplitKSemaphoreElements())
				if err := dev.WithContext(func() error { return dS.CopyFromHost(semZeros) }); err != nil {
					t.Fatalf("CopyFromHost S: %v", err)
				}

				if dtype == "bf16" {
					aBits, bBits := pl20BF16Data(mm.M, mm.N, mm.K, 0x7777)
					cBits1 := make([]uint16, mm.M*mm.N)
					cBits2 := make([]uint16, mm.M*mm.N)
					dC, err := cuda.Alloc[uint16](dev, len(cBits1))
					if err != nil {
						t.Fatalf("cuda.Alloc C: %v", err)
					}
					defer dC.Close()
					dA, err := cuda.Alloc[uint16](dev, len(aBits))
					if err != nil {
						t.Fatalf("cuda.Alloc A: %v", err)
					}
					defer dA.Close()
					dB, err := cuda.Alloc[uint16](dev, len(bBits))
					if err != nil {
						t.Fatalf("cuda.Alloc B: %v", err)
					}
					defer dB.Close()
					if err := dev.WithContext(func() error {
						if err := dA.CopyFromHost(aBits); err != nil {
							return err
						}
						return dB.CopyFromHost(bBits)
					}); err != nil {
						t.Fatalf("CopyFromHost: %v", err)
					}
					launch := func(dst []uint16) {
						if err := cuda.RawKernel(kern1.Raw()).Grid(uint32(grid1[0]), uint32(grid1[1]), uint32(grid1[2])).Block(reqBlk1[0], reqBlk1[1], reqBlk1[2]).On(stream).Launch(dC, dA, dB, dW, dS); err != nil {
							t.Fatalf("Launch: %v", err)
						}
						syncCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
						defer cancel()
						if err := stream.Synchronize(syncCtx); err != nil {
							t.Fatalf("Synchronize: %v", err)
						}
						if err := dev.WithContext(func() error { return dC.CopyToHost(dst) }); err != nil {
							t.Fatalf("CopyToHost: %v", err)
						}
					}
					launch(cBits1)
					launch(cBits2) // 2nd launch with zero memset between launches
					for c := range mm.N {
						if cBits1[c] != cBits2[c] {
							t.Fatalf("GPU single-launch SplitK BF16 C[0,%d] not bit-exact across replays: 0x%04x != 0x%04x", c, cBits1[c], cBits2[c])
						}
						ref := bf16DotRef(aBits, bBits, mm.N, mm.K, 0, c)
						got := float64(cuda.BF16frombits(cBits1[c]))
						wantBF := float64(cuda.BF16frombits(cuda.BF16bits(float32(ref))))
						tol := 0.02 + 0.02*math.Abs(wantBF)
						if math.IsNaN(got) || math.Abs(got-wantBF) > tol {
							t.Fatalf("GPU single-launch SplitK BF16 C[0,%d] = %v, want %v (ref=%v)", c, got, wantBF, ref)
						}
					}
				} else {
					a, b, sa, sb := pl20MXFP8Data(mm.M, mm.N, mm.K, 0x8888)
					cOut1 := make([]float32, mm.M*mm.N)
					cOut2 := make([]float32, mm.M*mm.N)
					dC, err := cuda.Alloc[float32](dev, len(cOut1))
					if err != nil {
						t.Fatalf("cuda.Alloc C: %v", err)
					}
					defer dC.Close()
					dA, err := cuda.Alloc[uint8](dev, len(a))
					if err != nil {
						t.Fatalf("cuda.Alloc A: %v", err)
					}
					defer dA.Close()
					dB, err := cuda.Alloc[uint8](dev, len(b))
					if err != nil {
						t.Fatalf("cuda.Alloc B: %v", err)
					}
					defer dB.Close()
					dSA, err := cuda.Alloc[uint8](dev, len(sa))
					if err != nil {
						t.Fatalf("cuda.Alloc SA: %v", err)
					}
					defer dSA.Close()
					dSB, err := cuda.Alloc[uint8](dev, len(sb))
					if err != nil {
						t.Fatalf("cuda.Alloc SB: %v", err)
					}
					defer dSB.Close()
					if err := dev.WithContext(func() error {
						if err := dA.CopyFromHost(a); err != nil {
							return err
						}
						if err := dB.CopyFromHost(b); err != nil {
							return err
						}
						if err := dSA.CopyFromHost(sa); err != nil {
							return err
						}
						return dSB.CopyFromHost(sb)
					}); err != nil {
						t.Fatalf("CopyFromHost: %v", err)
					}
					launchArgs := []any{dC, dA, dB, dSA, dSB}
					if mm.RuntimeK {
						launchArgs = append(launchArgs, int32(mm.K))
					}
					launchArgs = append(launchArgs, dW, dS)
					launch := func(dst []float32) {
						if err := cuda.RawKernel(kern1.Raw()).Grid(uint32(grid1[0]), uint32(grid1[1]), uint32(grid1[2])).Block(reqBlk1[0], reqBlk1[1], reqBlk1[2]).On(stream).Launch(launchArgs...); err != nil {
							t.Fatalf("Launch: %v", err)
						}
						syncCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
						defer cancel()
						if err := stream.Synchronize(syncCtx); err != nil {
							t.Fatalf("Synchronize: %v", err)
						}
						if err := dev.WithContext(func() error { return dC.CopyToHost(dst) }); err != nil {
							t.Fatalf("CopyToHost: %v", err)
						}
					}
					launch(cOut1)
					launch(cOut2)
					for c := range mm.N {
						if math.Float32bits(cOut1[c]) != math.Float32bits(cOut2[c]) {
							t.Fatalf("GPU single-launch SplitK MXFP8 C[0,%d] not bit-exact across replays: %v != %v", c, cOut1[c], cOut2[c])
						}
						ref := mxfp8DotRef(a, b, sa, sb, mm.M, mm.N, mm.K, 0, c)
						got := float64(cOut1[c])
						tol := 1e-2 + 1e-3*math.Abs(ref)
						if math.IsNaN(got) || math.Abs(got-ref) > tol {
							t.Fatalf("GPU single-launch SplitK MXFP8 C[0,%d] = %v, ref=%v", c, got, ref)
						}
					}
				}
			})
		}
	})

	// Targeted M4 BF16 tuning probe across M in {1, 8, 32, 128} x N in {960, 3840}
	// x K in {960, 3840}, benchmarking single-launch last-CTA deterministic Split-K
	// (with ZERO per-launch memset in the timed loop), BK in {64, 128}, and
	// LoadLatency in {4, 6}.
	t.Run("m4_bf16_tune", func(t *testing.T) {
		allowTrue := true
		const sms = 152
		bf16Spec := egraph.ScaleSpecBF16()
		tuneMs := []int{1, 8, 32, 128}
		tuneNKs := []int{960, 3840}

		type tuneCand struct {
			label string
			mm    Matmul
		}
		makeCand := func(label string, mDim, nDim, kDim, bm, bn, bk int, swapAB bool, occ, lat int) tuneCand {
			mm := Matmul{
				Name:        fmt.Sprintf("m4_bf16_%s_m%d_n%d_k%d", label, mDim, nDim, kDim),
				M:           mDim,
				N:           nDim,
				K:           kDim,
				BM:          bm,
				BN:          bn,
				BK:          bk,
				Scale:       &bf16Spec,
				OutputDType: BF16,
				SwapAB:      swapAB,
				LoadLatency: lat,
				AllowTMA:    &allowTrue,
				TargetArch:  "sm_103",
				RequireTMA:  true,
			}
			tilesM, tilesN := mm.tileCounts()
			kTiles := (kDim + bk - 1) / bk
			mm.SplitK = chooseSplitKForBase(tilesM*tilesN, kTiles, sms)
			if occ > 0 {
				mm.OccupancyHint = ClampOccupancyHint(occ, EstimateMatmulRegsPerCTA(mm))
			}
			return tuneCand{label: label, mm: mm}
		}

		for _, mDim := range tuneMs {
			for _, nDim := range tuneNKs {
				for _, kDim := range tuneNKs {
					var cands []tuneCand
					if mDim <= 32 {
						cands = append(cands,
							makeCand("swap_64x32x64_occ2_lat4", mDim, nDim, kDim, 64, 32, 64, true, 2, 4),
							makeCand("swap_64x32x64_occ2_lat6", mDim, nDim, kDim, 64, 32, 64, true, 2, 6),
							makeCand("swap_64x32x128_occ2_lat4", mDim, nDim, kDim, 64, 32, 128, true, 2, 4),
							makeCand("swap_64x32x128_occ2_lat6", mDim, nDim, kDim, 64, 32, 128, true, 2, 6),
						)
						if nDim%128 == 0 {
							cands = append(cands,
								makeCand("swap_128x32x64_occ2_lat4", mDim, nDim, kDim, 128, 32, 64, true, 2, 4),
								makeCand("swap_128x32x128_occ2_lat4", mDim, nDim, kDim, 128, 32, 128, true, 2, 4),
							)
						}
						cands = append(cands, makeCand("std_64x64x128_occ2_lat4", mDim, nDim, kDim, 64, 64, 128, false, 2, 4))
					} else {
						cands = append(cands,
							makeCand("std_64x64x64_occ2_lat4", mDim, nDim, kDim, 64, 64, 64, false, 2, 4),
							makeCand("std_64x64x64_occ2_lat6", mDim, nDim, kDim, 64, 64, 64, false, 2, 6),
							makeCand("std_64x64x128_occ2_lat4", mDim, nDim, kDim, 64, 64, 128, false, 2, 4),
							makeCand("std_64x64x128_occ2_lat6", mDim, nDim, kDim, 64, 64, 128, false, 2, 6),
							makeCand("std_128x64x64_occ2_lat4", mDim, nDim, kDim, 128, 64, 64, false, 2, 4),
							makeCand("std_128x64x128_occ2_lat4", mDim, nDim, kDim, 128, 64, 128, false, 2, 4),
						)
					}

					shapeName := fmt.Sprintf("m%d_n%d_k%d", mDim, nDim, kDim)
					t.Run(shapeName, func(t *testing.T) {
						var (
							aBits, bBits []uint16
							dA, dB, dC   cuda.Slice[uint16]
							timer        *cuda.EventTimer
						)
						if hasGPU {
							aBits, bBits = pl20BF16Data(mDim, nDim, kDim, uint64(mDim*1000003+nDim*1009+kDim*37))
							var err error
							dA, err = cuda.Alloc[uint16](dev, len(aBits))
							if err != nil {
								t.Fatalf("cuda.Alloc A: %v", err)
							}
							defer dA.Close()
							dB, err = cuda.Alloc[uint16](dev, len(bBits))
							if err != nil {
								t.Fatalf("cuda.Alloc B: %v", err)
							}
							defer dB.Close()
							dC, err = cuda.Alloc[uint16](dev, mDim*nDim)
							if err != nil {
								t.Fatalf("cuda.Alloc C: %v", err)
							}
							defer dC.Close()
							if err := dev.WithContext(func() error {
								if err := dA.CopyFromHost(aBits); err != nil {
									return err
								}
								return dB.CopyFromHost(bBits)
							}); err != nil {
								t.Fatalf("CopyFromHost: %v", err)
							}
							timer, err = cuda.NewEventTimer(dev, []*cuda.Stream{stream})
							if err != nil {
								t.Fatalf("NewEventTimer: %v", err)
							}
							defer timer.Close()
						}

						for _, cand := range cands {
							mm := cand.mm
							t.Run(cand.label, func(t *testing.T) {
								mod1, err := LowerMatmul(mm)
								if err != nil {
									t.Fatalf("LowerMatmul: %v", err)
								}
								bc1, err := mod1.EncodeBytecodeVersion(evalVersion(mod1))
								if err != nil {
									t.Fatalf("EncodeBytecodeVersion: %v", err)
								}
								ctx := testdeadline.Context(t)
								res1, err := tileir.Assemble(ctx, bc1,
									tileir.WithGPUName("sm_103"),
									tileir.WithOptLevel(3),
									tileir.WithRemarks("all"),
								)
								if err != nil {
									t.Fatalf("tileiras: %v", testdeadline.Err(ctx, err))
								}
								if err := CheckCubinRetainsNVHost(res1.CUBIN); err != nil {
									t.Fatalf("CheckCubinRetainsNVHost: %v", err)
								}
								regs := -1
								if krs, err := sass.InspectCubin(res1.CUBIN); err == nil {
									for _, kr := range krs {
										if kr.Name == mm.Name || len(krs) == 1 {
											regs = kr.Registers
											break
										}
									}
								}
								dis1, err := nvdisasm.DisassembleCUBIN(res1.CUBIN)
								if err != nil {
									t.Fatalf("nvdisasm: %v", err)
								}
								sc1 := countM3SASS(dis1)

								useSingleSplitK := mm.UsesSingleLaunchSplitK()
								avgUS := math.NaN()
								if hasGPU {
									reqBlk1, err := requiredBlock(res1.CUBIN, mm.Name)
									if err != nil {
										t.Fatalf("requiredBlock: %v", err)
									}
									grid1, err := mm.Grid()
									if err != nil {
										t.Fatalf("Grid: %v", err)
									}
									cuMod1, err := cuda.LoadModule(dev, res1.CUBIN)
									if err != nil {
										t.Fatalf("LoadModule: %v", err)
									}
									defer cuMod1.Close()
									kern1, err := cuMod1.Function(mm.Name)
									if err != nil {
										t.Fatalf("Function(%s): %v", mm.Name, err)
									}
									if regs < 0 {
										if r, err := kern1.Attribute(driver.FuncAttributeNumRegs); err == nil {
											regs = int(r)
										}
									}

									launchArgs := []any{dC, dA, dB}
									if useSingleSplitK {
										dW, err := cuda.Alloc[float32](dev, mm.SplitKWorkspaceElements())
										if err != nil {
											t.Fatalf("cuda.Alloc W: %v", err)
										}
										defer dW.Close()
										dS, err := cuda.Alloc[int32](dev, mm.SplitKSemaphoreElements())
										if err != nil {
											t.Fatalf("cuda.Alloc S: %v", err)
										}
										defer dS.Close()
										// Zero semaphores ONCE before correctness + warmup + timed loop.
										semZeros := make([]int32, mm.SplitKSemaphoreElements())
										if err := dev.WithContext(func() error { return dS.CopyFromHost(semZeros) }); err != nil {
											t.Fatalf("CopyFromHost S: %v", err)
										}
										launchArgs = append(launchArgs, dW, dS)
									}

									launchOnce := func() error {
										return cuda.RawKernel(kern1.Raw()).
											Grid(uint32(grid1[0]), uint32(grid1[1]), uint32(grid1[2])).
											Block(reqBlk1[0], reqBlk1[1], reqBlk1[2]).
											On(stream).
											Launch(launchArgs...)
									}

									// Two consecutive correctness launches with ZERO memset between them
									// to prove self-resetting semaphores stay bit-exact for graph replay.
									if err := launchOnce(); err != nil {
										t.Fatalf("Launch 1: %v", err)
									}
									syncCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
									defer cancel()
									if err := stream.Synchronize(syncCtx); err != nil {
										t.Fatalf("Synchronize 1: %v", err)
									}
									cBits1 := make([]uint16, mDim*nDim)
									if err := dev.WithContext(func() error { return dC.CopyToHost(cBits1) }); err != nil {
										t.Fatalf("CopyToHost 1: %v", err)
									}
									if err := launchOnce(); err != nil {
										t.Fatalf("Launch 2: %v", err)
									}
									if err := stream.Synchronize(syncCtx); err != nil {
										t.Fatalf("Synchronize 2: %v", err)
									}
									cBits2 := make([]uint16, mDim*nDim)
									if err := dev.WithContext(func() error { return dC.CopyToHost(cBits2) }); err != nil {
										t.Fatalf("CopyToHost 2: %v", err)
									}
									for _, pt := range sampleCoords(mDim, nDim, kDim) {
										r, c := pt[0], pt[1]
										if cBits1[r*nDim+c] != cBits2[r*nDim+c] {
											t.Fatalf("GPU replay C[%d,%d] not bit-exact: 0x%04x != 0x%04x", r, c, cBits1[r*nDim+c], cBits2[r*nDim+c])
										}
										ref := bf16DotRef(aBits, bBits, nDim, kDim, r, c)
										got := float64(cuda.BF16frombits(cBits1[r*nDim+c]))
										wantBF := float64(cuda.BF16frombits(cuda.BF16bits(float32(ref))))
										tol := 0.02 + 0.02*math.Abs(wantBF)
										if math.IsNaN(got) || math.Abs(got-wantBF) > tol {
											t.Fatalf("GPU parity C[%d,%d] = %v, want %v (ref=%v)", r, c, got, wantBF, ref)
										}
									}

									// Warmup + timed benchmark (ZERO per-launch memset in loop).
									const warmup, iters = 10, 50
									for range warmup {
										if err := launchOnce(); err != nil {
											t.Fatalf("warmup Launch: %v", err)
										}
									}
									if err := stream.Synchronize(syncCtx); err != nil {
										t.Fatalf("warmup Synchronize: %v", err)
									}
									dur, err := timer.Measure(func() error {
										for range iters {
											if err := launchOnce(); err != nil {
												return err
											}
										}
										return nil
									})
									if err != nil {
										t.Fatalf("EventTimer.Measure: %v", err)
									}
									avgUS = float64(dur.Nanoseconds()) / float64(iters) / 1000.0
								}

								t.Logf("M4_BF16_TUNE shape=%dx%dx%d cfg=%s tile=%dx%dx%d swap=%v occ=%d lat=%d splitK=%d single=%v regs=%d UTMALDG=%d UTCHMMA=%d spills=%d us=%.2f",
									mDim, nDim, kDim, cand.label, mm.BM, mm.BN, mm.BK, mm.SwapAB, mm.OccupancyHint, mm.LoadLatency, mm.SplitK, useSingleSplitK,
									regs, sc1.UTMALDG, sc1.UTCMMA, sc1.Spills, avgUS)
							})
						}
					})
				}
			}
		}
	})
}

func TestSelectMatmulScheduleGB300(t *testing.T) {
	// Small-M BF16 on GB300 (152 SMs): M=1, N=960, K=3840 has base grid 1x15 = 15 CTAs.
	// SelectMatmulSchedule enables SwapAB (BM=64, BN=32, BK=64), single-launch
	// deterministic last-CTA SplitK > 1, OccupancyHint=2, LoadLatency=4,
	// AllowTMA=true, and passes validation + consecutive-launch CPU parity.
	mm := SelectMatmulSchedule("bf16", 1, 960, 3840, 0)
	if !mm.SwapAB {
		t.Fatalf("BF16 M=1 N=960 K=3840 SwapAB = false, want true")
	}
	if mm.BM < 64 || mm.BN != 32 || mm.BK != 128 {
		t.Fatalf("BF16 M=1 SwapAB tile = %dx%dx%d, want BM >= 64, BN == 32, BK == 128", mm.BM, mm.BN, mm.BK)
	}
	if mm.SplitK <= 1 {
		t.Fatalf("BF16 M=1 N=960 K=3840 SplitK = %d, want > 1", mm.SplitK)
	}
	if !mm.UsesSingleLaunchSplitK() {
		t.Fatalf("BF16 M=1 N=960 K=3840 UsesSingleLaunchSplitK = false (ws=%v atomic=%v), want true", mm.SplitKWorkspace, mm.NondeterministicAtomics)
	}
	if mm.OccupancyHint != 2 {
		t.Fatalf("BF16 M=1 OccupancyHint = %d, want 2", mm.OccupancyHint)
	}
	if mm.LoadLatency != 4 {
		t.Fatalf("BF16 LoadLatency = %d, want 4", mm.LoadLatency)
	}
	if mm.AllowTMA == nil || !*mm.AllowTMA {
		t.Fatalf("BF16 AllowTMA = %v, want true", mm.AllowTMA)
	}
	grid, err := mm.Grid()
	if err != nil {
		t.Fatalf("Grid: %v", err)
	}
	baseCTAs := grid[0] * grid[1]
	totalCTAs := baseCTAs * grid[2]
	if baseCTAs != 15 {
		t.Fatalf("base CTAs = %d, want 15", baseCTAs)
	}
	if totalCTAs < 120 {
		t.Fatalf("total CTAs = %d (SplitK=%d), want raised toward 152 SMs", totalCTAs, mm.SplitK)
	}
	t.Logf("GB300 BF16 M=1 N=960 K=3840: tile=%dx%dx%d SwapAB=%v SplitK=%d single=%v occ=%d CTAs=%d (base=%d)",
		mm.BM, mm.BN, mm.BK, mm.SwapAB, mm.SplitK, mm.UsesSingleLaunchSplitK(), mm.OccupancyHint, totalCTAs, baseCTAs)

	if err := mm.CheckTMA(); err != nil {
		t.Fatalf("CheckTMA: %v", err)
	}
	mod, err := LowerMatmul(mm)
	if err != nil {
		t.Fatalf("LowerMatmul: %v", err)
	}
	if err := mod.CheckOpTable(); err != nil {
		t.Fatalf("CheckOpTable: %v", err)
	}
	if errs := mod.VerifyShapes(); len(errs) > 0 {
		t.Fatalf("VerifyShapes: %v", errs)
	}
	if got := opCount(mod.Functions[0].Operations, "cuda_tile.atomic_red_view_tko", true); got != 0 {
		t.Fatalf("atomic_red_view_tko = %d, want 0 (single-launch deterministic SplitK)", got)
	}
	if got := opCount(mod.Functions[0].Operations, "cuda_tile.atomic_rmw_tko", true); got != 1 {
		t.Fatalf("atomic_rmw_tko = %d, want 1 (semaphore increment)", got)
	}
	if got := opCount(mod.Functions[0].Operations, "cuda_tile.if", true); got != 1 {
		t.Fatalf("cuda_tile.if = %d, want 1 (last-CTA reduction)", got)
	}
	ver := evalVersion(mod)
	wantBC, err := mod.EncodeBytecodeVersion(ver)
	if err != nil {
		t.Fatalf("EncodeBytecodeVersion(%v): %v", ver, err)
	}
	parsed, err := tileir.ParseString(mod.String())
	if err != nil {
		t.Fatalf("ParseString: %v", err)
	}
	if gotBC, err := parsed.EncodeBytecodeVersion(ver); err != nil || !bytes.Equal(gotBC, wantBC) {
		t.Fatalf("bytecode round-trip mismatch: %v", err)
	}

	// Verify single-launch CPU-evaluator parity across all SplitK Z-slices on the
	// first and last N tiles, with NaN-poisoned W and C, across 2 consecutive
	// launches reusing semaphores without re-zeroing.
	aBits, bBits := pl20BF16Data(mm.M, mm.N, mm.K, 0x12345)
	wBuf := make([]float32, mm.SplitKWorkspaceElements())
	for i := range wBuf {
		wBuf[i] = float32(math.NaN())
	}
	semBuf := make([]int32, mm.SplitKSemaphoreElements())
	cBits1 := make([]uint16, mm.M*mm.N)
	for i := range cBits1 {
		cBits1[i] = 0xdead
	}
	var blks [][3]int
	for _, by := range []int{0, grid[1] - 1} {
		for bz := range grid[2] {
			blks = append(blks, [3]int{0, by, bz})
		}
	}
	if err := evalBlocks(mod, grid, blks, map[string]any{"C": cBits1, "A": aBits, "B": bBits, "W": wBuf, "S": semBuf}); err != nil {
		t.Fatalf("evalBlocks launch 1: %v", err)
	}
	for i, v := range semBuf {
		if v != 0 {
			t.Fatalf("semaphore[%d] = %d after launch 1, want 0", i, v)
		}
	}
	cBits2 := make([]uint16, mm.M*mm.N)
	for i := range cBits2 {
		cBits2[i] = 0xbeef
	}
	if err := evalBlocks(mod, grid, blks, map[string]any{"C": cBits2, "A": aBits, "B": bBits, "W": wBuf, "S": semBuf}); err != nil {
		t.Fatalf("evalBlocks launch 2: %v", err)
	}
	tileN := mm.BN
	if mm.SwapAB {
		tileN = mm.BM
	}
	var maxAbs, maxRel float64
	for _, by := range []int{0, grid[1] - 1} {
		c0 := by * tileN
		c1 := min(c0+tileN, mm.N)
		for c := c0; c < c1; c++ {
			if cBits1[c] != cBits2[c] {
				t.Fatalf("SplitK BF16 C[0,%d] launch 2 (0x%04x) != launch 1 (0x%04x)", c, cBits2[c], cBits1[c])
			}
			ref := bf16DotRef(aBits, bBits, mm.N, mm.K, 0, c)
			got := float64(cuda.BF16frombits(cBits1[c]))
			absErr, _ := updateErr(&maxAbs, &maxRel, got, ref)
			wantBF := float64(cuda.BF16frombits(cuda.BF16bits(float32(ref))))
			tol := 0.02 + 0.02*math.Abs(wantBF)
			if math.IsNaN(got) || math.Abs(got-wantBF) > tol {
				t.Fatalf("SplitK BF16 C[0,%d] = %v, want %v (ref=%v, absErr=%.3g > tol=%.3g)", c, got, wantBF, ref, absErr, tol)
			}
		}
	}
	t.Logf("SplitK BF16 parity (SplitK=%d, tiles=0,%d): max_abs=%.3e max_rel=%.3e",
		mm.SplitK, grid[1]-1, maxAbs, maxRel)

	// Large-M BF16 already saturates 152 SMs -> SplitK == 1, OccupancyHint == 2, compact 64x64x128.
	large := SelectMatmulSchedule("bf16", 2048, 960, 3840, 0)
	if large.SplitK != 1 {
		t.Fatalf("BF16 M=2048 SplitK = %d, want 1", large.SplitK)
	}
	if large.OccupancyHint != 2 || large.BM != 64 || large.BN != 64 || large.BK != 128 {
		t.Fatalf("BF16 M=2048 tile=%dx%dx%d occ=%d, want 64x64x128 occ=2", large.BM, large.BN, large.BK, large.OccupancyHint)
	}

	// MXFP8 keeps BM >= 128, BK >= 128 and selects SplitK > 1 at small M.
	mx := SelectMatmulSchedule("mxfp8", 1, 960, 3840, 0)
	if mx.BM < 128 || mx.BK < 128 {
		t.Fatalf("MXFP8 tile = %dx%dx%d, want BM >= 128 and BK >= 128", mx.BM, mx.BN, mx.BK)
	}
	if mx.SplitK <= 1 || !mx.UsesSingleLaunchSplitK() {
		t.Fatalf("MXFP8 M=1 N=960 K=3840 SplitK = %d single=%v, want > 1 and single-launch", mx.SplitK, mx.UsesSingleLaunchSplitK())
	}
	if mx.LoadLatency != 4 {
		t.Fatalf("MXFP8 LoadLatency = %d, want 4", mx.LoadLatency)
	}
}

func TestMatmulOptimizationHints(t *testing.T) {
	allowTrue := true
	spec := egraph.ScaleSpecBF16()
	mm := Matmul{
		Name:          "bf16_hints",
		M:             64,
		N:             64,
		K:             128,
		BM:            64,
		BN:            64,
		BK:            64,
		Scale:         &spec,
		OutputDType:   BF16,
		LoadLatency:   4,
		AllowTMA:      &allowTrue,
		OccupancyHint: 2,
		RequireTMA:    true,
	}
	mod, err := LowerMatmul(mm)
	if err != nil {
		t.Fatalf("LowerMatmul: %v", err)
	}
	if err := mod.CheckOpTable(); err != nil {
		t.Fatalf("CheckOpTable: %v", err)
	}
	if errs := mod.VerifyShapes(); len(errs) > 0 {
		t.Fatalf("VerifyShapes: %v", errs)
	}
	wantEntryHints := "<sm_103 = {occupancy = 2}>"
	if mod.Functions[0].OptHints != wantEntryHints {
		t.Fatalf("entry OptHints = %q, want %q", mod.Functions[0].OptHints, wantEntryHints)
	}
	text := mod.String()
	wantLoadHints := "optimization_hints = <sm_103 = {allow_tma = true, latency = 4}>"
	if !strings.Contains(text, wantLoadHints) {
		t.Fatalf("lowered Tile IR missing load_view_tko hints %q:\n%s", wantLoadHints, text)
	}
	for _, ver := range []tileir.BytecodeVersion{{Major: 13, Minor: 4}, {Major: 13, Minor: 5}} {
		bc, err := mod.EncodeBytecodeVersion(ver)
		if err != nil {
			t.Fatalf("EncodeBytecodeVersion(%s): %v", ver, err)
		}
		parsed, err := tileir.ParseString(text)
		if err != nil {
			t.Fatalf("ParseString: %v", err)
		}
		bc2, err := parsed.EncodeBytecodeVersion(ver)
		if err != nil || !bytes.Equal(bc, bc2) {
			t.Fatalf("bytecode round-trip(%s) mismatch: %v", ver, err)
		}
	}
	grid, err := mm.Grid()
	if err != nil {
		t.Fatalf("Grid: %v", err)
	}
	aBits, bBits := pl20BF16Data(mm.M, mm.N, mm.K, 0x9999)
	cBits := make([]uint16, mm.M*mm.N)
	if err := evalBlocks(mod, grid, nil, map[string]any{"C": cBits, "A": aBits, "B": bBits}); err != nil {
		t.Fatalf("evalBlocks: %v", err)
	}
}

func TestSelectMatmulScheduleWaveQuantization(t *testing.T) {
	const gb300SMs = 152

	// BF16 128x3840xK already has 120 base CTAs (78.9% of 152 SMs >= 75%).
	// Forcing SplitK=2 or 3 creates 2-3 waves and regresses latency; the
	// wave-quantization scheduler must select SplitK=1 for all K.
	for _, k := range []int{960, 1920, 3840} {
		mm := SelectMatmulSchedule("bf16", 128, 3840, k, gb300SMs)
		if mm.SplitK != 1 {
			t.Errorf("BF16 128x3840x%d: SplitK = %d (tile %dx%dx%d), want 1", k, mm.SplitK, mm.BM, mm.BN, mm.BK)
		}
		grid, err := mm.Grid()
		if err != nil {
			t.Fatalf("Grid(128x3840x%d): %v", k, err)
		}
		if grid[2] != 1 {
			t.Errorf("BF16 128x3840x%d: grid Z = %d, want 1", k, grid[2])
		}
		t.Logf("BF16 128x3840x%d: tile=%dx%dx%d SplitK=%d grid=%v", k, mm.BM, mm.BN, mm.BK, mm.SplitK, grid)
	}

	// Small-M shapes (M in {1, 8, 16, 32}) have low base CTA counts and must
	// select beneficial SplitK > 1 that fits within 1 wave (totalCTAs <= 152).
	for _, m := range []int{1, 8, 16, 32} {
		for _, n := range []int{960, 1920, 3840} {
			for _, k := range []int{960, 1920, 3840} {
				mm := SelectMatmulSchedule("bf16", m, n, k, gb300SMs)
				if mm.SplitK <= 1 {
					t.Errorf("BF16 %dx%dx%d: SplitK = %d, want > 1", m, n, k, mm.SplitK)
				}
				grid, err := mm.Grid()
				if err != nil {
					t.Fatalf("Grid(%dx%dx%d): %v", m, n, k, err)
				}
				totalCTAs := grid[0] * grid[1] * grid[2]
				if totalCTAs > gb300SMs {
					t.Errorf("BF16 %dx%dx%d: totalCTAs=%d (SplitK=%d) overshoots %d SMs into 2+ waves",
						m, n, k, totalCTAs, mm.SplitK, gb300SMs)
				}
			}
		}
	}

	// MXFP8 small-M shapes also pick beneficial SplitK > 1 within 1 wave.
	for _, m := range []int{1, 8, 16, 32} {
		mm := SelectMatmulSchedule("mxfp8", m, 960, 3840, gb300SMs)
		if mm.SplitK <= 1 {
			t.Errorf("MXFP8 %dx960x3840: SplitK = %d, want > 1", m, mm.SplitK)
		}
		grid, err := mm.Grid()
		if err != nil {
			t.Fatalf("Grid(MXFP8 %dx960x3840): %v", m, err)
		}
		if totalCTAs := grid[0] * grid[1] * grid[2]; totalCTAs > gb300SMs {
			t.Errorf("MXFP8 %dx960x3840: totalCTAs=%d overshoots %d SMs", m, totalCTAs, gb300SMs)
		}
	}
}

func TestSplitKWorkspaceParity(t *testing.T) {
	t.Run("bf16_workspace_vs_atomic", func(t *testing.T) {
		mm := SelectMatmulSchedule("bf16", 1, 960, 3840, 0)
		mm.SplitKWorkspace = true
		if mm.SplitK <= 1 {
			t.Fatalf("expected SplitK > 1, got %d", mm.SplitK)
		}
		mod1, err := LowerMatmul(mm)
		if err != nil {
			t.Fatalf("LowerMatmul(workspace): %v", err)
		}
		mod2, err := LowerSplitKReduce(mm)
		if err != nil {
			t.Fatalf("LowerSplitKReduce: %v", err)
		}
		for _, pair := range []struct {
			name string
			mod  *tileir.Module
		}{{"stage1", mod1}, {"stage2", mod2}} {
			if err := pair.mod.CheckOpTable(); err != nil {
				t.Fatalf("%s CheckOpTable: %v", pair.name, err)
			}
			if errs := pair.mod.VerifyShapes(); len(errs) > 0 {
				t.Fatalf("%s VerifyShapes: %v", pair.name, errs)
			}
			if got := opCount(pair.mod.Functions[0].Operations, "cuda_tile.atomic_red_view_tko", true); got != 0 {
				t.Fatalf("%s atomic_red_view_tko = %d, want 0", pair.name, got)
			}
			ver := evalVersion(pair.mod)
			wantBC, err := pair.mod.EncodeBytecodeVersion(ver)
			if err != nil {
				t.Fatalf("%s EncodeBytecodeVersion: %v", pair.name, err)
			}
			parsed, err := tileir.ParseString(pair.mod.String())
			if err != nil {
				t.Fatalf("%s ParseString: %v", pair.name, err)
			}
			if gotBC, err := parsed.EncodeBytecodeVersion(ver); err != nil || !bytes.Equal(gotBC, wantBC) {
				t.Fatalf("%s bytecode round-trip mismatch: %v", pair.name, err)
			}
		}

		grid1, err := mm.Grid()
		if err != nil {
			t.Fatalf("Grid: %v", err)
		}
		grid2, err := mm.ReduceGrid()
		if err != nil {
			t.Fatalf("ReduceGrid: %v", err)
		}

		aBits, bBits := pl20BF16Data(mm.M, mm.N, mm.K, 0x24680)
		// Poison workspace W and output C with NaN/0xdead to prove zero memset is required.
		wBuf := make([]float32, mm.SplitKWorkspaceElements())
		for i := range wBuf {
			wBuf[i] = float32(math.NaN())
		}
		cBits := make([]uint16, mm.M*mm.N)
		for i := range cBits {
			cBits[i] = 0xdead
		}

		var stage1Blks, stage2Blks [][3]int
		for _, by := range []int{0, grid1[1] - 1} {
			stage2Blks = append(stage2Blks, [3]int{0, by, 0})
			for bz := range grid1[2] {
				stage1Blks = append(stage1Blks, [3]int{0, by, bz})
			}
		}
		if err := evalBlocks(mod1, grid1, stage1Blks, map[string]any{"W": wBuf, "A": aBits, "B": bBits}); err != nil {
			t.Fatalf("evalBlocks stage1: %v", err)
		}
		if err := evalBlocks(mod2, grid2, stage2Blks, map[string]any{"C": cBits, "W": wBuf}); err != nil {
			t.Fatalf("evalBlocks stage2: %v", err)
		}

		tileN := mm.BN
		if mm.SwapAB {
			tileN = mm.BM
		}
		var maxAbs, maxRel float64
		for _, by := range []int{0, grid1[1] - 1} {
			c0 := by * tileN
			c1 := min(c0+tileN, mm.N)
			for c := c0; c < c1; c++ {
				ref := bf16DotRef(aBits, bBits, mm.N, mm.K, 0, c)
				got := float64(cuda.BF16frombits(cBits[c]))
				wantBF := float64(cuda.BF16frombits(cuda.BF16bits(float32(ref))))
				updateErr(&maxAbs, &maxRel, got, ref)
				// Workspace path accumulates in FP32 and rounds to BF16 once (tighter than atomic BF16).
				tol := 0.02 + 0.02*math.Abs(wantBF)
				if math.IsNaN(got) || math.Abs(got-wantBF) > tol {
					t.Fatalf("SplitKWorkspace BF16 C[0,%d] = %v, want %v (ref=%v)", c, got, wantBF, ref)
				}
			}
		}
		t.Logf("SplitKWorkspace BF16 parity (SplitK=%d): max_abs=%.3e max_rel=%.3e", mm.SplitK, maxAbs, maxRel)
	})

	t.Run("mxfp8_workspace_parity", func(t *testing.T) {
		mm := SelectMatmulSchedule("mxfp8", 1, 960, 3840, 0)
		mm.SplitKWorkspace = true
		mod1, err := LowerMatmul(mm)
		if err != nil {
			t.Fatalf("LowerMatmul(MXFP8 workspace): %v", err)
		}
		mod2, err := LowerSplitKReduce(mm)
		if err != nil {
			t.Fatalf("LowerSplitKReduce(MXFP8): %v", err)
		}
		if err := mod1.CheckOpTable(); err != nil {
			t.Fatalf("stage1 CheckOpTable: %v", err)
		}
		if err := mod2.CheckOpTable(); err != nil {
			t.Fatalf("stage2 CheckOpTable: %v", err)
		}
		if errs := mod1.VerifyShapes(); len(errs) > 0 {
			t.Fatalf("stage1 VerifyShapes: %v", errs)
		}
		if errs := mod2.VerifyShapes(); len(errs) > 0 {
			t.Fatalf("stage2 VerifyShapes: %v", errs)
		}

		grid1, _ := mm.Grid()
		grid2, _ := mm.ReduceGrid()
		a, b, sa, sb := pl20MXFP8Data(mm.M, mm.N, mm.K, 0x13579)
		wBuf := make([]float32, mm.SplitKWorkspaceElements())
		for i := range wBuf {
			wBuf[i] = float32(math.NaN())
		}
		cOut := make([]float32, mm.M*mm.N)
		for i := range cOut {
			cOut[i] = float32(math.NaN())
		}

		var stage1Blks, stage2Blks [][3]int
		for _, by := range []int{0, grid1[1] - 1} {
			stage2Blks = append(stage2Blks, [3]int{0, by, 0})
			for bz := range grid1[2] {
				stage1Blks = append(stage1Blks, [3]int{0, by, bz})
			}
		}
		if err := evalBlocks(mod1, grid1, stage1Blks, map[string]any{
			"W": wBuf, "A": a, "B": b, "SA": sa, "SB": sb, "K": []int32{int32(mm.K)},
		}); err != nil {
			t.Fatalf("evalBlocks stage1: %v", err)
		}
		if err := evalBlocks(mod2, grid2, stage2Blks, map[string]any{"C": cOut, "W": wBuf}); err != nil {
			t.Fatalf("evalBlocks stage2: %v", err)
		}

		tileN := mm.BN
		if mm.SwapAB {
			tileN = mm.BM
		}
		var maxAbs, maxRel float64
		for _, by := range []int{0, grid1[1] - 1} {
			c0 := by * tileN
			c1 := min(c0+tileN, mm.N)
			for c := c0; c < c1; c++ {
				ref := mxfp8DotRef(a, b, sa, sb, mm.M, mm.N, mm.K, 0, c)
				got := float64(cOut[c])
				absErr, _ := updateErr(&maxAbs, &maxRel, got, ref)
				tol := 1e-3 + 1e-4*math.Abs(ref)
				if math.IsNaN(got) || absErr > tol {
					t.Fatalf("SplitKWorkspace MXFP8 C[0,%d] = %v, ref=%v, absErr=%.3g", c, got, ref, absErr)
				}
			}
		}
		t.Logf("SplitKWorkspace MXFP8 parity (SplitK=%d): max_abs=%.3e max_rel=%.3e", mm.SplitK, maxAbs, maxRel)
	})

	t.Run("fp8_output_allowed_with_workspace", func(t *testing.T) {
		spec := egraph.ScaleSpecBF16()
		mm := Matmul{
			Name:            "mm_splitk_ws_fp8",
			M:               16,
			N:               32,
			K:               128,
			BM:              16,
			BN:              32,
			BK:              32,
			Scale:           &spec,
			OutputDType:     E4M3,
			SplitK:          2,
			SplitKWorkspace: true,
			RequireTMA:      true,
		}
		if _, err := LowerMatmul(mm); err != nil {
			t.Fatalf("LowerMatmul(FP8 out + SplitKWorkspace): %v", err)
		}
		if _, err := LowerSplitKReduce(mm); err != nil {
			t.Fatalf("LowerSplitKReduce(FP8 out): %v", err)
		}
	})
}

func TestSingleLaunchSplitKParity(t *testing.T) {
	// Verify single-launch deterministic last-CTA Split-K across BF16 and MXFP8,
	// both standard and SwapAB layouts:
	//   - NaN-poisoned C and W buffers (proving zero memset of C or W is needed)
	//   - 2 consecutive launches reusing the same semaphore buffer without re-zeroing
	//     produce bit-exact identical outputs (proving self-resetting semaphores for
	//     CUDA graph replay)
	//   - NondeterministicAtomics=false emits 0 atomic_red_view_tko; true opts into it
	//   - Valid isa/tileir bytecode round-trip
	cases := []struct {
		name       string
		dtype      string
		m, n, k    int
		bm, bn, bk int
		swapAB     bool
		splitK     int
	}{
		{"bf16_std_splitk4", "bf16", 32, 128, 256, 64, 64, 64, false, 4},
		{"bf16_swapab_splitk4", "bf16", 16, 128, 256, 64, 32, 64, true, 4},
		{"bf16_swapab_bk128_splitk2", "bf16", 8, 128, 256, 64, 32, 128, true, 2},
		{"mxfp8_std_splitk2", "mxfp8", 32, 128, 256, 128, 64, 128, false, 2},
		{"mxfp8_swapab_splitk2", "mxfp8", 16, 256, 256, 128, 32, 128, true, 2},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			mm := Matmul{
				Name:       "single_" + tc.name,
				M:          tc.m,
				N:          tc.n,
				K:          tc.k,
				BM:         tc.bm,
				BN:         tc.bn,
				BK:         tc.bk,
				SwapAB:     tc.swapAB,
				SplitK:     tc.splitK,
				RequireTMA: true,
			}
			if tc.dtype == "bf16" {
				spec := egraph.ScaleSpecBF16()
				mm.Scale = &spec
				mm.OutputDType = BF16
			} else {
				spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)
				mm.Scale = &spec
				mm.OutputDType = F32
				mm.RuntimeK = true
			}
			if !mm.UsesSingleLaunchSplitK() {
				t.Fatalf("UsesSingleLaunchSplitK = false, want true")
			}
			if err := mm.CheckTMA(); err != nil {
				t.Fatalf("CheckTMA: %v", err)
			}
			mod, err := LowerMatmul(mm)
			if err != nil {
				t.Fatalf("LowerMatmul: %v", err)
			}
			if err := mod.CheckOpTable(); err != nil {
				t.Fatalf("CheckOpTable: %v", err)
			}
			if errs := mod.VerifyShapes(); len(errs) > 0 {
				t.Fatalf("VerifyShapes: %v", errs)
			}
			if got := opCount(mod.Functions[0].Operations, "cuda_tile.atomic_red_view_tko", true); got != 0 {
				t.Fatalf("atomic_red_view_tko = %d, want 0", got)
			}
			if got := opCount(mod.Functions[0].Operations, "cuda_tile.atomic_rmw_tko", true); got != 1 {
				t.Fatalf("atomic_rmw_tko = %d, want 1", got)
			}
			if got := opCount(mod.Functions[0].Operations, "cuda_tile.if", true); got != 1 {
				t.Fatalf("cuda_tile.if = %d, want 1", got)
			}
			ver := evalVersion(mod)
			wantBC, err := mod.EncodeBytecodeVersion(ver)
			if err != nil {
				t.Fatalf("EncodeBytecodeVersion: %v", err)
			}
			parsed, err := tileir.ParseString(mod.String())
			if err != nil {
				t.Fatalf("ParseString: %v", err)
			}
			if gotBC, err := parsed.EncodeBytecodeVersion(ver); err != nil || !bytes.Equal(gotBC, wantBC) {
				t.Fatalf("bytecode round-trip mismatch: %v", err)
			}

			grid, err := mm.Grid()
			if err != nil {
				t.Fatalf("Grid: %v", err)
			}
			wBuf := make([]float32, mm.SplitKWorkspaceElements())
			for i := range wBuf {
				wBuf[i] = float32(math.NaN())
			}
			semBuf := make([]int32, mm.SplitKSemaphoreElements())

			seed := uint64(tc.m*7919 + tc.n*101 + tc.k*17)
			if tc.dtype == "bf16" {
				aBits, bBits := pl20BF16Data(tc.m, tc.n, tc.k, seed)
				c1 := make([]uint16, tc.m*tc.n)
				c2 := make([]uint16, tc.m*tc.n)
				for i := range c1 {
					c1[i] = 0x7fc0 // BF16 quiet NaN
					c2[i] = 0xdead
				}
				if err := evalBlocks(mod, grid, nil, map[string]any{"C": c1, "A": aBits, "B": bBits, "W": wBuf, "S": semBuf}); err != nil {
					t.Fatalf("evalBlocks launch 1: %v", err)
				}
				for i, v := range semBuf {
					if v != 0 {
						t.Fatalf("semaphore[%d] = %d after launch 1, want 0", i, v)
					}
				}
				// Re-poison W to prove launch 2 overwrites every partial slot.
				for i := range wBuf {
					wBuf[i] = float32(math.NaN())
				}
				if err := evalBlocks(mod, grid, nil, map[string]any{"C": c2, "A": aBits, "B": bBits, "W": wBuf, "S": semBuf}); err != nil {
					t.Fatalf("evalBlocks launch 2: %v", err)
				}
				for i, v := range semBuf {
					if v != 0 {
						t.Fatalf("semaphore[%d] = %d after launch 2, want 0", i, v)
					}
				}
				for r := range tc.m {
					for c := range tc.n {
						idx := r*tc.n + c
						if c1[idx] != c2[idx] {
							t.Fatalf("BF16 C[%d,%d] launch 2 (0x%04x) != launch 1 (0x%04x)", r, c, c2[idx], c1[idx])
						}
						ref := bf16DotRef(aBits, bBits, tc.n, tc.k, r, c)
						got := float64(cuda.BF16frombits(c1[idx]))
						wantBF := float64(cuda.BF16frombits(cuda.BF16bits(float32(ref))))
						tol := 0.02 + 0.02*math.Abs(wantBF)
						if math.IsNaN(got) || math.Abs(got-wantBF) > tol {
							t.Fatalf("BF16 C[%d,%d] = %v, want %v (ref=%v)", r, c, got, wantBF, ref)
						}
					}
				}
				return
			}

			a, b, sa, sb := pl20MXFP8Data(tc.m, tc.n, tc.k, seed)
			c1 := make([]float32, tc.m*tc.n)
			c2 := make([]float32, tc.m*tc.n)
			for i := range c1 {
				c1[i] = float32(math.NaN())
				c2[i] = float32(math.NaN())
			}
			if err := evalBlocks(mod, grid, nil, map[string]any{
				"C": c1, "A": a, "B": b, "SA": sa, "SB": sb, "K": []int32{int32(tc.k)}, "W": wBuf, "S": semBuf,
			}); err != nil {
				t.Fatalf("evalBlocks launch 1: %v", err)
			}
			for i, v := range semBuf {
				if v != 0 {
					t.Fatalf("semaphore[%d] = %d after launch 1, want 0", i, v)
				}
			}
			for i := range wBuf {
				wBuf[i] = float32(math.NaN())
			}
			if err := evalBlocks(mod, grid, nil, map[string]any{
				"C": c2, "A": a, "B": b, "SA": sa, "SB": sb, "K": []int32{int32(tc.k)}, "W": wBuf, "S": semBuf,
			}); err != nil {
				t.Fatalf("evalBlocks launch 2: %v", err)
			}
			for r := range tc.m {
				for c := range tc.n {
					idx := r*tc.n + c
					if math.Float32bits(c1[idx]) != math.Float32bits(c2[idx]) {
						t.Fatalf("MXFP8 C[%d,%d] launch 2 (%v) != launch 1 (%v)", r, c, c2[idx], c1[idx])
					}
					ref := mxfp8DotRef(a, b, sa, sb, tc.m, tc.n, tc.k, r, c)
					got := float64(c1[idx])
					tol := 1e-3 + 1e-4*math.Abs(ref)
					if math.IsNaN(got) || math.Abs(got-ref) > tol {
						t.Fatalf("MXFP8 C[%d,%d] = %v, ref=%v", r, c, got, ref)
					}
				}
			}
		})
	}

	t.Run("fp8_output_deterministic_vs_atomic", func(t *testing.T) {
		spec := egraph.ScaleSpecBF16()
		mm := Matmul{
			Name:        "mm_single_splitk_fp8",
			M:           16,
			N:           32,
			K:           128,
			BM:          16,
			BN:          32,
			BK:          32,
			Scale:       &spec,
			OutputDType: E4M3,
			SplitK:      2,
			RequireTMA:  true,
		}
		if _, err := LowerMatmul(mm); err != nil {
			t.Fatalf("LowerMatmul(FP8 out + default deterministic SplitK): %v", err)
		}
		mm.NondeterministicAtomics = true
		if _, err := LowerMatmul(mm); err == nil {
			t.Fatalf("LowerMatmul(FP8 out + NondeterministicAtomics=true) succeeded, want error")
		}
	})
}
