package lower

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestLowerMatmulTensorViewBF16PL20(t *testing.T) {
	bf16Spec := egraph.ScaleSpecBF16()
	shapes := []struct {
		name       string
		m, n, k    int
		bm, bn, bk int
		eval       bool
	}{
		{"pl20_m1_1920x1920", 1, 1920, 1920, 16, 64, 64, false},
		{"pl20_m32_1920x1920", 32, 1920, 1920, 32, 64, 64, false},
		{"pl20_m128_3840x1920", 128, 3840, 1920, 64, 64, 64, false},
		{"pl20_m32_7680x3840", 32, 7680, 3840, 32, 64, 64, false},
		{"pl20_eval_m32_64x128", 32, 64, 128, 16, 32, 32, true},
		{"pl20_eval_m1_1920x128", 1, 1920, 128, 16, 64, 64, true},
	}

	for _, sc := range shapes {
		t.Run(sc.name, func(t *testing.T) {
			m := Matmul{
				Name:        sc.name,
				M:           sc.m,
				N:           sc.n,
				K:           sc.k,
				BM:          sc.bm,
				BN:          sc.bn,
				BK:          sc.bk,
				Scale:       &bf16Spec,
				OutputDType: BF16,
				RequireTMA:  true,
			}
			if err := m.CheckTMA(); err != nil {
				t.Fatalf("CheckTMA: %v", err)
			}
			mod, err := LowerMatmul(m)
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
				t.Fatalf("make_tensor_view count = %d, want >= 3 (A, B, C)", got)
			}
			if got := opCount(ops, "cuda_tile.load_view_tko", true); got < 2 {
				t.Fatalf("load_view_tko count = %d, want >= 2 (A, B)", got)
			}
			if got := opCount(ops, "cuda_tile.store_view_tko", true); got != 1 {
				t.Fatalf("store_view_tko count = %d, want 1 (C)", got)
			}
			if got := opCount(ops, "cuda_tile.load_ptr_tko", true); got != 0 {
				t.Fatalf("unexpected narrow load_ptr_tko count = %d, want 0", got)
			}
			if got := opCount(ops, "cuda_tile.store_ptr_tko", true); got != 0 {
				t.Fatalf("unexpected narrow store_ptr_tko count = %d, want 0", got)
			}
			if got := opCount(ops, "cuda_tile.mmaf", true); got != 1 {
				t.Fatalf("mmaf count = %d, want 1", got)
			}
			if !strings.Contains(mod.String(), "div_by<16>") {
				t.Fatalf("expected assume div_by<16> in TMA-eligible Tile IR:\n%s", mod.String())
			}
			want, err := mod.EncodeBytecode()
			if err != nil {
				t.Fatalf("EncodeBytecode: %v", err)
			}
			parsed, err := tileir.ParseString(mod.String())
			if err != nil {
				t.Fatalf("ParseString: %v", err)
			}
			if got, err := parsed.EncodeBytecode(); err != nil || !bytes.Equal(got, want) {
				t.Fatalf("bytecode round-trip mismatch: %v", err)
			}

			if !sc.eval {
				return
			}
			aBits := make([]uint16, m.M*m.K)
			bBits := make([]uint16, m.K*m.N)
			aF := make([]float32, m.M*m.K)
			bF := make([]float32, m.K*m.N)
			for i := range aBits {
				aBits[i] = cuda.BF16bits(float32((i*5+1)%11-5) * 0.125)
				aF[i] = cuda.BF16frombits(aBits[i])
			}
			for i := range bBits {
				bBits[i] = cuda.BF16bits(float32((i*7+2)%9-4) * 0.125)
				bF[i] = cuda.BF16frombits(bBits[i])
			}
			cBits := make([]uint16, m.M*m.N)
			grid, err := m.Grid()
			if err != nil {
				t.Fatal(err)
			}
			if err := EvalBuffers(mod, grid, map[string]any{"C": cBits, "A": aBits, "B": bBits}); err != nil {
				t.Fatalf("EvalBuffers: %v", err)
			}
			ref := matmulReference(m, aF, bF)
			for i, r := range ref {
				wantBF := cuda.BF16frombits(cuda.BF16bits(float32(r)))
				gotBF := cuda.BF16frombits(cBits[i])
				tol := 0.02 + 0.02*math.Abs(float64(wantBF))
				if math.Abs(float64(gotBF)-float64(wantBF)) > tol {
					t.Fatalf("C[%d] = %v, want %v (ref %v)", i, gotBF, wantBF, r)
				}
			}
		})
	}
}

func TestLowerMatmulTransposeBAndSliceViewGateUp(t *testing.T) {
	bf16Spec := egraph.ScaleSpecBF16()
	const (
		M  = 16
		N  = 32
		K  = 64
		BM = 16
		BN = 32
		BK = 32
	)

	// Paired gate+up weight w1 of shape [2*N, K] row-major (strides [K, 1]).
	aBits := make([]uint16, M*K)
	aF := make([]float32, M*K)
	for i := range aBits {
		aBits[i] = cuda.BF16bits(float32((i*3+1)%9-4) * 0.25)
		aF[i] = cuda.BF16frombits(aBits[i])
	}
	w1Bits := make([]uint16, 2*N*K)
	w1F := make([]float32, 2*N*K)
	for i := range w1Bits {
		w1Bits[i] = cuda.BF16bits(float32((i*7+2)%11-5) * 0.125)
		w1F[i] = cuda.BF16frombits(w1Bits[i])
	}

	// Lower gate (SliceOffset=0) and up (SliceOffset=N*K) without copying w1.
	for _, tc := range []struct {
		name   string
		offset int64
	}{
		{"gate", 0},
		{"up", int64(N * K)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := Matmul{
				Name:        "mm_w1_" + tc.name,
				M:           M,
				N:           N,
				K:           K,
				BM:          BM,
				BN:          BN,
				BK:          BK,
				Scale:       &bf16Spec,
				OutputDType: F32,
				TransposeB:  true,
				SliceOffset: tc.offset,
				SliceExtent: N,
				RequireTMA:  true,
			}
			mod, err := LowerMatmul(m)
			if err != nil {
				t.Fatalf("LowerMatmul(%s): %v", tc.name, err)
			}
			if err := mod.CheckOpTable(); err != nil {
				t.Fatalf("CheckOpTable: %v", err)
			}
			if errs := mod.VerifyShapes(); len(errs) > 0 {
				t.Fatalf("VerifyShapes: %v", errs)
			}
			if got := opCount(mod.Functions[0].Operations, "cuda_tile.permute", true); got != 1 {
				t.Fatalf("expected 1 tile permute for TransposeB, got %d", got)
			}
			if _, err := mod.EncodeBytecode(); err != nil {
				t.Fatalf("EncodeBytecode: %v", err)
			}

			c := make([]float32, M*N)
			grid, err := m.Grid()
			if err != nil {
				t.Fatal(err)
			}
			if err := EvalBuffers(mod, grid, map[string]any{"C": c, "A": aBits, "B": w1Bits}); err != nil {
				t.Fatalf("EvalBuffers: %v", err)
			}

			// Reference: C[i, j] = sum_k A[i, k] * w1[offset + j*K + k]
			for i := range M {
				for j := range N {
					var ref float64
					for k := range K {
						ref += float64(aF[i*K+k]) * float64(w1F[int(tc.offset)+j*K+k])
					}
					if math.Abs(float64(c[i*N+j])-ref) > 1e-3 {
						t.Fatalf("%s C[%d,%d] = %v, want %v", tc.name, i, j, c[i*N+j], ref)
					}
				}
			}
		})
	}
}

func TestLowerMatmulSplitK(t *testing.T) {
	bf16Spec := egraph.ScaleSpecBF16()
	base := Matmul{
		Name:        "mm_splitk",
		M:           16,
		N:           32,
		K:           128,
		BM:          16,
		BN:          32,
		BK:          32,
		Scale:       &bf16Spec,
		OutputDType: F32,
		SplitK:      2,
		RequireTMA:  true,
	}

	aBits := make([]uint16, base.M*base.K)
	bBits := make([]uint16, base.K*base.N)
	aF := make([]float32, base.M*base.K)
	bF := make([]float32, base.K*base.N)
	for i := range aBits {
		aBits[i] = cuda.BF16bits(float32((i*5+1)%9-4) * 0.25)
		aF[i] = cuda.BF16frombits(aBits[i])
	}
	for i := range bBits {
		bBits[i] = cuda.BF16bits(float32((i*3+2)%7-3) * 0.25)
		bF[i] = cuda.BF16frombits(bBits[i])
	}
	ref := matmulReference(base, aF, bF)

	t.Run("default_deterministic_single_launch", func(t *testing.T) {
		m := base
		if !m.UsesSingleLaunchSplitK() {
			t.Fatalf("expected UsesSingleLaunchSplitK=true by default for SplitK=2")
		}
		grid, err := m.Grid()
		if err != nil {
			t.Fatalf("Grid: %v", err)
		}
		if grid[2] != 2 {
			t.Fatalf("Grid Z = %d, want 2 for SplitK=2", grid[2])
		}
		mod, err := LowerMatmul(m)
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
			t.Fatalf("expected 0 atomic_red_view_tko for deterministic SplitK=2, got %d", got)
		}
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.atomic_rmw_tko", true); got != 1 {
			t.Fatalf("expected 1 atomic_rmw_tko for deterministic SplitK=2, got %d", got)
		}
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.if", true); got != 1 {
			t.Fatalf("expected 1 cuda_tile.if for deterministic SplitK=2, got %d", got)
		}
		if _, err := mod.EncodeBytecode(); err != nil {
			t.Fatalf("EncodeBytecode: %v", err)
		}

		c := make([]float32, m.M*m.N)
		w := make([]float32, m.SplitKWorkspaceElements())
		for i := range c {
			c[i] = float32(math.NaN())
		}
		for i := range w {
			w[i] = float32(math.NaN())
		}
		sem := make([]int32, m.SplitKSemaphoreElements())
		if err := EvalBuffers(mod, grid, map[string]any{"C": c, "A": aBits, "B": bBits, "W": w, "S": sem}); err != nil {
			t.Fatalf("EvalBuffers launch 1: %v", err)
		}
		for i, v := range sem {
			if v != 0 {
				t.Fatalf("semaphore[%d] = %d after launch 1, want 0 (self-reset)", i, v)
			}
		}
		for i, r := range ref {
			if math.Abs(float64(c[i])-r) > 1e-3 {
				t.Fatalf("SplitK launch 1 C[%d] = %v, want %v", i, c[i], r)
			}
		}

		// Launch 2 reusing the same semaphores without re-zeroing (graph replay).
		c2 := make([]float32, m.M*m.N)
		for i := range c2 {
			c2[i] = float32(math.NaN())
		}
		if err := EvalBuffers(mod, grid, map[string]any{"C": c2, "A": aBits, "B": bBits, "W": w, "S": sem}); err != nil {
			t.Fatalf("EvalBuffers launch 2: %v", err)
		}
		for i := range c {
			if math.Float32bits(c[i]) != math.Float32bits(c2[i]) {
				t.Fatalf("launch 2 C[%d] = %v (%#x) != launch 1 %v (%#x)", i, c2[i], math.Float32bits(c2[i]), c[i], math.Float32bits(c[i]))
			}
		}
	})

	t.Run("nondeterministic_atomics_opt_in", func(t *testing.T) {
		m := base
		m.Name = "mm_2cta_splitk_atomic"
		m.NondeterministicAtomics = true
		grid, err := m.Grid()
		if err != nil {
			t.Fatalf("Grid: %v", err)
		}
		mod, err := LowerMatmul(m)
		if err != nil {
			t.Fatalf("LowerMatmul: %v", err)
		}
		if err := mod.CheckOpTable(); err != nil {
			t.Fatalf("CheckOpTable: %v", err)
		}
		if errs := mod.VerifyShapes(); len(errs) > 0 {
			t.Fatalf("VerifyShapes: %v", errs)
		}
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.atomic_red_view_tko", true); got != 1 {
			t.Fatalf("expected 1 atomic_red_view_tko for NondeterministicAtomics=true, got %d", got)
		}
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.atomic_rmw_tko", true); got != 0 {
			t.Fatalf("expected 0 atomic_rmw_tko for NondeterministicAtomics=true, got %d", got)
		}
		if _, err := mod.EncodeBytecode(); err != nil {
			t.Fatalf("EncodeBytecode: %v", err)
		}
		c := make([]float32, m.M*m.N)
		if err := EvalBuffers(mod, grid, map[string]any{"C": c, "A": aBits, "B": bBits}); err != nil {
			t.Fatalf("EvalBuffers: %v", err)
		}
		for i, r := range ref {
			if math.Abs(float64(c[i])-r) > 1e-3 {
				t.Fatalf("SplitK atomic C[%d] = %v, want %v", i, c[i], r)
			}
		}
	})
}

func TestLowerMatmulScaledTensorView(t *testing.T) {
	t.Run("mxfp8_tensor_view", func(t *testing.T) {
		spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)
		m := Matmul{
			Name:       "mm_mxfp8_view",
			M:          16,
			N:          32,
			K:          64,
			BM:         16,
			BN:         32,
			BK:         32,
			Scale:      &spec,
			RequireTMA: true,
		}
		mod, err := LowerMatmul(m)
		if err != nil {
			t.Fatalf("LowerMatmul(MXFP8): %v", err)
		}
		if err := mod.CheckOpTable(); err != nil {
			t.Fatalf("CheckOpTable: %v", err)
		}
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.make_tensor_view", true); got != 5 {
			t.Fatalf("make_tensor_view count = %d, want 5 (A, B, C, SA, SB)", got)
		}
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.load_view_tko", true); got != 4 {
			t.Fatalf("load_view_tko count = %d, want 4 (A, B, SA, SB)", got)
		}
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.load_ptr_tko", true); got != 0 {
			t.Fatalf("load_ptr_tko count = %d, want 0", got)
		}
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.store_view_tko", true); got != 1 {
			t.Fatalf("store_view_tko count = %d, want 1", got)
		}
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.mmaf_scaled", true); got != 1 {
			t.Fatalf("mmaf_scaled count = %d, want 1", got)
		}
	})

	t.Run("nvfp4_tensor_view_transposed", func(t *testing.T) {
		spec := egraph.ScaleSpecNVFP4(egraph.ScaleStorageFlat, egraph.ScaleVec4X)
		m := Matmul{
			Name:       "mm_nvfp4_view_t",
			M:          16,
			N:          32,
			K:          64,
			BM:         16,
			BN:         32,
			BK:         32,
			Scale:      &spec,
			TransposeB: true,
			RequireTMA: true,
		}
		mod, err := LowerMatmul(m)
		if err != nil {
			t.Fatalf("LowerMatmul(NVFP4 TransposeB): %v", err)
		}
		if err := mod.CheckOpTable(); err != nil {
			t.Fatalf("CheckOpTable: %v", err)
		}
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.mmaf_scaled", true); got != 1 {
			t.Fatalf("mmaf_scaled count = %d, want 1", got)
		}
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.store_view_tko", true); got != 1 {
			t.Fatalf("store_view_tko count = %d, want 1", got)
		}
	})
}

func TestLowerMatmulOccupancyClamp(t *testing.T) {
	// On tileiras 620.70.06, occupancy=2 with > 32768 regs/CTA spins forever
	// in USETMAXREG.TRY_ALLOC. LowerMatmul must refuse exceeding 65536/occupancy.
	bf16Spec := egraph.ScaleSpecBF16()
	bad := Matmul{
		Name:                "mm_occ_spin",
		M:                   32,
		N:                   64,
		K:                   64,
		BM:                  32,
		BN:                  64,
		BK:                  32,
		Scale:               &bf16Spec,
		OccupancyHint:       2,
		EstimatedRegsPerCTA: 40000, // > 65536 / 2 = 32768
	}
	if _, err := LowerMatmul(bad); !errors.Is(err, ErrTileIRUnsupported) {
		t.Fatalf("LowerMatmul(occupancy=2, regs=40000) = %v, want ErrTileIRUnsupported", err)
	}

	// ClampOccupancyHint returns the highest safe occupancy <= requested.
	if got := ClampOccupancyHint(2, 40000); got != 1 {
		t.Errorf("ClampOccupancyHint(2, 40000) = %d, want 1", got)
	}
	if got := ClampOccupancyHint(4, 16384); got != 4 {
		t.Errorf("ClampOccupancyHint(4, 16384) = %d, want 4", got)
	}
	if got := ClampOccupancyHint(4, 24000); got != 2 {
		t.Errorf("ClampOccupancyHint(4, 24000) = %d, want 2", got)
	}

	// Safe occupancy hint lowers cleanly.
	good := bad
	good.Name = "mm_occ_safe"
	good.OccupancyHint = ClampOccupancyHint(2, 40000)
	if _, err := LowerMatmul(good); err != nil {
		t.Fatalf("LowerMatmul(clamped occupancy=%d) = %v, want nil", good.OccupancyHint, err)
	}
}

func TestQuantizeUE8M0Range(t *testing.T) {
	// Zero and tiny values clamp to 1 (never 0).
	if got := QuantizeUE8M0(0); got != 1 {
		t.Errorf("QuantizeUE8M0(0) = %d, want 1", got)
	}
	if got := QuantizeUE8M0(math.SmallestNonzeroFloat32); got != 1 {
		t.Errorf("QuantizeUE8M0(subnormal) = %d, want 1", got)
	}
	// 1.0 -> 127.
	if got := QuantizeUE8M0(1.0); got != 127 {
		t.Errorf("QuantizeUE8M0(1.0) = %d, want 127", got)
	}
	// 2^127 -> 254 (0xFE), must NOT be flushed to 0 (confirmed non-zero on GB300).
	maxScale := float32(math.Ldexp(1.0, 127))
	if got := QuantizeUE8M0(maxScale); got != 254 {
		t.Errorf("QuantizeUE8M0(2^127) = %d, want 254", got)
	}
	if dec := FromUE8M0(254); dec == 0 || math.IsNaN(float64(dec)) || math.IsInf(float64(dec), 0) {
		t.Errorf("FromUE8M0(254) = %v, want finite non-zero 2^127", dec)
	}
	// +Inf and NaN clamp to 254 (never 0 or 255).
	if got := QuantizeUE8M0(float32(math.Inf(1))); got != 254 {
		t.Errorf("QuantizeUE8M0(+Inf) = %d, want 254", got)
	}
	if got := QuantizeUE8M0(float32(math.NaN())); got != 254 {
		t.Errorf("QuantizeUE8M0(NaN) = %d, want 254", got)
	}
}

// buildMinimalELF64 creates a tiny valid 64-bit little-endian ELF image with
// the given section names for unit-testing the .nv.host retention check.
func buildMinimalELF64(sectionNames ...string) []byte {
	var shstrtab []byte
	shstrtab = append(shstrtab, 0)
	offsets := make([]uint32, len(sectionNames))
	for i, name := range sectionNames {
		offsets[i] = uint32(len(shstrtab))
		shstrtab = append(shstrtab, name...)
		shstrtab = append(shstrtab, 0)
	}
	shstrNameOff := uint32(len(shstrtab))
	shstrtab = append(shstrtab, ".shstrtab"...)
	shstrtab = append(shstrtab, 0)

	const (
		ehdrSize = 64
		shdrSize = 64
	)
	shoff := uint64(ehdrSize + len(shstrtab))
	shnum := uint16(1 + len(sectionNames) + 1) // null + sections + .shstrtab
	shstrndx := shnum - 1

	var buf bytes.Buffer
	// ELF64 header
	ehdr := make([]byte, ehdrSize)
	copy(ehdr[0:4], "\x7fELF")
	ehdr[4] = 2                                     // ELFCLASS64
	ehdr[5] = 1                                     // ELFDATA2LSB
	ehdr[6] = 1                                     // EV_CURRENT
	binary.LittleEndian.PutUint16(ehdr[16:18], 2)   // ET_EXEC
	binary.LittleEndian.PutUint16(ehdr[18:20], 190) // EM_CUDA
	binary.LittleEndian.PutUint32(ehdr[20:24], 1)
	binary.LittleEndian.PutUint64(ehdr[40:48], shoff)
	binary.LittleEndian.PutUint16(ehdr[52:54], ehdrSize)
	binary.LittleEndian.PutUint16(ehdr[58:60], shdrSize)
	binary.LittleEndian.PutUint16(ehdr[60:62], shnum)
	binary.LittleEndian.PutUint16(ehdr[62:64], shstrndx)
	buf.Write(ehdr)
	buf.Write(shstrtab)

	// Null section header
	buf.Write(make([]byte, shdrSize))
	// Requested sections
	for _, off := range offsets {
		sh := make([]byte, shdrSize)
		binary.LittleEndian.PutUint32(sh[0:4], off)
		binary.LittleEndian.PutUint32(sh[4:8], 1) // SHT_PROGBITS
		buf.Write(sh)
	}
	// .shstrtab section header
	shStr := make([]byte, shdrSize)
	binary.LittleEndian.PutUint32(shStr[0:4], shstrNameOff)
	binary.LittleEndian.PutUint32(shStr[4:8], 3) // SHT_STRTAB
	binary.LittleEndian.PutUint64(shStr[24:32], ehdrSize)
	binary.LittleEndian.PutUint64(shStr[32:40], uint64(len(shstrtab)))
	buf.Write(shStr)
	return buf.Bytes()
}

func TestCheckCubinRetainsNVHost(t *testing.T) {
	withNVHost := buildMinimalELF64(".text.mm", ".nv.info", ".nv.host")
	if err := CheckCubinRetainsNVHost(withNVHost); err != nil {
		t.Fatalf("CheckCubinRetainsNVHost(with .nv.host) = %v, want nil", err)
	}

	stripped := buildMinimalELF64(".text.mm", ".nv.info")
	if err := CheckCubinRetainsNVHost(stripped); err == nil {
		t.Fatalf("CheckCubinRetainsNVHost(stripped .nv.host) = nil, want error")
	}
}

func TestLowerMatmulSingleLaunchSplitKReduceAllowTMAFalse(t *testing.T) {
	allowTrue := true
	spec := egraph.ScaleSpecBF16()
	mm := Matmul{
		Name:        "mm_splitk_notma_reduce",
		M:           16,
		N:           64,
		K:           256,
		BM:          16,
		BN:          64,
		BK:          64,
		Scale:       &spec,
		OutputDType: BF16,
		SplitK:      2,
		LoadLatency: 4,
		AllowTMA:    &allowTrue,
		TargetArch:  "sm_103",
		RequireTMA:  true,
	}
	mod, err := LowerMatmul(mm)
	if err != nil {
		t.Fatalf("LowerMatmul: %v", err)
	}
	text := mod.String()
	ifIdx := strings.Index(text, "cuda_tile.if")
	if ifIdx < 0 {
		t.Fatalf("missing cuda_tile.if in single-launch Split-K IR:\n%s", text)
	}
	reduceRegion := text[ifIdx:]
	if !strings.Contains(reduceRegion, "allow_tma = false") {
		t.Fatalf("expected %%W load_view_tko inside cuda_tile.if to carry allow_tma = false:\n%s", reduceRegion)
	}
	if _, err := mod.EncodeBytecodeVersion(tileir.BytecodeVersion{Major: 13, Minor: 4}); err != nil {
		t.Fatalf("EncodeBytecodeVersion: %v", err)
	}
}

func TestLowerMatmulMXFP8TransposeBSliceOffsetK2880(t *testing.T) {
	// A sliced transposed B uses padded scale rows: K=2880 has ks=90 scale columns, padded to AlignScaleStride(90)=96.
	// Up-half of paired w1 ([2*N, K]) must offset %SB by N*96 (not SliceOffset/32 = N*90).
	const M, N, K = 16, 16, 2880
	spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)
	ks := K / spec.BlockSize         // 90
	ksStride := AlignScaleStride(ks) // 96
	if ks != 90 || ksStride != 96 {
		t.Fatalf("unexpected ks=%d ksStride=%d", ks, ksStride)
	}

	m := Matmul{
		Name:        "mm_mxfp8_k2880_up",
		M:           M,
		N:           N,
		K:           K,
		BM:          16,
		BN:          16,
		BK:          64,
		Scale:       &spec,
		OutputDType: F32,
		TransposeB:  true,
		SliceOffset: int64(N * K),
		SliceExtent: N,
		RequireTMA:  true,
	}
	mod, err := LowerMatmul(m)
	if err != nil {
		t.Fatalf("LowerMatmul: %v", err)
	}
	if err := mod.CheckOpTable(); err != nil {
		t.Fatalf("CheckOpTable: %v", err)
	}
	if errs := mod.VerifyShapes(); len(errs) > 0 {
		t.Fatalf("VerifyShapes: %v", errs)
	}

	a := make([]uint8, M*K)
	w1 := make([]uint8, 2*N*K)
	saRowMajor := make([]uint8, M*ks)
	sw1 := make([]uint8, 2*N*ksStride)

	for i := range a {
		a[i] = cuda.E4M3bits(float32((i*3+1)%5-2) * 0.25)
	}
	for i := range w1 {
		w1[i] = cuda.E4M3bits(float32((i*5+2)%5-2) * 0.25)
	}
	scales := []float32{0.5, 1.0, 2.0, 4.0}
	for i := range saRowMajor {
		saRowMajor[i] = cuda.E8M0bits(scales[i%len(scales)])
	}
	// Poison gate half scales with 4.0 and give up half distinct per-row/per-kb scales
	// so any wrong stride offset immediately mismatches the reference.
	for r := range N {
		for kb := range ks {
			sw1[r*ksStride+kb] = cuda.E8M0bits(4.0)
			sw1[(N+r)*ksStride+kb] = cuda.E8M0bits(scales[(r+kb)%len(scales)])
		}
	}
	sa, err := PackTransposedScaleA(saRowMajor, M, ks, m.ScaleStrideA())
	if err != nil {
		t.Fatalf("PackTransposedScaleA: %v", err)
	}

	c := make([]float32, M*N)
	grid, err := m.Grid()
	if err != nil {
		t.Fatal(err)
	}
	if err := EvalBuffers(mod, grid, map[string]any{
		"C": c, "A": a, "B": w1, "SA": sa, "SB": sw1,
	}); err != nil {
		t.Fatalf("EvalBuffers: %v", err)
	}

	for i := range M {
		for j := range N {
			var ref float64
			for kb := range ks {
				saVal := float64(cuda.E8M0frombits(saRowMajor[i*ks+kb]))
				sbVal := float64(cuda.E8M0frombits(sw1[(N+j)*ksStride+kb]))
				var dot float64
				for kk := range spec.BlockSize {
					k := kb*spec.BlockSize + kk
					dot += float64(cuda.E4M3frombits(a[i*K+k])) * float64(cuda.E4M3frombits(w1[(N+j)*K+k]))
				}
				ref += dot * saVal * sbVal
			}
			if math.Abs(float64(c[i*N+j])-ref) > 1e-2*(1+math.Abs(ref)) {
				t.Fatalf("C[%d,%d] = %v, want %v", i, j, c[i*N+j], ref)
			}
		}
	}
}

func TestPackTransposedScaleAAndUnalignedM1N99F32(t *testing.T) {
	// Validate the scale-packing contract: PackTransposedScaleA returns an error instead of panicking on short src.
	if _, err := PackTransposedScaleA(make([]uint8, 3), 2, 4, 0); err == nil {
		t.Fatalf("PackTransposedScaleA(short src) = nil error, want error")
	}
	if _, err := PackTransposedScaleA(make([]uint8, 8), 2, 4, 1); err == nil {
		t.Fatalf("PackTransposedScaleA(strideM < m) = nil error, want error")
	}

	// Validate the scale-packing contract: MXFP8 M=1, N=99, f32 output (CheckTMA fails on N=99),
	// yet ScaleStrideA() is unconditionally AlignScaleStride(1)=16 and matches PackTransposedScaleA(..., 0).
	const M, N, K = 1, 99, 64
	spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)
	ks := K / spec.BlockSize
	m := Matmul{
		Name:        "mm_mxfp8_m1_n99_f32",
		M:           M,
		N:           N,
		K:           K,
		BM:          16,
		BN:          32,
		BK:          64,
		Scale:       &spec,
		OutputDType: F32,
	}
	if m.CheckTMA() == nil {
		t.Fatalf("expected CheckTMA to fail for N=99")
	}
	if got := m.ScaleStrideB(); got != 112 {
		t.Fatalf("ScaleStrideB() = %d, want 112", got)
	}
	if got := m.ScaleStrideA(); got != 16 {
		t.Fatalf("ScaleStrideA() = %d, want 16", got)
	}
	mod, err := LowerMatmul(m)
	if err != nil {
		t.Fatalf("LowerMatmul: %v", err)
	}

	a := make([]uint8, M*K)
	b := make([]uint8, K*N)
	saRowMajor := make([]uint8, M*ks)
	sb := make([]uint8, ks*m.ScaleStrideB())
	sbLogical := make([]uint8, ks*N)
	for i := range a {
		a[i] = cuda.E4M3bits(float32((i%5)-2) * 0.5)
	}
	for i := range b {
		b[i] = cuda.E4M3bits(float32(((i*3)%5)-2) * 0.5)
	}
	for i := range saRowMajor {
		saRowMajor[i] = cuda.E8M0bits(float32(int(1) << (i % 2)))
	}
	for i := range sbLogical {
		sbLogical[i] = cuda.E8M0bits(float32(int(1) << ((i + 1) % 2)))
	}
	for row := range ks {
		copy(sb[row*m.ScaleStrideB():], sbLogical[row*N:(row+1)*N])
	}
	sa, err := PackTransposedScaleA(saRowMajor, M, ks, 0)
	if err != nil {
		t.Fatalf("PackTransposedScaleA: %v", err)
	}

	c := make([]float32, M*N)
	grid, err := m.Grid()
	if err != nil {
		t.Fatal(err)
	}
	if err := EvalBuffers(mod, grid, map[string]any{
		"C": c, "A": a, "B": b, "SA": sa, "SB": sb,
	}); err != nil {
		t.Fatalf("EvalBuffers: %v", err)
	}
	want := refMmaFScaled(1, M, K, N, ks, a, b, saRowMajor, sbLogical, make([]float32, M*N), cuda.E4M3frombits, cuda.E8M0frombits)
	for j := range N {
		if math.Abs(float64(c[j])-float64(want[j])) > 1e-3 {
			t.Fatalf("C[0,%d] = %v, want %v", j, c[j], want[j])
		}
	}
}

func TestLowerMatmulRuntimeKAssumeDivByOnlyWithRequireTMA(t *testing.T) {
	// Preserve the runtime K contract: RuntimeK without RequireTMA must NOT emit assume div_by on %K,
	// so unaligned runtime K (e.g. BF16 K=100) has no unchecked UB.
	spec := egraph.ScaleSpecBF16()
	base := Matmul{
		Name:        "mm_bf16_rtk",
		M:           16,
		N:           32,
		BM:          16,
		BN:          32,
		BK:          32,
		RuntimeK:    true,
		Scale:       &spec,
		OutputDType: F32,
	}

	modNoTMA, err := LowerMatmul(base)
	if err != nil {
		t.Fatalf("LowerMatmul(RequireTMA=false): %v", err)
	}
	for _, line := range strings.Split(modNoTMA.String(), "\n") {
		if strings.Contains(line, "div_by<") && strings.Contains(line, "tile<i32>") {
			t.Fatalf("RuntimeK without RequireTMA must not emit assume div_by on %%K:\n%s", line)
		}
	}
	// Evaluate with unaligned K=100 (100 % 8 != 0).
	const K = 100
	aBits := make([]uint16, base.M*K)
	bBits := make([]uint16, K*base.N)
	aF := make([]float32, base.M*K)
	bF := make([]float32, K*base.N)
	for i := range aBits {
		aBits[i] = cuda.BF16bits(float32((i%7)-3) * 0.25)
		aF[i] = cuda.BF16frombits(aBits[i])
	}
	for i := range bBits {
		bBits[i] = cuda.BF16bits(float32(((i*3)%7)-3) * 0.25)
		bF[i] = cuda.BF16frombits(bBits[i])
	}
	c := make([]float32, base.M*base.N)
	grid, err := base.Grid()
	if err != nil {
		t.Fatal(err)
	}
	if err := EvalBuffers(modNoTMA, grid, map[string]any{
		"C": c, "A": aBits, "B": bBits, "K": []int32{K},
	}); err != nil {
		t.Fatalf("EvalBuffers(K=100): %v", err)
	}
	ref := matmulReference(Matmul{M: base.M, N: base.N, K: K}, aF, bF)
	for i := range ref {
		if math.Abs(float64(c[i])-float64(ref[i])) > 1e-3 {
			t.Fatalf("C[%d] = %v, want %v", i, c[i], ref[i])
		}
	}

	// With RequireTMA=true, assume div_by<8> IS emitted on %K.
	withTMA := base
	withTMA.RequireTMA = true
	modTMA, err := LowerMatmul(withTMA)
	if err != nil {
		t.Fatalf("LowerMatmul(RequireTMA=true): %v", err)
	}
	if !strings.Contains(modTMA.String(), "predicate = div_by<8>") {
		t.Fatalf("expected predicate = div_by<8> on %%K when RequireTMA=true:\n%s", modTMA.String())
	}
}

func TestLowerMatmulRejectsRuntimeKTransposedScaleSlice(t *testing.T) {
	spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)
	_, err := LowerMatmul(Matmul{
		Name: "runtime_k_scale_slice", M: 64, N: 64, RuntimeK: true,
		TransposeB: true, SliceOffset: 64, Scale: &spec,
	})
	if err == nil || !strings.Contains(err.Error(), "scaled TransposeB with RuntimeK cannot use a nonzero SliceOffset") {
		t.Fatalf("LowerMatmul error = %v", err)
	}
}

func TestSelectMatmulBF16DefaultBlockK(t *testing.T) {
	spec := egraph.ScaleSpecBF16()
	_, _, bk := defaultMatmulTile(Matmul{Scale: &spec})
	if bk != 128 {
		t.Fatalf("default BF16 BK = %d, want 128", bk)
	}
}
