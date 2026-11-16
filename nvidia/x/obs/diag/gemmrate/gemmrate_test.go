package gemmrate

import (
	"math"
	"slices"
	"strings"
	"testing"
)

func TestSummarize(t *testing.T) {
	for _, tc := range []struct {
		name             string
		rates            []float64
		median, min, max float64
		wantErr          string
	}{
		{name: "one", rates: []float64{5}, median: 5, min: 5, max: 5},
		{name: "odd", rates: []float64{3, 1, 2}, median: 2, min: 1, max: 3},
		{name: "even", rates: []float64{4, 1, 3, 2}, median: 2.5, min: 1, max: 4},
		{name: "empty", rates: nil, wantErr: "no rates"},
		{name: "zero", rates: []float64{1, 0}, wantErr: "rate 1"},
		{name: "negative", rates: []float64{-1}, wantErr: "rate 0"},
		{name: "nan", rates: []float64{1, math.NaN()}, wantErr: "rate 1"},
		{name: "inf", rates: []float64{math.Inf(1)}, wantErr: "rate 0"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			in := slices.Clone(tc.rates)
			median, min, max, err := Summarize(tc.rates)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("Summarize(%v) error = %v, want %q", tc.rates, err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if median != tc.median || min != tc.min || max != tc.max {
				t.Errorf("Summarize(%v) = %v, %v, %v, want %v, %v, %v", tc.rates, median, min, max, tc.median, tc.min, tc.max)
			}
			if !slices.Equal(in, tc.rates) {
				t.Errorf("Summarize reordered its input: %v, was %v", tc.rates, in)
			}
		})
	}
}

func TestConfigValidate(t *testing.T) {
	ok := Config{M: 64, N: 64, K: 64, Precision: BF16, Runs: 1, Ring: 1}
	for _, tc := range []struct {
		name    string
		edit    func(*Config)
		wantErr string
	}{
		{name: "ok", edit: func(*Config) {}},
		{name: "fp8", edit: func(c *Config) { c.Precision = FP8 }},
		{name: "bf16 odd shape", edit: func(c *Config) { c.M = 37 }},
		{name: "precision", edit: func(c *Config) { c.Precision = "fp16" }, wantErr: "unknown precision"},
		{name: "zero K", edit: func(c *Config) { c.K = 0 }, wantErr: "not positive"},
		{name: "nvfp4", edit: func(c *Config) { c.Precision = NVFP4 }},
		{name: "nvfp4 odd shape", edit: func(c *Config) { c.Precision, c.K = NVFP4, 48 }, wantErr: "multiple of 32"},
		{name: "fp8 odd shape", edit: func(c *Config) { c.Precision, c.N = FP8, 40 }, wantErr: "multiple of 16"},
		{name: "runs", edit: func(c *Config) { c.Runs = 0 }, wantErr: "runs"},
		{name: "warmup", edit: func(c *Config) { c.Warmup = -1 }, wantErr: "warmup"},
		{name: "ring", edit: func(c *Config) { c.Ring = 0 }, wantErr: "ring"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := ok
			tc.edit(&c)
			err := c.validate()
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("validate(%+v) = %v", c, err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("validate(%+v) = %v, want %q", c, err, tc.wantErr)
			}
		})
	}
}

// TestRefGEMM checks the reference against a product worked by hand.
func TestRefGEMM(t *testing.T) {
	// op(A) = [[1 2 3] [4 5 6]], stored K by M column-major.
	a := []float32{1, 2, 3, 4, 5, 6}
	// B = [[1 2] [0 1] [-1 0]], K by N column-major.
	b := []float32{1, 0, -1, 2, 1, 0}
	want := []float32{-2, -2, 4, 13} // M by N column-major
	if got := refGEMMScaled(a, b, 2, 2, 3, unitScale, unitScale); !slices.Equal(got, want) {
		t.Errorf("refGEMMScaled = %v, want %v", got, want)
	}
	if got := refRow(a, b, 2, 3, 1); !slices.Equal(got, []float32{-2, 13}) {
		t.Errorf("refRow = %v, want [-2 13]", got)
	}

	// One row and column of 32 ones: block 0 scaled by 2*3, block 1 by 0.5*1.
	ones := slices.Repeat([]float32{1}, 32)
	sa := func(r, c int) float32 { return []float32{2, 0.5}[c] }
	sb := func(r, c int) float32 { return []float32{3, 1}[c] }
	if got := refGEMMScaled(ones, ones, 1, 1, 32, sa, sb); got[0] != 16*6+16*0.5 {
		t.Errorf("refGEMMScaled with scales = %v, want 104", got)
	}
}

// TestGate checks what the exact gate relies on: its inputs use every
// E2M1 value, the reference agrees with a product computed from the
// definition, every value is within the bound gateInputs argues and exact
// in BF16, and compare rejects a one-element change.
func TestGate(t *testing.T) {
	const m, n, k = gateM, gateN, gateK
	a, b := gateInputs(m, n, k)
	for _, xs := range [][]float32{a, b} {
		seen := map[float32]bool{}
		for _, x := range xs {
			seen[x] = true
		}
		for c := range uint8(16) {
			if x := decodeE2M1(c); !seen[x] {
				t.Errorf("gate input lacks e2m1 value %v", x)
			}
		}
	}
	for _, p := range []string{BF16, FP8, NVFP4} {
		if _, err := encode(p, append(slices.Clone(a), b...)); err != nil {
			t.Errorf("gate input not exact in %s: %v", p, err)
		}
	}
	ref := refGEMMScaled(a, b, m, n, k, unitScale, unitScale)
	for _, x := range ref {
		if math.Abs(float64(x)) > 104 {
			t.Fatalf("gate reference value %v exceeds the bound 104", x)
		}
	}
	for i := range m {
		for j := range n {
			var sum float32
			for p := range k {
				sum += a[p+i*k] * b[p+j*k]
			}
			if ref[i+j*m] != sum {
				t.Fatalf("ref D[%d,%d] = %v, want %v", i, j, ref[i+j*m], sum)
			}
		}
	}
	if _, err := encode(BF16, ref); err != nil {
		t.Fatalf("gate reference not exact in bf16: %v", err)
	}
	nonzero := 0
	for _, x := range ref {
		if x != 0 {
			nonzero++
		}
	}
	if nonzero < len(ref)/2 {
		t.Fatalf("gate reference has %d of %d nonzero elements", nonzero, len(ref))
	}
	if err := compare(slices.Clone(ref), ref, 0); err != nil {
		t.Fatal(err)
	}
	got := slices.Clone(ref)
	got[len(got)/3]++
	if err := compare(got, ref, 0); err == nil {
		t.Fatal("compare accepted a changed element")
	}
	got[len(got)/3] = float32(math.NaN())
	if err := compare(got, ref, timedULPs); err == nil {
		t.Fatal("compare accepted NaN")
	}
}

func TestCompareTolerance(t *testing.T) {
	for _, tc := range []struct {
		got, want float32
		ulps      int
		ok        bool
	}{
		{got: 100, want: 100, ulps: 0, ok: true},
		{got: 100.5, want: 100, ulps: 1, ok: true}, // ulp at 100 is 0.5
		{got: 101, want: 100, ulps: 1, ok: false},
		{got: 2.5, want: 2, ulps: 0, ok: false},
		{got: 1, want: 0, ulps: 1, ok: false}, // ulp floor is that of 1, 1/128
		{got: 1.0 / 128, want: 0, ulps: 1, ok: true},
	} {
		err := compare([]float32{tc.got}, []float32{tc.want}, tc.ulps)
		if (err == nil) != tc.ok {
			t.Errorf("compare(%v, %v, %d) = %v, want ok %v", tc.got, tc.want, tc.ulps, err, tc.ok)
		}
	}
}

func TestEncode(t *testing.T) {
	for _, tc := range []struct {
		precision string
		x         float32
		want      []byte // nil: not exact
	}{
		{BF16, 1, []byte{0x80, 0x3f}},
		{BF16, -2, []byte{0x00, 0xc0}},
		{BF16, 0, []byte{0, 0}},
		{BF16, 1 + 1.0/1024, nil},
		{FP8, 0, []byte{0x00}},
		{FP8, 1, []byte{0x38}},
		{FP8, 2, []byte{0x40}},
		{FP8, -2, []byte{0xc0}},
		{FP8, 448, []byte{0x7e}},
		{FP8, 18, []byte{0x59}},
		{FP8, 17, nil},
		{FP8, 480, nil},
	} {
		got, err := encode(tc.precision, []float32{tc.x})
		if tc.want == nil {
			if err == nil {
				t.Errorf("encode(%s, %v) = %x, want error", tc.precision, tc.x, got)
			}
			continue
		}
		if err != nil || !slices.Equal(got, tc.want) {
			t.Errorf("encode(%s, %v) = %x, %v, want %x", tc.precision, tc.x, got, err, tc.want)
		}
	}
	if x := decodeE4M3(0x7f); !math.IsNaN(float64(x)) {
		t.Errorf("decodeE4M3(0x7f) = %v, want NaN", x)
	}
	if x := decodeE4M3(0x01); x != 1.0/512 {
		t.Errorf("decodeE4M3(0x01) = %v, want 2^-9", x)
	}
	if got := decodeBF16s([]byte{0x80, 0x3f, 0x00, 0xc0}); !slices.Equal(got, []float32{1, -2}) {
		t.Errorf("decodeBF16s = %v, want [1 -2]", got)
	}
}

func TestPattern(t *testing.T) {
	xs := pattern(1000, 7, 2)
	if !slices.Equal(xs, pattern(1000, 7, 2)) {
		t.Fatal("pattern is not deterministic")
	}
	if slices.Equal(xs, pattern(1000, 8, 2)) {
		t.Fatal("pattern ignores its seed")
	}
	seen := map[float32]int{}
	for _, x := range xs {
		seen[x]++
	}
	for v := float32(-2); v <= 2; v++ {
		if seen[v] == 0 {
			t.Errorf("pattern never yields %v", v)
		}
	}
	if len(seen) != 5 {
		t.Errorf("pattern yields %d distinct values, want 5: %v", len(seen), seen)
	}
	for _, p := range []string{BF16, FP8, NVFP4} {
		if _, err := encode(p, xs); err != nil {
			t.Errorf("pattern not exact in %s: %v", p, err)
		}
	}
}

func TestMethod(t *testing.T) {
	m := method(Config{M: 4096, N: 4096, K: 4096, Precision: BF16, Runs: 50, Warmup: 20, Ring: 8}, "cuBLASLt 13.1.0")
	nv := method(Config{M: 4096, N: 4096, K: 4096, Precision: NVFP4, Runs: 50, Warmup: 20, Ring: 8}, "cuBLASLt 13.1.0")
	for _, want := range []string{"NVFP4 (E2M1, VEC16 UE4M3", "8 A/B pairs (144 MiB)"} {
		if !strings.Contains(nv, want) {
			t.Errorf("method = %q, missing %q", nv, want)
		}
	}
	for _, want := range []string{"cuBLASLt 13.1.0 matmul TN", "BF16 inputs", "CUBLAS_COMPUTE_32F", "after 20 untimed calls", "8 A/B pairs (512 MiB)"} {
		if !strings.Contains(m, want) {
			t.Errorf("method = %q, missing %q", m, want)
		}
	}
}

func TestE2M1(t *testing.T) {
	// Every code decodes to a value that encodes back to it; -0 encodes as +0.
	for c := range uint8(16) {
		x := decodeE2M1(c)
		got, ok := encodeE2M1(x)
		want := c
		if c == 8 {
			want = 0
		}
		if !ok || got != want {
			t.Errorf("encodeE2M1(decodeE2M1(%#x) = %v) = %#x, %v, want %#x", c, x, got, ok, want)
		}
	}
	for _, tc := range []struct {
		x    float32
		code uint8
		ok   bool
	}{
		{0, 0x0, true},
		{0.5, 0x1, true},
		{1, 0x2, true},
		{1.5, 0x3, true},
		{2, 0x4, true},
		{3, 0x5, true},
		{4, 0x6, true},
		{6, 0x7, true},
		{-0.5, 0x9, true},
		{-6, 0xf, true},
		{0.25, 0, false},
		{2.5, 0, false},
		{5, 0, false},
		{7, 0, false},
		{-8, 0, false},
		{float32(math.NaN()), 0, false},
		{float32(math.Inf(1)), 0, false},
	} {
		code, ok := encodeE2M1(tc.x)
		if ok != tc.ok || code != tc.code {
			t.Errorf("encodeE2M1(%v) = %#x, %v, want %#x, %v", tc.x, code, ok, tc.code, tc.ok)
		}
	}
}

// TestEncodeNVFP4 checks the packing: two values per byte, the first in
// the low 4 bits.
func TestEncodeNVFP4(t *testing.T) {
	for _, tc := range []struct {
		xs   []float32
		want []byte // nil: error
	}{
		{[]float32{1, 2}, []byte{0x42}},
		{[]float32{-0.5, 6, 0, -3}, []byte{0x79, 0xd0}},
		{[]float32{1}, nil},
		{[]float32{1, 5}, nil},
	} {
		got, err := encode(NVFP4, tc.xs)
		if tc.want == nil {
			if err == nil {
				t.Errorf("encode(nvfp4, %v) = %x, want error", tc.xs, got)
			}
			continue
		}
		if err != nil || !slices.Equal(got, tc.want) {
			t.Errorf("encode(nvfp4, %v) = %x, %v, want %x", tc.xs, got, err, tc.want)
		}
	}
}

func TestScaleBytes(t *testing.T) {
	for _, tc := range []struct{ rows, k, want int }{
		{64, 64, 128 * 4},
		{128, 64, 128 * 4},
		{130, 80, 256 * 8},
		{4096, 4096, 4096 * 256},
	} {
		if got := scaleBytes(tc.rows, tc.k); got != tc.want {
			t.Errorf("scaleBytes(%d, %d) = %d, want %d", tc.rows, tc.k, got, tc.want)
		}
	}
	if decodeE4M3(ue4m3One) != 1 {
		t.Errorf("ue4m3One %#x decodes to %v, want 1", ue4m3One, decodeE4M3(ue4m3One))
	}
}

func TestUE4M3Scales(t *testing.T) {
	for _, tc := range []struct {
		x    float32
		code uint8
	}{{0.5, 0x30}, {1, 0x38}, {2, 0x40}, {4, 0x48}} {
		if got, ok := e4m3[tc.x]; !ok || got != tc.code {
			t.Errorf("ue4m3(%v) = %#x, %v, want %#x", tc.x, got, ok, tc.code)
		}
		if got := decodeE4M3(tc.code); got != tc.x {
			t.Errorf("decode ue4m3 %#x = %v, want %v", tc.code, got, tc.x)
		}
	}
}

// TestScaleOffset checks offsets worked by hand for 256 rows and 8
// k-blocks: two by two tiles of 128 rows by 4 blocks.
func TestScaleOffset(t *testing.T) {
	const rows, cols = 256, 8
	for _, tc := range []struct {
		r, c           int
		kFast, rowFast int
	}{
		{0, 0, 0, 0},
		{1, 0, 16, 16},
		{32, 0, 4, 4},
		{0, 1, 1, 1},
		{127, 3, 511, 511},
		{0, 4, 512, 1024},
		{128, 0, 1024, 512},
		{200, 5, 1673, 1673}, // tile 3: 8*16 + 2*4 + 1
		{255, 7, 2047, 2047},
	} {
		if got := scaleOffset(tc.r, tc.c, rows, cols, kTilesFastest); got != tc.kFast {
			t.Errorf("scaleOffset(%d, %d, k-tiles-fastest) = %d, want %d", tc.r, tc.c, got, tc.kFast)
		}
		if got := scaleOffset(tc.r, tc.c, rows, cols, rowTilesFastest); got != tc.rowFast {
			t.Errorf("scaleOffset(%d, %d, row-tiles-fastest) = %d, want %d", tc.r, tc.c, got, tc.rowFast)
		}
	}
	for _, order := range []tileOrder{kTilesFastest, rowTilesFastest} {
		seen := make([]bool, scaleBytes(rows, 16*cols))
		for r := range rows {
			for c := range cols {
				off := scaleOffset(r, c, rows, cols, order)
				if seen[off] {
					t.Fatalf("%v: offset %d of (%d, %d) used twice", order, off, r, c)
				}
				seen[off] = true
			}
		}
		if slices.Contains(seen, false) {
			t.Errorf("%v: offsets do not cover the buffer", order)
		}
	}
}

// TestScaleGate checks what the scale gate relies on: its reference is
// exact in BF16, every scale reaches some output, and reading either
// operand's scales in the wrong tile order changes the reference.
func TestScaleGate(t *testing.T) {
	const m, n, k = scaleGateM, scaleGateN, scaleGateK
	a, b := scaleGateInputs(m, n, k)
	sa, sb := gateScale(1), gateScale(2)
	if _, err := encode(NVFP4, append(slices.Clone(a), b...)); err != nil {
		t.Fatal(err)
	}
	ref := refGEMMScaled(a, b, m, n, k, sa, sb)
	if _, err := encode(BF16, ref); err != nil {
		t.Fatalf("scale gate reference not exact in bf16: %v", err)
	}
	usedA, usedB := map[[2]int]bool{}, map[[2]int]bool{}
	for i := range m {
		for j := range n {
			c := ((i-j)%16 + 16) % 16
			if ref[i+j*m] != 0 {
				usedA[[2]int{i, c}], usedB[[2]int{j, c}] = true, true
			}
		}
	}
	if len(usedA) != m*k/16 || len(usedB) != n*k/16 {
		t.Errorf("outputs reach %d of %d A scales and %d of %d B scales", len(usedA), m*k/16, len(usedB), n*k/16)
	}
	vals := map[float32]bool{}
	for r := range m {
		for c := range k / 16 {
			vals[sa(r, c)], vals[sb(r, c)] = true, true
		}
	}
	if len(vals) != 4 {
		t.Errorf("gate scales take %d values, want 4", len(vals))
	}

	bufA, err := encodeScales(m, k, sa, kTilesFastest)
	if err != nil {
		t.Fatal(err)
	}
	bufB, err := encodeScales(n, k, sb, kTilesFastest)
	if err != nil {
		t.Fatal(err)
	}
	right := refGEMMScaled(a, b, m, n, k, decodeScales(bufA, m, k, kTilesFastest), decodeScales(bufB, n, k, kTilesFastest))
	if err := compare(right, ref, 0); err != nil {
		t.Errorf("scales read back in their own order: %v", err)
	}
	wrongA := refGEMMScaled(a, b, m, n, k, decodeScales(bufA, m, k, rowTilesFastest), sb)
	if compare(wrongA, ref, 0) == nil {
		t.Error("A scales read in the wrong tile order leave the reference unchanged")
	}
	wrongB := refGEMMScaled(a, b, m, n, k, sa, decodeScales(bufB, n, k, rowTilesFastest))
	if compare(wrongB, ref, 0) == nil {
		t.Error("B scales read in the wrong tile order leave the reference unchanged")
	}
}
