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
	if got := refGEMM(a, b, 2, 2, 3); !slices.Equal(got, want) {
		t.Errorf("refGEMM = %v, want %v", got, want)
	}
}

// TestGate checks what the exact gate relies on: at the gate shape, the
// reference agrees with a product computed from the definition, every
// value is exact in BF16, and compare rejects a one-element change.
func TestGate(t *testing.T) {
	const m, n, k = gateM, gateN, gateK
	a, b := pattern(k*m, 1), pattern(k*n, 2)
	ref := refGEMM(a, b, m, n, k)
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
	xs := pattern(1000, 7)
	if !slices.Equal(xs, pattern(1000, 7)) {
		t.Fatal("pattern is not deterministic")
	}
	if slices.Equal(xs, pattern(1000, 8)) {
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
	for _, p := range []string{BF16, FP8} {
		if _, err := encode(p, xs); err != nil {
			t.Errorf("pattern not exact in %s: %v", p, err)
		}
	}
}

func TestMethod(t *testing.T) {
	m := method(Config{M: 4096, N: 4096, K: 4096, Precision: BF16, Runs: 50, Warmup: 20, Ring: 8}, "cuBLASLt 13.1.0")
	for _, want := range []string{"cuBLASLt 13.1.0 matmul TN", "BF16 inputs", "CUBLAS_COMPUTE_32F", "after 20 untimed calls", "8 A/B pairs (512 MiB)"} {
		if !strings.Contains(m, want) {
			t.Errorf("method = %q, missing %q", m, want)
		}
	}
}
