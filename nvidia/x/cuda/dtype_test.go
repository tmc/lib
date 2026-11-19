package cuda

import (
	"encoding/json"
	"math"
	"testing"
)

func TestString(t *testing.T) {
	tests := []struct {
		d    DType
		want string
		bits int
		c    string
	}{
		{F32, "f32", 32, "float"},
		{BF16, "bf16", 16, "uint16_t"},
		{E4M3, "e4m3", 8, "uint8_t"},
		{E2M1, "e2m1", 4, "uint8_t"},
		{U8, "u8", 8, "uint8_t"},
		{I32, "i32", 32, "int32_t"},
		{I64, "i64", 64, "int64_t"},
		{F16, "f16", 16, "uint16_t"},
		{F64, "f64", 64, "double"},
		{E5M2, "e5m2", 8, "uint8_t"},
		{E8M0, "e8m0", 8, "uint8_t"},
	}
	if len(tests) != int(numDTypes)-1 {
		t.Fatalf("table covers %d DTypes, want %d", len(tests), numDTypes-1)
	}
	for i, tt := range tests {
		if tt.d != DType(i+1) {
			t.Errorf("tests[%d] is %d, want %d (the values are stable)", i, uint8(tt.d), i+1)
		}
		if got := tt.d.String(); got != tt.want {
			t.Errorf("DType(%d).String() = %q, want %q", uint8(tt.d), got, tt.want)
		}
		if got := tt.d.Bits(); got != tt.bits {
			t.Errorf("%v.Bits() = %d, want %d", tt.d, got, tt.bits)
		}
		if got := tt.d.CType(); got != tt.c {
			t.Errorf("%v.CType() = %q, want %q", tt.d, got, tt.c)
		}
		got, err := ParseDType(tt.want)
		if err != nil || got != tt.d {
			t.Errorf("ParseDType(%q) = %v, %v, want %v", tt.want, got, err, tt.d)
		}
	}
}

// TestEveryValue fails when a constant is added without a name, width or C type.
func TestEveryValue(t *testing.T) {
	for d := DType(1); d < numDTypes; d++ {
		if names[d] == "" || d.Bits() == 0 || d.CType() == "" {
			t.Errorf("DType(%d): name %q, Bits %d, CType %q; want all set", uint8(d), names[d], d.Bits(), d.CType())
		}
	}
}

func TestInvalid(t *testing.T) {
	for _, d := range []DType{0, numDTypes, 255} {
		if d.Bits() != 0 || d.CType() != "" {
			t.Errorf("DType(%d): Bits %d, CType %q; want 0, \"\"", uint8(d), d.Bits(), d.CType())
		}
	}
	if got := DType(0).String(); got != "DType(0)" {
		t.Errorf("DType(0).String() = %q", got)
	}
	for _, s := range []string{"", "F32", "fp32", "nvfp4", "DType(1)"} {
		if d, err := ParseDType(s); err == nil {
			t.Errorf("ParseDType(%q) = %v, want error", s, d)
		}
	}
	if _, err := DType(numDTypes).MarshalText(); err == nil {
		t.Errorf("DType(%d).MarshalText() succeeded, want error", uint8(numDTypes))
	}
}

func TestJSON(t *testing.T) {
	type spec struct {
		In  DType `json:"in"`
		Out DType `json:"out"`
	}
	b, err := json.Marshal(spec{In: BF16})
	if err != nil {
		t.Fatal(err)
	}
	if want := `{"in":"bf16","out":""}`; string(b) != want {
		t.Fatalf("Marshal = %s, want %s", b, want)
	}
	var got spec
	if err := json.Unmarshal([]byte(`{"in":"e4m3","out":""}`), &got); err != nil {
		t.Fatal(err)
	}
	if got != (spec{In: E4M3}) {
		t.Fatalf("Unmarshal = %+v", got)
	}
	if err := json.Unmarshal([]byte(`{"in":"fp8"}`), &got); err == nil {
		t.Fatal("Unmarshal of unknown name succeeded")
	}
}

func TestRound(t *testing.T) {
	tests := []struct {
		d    DType
		in   float32
		want float32
	}{
		{F32, 1.0000001, 1.0000001},
		{I32, 1.5, 1.5},
		{BF16, 1 + 1.0/256, 1},           // tie, rounds to even
		{BF16, 1 + 3.0/256, 1 + 4.0/256}, // tie, rounds to even
		{BF16, 1 + 1.0/256 + 1e-6, 1 + 1.0/128},
		{F16, 1 + 1.0/2048, 1},                  // tie, rounds to even
		{F16, 1 + 3.0/2048, 1 + 4.0/2048},       // tie, rounds to even
		{F16, 65520, float32(math.Inf(1))},      // overflow
		{F16, 1.0 / (1 << 24), 1.0 / (1 << 24)}, // smallest subnormal
		{F16, -2, -2},
		{E4M3, 1000, 448}, // saturates
		{E4M3, -1000, -448},
		{E4M3, 1.0625, 1},            // tie, rounds to even
		{E4M3, 1.0 / 512, 1.0 / 512}, // smallest subnormal
		{E5M2, 61440, 57344},         // saturates (cvt.rn.satfinite.e5m2x2.f32)
		{E5M2, 100000, 57344},
		{E5M2, -100000, -57344},
		{E5M2, float32(math.Inf(1)), 57344},
		{E5M2, float32(math.Inf(-1)), -57344},
		{E5M2, 1.125, 1},                 // tie, rounds to even
		{E5M2, 1.375, 1.5},               // tie, rounds to even
		{E5M2, 1.0 / 65536, 1.0 / 65536}, // smallest subnormal
		{E8M0, 1.5, 2},                   // positive_inf rounds up to 2^1
		{E8M0, -1.5, 2},                  // |x| rounds up to 2^1
		{E8M0, 1.0, 1},
		{E8M0, float32(math.Inf(-1)), float32(math.Ldexp(1, 127))},
		{E8M0, float32(math.Ldexp(1, -127)), float32(math.Ldexp(1, -127))},
		{E8M0, float32(math.Ldexp(1, 127)), float32(math.Ldexp(1, 127))},
	}
	for _, tt := range tests {
		if got := tt.d.Round(tt.in); got != tt.want {
			t.Errorf("%v.Round(%v) = %v, want %v", tt.d, tt.in, got, tt.want)
		}
	}
	for _, d := range []DType{BF16, F16, E4M3, E5M2, E8M0} {
		if got := d.Round(float32(math.NaN())); got == got {
			t.Errorf("%v.Round(NaN) = %v, want NaN", d, got)
		}
	}
}
