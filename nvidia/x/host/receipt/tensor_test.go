package receipt

import (
	"encoding/binary"
	"math"
	"math/big"
	"math/rand/v2"
	"testing"
)

// refMinifloat is an independent reference decoding by the textbook
// formula (-1)^s * 2^(e-bias) * (1 + m/2^mbits), with subnormals at e == 0.
func refMinifloat(bits uint32, ebits, mbits int, ieee bool) float64 {
	s := bits >> (ebits + mbits) & 1
	e := int(bits>>mbits) & (1<<ebits - 1)
	m := float64(bits & (1<<mbits - 1))
	bias := 1<<(ebits-1) - 1
	sign := 1.0
	if s == 1 {
		sign = -1
	}
	if ieee && e == 1<<ebits-1 {
		if m == 0 {
			return sign * math.Inf(1)
		}
		return math.NaN()
	}
	frac := m / math.Pow(2, float64(mbits))
	if e == 0 {
		return sign * math.Pow(2, float64(1-bias)) * frac
	}
	return sign * math.Pow(2, float64(e-bias)) * (1 + frac)
}

func sameFloat(a, b float64) bool {
	if math.IsNaN(a) || math.IsNaN(b) {
		return math.IsNaN(a) && math.IsNaN(b)
	}
	return math.Float64bits(a) == math.Float64bits(b)
}

func TestDecodeExhaustive(t *testing.T) {
	tests := []struct {
		d     DType
		width int // bits of one pattern
		ebits int
		mbits int
		ieee  bool
	}{
		{DTypeBF16, 16, 8, 7, true},
		{DTypeF16, 16, 5, 10, true},
		{DTypeF8E5M2, 8, 5, 2, true},
		{DTypeF8E4M3, 8, 4, 3, false},
		{DTypeF4E2M1, 4, 2, 1, false},
	}
	for _, tt := range tests {
		t.Run(string(tt.d), func(t *testing.T) {
			n := 1 << tt.width
			var data []byte
			switch tt.width {
			case 16:
				data = make([]byte, 2*n)
				for i := range n {
					binary.LittleEndian.PutUint16(data[2*i:], uint16(i))
				}
			case 8:
				data = make([]byte, n)
				for i := range n {
					data[i] = byte(i)
				}
			case 4:
				data = make([]byte, n/2)
				for i := range n {
					data[i/2] |= byte(i) << (4 * (i % 2))
				}
			}
			got, err := DecodeF64(tt.d, data, int64(n))
			if err != nil {
				t.Fatal(err)
			}
			for i := range n {
				want := refMinifloat(uint32(i), tt.ebits, tt.mbits, tt.ieee)
				if tt.d == DTypeF8E4M3 && i&0x7f == 0x7f {
					want = math.NaN()
				}
				if !sameFloat(got[i], want) {
					t.Errorf("pattern %#x: got %v, want %v", i, got[i], want)
				}
			}
		})
	}
}

func TestDecodeAnchors(t *testing.T) {
	// Values from the IEEE 754 and OCP 8-bit/4-bit float specifications.
	tests := []struct {
		d    DType
		bits uint16
		want float64
	}{
		{DTypeBF16, 0x3f80, 1},
		{DTypeBF16, 0x7f7f, 3.3895313892515355e38},
		{DTypeBF16, 0x0001, 0x1p-133},
		{DTypeBF16, 0x8000, math.Copysign(0, -1)},
		{DTypeBF16, 0xff80, math.Inf(-1)},
		{DTypeF16, 0x3c00, 1},
		{DTypeF16, 0x7bff, 65504},
		{DTypeF16, 0x0001, 0x1p-24},
		{DTypeF16, 0x7c00, math.Inf(1)},
		{DTypeF8E4M3, 0x7e, 448},
		{DTypeF8E4M3, 0x01, 0x1p-9},
		{DTypeF8E4M3, 0x08, 0x1p-6},
		{DTypeF8E4M3, 0x7f, math.NaN()},
		{DTypeF8E4M3, 0xff, math.NaN()},
		{DTypeF8E4M3, 0x78, 256},
		{DTypeF8E5M2, 0x7b, 57344},
		{DTypeF8E5M2, 0x7c, math.Inf(1)},
		{DTypeF8E5M2, 0x01, 0x1p-16},
		{DTypeF4E2M1, 0x7, 6},
		{DTypeF4E2M1, 0x1, 0.5},
		{DTypeF4E2M1, 0xf, -6},
	}
	for _, tt := range tests {
		var data []byte
		switch tt.d.Bits() {
		case 16:
			data = binary.LittleEndian.AppendUint16(nil, tt.bits)
		default:
			data = []byte{byte(tt.bits)}
		}
		got, err := DecodeF64(tt.d, data, 1)
		if err != nil {
			t.Fatal(err)
		}
		if !sameFloat(got[0], tt.want) {
			t.Errorf("%s %#x: got %v, want %v", tt.d, tt.bits, got[0], tt.want)
		}
	}
}

func TestDecodeIntsAndBool(t *testing.T) {
	data := []byte{0xff, 0x7f}
	got, err := DecodeF64(DTypeI16, data, 1)
	if err != nil || got[0] != 32767 {
		t.Errorf("i16: got %v, %v", got, err)
	}
	got, err = DecodeF64(DTypeI8, []byte{0x80}, 1)
	if err != nil || got[0] != -128 {
		t.Errorf("i8: got %v, %v", got, err)
	}
	if _, err := DecodeF64(DTypeBool, []byte{2}, 1); err == nil {
		t.Error("bool byte 2: no error")
	}
	if _, err := DecodeF64(DTypeF32, []byte{0, 0, 0}, 1); err == nil {
		t.Error("short f32: no error")
	}
}

// TestRoundToSingleRNE pins amendment (c): @dtype rounds once. PyTorch's
// f64 -> bf16 cast goes through f32 and gives 1.0 here (mutant M18).
func TestRoundToSingleRNE(t *testing.T) {
	x := 1 + 0x1p-8 + 0x1p-40
	got, err := RoundTo(DTypeBF16, x)
	if err != nil {
		t.Fatal(err)
	}
	if got != 1.0078125 {
		t.Errorf("RoundTo(bf16, 1+2^-8+2^-40) = %v, want 1.0078125", got)
	}
	viaF32 := roundBinary(float64(float32(x)), 8, 7)
	if viaF32 != 1 {
		t.Fatalf("double rounding through f32 gives %v, want 1 (vector no longer discriminates)", viaF32)
	}
	tests := []struct {
		d       DType
		in, out float64
	}{
		{DTypeBF16, 1 + 0x1p-8, 1},              // tie, to even
		{DTypeBF16, 1 + 3*0x1p-8, 1 + 2*0x1p-7}, // tie, to even
		{DTypeBF16, 3.3895313892515355e38 * 1.01, math.Inf(1)},
		{DTypeBF16, 0x1p-134, 0}, // half the least subnormal: tie to 0
		{DTypeBF16, 0x1.8p-134, 0x1p-133},
		{DTypeF16, 65520, math.Inf(1)}, // halfway to 2^16 rounds up
		{DTypeF16, 65519, 65504},
		{DTypeF16, 0x1p-25, 0},
		{DTypeF16, -0x1.8p-25, -0x1p-24},
	}
	for _, tt := range tests {
		got, err := RoundTo(tt.d, tt.in)
		if err != nil {
			t.Fatal(err)
		}
		if !sameFloat(got, tt.out) {
			t.Errorf("RoundTo(%s, %v) = %v, want %v", tt.d, tt.in, got, tt.out)
		}
	}
}

// TestRoundToBigFloat checks single rounding against math/big in the normal
// range, where a precision-p big.Float with ToNearestEven is the reference.
func TestRoundToBigFloat(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for _, f := range []struct {
		d    DType
		prec uint
		lo   int
		hi   int
	}{{DTypeBF16, 8, -126, 127}, {DTypeF16, 11, -14, 15}} {
		for range 200000 {
			x := math.Ldexp(1+rng.Float64(), f.lo+rng.IntN(f.hi-f.lo))
			if rng.IntN(2) == 0 {
				x = -x
			}
			want, _ := new(big.Float).SetPrec(f.prec).SetMode(big.ToNearestEven).SetFloat64(x).Float64()
			if e := math.Abs(want); e >= math.Ldexp(2, f.hi) {
				continue
			}
			got, _ := RoundTo(f.d, x)
			if got != want {
				t.Fatalf("RoundTo(%s, %v) = %v, want %v", f.d, x, got, want)
			}
		}
	}
}

func TestEncodeRoundTrip(t *testing.T) {
	for _, d := range []DType{DTypeBF16, DTypeF16} {
		data := make([]byte, 2<<16)
		for i := range 1 << 16 {
			binary.LittleEndian.PutUint16(data[2*i:], uint16(i))
		}
		v, err := DecodeF64(d, data, 1<<16)
		if err != nil {
			t.Fatal(err)
		}
		enc, err := EncodeF64(d, v)
		if err != nil {
			t.Fatal(err)
		}
		for i := range 1 << 16 {
			if math.IsNaN(v[i]) {
				continue
			}
			if got := binary.LittleEndian.Uint16(enc[2*i:]); got != uint16(i) {
				t.Errorf("%s: %#04x -> %v -> %#04x", d, i, v[i], got)
			}
		}
	}
}

func TestByteSize(t *testing.T) {
	tests := []struct {
		d     DType
		shape []int64
		want  int64
	}{
		{DTypeBF16, []int64{1, 16, 2048, 64}, 4194304},
		{DTypeF4E2M1, []int64{3}, 2},
		{DTypeF64, []int64{}, 8},
		{DTypeBool, []int64{0, 5}, 0},
	}
	for _, tt := range tests {
		got, err := ByteSize(tt.d, tt.shape)
		if err != nil || got != tt.want {
			t.Errorf("ByteSize(%s, %v) = %d, %v; want %d", tt.d, tt.shape, got, err, tt.want)
		}
	}
	if _, err := ByteSize("f128", []int64{1}); err == nil {
		t.Error("unknown dtype: no error")
	}
	if _, err := ByteSize(DTypeF64, []int64{1 << 40, 1 << 40}); err == nil {
		t.Error("overflow: no error")
	}
}
