package eval_test

import (
	"errors"
	bitsweep "github.com/tmc/lib/nvidia/x/host/eval"
	"strings"
	"testing"
)

func TestClassify(t *testing.T) {
	for _, tt := range []struct {
		f    bitsweep.Format
		x    uint32
		want bitsweep.Class
	}{
		{bitsweep.Float32, 0x00000000, bitsweep.PosZero},
		{bitsweep.Float32, 0x80000000, bitsweep.NegZero},
		{bitsweep.Float32, 0x00000001, bitsweep.PosSubnormal},
		{bitsweep.Float32, 0x807fffff, bitsweep.NegSubnormal},
		{bitsweep.Float32, 0x00800000, bitsweep.PosNormal},
		{bitsweep.Float32, 0xbf800000, bitsweep.NegNormal},
		{bitsweep.Float32, 0x7f800000, bitsweep.PosInf},
		{bitsweep.Float32, 0xff800000, bitsweep.NegInf},
		{bitsweep.Float32, 0x7f800001, bitsweep.PosNaN},
		{bitsweep.Float32, 0xffc00000, bitsweep.NegNaN},
		{bitsweep.Float16, 0x0000, bitsweep.PosZero},
		{bitsweep.Float16, 0x83ff, bitsweep.NegSubnormal},
		{bitsweep.Float16, 0x0400, bitsweep.PosNormal},
		{bitsweep.Float16, 0x7c00, bitsweep.PosInf},
		{bitsweep.Float16, 0xfc01, bitsweep.NegNaN},
		{bitsweep.BFloat16, 0x8000, bitsweep.NegZero},
		{bitsweep.BFloat16, 0x007f, bitsweep.PosSubnormal},
		{bitsweep.BFloat16, 0x3f80, bitsweep.PosNormal},
		{bitsweep.BFloat16, 0xff80, bitsweep.NegInf},
		{bitsweep.BFloat16, 0x7fc0, bitsweep.PosNaN},
	} {
		if got := tt.f.Classify(tt.x); got != tt.want {
			t.Errorf("%v.Classify(%#x) = %v, want %v", tt.f, tt.x, got, tt.want)
		}
	}
}

func identity(in, out []uint32) error {
	copy(out, in)
	return nil
}

func self(x uint32) uint32 { return x }

func TestSweepCountsWholeDomain(t *testing.T) {
	tally, err := bitsweep.Sweep(bitsweep.Spec{In: bitsweep.Float16, Batch: 1000, Eval: identity, Want: self})
	if err != nil {
		t.Fatal(err)
	}
	if err := tally.Err(); err != nil {
		t.Fatal(err)
	}
	// Each sign of binary16 has one zero, 1023 subnormals, 30 exponents of
	// 1024 normals, one infinity and 1023 NaNs: 32768 patterns.
	want := [bitsweep.NumClass]uint64{1, 1, 1023, 1023, 30720, 30720, 1, 1, 1023, 1023}
	if tally.Compared != want {
		t.Fatalf("Compared = %v, want %v", tally.Compared, want)
	}
	if tally.Total() != 1<<16 {
		t.Fatalf("Total = %d, want %d", tally.Total(), 1<<16)
	}
}

func TestSweepStride(t *testing.T) {
	var calls, inputs int
	s := bitsweep.Spec{
		In:     bitsweep.Float32,
		Stride: 1 << 16,
		Batch:  10000,
		Eval: func(in, out []uint32) error {
			calls++
			inputs += len(in)
			for i, x := range in {
				if x%(1<<16) != 0 {
					t.Fatalf("input %#x is off the stride", x)
				}
				out[i] = x
			}
			return nil
		},
		Want: self,
	}
	tally, err := bitsweep.Sweep(s)
	if err != nil {
		t.Fatal(err)
	}
	if s.Size() != 1<<16 || tally.Total() != 1<<16 || inputs != 1<<16 || calls != 7 {
		t.Fatalf("Size %d, Total %d, inputs %d, calls %d; want 65536, 65536, 65536, 7", s.Size(), tally.Total(), inputs, calls)
	}
	if tally.Compared[bitsweep.PosInf] != 1 || tally.Compared[bitsweep.NegNaN] != 127 {
		t.Fatalf("+inf %d, -nan %d; want 1, 127", tally.Compared[bitsweep.PosInf], tally.Compared[bitsweep.NegNaN])
	}
}

func TestSweepFindsMismatches(t *testing.T) {
	// The function under test gets every negative subnormal wrong.
	eval := func(in, out []uint32) error {
		for i, x := range in {
			out[i] = x
			if bitsweep.BFloat16.Classify(x) == bitsweep.NegSubnormal {
				out[i] = 0x8000
			}
		}
		return nil
	}
	tally, err := bitsweep.Sweep(bitsweep.Spec{In: bitsweep.BFloat16, Eval: eval, Want: self})
	if err != nil {
		t.Fatal(err)
	}
	for c := range bitsweep.NumClass {
		want := uint64(0)
		if c == bitsweep.NegSubnormal {
			want = 127
		}
		if tally.Mismatched[c] != want {
			t.Errorf("Mismatched[%v] = %d, want %d", c, tally.Mismatched[c], want)
		}
	}
	err = tally.Err()
	if err == nil || !strings.Contains(err.Error(), "127 of 65536 bfloat16 inputs mismatched: -subnormal 127/127 [in 0x8001 got 0x8000 want 0x8001]") {
		t.Fatalf("Err = %v", err)
	}
	if len(tally.Examples[bitsweep.NegSubnormal]) != bitsweep.MaxExamples {
		t.Fatalf("kept %d examples, want %d", len(tally.Examples[bitsweep.NegSubnormal]), bitsweep.MaxExamples)
	}
}

func TestSweepErrors(t *testing.T) {
	boom := errors.New("boom")
	_, err := bitsweep.Sweep(bitsweep.Spec{In: bitsweep.Float16, Eval: func(in, out []uint32) error { return boom }, Want: self})
	if !errors.Is(err, boom) {
		t.Fatalf("Sweep error = %v, want boom", err)
	}
	if _, err := bitsweep.Sweep(bitsweep.Spec{In: bitsweep.Float16, Want: self}); err == nil {
		t.Fatal("Sweep accepted a spec without Eval")
	}
}

func TestULP(t *testing.T) {
	bf1 := bitsweep.ULP(bitsweep.BFloat16, 1)
	f2 := bitsweep.ULP(bitsweep.Float32, 2)
	for _, tt := range []struct {
		name      string
		equal     func(got, want uint32) bool
		got, want uint32
		ok        bool
	}{
		{"same", bf1, 0x3f80, 0x3f80, true},
		{"one up", bf1, 0x3f81, 0x3f80, true},
		{"two up", bf1, 0x3f82, 0x3f80, false},
		{"one down across exponent", bf1, 0x3f7f, 0x3f80, true},
		{"zeros", bf1, 0x8000, 0x0000, true},
		{"across zero", f2, 0x80000001, 0x00000001, true},
		{"across zero too far", bf1, 0x8001, 0x0001, false},
		{"nan payloads", bf1, 0x7fc0, 0xffc1, true},
		{"nan for inf", bf1, 0x7fc0, 0x7f80, false},
		{"inf for max", bf1, 0x7f80, 0x7f7f, true},
		{"opposite infinities", f2, 0xff800000, 0x7f800000, false},
	} {
		if got := tt.equal(tt.got, tt.want); got != tt.ok {
			t.Errorf("%s: equal(%#x, %#x) = %v, want %v", tt.name, tt.got, tt.want, got, tt.ok)
		}
	}
}

func TestControl(t *testing.T) {
	at := []uint32{0, 0x8000, 0x0001, 0x8001, 0x3c00, 0xbc00, 0x7c00, 0xfc00, 0x7e00, 0xfe00}
	s := bitsweep.Spec{In: bitsweep.Float16, Eval: identity, Want: self, Equal: bitsweep.ULP(bitsweep.Float16, 4)}
	if err := bitsweep.Control(s, at); err != nil {
		t.Fatal(err)
	}

	lenient := s
	lenient.Equal = func(got, want uint32) bool { return true }
	if err := bitsweep.Control(lenient, at); err == nil {
		t.Fatal("Control passed an equality that accepts everything")
	}

	wrong := s
	wrong.Want = func(x uint32) uint32 { return x ^ 0x8000 }
	if err := bitsweep.Control(wrong, at[2:]); err == nil {
		t.Fatal("Control passed a reference the function disagrees with")
	}

	if err := bitsweep.Control(s, nil); err == nil {
		t.Fatal("Control passed with no inputs")
	}
}

func TestSweepUnwrittenResults(t *testing.T) {
	// The function under test writes nothing for odd inputs. Whatever the
	// slot held before must not pass for them: neither the previous batch's
	// result for an identity, nor a zero for a function that returns zero.
	evenOnly := func(f func(uint32) uint32) func(in, out []uint32) error {
		return func(in, out []uint32) error {
			for i, x := range in {
				if x%2 == 0 {
					out[i] = f(x)
				}
			}
			return nil
		}
	}
	zero := func(uint32) uint32 { return 0 }
	for _, tt := range []struct {
		name string
		f    func(uint32) uint32
	}{
		{"identity", self},
		{"zero", zero},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := bitsweep.Spec{In: bitsweep.Float16, Batch: 100, Eval: evenOnly(tt.f), Want: tt.f}
			tally, err := bitsweep.Sweep(s)
			if err != nil {
				t.Fatal(err)
			}
			if got := tally.Mismatches(); got != 1<<15 {
				t.Fatalf("Mismatches = %d, want %d", got, 1<<15)
			}
			if err := bitsweep.Control(s, []uint32{1}); err == nil {
				t.Fatal("Control passed an input Eval did not write")
			}
		})
	}
}

func TestSweepUnknownFormat(t *testing.T) {
	_, err := bitsweep.Sweep(bitsweep.Spec{In: bitsweep.Format(7), Eval: identity, Want: self})
	if err == nil || !strings.Contains(err.Error(), "unknown input format") {
		t.Fatalf("Sweep error = %v, want unknown input format", err)
	}
	if b := bitsweep.Format(7).Bits(); b != 0 {
		t.Fatalf("Format(7).Bits() = %d, want 0", b)
	}
}

func TestSpecSize(t *testing.T) {
	for _, tt := range []struct {
		in     bitsweep.Format
		stride uint32
		want   uint64
	}{
		{bitsweep.Float16, 0, 1 << 16},
		{bitsweep.Float16, 1, 1 << 16},
		{bitsweep.Float16, 3, 21846}, // 0, 3, ..., 65535
		{bitsweep.BFloat16, 1 << 16, 1},
		{bitsweep.Float32, 0, 1 << 32},
		{bitsweep.Float32, 7, 613566757}, // ceil(2^32 / 7)
	} {
		if got := (bitsweep.Spec{In: tt.in, Stride: tt.stride}).Size(); got != tt.want {
			t.Errorf("%v stride %d: Size = %d, want %d", tt.in, tt.stride, got, tt.want)
		}
	}
}
