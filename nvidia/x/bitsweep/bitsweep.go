package bitsweep

import (
	"errors"
	"fmt"
	"strings"
)

// A Format is a binary floating-point format, which fixes the width of its
// bit patterns and how they are classified.
type Format int

const (
	Float32  Format = iota // IEEE binary32
	Float16                // IEEE binary16
	BFloat16               // bfloat16: binary32's top 16 bits
)

// layout returns f's sign bit, exponent mask, and mantissa mask.
func (f Format) layout() (sign, exp, man uint32) {
	switch f {
	case Float16:
		return 1 << 15, 0x7c00, 0x03ff
	case BFloat16:
		return 1 << 15, 0x7f80, 0x007f
	}
	return 1 << 31, 0x7f800000, 0x007fffff
}

// Bits returns the width of f's bit patterns, or 0 for an unknown format.
func (f Format) Bits() int {
	switch f {
	case Float32:
		return 32
	case Float16, BFloat16:
		return 16
	}
	return 0
}

func (f Format) String() string {
	switch f {
	case Float32:
		return "float32"
	case Float16:
		return "float16"
	case BFloat16:
		return "bfloat16"
	}
	return fmt.Sprintf("Format(%d)", int(f))
}

// A Class is the sign and IEEE class of a bit pattern. Even classes are
// positive and the odd class after each is its negative.
type Class int

const (
	PosZero Class = iota
	NegZero
	PosSubnormal
	NegSubnormal
	PosNormal
	NegNormal
	PosInf
	NegInf
	PosNaN
	NegNaN
	NumClass
)

var classNames = [NumClass]string{"+0", "-0", "+subnormal", "-subnormal", "+normal", "-normal", "+inf", "-inf", "+nan", "-nan"}

func (c Class) String() string {
	if c < 0 || c >= NumClass {
		return fmt.Sprintf("Class(%d)", int(c))
	}
	return classNames[c]
}

// Classify returns the class of the pattern x in format f.
func (f Format) Classify(x uint32) Class {
	sign, exp, man := f.layout()
	var c Class
	switch e, m := x&exp, x&man; {
	case e == exp && m != 0:
		c = PosNaN
	case e == exp:
		c = PosInf
	case e == 0 && m == 0:
		c = PosZero
	case e == 0:
		c = PosSubnormal
	default:
		c = PosNormal
	}
	if x&sign != 0 {
		c++
	}
	return c
}

// Bitwise reports whether got and want are the same pattern.
func Bitwise(got, want uint32) bool { return got == want }

// ULP returns an equality that accepts patterns of format f within n units
// in the last place of each other, counting across zero, and any NaN for a
// NaN. Patterns of different signs that are not both zeros are more than n
// apart unless n spans the gap through zero.
func ULP(f Format, n uint32) func(got, want uint32) bool {
	return func(got, want uint32) bool {
		gc, wc := f.Classify(got), f.Classify(want)
		gn, wn := gc == PosNaN || gc == NegNaN, wc == PosNaN || wc == NegNaN
		if gn || wn {
			return gn && wn
		}
		d := f.ordered(got) - f.ordered(want)
		if d < 0 {
			d = -d
		}
		return d <= int64(n)
	}
}

// ordered maps a non-NaN pattern to an integer that orders as its value
// does, with both zeros at 0.
func (f Format) ordered(x uint32) int64 {
	sign, _, _ := f.layout()
	mag := int64(x &^ sign)
	if x&sign != 0 {
		return -mag
	}
	return mag
}

// A Spec describes one sweep.
type Spec struct {
	// In is the input format; the domain is its bit patterns.
	In Format

	// Stride selects patterns 0, Stride, 2*Stride, ... below 2^In.Bits().
	// Zero or one sweeps every pattern.
	Stride uint32

	// Batch is how many inputs Eval receives at a time; zero means 1<<16.
	Batch int

	// Eval runs the function under test on in, writing one result
	// pattern per input to out, which has the same length.
	Eval func(in, out []uint32) error

	// Want returns the reference result for input x.
	Want func(x uint32) uint32

	// Equal reports whether got matches want; nil means Bitwise.
	Equal func(got, want uint32) bool
}

// A Mismatch is one input whose result differed from the reference.
type Mismatch struct {
	In, Got, Want uint32
}

// MaxExamples is how many mismatches a Tally keeps for each class.
const MaxExamples = 4

// A Tally counts a sweep's compared inputs and mismatches by the class of
// the input.
type Tally struct {
	In         Format
	Compared   [NumClass]uint64
	Mismatched [NumClass]uint64
	Examples   [NumClass][]Mismatch
}

// Total returns the number of inputs compared.
func (t *Tally) Total() uint64 {
	var n uint64
	for _, c := range t.Compared {
		n += c
	}
	return n
}

// Mismatches returns the number of inputs whose result differed.
func (t *Tally) Mismatches() uint64 {
	var n uint64
	for _, c := range t.Mismatched {
		n += c
	}
	return n
}

// Err returns nil if no input mismatched, and otherwise an error that names
// the mismatch counts by class with their first examples.
func (t *Tally) Err() error {
	if t.Mismatches() == 0 {
		return nil
	}
	var b strings.Builder
	fmt.Fprintf(&b, "bitsweep: %d of %d %s inputs mismatched:", t.Mismatches(), t.Total(), t.In)
	for c := range NumClass {
		if t.Mismatched[c] == 0 {
			continue
		}
		fmt.Fprintf(&b, " %s %d/%d", c, t.Mismatched[c], t.Compared[c])
		for _, m := range t.Examples[c] {
			fmt.Fprintf(&b, " [in %#x got %#x want %#x]", m.In, m.Got, m.Want)
		}
		b.WriteString(";")
	}
	return errors.New(strings.TrimSuffix(b.String(), ";"))
}

// String returns one line per class with its compared and mismatch counts.
func (t *Tally) String() string {
	var b strings.Builder
	for c := range NumClass {
		fmt.Fprintf(&b, "%-11s %12d compared %12d mismatched\n", c, t.Compared[c], t.Mismatched[c])
	}
	fmt.Fprintf(&b, "%-11s %12d compared %12d mismatched\n", "total", t.Total(), t.Mismatches())
	return b.String()
}

// Size returns the number of inputs s sweeps.
func (s Spec) Size() uint64 {
	stride := uint64(max(s.Stride, 1))
	return (uint64(1)<<s.In.Bits() + stride - 1) / stride
}

// Sweep runs s and returns its tally. The error is non-nil only if s is
// malformed, Eval fails, or the tally did not compare exactly s.Size()
// inputs; mismatches are reported by the tally's Err. Before each call to
// Eval, Sweep fills out with patterns that mismatch the reference, so a
// result Eval does not write counts as a mismatch.
func Sweep(s Spec) (*Tally, error) {
	if s.Eval == nil || s.Want == nil {
		return nil, errors.New("bitsweep: spec needs Eval and Want")
	}
	if s.In.Bits() == 0 {
		return nil, fmt.Errorf("bitsweep: unknown input format %v", s.In)
	}
	equal := s.Equal
	if equal == nil {
		equal = Bitwise
	}
	stride := uint64(max(s.Stride, 1))
	batch := s.Batch
	if batch <= 0 {
		batch = 1 << 16
	}
	size := s.Size()
	in, out, want := make([]uint32, batch), make([]uint32, batch), make([]uint32, batch)
	t := &Tally{In: s.In}
	for i := uint64(0); i < size; i += uint64(batch) {
		n := int(min(uint64(batch), size-i))
		for j := range n {
			in[j] = uint32((i + uint64(j)) * stride)
			// Poison the result slot: a result Eval leaves unwritten is then
			// a mismatch, not a stale or zero value that may pass.
			want[j] = s.Want(in[j])
			out[j] = want[j] ^ perturb
		}
		if err := s.Eval(in[:n], out[:n]); err != nil {
			return nil, fmt.Errorf("bitsweep: eval inputs %#x..: %w", in[0], err)
		}
		for j, x := range in[:n] {
			c := s.In.Classify(x)
			t.Compared[c]++
			if w := want[j]; !equal(out[j], w) {
				t.Mismatched[c]++
				if len(t.Examples[c]) < MaxExamples {
					t.Examples[c] = append(t.Examples[c], Mismatch{x, out[j], w})
				}
			}
		}
	}
	if t.Total() != size {
		return nil, fmt.Errorf("bitsweep: compared %d inputs, want %d", t.Total(), size)
	}
	return t, nil
}

// perturb changes a result pattern of either width far beyond any ULP
// tolerance: it flips the top exponent bit of a 32-bit and of a 16-bit
// pattern, turning NaN and Inf finite and finite values large or small.
const perturb = 1<<30 | 1<<14

// Control checks that s's comparison can fail. It runs Eval on the inputs at
// and requires that each matches Want and that each mismatches a reference
// perturbed in its top exponent bit. Run it with inputs from every class the
// sweep covers.
func Control(s Spec, at []uint32) error {
	if len(at) == 0 {
		return errors.New("bitsweep: control needs inputs")
	}
	equal := s.Equal
	if equal == nil {
		equal = Bitwise
	}
	want, out := make([]uint32, len(at)), make([]uint32, len(at))
	for i, x := range at {
		want[i] = s.Want(x)
		out[i] = want[i] ^ perturb
	}
	if err := s.Eval(at, out); err != nil {
		return fmt.Errorf("bitsweep: control eval: %w", err)
	}
	for i, x := range at {
		w := want[i]
		if !equal(out[i], w) {
			return fmt.Errorf("bitsweep: control input %#x: got %#x, want %#x", x, out[i], w)
		}
		if equal(out[i], w^perturb) {
			return fmt.Errorf("bitsweep: control input %#x: result %#x also matches perturbed reference %#x", x, out[i], w^perturb)
		}
	}
	return nil
}
