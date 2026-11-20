package errboundcuda

import (
	"encoding/binary"
	"fmt"
	"math"
	"strconv"
)

// A Launch describes how to run one CUDA kernel on a graph's inputs:
// its source, entry point, launch shape and argument list.
type Launch struct {
	Source string // CUDA C++ source
	Entry  string // extern "C" __global__ function name

	Grid, Block [3]int // launch shape; zero dimensions count as 1
	Shared      int    // dynamic shared memory bytes

	Args []Arg
}

// An Arg is one kernel argument.
type Arg struct {
	kind  argKind
	index int
	i     int32
	f     float32
}

type argKind int

const (
	argInput argKind = iota
	argInputBF16
	argOutput
	argOutputBF16
	argInt
	argFloat
	argNull
)

// Input passes graph input i as a float32 buffer.
func Input(i int) Arg { return Arg{kind: argInput, index: i} }

// InputBF16 passes graph input i as a buffer of bfloat16 bit patterns
// (unsigned short). The input's values must be representable in bfloat16.
func InputBF16(i int) Arg { return Arg{kind: argInputBF16, index: i} }

// Output passes graph output i as a float32 buffer.
func Output(i int) Arg { return Arg{kind: argOutput, index: i} }

// OutputBF16 passes graph output i as a buffer of bfloat16 bit patterns
// (unsigned short), for a kernel declared to write bfloat16.
func OutputBF16(i int) Arg { return Arg{kind: argOutputBF16, index: i} }

// Int passes an int scalar.
func Int(v int) Arg { return Arg{kind: argInt, i: int32(v)} }

// Float passes a float scalar.
func Float(v float32) Arg { return Arg{kind: argFloat, f: v} }

// Null passes a null pointer, for an optional buffer argument.
func Null() Arg { return Arg{kind: argNull} }

func dim(d [3]int) [3]int {
	for i := range d {
		if d[i] <= 0 {
			d[i] = 1
		}
	}
	return d
}

func (l *Launch) check(nin, nout int) error {
	if l.Entry == "" {
		return fmt.Errorf("launch: no entry point")
	}
	for _, a := range l.Args {
		switch a.kind {
		case argInput, argInputBF16:
			if a.index < 0 || a.index >= nin {
				return fmt.Errorf("launch %s: input %d out of range", l.Entry, a.index)
			}
		case argOutput, argOutputBF16:
			if a.index < 0 || a.index >= nout {
				return fmt.Errorf("launch %s: output %d out of range", l.Entry, a.index)
			}
		}
	}
	return nil
}

func encodeF32(xs []float64) []byte {
	b := make([]byte, 4*len(xs))
	for i, x := range xs {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(float32(x)))
	}
	return b
}

func decodeF32(xs []float64, b []byte) error {
	if len(b) < 4*len(xs) {
		return fmt.Errorf("output has %d bytes, want %d", len(b), 4*len(xs))
	}
	for i := range xs {
		xs[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:])))
	}
	return nil
}

// bf16 returns the bfloat16 bits of x, which must be representable.
func bf16(x float64) (uint16, error) {
	b := math.Float32bits(float32(x))
	if b&0xffff != 0 {
		return 0, fmt.Errorf("%v is not a bfloat16 value", x)
	}
	return uint16(b >> 16), nil
}

// bf16Fill returns the bfloat16 bits of x rounded to nearest even, for
// the initial contents of an output buffer.
func bf16Fill(x float64) uint16 {
	if math.IsNaN(x) {
		return 0x7fc0
	}
	b := math.Float32bits(float32(x))
	return uint16((b + 0x7fff + (b>>16)&1) >> 16)
}

func decodeBF16(xs []float64, b []byte) error {
	if len(b) < 2*len(xs) {
		return fmt.Errorf("output has %d bytes, want %d", len(b), 2*len(xs))
	}
	for i := range xs {
		xs[i] = float64(math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[2*i:])) << 16))
	}
	return nil
}

func encodeBF16Fill(xs []float64) []byte {
	b := make([]byte, 2*len(xs))
	for i, x := range xs {
		binary.LittleEndian.PutUint16(b[2*i:], bf16Fill(x))
	}
	return b
}

func encodeBF16(xs []float64) ([]byte, error) {
	b := make([]byte, 2*len(xs))
	for i, x := range xs {
		h, err := bf16(x)
		if err != nil {
			return nil, err
		}
		binary.LittleEndian.PutUint16(b[2*i:], h)
	}
	return b, nil
}

// floatLiteral returns an exact C++ hexadecimal literal for f.
func floatLiteral(f float32) string {
	return strconv.FormatFloat(float64(f), 'x', -1, 32) + "f"
}
