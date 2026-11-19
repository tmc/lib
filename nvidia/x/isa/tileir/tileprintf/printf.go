// Package tileprintf formats what the Tile IR operation print_tko prints:
// a C printf format whose expressions each print a tile of integers or
// floats.
//
// A device prints the format once, and each expression prints its whole
// tile as a list: the elements, each by the expression's conversion,
// separated by a comma and a space inside square brackets, as in
// "[1, 2, 3]" for %d of a tile of three elements, and nested for a tile of
// more than one dimension: "[[1, 2], [3, 4]]" for two rows of two. That is
// what a device was observed to print for tiles of one, two and three
// dimensions, through the CUDA driver (API version 13050, CUDA 13.5) on an
// sm_121 GPU, compiling Tile IR 13.4, and through CUBINs that tileiras 13.4
// and 13.5 assembled from it. A tile of rank zero is printed without
// brackets.
//
// It is the reference for the CPU implementation of a print and for the
// Tile IR interpreter, which share it so that they cannot disagree. It
// has the part of printf that applies to the elements: the flags "-+ #0",
// a width, a precision, and the conversions d, i, u, o, x, X, c, e, E, f,
// F, g and G. A length modifier is read and ignored, because an element
// has the width of its own type. The width applies to each element. A
// conversion that does not fit its element is an error, where a device's
// output is undefined.
//
// The import path of this package is provisional: the package may move.
package tileprintf

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// An Arg is one element to format: an integer of some width, or a float.
// Tile IR integers have no sign, so an Int holds the bits of the element,
// sign-extended from its width.
type Arg struct {
	float bool
	bits  uint
	i     int64
	f     float64
}

// Int returns the integer element whose low bits bits hold the two's
// complement encoding of v: 1, 8, 16, 32 or 64.
func Int(v int64, bits uint) Arg { return Arg{i: v, bits: bits} }

// Float returns the floating-point element v. An element of 32 bits or
// fewer is passed as the float64 that holds it, as C's varargs do.
func Float(v float64) Arg { return Arg{float: true, f: v} }

func wrap(v int64, bits uint) int64 {
	if bits == 0 || bits >= 64 {
		return v
	}
	shift := 64 - bits
	return v << shift >> shift
}

func unsigned(v int64, bits uint) uint64 {
	if bits == 0 || bits >= 64 {
		return uint64(v)
	}
	return uint64(v) & (1<<bits - 1)
}

// Expressions returns the number of format expressions in format: each
// starts with a % that is not the second of a %% pair, and ends at the
// first character of "diuoxXeEfFgGaAcsSpn%" after it. A "%%" is an
// escaped percent sign, not an expression. It is the count that the
// vendor verifier of print_tko requires to equal the number of arguments
// (CudaTile.cpp:5880-5913). It returns an error for an expression that is
// not ended.
func Expressions(format string) (int, error) {
	n := 0
	for i := 0; i < len(format); i++ {
		if format[i] != '%' {
			continue
		}
		end := strings.IndexAny(format[i+1:], "diuoxXeEfFgGaAcsSpn%")
		if end < 0 {
			return 0, fmt.Errorf("unterminated format expression at byte %d of %q", i, format)
		}
		if end == 0 && format[i+1] == '%' {
			i++ // the escaped percent sign
			continue
		}
		n++
	}
	return n, nil
}

// A Tile is a tile to print: its shape, empty for a scalar, and its
// elements in row-major order.
type Tile struct {
	Shape []int64
	Elems []Arg
}

// Sprintf formats tiles by the C printf format, one tile for each
// expression. An integer given to a float conversion, or a float to an
// integer one, is an error, as are a format with other than one
// expression for each tile, a tile with other than as many elements as
// its shape has, and a conversion that is not one of those in the package
// comment.
func Sprintf(format string, tiles ...Tile) (string, error) {
	var out strings.Builder
	next := 0
	for i := 0; i < len(format); i++ {
		if format[i] != '%' {
			out.WriteByte(format[i])
			continue
		}
		j := i + 1
		for j < len(format) && strings.IndexByte("-+ #0", format[j]) >= 0 {
			j++
		}
		flags := format[i+1 : j]
		start := j
		for j < len(format) && format[j] >= '0' && format[j] <= '9' {
			j++
		}
		width := format[start:j]
		precision, hasPrecision := "", false
		if j < len(format) && format[j] == '.' {
			hasPrecision = true
			start = j + 1
			for j = start; j < len(format) && format[j] >= '0' && format[j] <= '9'; j++ {
			}
			precision = format[start:j]
		}
		for j < len(format) && strings.IndexByte("hlLzjt", format[j]) >= 0 {
			j++
		}
		if j >= len(format) {
			return "", fmt.Errorf("unterminated format expression")
		}
		verb := format[j]
		escaped := j == i+1 && verb == '%'
		i = j
		if escaped {
			out.WriteByte('%')
			continue
		}
		if next >= len(tiles) {
			return "", fmt.Errorf("more format expressions than arguments")
		}
		t := tiles[next]
		next++
		s, err := formatTile(t, flags, width, precision, hasPrecision, verb)
		if err != nil {
			return "", err
		}
		out.WriteString(s)
	}
	if next != len(tiles) {
		return "", fmt.Errorf("%d format expressions for %d arguments", next, len(tiles))
	}
	return out.String(), nil
}

// formatTile formats the tile t by one conversion: its elements as a
// list, nested by dimension.
func formatTile(t Tile, flags, width, precision string, hasPrecision bool, verb byte) (string, error) {
	n := 1
	for _, d := range t.Shape {
		n *= int(d)
	}
	if n != len(t.Elems) {
		return "", fmt.Errorf("a tile of shape %v has %d elements", t.Shape, len(t.Elems))
	}
	var out strings.Builder
	var walk func(dim, off int) error
	walk = func(dim, off int) error {
		if dim == len(t.Shape) {
			s, err := formatArg(t.Elems[off], flags, width, precision, hasPrecision, verb)
			out.WriteString(s)
			return err
		}
		stride := 1
		for _, d := range t.Shape[dim+1:] {
			stride *= int(d)
		}
		out.WriteByte('[')
		for i := range int(t.Shape[dim]) {
			if i > 0 {
				out.WriteString(", ")
			}
			if err := walk(dim+1, off+i*stride); err != nil {
				return err
			}
		}
		out.WriteByte(']')
		return nil
	}
	err := walk(0, 0)
	return out.String(), err
}

// formatArg formats one element by one conversion.
func formatArg(a Arg, flags, width, precision string, hasPrecision bool, verb byte) (string, error) {
	goFlags := strings.ReplaceAll(flags, "'", "")
	spec := "%" + goFlags + width
	if hasPrecision {
		if precision == "" {
			precision = "0"
		}
		spec += "." + precision
	}
	switch verb {
	case 'd', 'i', 'u', 'o', 'x', 'X', 'c':
		if a.float {
			return "", fmt.Errorf("%%%c is given a float", verb)
		}
		bits := a.bits
		switch verb {
		case 'd', 'i':
			return fmt.Sprintf(spec+"d", wrap(a.i, bits)), nil
		case 'c':
			return fmt.Sprintf("%"+strings.ReplaceAll(goFlags, "0", "")+width+"c", rune(byte(a.i))), nil
		case 'u':
			return fmt.Sprintf(spec+"d", unsigned(a.i, bits)), nil
		}
		return fmt.Sprintf(spec+string(verb), unsigned(a.i, bits)), nil
	case 'e', 'E', 'f', 'F', 'g', 'G':
		if !a.float {
			return "", fmt.Errorf("%%%c is given an integer", verb)
		}
		if math.IsNaN(a.f) || math.IsInf(a.f, 0) {
			s := "nan"
			switch {
			case math.IsInf(a.f, 1):
				s = "inf"
				if strings.Contains(flags, "+") {
					s = "+inf"
				}
			case math.IsInf(a.f, -1):
				s = "-inf"
			}
			if verb == 'E' || verb == 'F' || verb == 'G' {
				s = strings.ToUpper(s)
			}
			w, _ := strconv.Atoi(width)
			for len(s) < w && !strings.Contains(flags, "-") {
				s = " " + s
			}
			for len(s) < w {
				s += " "
			}
			return s, nil
		}
		if !hasPrecision {
			spec += ".6" // C's default; Go's %g would print the shortest digits
		}
		if verb == 'F' {
			verb = 'f'
		}
		return fmt.Sprintf(spec+string(verb), a.f), nil
	}
	return "", fmt.Errorf("conversion %%%c is not interpreted", verb)
}
