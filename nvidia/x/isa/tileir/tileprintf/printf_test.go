package tileprintf

import (
	"math"
	"strings"
	"testing"
)

func TestExpressions(t *testing.T) {
	tests := []struct {
		format string
		want   int
		err    bool
	}{
		{"", 0, false},
		{"hello", 0, false},
		{"%d", 1, false},
		{"a %d b %5.2f c %+08.3f", 3, false},
		{"100%% done", 0, false},
		{"%%%d", 1, false},
		{"%lld %hhu %x", 3, false},
		{"%", 0, true},
		{"%5", 0, true},
		{"%5%", 0, true}, // %5% is an expression, and the last % starts another
		{"%d%", 0, true},
	}
	for _, tt := range tests {
		got, err := Expressions(tt.format)
		if (err != nil) != tt.err || got != tt.want {
			t.Errorf("Expressions(%q) = %d, %v; want %d, error %v", tt.format, got, err, tt.want, tt.err)
		}
	}
}

// sc is the scalar tile of one element.
func sc(a Arg) Tile { return Tile{Elems: []Arg{a}} }

func TestSprintf(t *testing.T) {
	tests := []struct {
		format string
		args   []Tile
		want   string
		err    string
	}{
		{"hi", nil, "hi", ""},
		{"%d", []Tile{sc(Int(-2, 32))}, "-2", ""},
		{"%d", []Tile{sc(Int(200, 8))}, "-56", ""}, // the bits of 200 in 8 bits
		{"%u", []Tile{sc(Int(-1, 32))}, "4294967295", ""},
		{"%u", []Tile{sc(Int(-1, 64))}, "18446744073709551615", ""},
		{"%x %X %o", []Tile{sc(Int(-1, 8)), sc(Int(255, 16)), sc(Int(8, 32))}, "ff FF 10", ""},
		{"%#x", []Tile{sc(Int(255, 32))}, "0xff", ""},
		{"[%5d|%-5d|%05d|%+d|% d]", []Tile{sc(Int(7, 32)), sc(Int(7, 32)), sc(Int(7, 32)), sc(Int(7, 32)), sc(Int(7, 32))}, "[    7|7    |00007|+7| 7]", ""},
		{"%.3d", []Tile{sc(Int(7, 32))}, "007", ""},
		{"%lld %hhd %zu", []Tile{sc(Int(1, 64)), sc(Int(2, 8)), sc(Int(3, 64))}, "1 2 3", ""},
		{"%c", []Tile{sc(Int('a', 8))}, "a", ""},
		{"100%%", nil, "100%", ""},
		{"%f", []Tile{sc(Float(1.5))}, "1.500000", ""},
		{"%.2f|%8.3f|%-8.1f|%+f", []Tile{sc(Float(2.345)), sc(Float(-1)), sc(Float(1.25)), sc(Float(1))}, "2.35|  -1.000|1.2     |+1.000000", ""},
		{"%e %E", []Tile{sc(Float(1234.5)), sc(Float(0.00012))}, "1.234500e+03 1.200000E-04", ""},
		{"%g %g %g %G", []Tile{sc(Float(100000)), sc(Float(1e6)), sc(Float(0.0001)), sc(Float(1e-5))}, "100000 1e+06 0.0001 1E-05", ""},
		{"%f %f %f", []Tile{sc(Float(math.Inf(1))), sc(Float(math.Inf(-1))), sc(Float(math.NaN()))}, "inf -inf nan", ""},
		{"%F %G", []Tile{sc(Float(math.Inf(1))), sc(Float(math.NaN()))}, "INF NAN", ""},
		{"%6f|%-6f|%+f", []Tile{sc(Float(math.Inf(1))), sc(Float(math.NaN())), sc(Float(math.Inf(1)))}, "   inf|nan   |+inf", ""},
		{"%d", []Tile{sc(Float(1))}, "", "%d is given a float"},
		{"%f", []Tile{sc(Int(1, 32))}, "", "%f is given an integer"},
		{"%s", []Tile{sc(Int(1, 32))}, "", "%s is not interpreted"},
		{"%a", []Tile{sc(Float(1))}, "", "%a is not interpreted"},
		{"%d %d", []Tile{sc(Int(1, 32))}, "", "more format expressions than arguments"},
		{"%d", []Tile{sc(Int(1, 32)), sc(Int(2, 32))}, "", "1 format expressions for 2 arguments"},
		{"%", nil, "", "unterminated"},
	}
	for _, tt := range tests {
		got, err := Sprintf(tt.format, tt.args...)
		switch {
		case tt.err != "" && (err == nil || !strings.Contains(err.Error(), tt.err)):
			t.Errorf("Sprintf(%q) = %q, %v; want error %q", tt.format, got, err, tt.err)
		case tt.err == "" && (err != nil || got != tt.want):
			t.Errorf("Sprintf(%q) = %q, %v; want %q", tt.format, got, err, tt.want)
		}
	}
}

// TestSprintfTiles checks a tile that has elements: the list of them
// that a device was observed to print, nested for more dimensions. The
// cases of two and three dimensions with the elements 7i-20 are the text
// a device printed, from the kernels of cutile-go's internal/printkernels.
func TestSprintfTiles(t *testing.T) {
	ints := func(shape []int64, vs ...int64) Tile {
		tl := Tile{Shape: shape}
		for _, v := range vs {
			tl.Elems = append(tl.Elems, Int(v, 32))
		}
		return tl
	}
	tests := []struct {
		format string
		tiles  []Tile
		want   string
		err    string
	}{
		{"%d ", []Tile{ints([]int64{3}, 1, -2, 3)}, "[1, -2, 3] ", ""},
		{"%d|%x", []Tile{ints([]int64{2}, 10, 11), ints([]int64{2}, 10, 11)}, "[10, 11]|[a, b]", ""},
		{"%03d", []Tile{ints([]int64{2}, 1, 22)}, "[001, 022]", ""},
		{"%d", []Tile{ints([]int64{2, 2}, 1, 2, 3, 4)}, "[[1, 2], [3, 4]]", ""},
		{"%d", []Tile{ints([]int64{1, 2, 1}, 1, 2)}, "[[[1], [2]]]", ""},
		{"%d|%x", []Tile{ints([]int64{2, 4}, -20, -13, -6, 1, 8, 15, 22, 29), ints([]int64{2, 4}, -20, -13, -6, 1, 8, 15, 22, 29)},
			"[[-20, -13, -6, 1], [8, 15, 22, 29]]|[[ffffffec, fffffff3, fffffffa, 1], [8, f, 16, 1d]]", ""},
		{"%d", []Tile{ints([]int64{2, 2, 2}, -20, -13, -6, 1, 8, 15, 22, 29)}, "[[[-20, -13], [-6, 1]], [[8, 15], [22, 29]]]", ""},
		{"%d", []Tile{ints([]int64{4, 1}, -20, -13, -6, 1)}, "[[-20], [-13], [-6], [1]]", ""},
		{"%d", []Tile{ints(nil, 5)}, "5", ""},
		{"%f", []Tile{{Shape: []int64{2}, Elems: []Arg{Float(1.5), Float(math.Inf(-1))}}}, "[1.500000, -inf]", ""},
		{"%d", []Tile{ints([]int64{2}, 1)}, "", "a tile of shape [2] has 1 elements"},
		{"%f", []Tile{ints([]int64{2}, 1, 2)}, "", "%f is given an integer"},
	}
	for _, tt := range tests {
		got, err := Sprintf(tt.format, tt.tiles...)
		switch {
		case tt.err != "" && (err == nil || !strings.Contains(err.Error(), tt.err)):
			t.Errorf("Sprintf(%q) = %q, %v; want error %q", tt.format, got, err, tt.err)
		case tt.err == "" && (err != nil || got != tt.want):
			t.Errorf("Sprintf(%q) = %q, %v; want %q", tt.format, got, err, tt.want)
		}
	}
}
