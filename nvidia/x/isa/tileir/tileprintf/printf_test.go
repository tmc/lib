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

func TestSprintf(t *testing.T) {
	tests := []struct {
		format string
		args   []Arg
		want   string
		err    string
	}{
		{"hi", nil, "hi", ""},
		{"%d", []Arg{Int(-2, 32)}, "-2", ""},
		{"%d", []Arg{Int(200, 8)}, "-56", ""}, // the bits of 200 in 8 bits
		{"%u", []Arg{Int(-1, 32)}, "4294967295", ""},
		{"%u", []Arg{Int(-1, 64)}, "18446744073709551615", ""},
		{"%x %X %o", []Arg{Int(-1, 8), Int(255, 16), Int(8, 32)}, "ff FF 10", ""},
		{"%#x", []Arg{Int(255, 32)}, "0xff", ""},
		{"[%5d|%-5d|%05d|%+d|% d]", []Arg{Int(7, 32), Int(7, 32), Int(7, 32), Int(7, 32), Int(7, 32)}, "[    7|7    |00007|+7| 7]", ""},
		{"%.3d", []Arg{Int(7, 32)}, "007", ""},
		{"%lld %hhd %zu", []Arg{Int(1, 64), Int(2, 8), Int(3, 64)}, "1 2 3", ""},
		{"%c", []Arg{Int('a', 8)}, "a", ""},
		{"100%%", nil, "100%", ""},
		{"%f", []Arg{Float(1.5)}, "1.500000", ""},
		{"%.2f|%8.3f|%-8.1f|%+f", []Arg{Float(2.345), Float(-1), Float(1.25), Float(1)}, "2.35|  -1.000|1.2     |+1.000000", ""},
		{"%e %E", []Arg{Float(1234.5), Float(0.00012)}, "1.234500e+03 1.200000E-04", ""},
		{"%g %g %g %G", []Arg{Float(100000), Float(1e6), Float(0.0001), Float(1e-5)}, "100000 1e+06 0.0001 1E-05", ""},
		{"%f %f %f", []Arg{Float(math.Inf(1)), Float(math.Inf(-1)), Float(math.NaN())}, "inf -inf nan", ""},
		{"%F %G", []Arg{Float(math.Inf(1)), Float(math.NaN())}, "INF NAN", ""},
		{"%6f|%-6f|%+f", []Arg{Float(math.Inf(1)), Float(math.NaN()), Float(math.Inf(1))}, "   inf|nan   |+inf", ""},
		{"%d", []Arg{Float(1)}, "", "%d is given a float"},
		{"%f", []Arg{Int(1, 32)}, "", "%f is given an integer"},
		{"%s", []Arg{Int(1, 32)}, "", "%s is not interpreted"},
		{"%a", []Arg{Float(1)}, "", "%a is not interpreted"},
		{"%d %d", []Arg{Int(1, 32)}, "", "more format expressions than arguments"},
		{"%d", []Arg{Int(1, 32), Int(2, 32)}, "", "1 format expressions for 2 arguments"},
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
