package budget

import (
	"fmt"
	"strings"
)

// entryKey returns the key a function name is matched by: the name itself
// for an extern "C" function, and for a C++ (Itanium-mangled) one the name
// with the 64-bit integer types folded together. nvcc's host headers define
// int64_t and uint64_t as long and unsigned long (mangled l and m), while
// NVRTC defines them as long long and unsigned long long (x and y), so one
// kernel has two names. Source names (length-prefixed identifiers), template
// and substitution indexes, array bounds and literal values are copied
// unchanged; every other l becomes x and every other m becomes y.
//
// Folding can make two distinct overloads collide; checkUnit refuses a unit
// with two functions under one key.
func entryKey(name string) string {
	if !strings.HasPrefix(name, "_Z") {
		return name
	}
	b := []byte(name)
	out := make([]byte, 0, len(b))
	out = append(out, "_Z"...)
	digits := func(i int) int {
		for i < len(b) && b[i] >= '0' && b[i] <= '9' {
			i++
		}
		return i
	}
	// index copies [0-9A-Z]* and the closing _ of a substitution,
	// template parameter, array or vector bound.
	index := func(i int) int {
		for i < len(b) && (b[i] >= '0' && b[i] <= '9' || b[i] >= 'A' && b[i] <= 'Z') {
			i++
		}
		if i < len(b) && b[i] == '_' {
			i++
		}
		return i
	}
	for i := 2; i < len(b); {
		c := b[i]
		switch {
		case c >= '0' && c <= '9': // <source-name>: length, then the identifier
			j := digits(i)
			n := 0
			fmt.Sscan(string(b[i:j]), &n)
			end := min(j+n, len(b))
			out = append(out, b[i:end]...)
			i = end
		case c == 'S' && i+1 < len(b) && b[i+1] >= 'a' && b[i+1] <= 'z': // St, Sa, Ss, ...
			out = append(out, b[i:i+2]...)
			i += 2
		case c == 'S' || c == 'T' || c == 'A':
			j := index(i + 1)
			out = append(out, b[i:j]...)
			i = j
		case c == 'D' && i+1 < len(b) && b[i+1] == 'v': // vector: Dv<n>_
			j := index(i + 2)
			out = append(out, b[i:j]...)
			i = j
		case c == 'L': // literal: L<type><value>E, or L_Z<encoding>E
			j := strings.IndexByte(name[i:], 'E')
			if j < 0 {
				j = len(b) - i - 1
			}
			lit := []byte(name[i : i+j+1])
			if len(lit) > 1 {
				lit[1] = fold(lit[1])
			}
			out = append(out, lit...)
			i += j + 1
		default:
			out = append(out, fold(c))
			i++
		}
	}
	return string(out)
}

// fold maps the 64-bit integer builtin type codes, l and m, to x and y.
func fold(c byte) byte {
	switch c {
	case 'l':
		return 'x'
	case 'm':
		return 'y'
	}
	return c
}
