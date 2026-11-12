package cudahostemu

import (
	"regexp"
	"strings"
)

var (
	// externSharedRE matches, at its start, "extern __shared__ T name[];"
	// with any further bounds after the empty one. Group 1 is the element
	// type with its alignment specifiers, 2 the name, 3 the further bounds.
	externSharedRE = regexp.MustCompile(`^extern\s+__shared__\s+([^;\[\]{}]+?)\s*\b([A-Za-z_]\w*)\s*\[\s*\]((?:\s*\[[^\]]*\])*)\s*;`)
	alignRE        = regexp.MustCompile(`(?:__align__|alignas)\s*\([^)]*\)`)
	// transparentRE matches the text before a brace that opens a namespace
	// or a linkage specification, not a body.
	transparentRE = regexp.MustCompile(`(?:^|[\s;{}])(?:namespace(?:\s+[\w:]+)?|extern\s+"[^"]*")\s*$`)
)

// RewriteExternShared returns CUDA source with each dynamic shared memory
// declaration,
//
//	extern __shared__ T name[];
//
// replaced by the emulator's form of it, since "extern static" is not C++.
// [Run] applies it to [Program.Source]; a caller that compiles kernel source
// against the headers itself (see [WriteHeaders]) calls it first.
//
// Every rewritten name is the start of the running block's dynamic shared
// memory, whose size in bytes is the third argument of eg_emu_launch or
// CUDAHOSTEMU_LAUNCH, so several declarations alias one region and a kernel
// carves it up by hand, as on a GPU. An alignment specifier is dropped: the
// region is always 1024-byte aligned. Inside a function the name stays an
// array in every expression, and a declaration in a macro body is taken to
// be used inside one. At namespace scope it is an object that converts to
// T*, which reinterpret_cast and template argument deduction do not accept.
//
// The rewrite is textual. It keeps line numbers, skips comments and string
// literals, and does not see a declaration assembled by macro expansion,
// which then fails to compile.
func RewriteExternShared(src string) string {
	var out strings.Builder
	var transparent []bool // one per open brace: opens a namespace or linkage specification
	depth := 0             // open braces that open anything else
	stmt := 0              // start of the text since the last brace or semicolon
	last := 0              // start of the text not yet copied to out
	for i := 0; i < len(src); {
		switch c := src[i]; {
		case strings.HasPrefix(src[i:], "//"):
			i = skipTo(src, i, "\n")
		case strings.HasPrefix(src[i:], "/*"):
			i = skipTo(src, i+2, "*/")
		case c == '"', c == '\'' && (i == 0 || !isWord(src[i-1])):
			i = skipLiteral(src, i)
		case c == '{':
			t := transparentRE.MatchString(src[stmt:i])
			transparent = append(transparent, t)
			if !t {
				depth++
			}
			i++
			stmt = i
		case c == '}':
			if n := len(transparent); n > 0 {
				if !transparent[n-1] {
					depth--
				}
				transparent = transparent[:n-1]
			}
			i++
			stmt = i
		case c == ';':
			i++
			stmt = i
		case c == 'e' && (i == 0 || !isWord(src[i-1])):
			m := externSharedRE.FindStringSubmatch(src[i:])
			if m == nil {
				i++
				continue
			}
			elem := strings.Join(strings.Fields(alignRE.ReplaceAllString(m[1], " ")), " ")
			name, dims := m[2], strings.Join(strings.Fields(m[3]), "")
			out.WriteString(src[last:i])
			if depth > 0 || inDirective(src, i) {
				out.WriteString(elem + " (&" + name + ")[]" + dims + " = eg_emu_dynamic_shared_array<" + elem + " []" + dims + ">();")
			} else {
				out.WriteString("static const eg_emu_dynamic_shared<" + elem + " " + dims + "> " + name + "{};")
			}
			out.WriteString(strings.Repeat("\n", strings.Count(m[0], "\n")))
			i += len(m[0])
			last, stmt = i, i
		default:
			i++
		}
	}
	if last == 0 {
		return src
	}
	out.WriteString(src[last:])
	return out.String()
}

// inDirective reports whether src[i] is in a preprocessor directive, such
// as the body of a #define.
func inDirective(src string, i int) bool {
	for {
		start := strings.LastIndexByte(src[:i], '\n') + 1
		if strings.HasPrefix(strings.TrimLeft(src[start:i], " \t"), "#") {
			return true
		}
		if start < 2 || src[start-2] != '\\' {
			return false
		}
		i = start - 1
	}
}

func isWord(c byte) bool {
	return c == '_' || '0' <= c && c <= '9' || 'a' <= c && c <= 'z' || 'A' <= c && c <= 'Z'
}

// skipTo returns the index just past the first end in src[i:], or len(src).
func skipTo(src string, i int, end string) int {
	j := strings.Index(src[i:], end)
	if j < 0 {
		return len(src)
	}
	return i + j + len(end)
}

// skipLiteral returns the index just past the string or character literal
// that starts at src[i]. An unterminated literal ends at its line's end.
func skipLiteral(src string, i int) int {
	quote := src[i]
	for i++; i < len(src); i++ {
		switch src[i] {
		case '\\':
			i++
		case quote:
			return i + 1
		case '\n':
			return i
		}
	}
	return len(src)
}
