package ptxast

import "fmt"

type tokKind uint8

const (
	tEOF tokKind = iota
	tIdent
	tNum
	tString
	tPunct
)

// A token is one lexical element of PTX source. Comments and white space
// are not tokens.
type token struct {
	kind     tokKind
	text     string
	line     int // 1-based
	off, end int // byte offsets in the source
}

// lex splits src into tokens.
//
// Identifiers take in the dots and double colons PTX uses inside one
// name: an opcode with its modifiers (ld.global.v4.f32), a special
// register with its component (%tid.x) and a qualifier (.shared::cta)
// are each one token. A lone ':' (a label) and every other punctuation
// character are tokens of their own.
func lex(src string) ([]token, error) {
	var toks []token
	line := 1
	for i := 0; i < len(src); {
		c := src[i]
		switch {
		case c == '\n':
			line++
			i++
		case c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v':
			i++
		case c == '/' && i+1 < len(src) && src[i+1] == '/':
			for i < len(src) && src[i] != '\n' {
				i++
			}
		case c == '/' && i+1 < len(src) && src[i+1] == '*':
			start := line
			j := i + 2
			for ; j+1 < len(src) && !(src[j] == '*' && src[j+1] == '/'); j++ {
				if src[j] == '\n' {
					line++
				}
			}
			if j+1 >= len(src) {
				return nil, fmt.Errorf("line %d: unterminated block comment", start)
			}
			i = j + 2
		case c == '#' && atLineStart(src, i):
			// cpp line markers (PTX ISA, "Source Format").
			for i < len(src) && src[i] != '\n' {
				i++
			}
		case c == '"':
			start, startLine := i, line
			j := i + 1
			for ; j < len(src) && src[j] != '"'; j++ {
				switch src[j] {
				case '\\':
					j++
				case '\n':
					line++
				}
			}
			if j >= len(src) {
				return nil, fmt.Errorf("line %d: unterminated string", startLine)
			}
			i = j + 1
			toks = append(toks, token{tString, src[start:i], startLine, start, i})
		case identStart(c):
			start := i
			i++
			for i < len(src) {
				if identChar(src[i]) || src[i] == '.' {
					i++
					continue
				}
				if src[i] == ':' && i+2 < len(src) && src[i+1] == ':' && identChar(src[i+2]) {
					i += 2
					continue
				}
				break
			}
			toks = append(toks, token{tIdent, src[start:i], line, start, i})
		case isDigit(c):
			start := i
			i = scanNumber(src, i)
			toks = append(toks, token{tNum, src[start:i], line, start, i})
		default:
			toks = append(toks, token{tPunct, src[i : i+1], line, i, i + 1})
			i++
		}
	}
	toks = append(toks, token{kind: tEOF, line: line, off: len(src), end: len(src)})
	return toks, nil
}

// scanNumber returns the end of the numeric literal at src[i]: an integer
// in any base with an optional U suffix, a hexadecimal float (0f, 0d), or
// a decimal float with an optional signed exponent.
func scanNumber(src string, i int) int {
	start := i
	for i < len(src) && (identChar(src[i]) || src[i] == '.') {
		i++
	}
	lit := src[start:i]
	hex := len(lit) > 1 && lit[0] == '0' && (lit[1]|0x20 == 'x' || lit[1]|0x20 == 'f' || lit[1]|0x20 == 'd')
	if !hex && i+1 < len(src) && (src[i-1]|0x20 == 'e') && (src[i] == '+' || src[i] == '-') && isDigit(src[i+1]) {
		i++
		for i < len(src) && isDigit(src[i]) {
			i++
		}
	}
	return i
}

func atLineStart(src string, i int) bool {
	for j := i - 1; j >= 0; j-- {
		switch src[j] {
		case '\n':
			return true
		case ' ', '\t', '\r':
		default:
			return false
		}
	}
	return true
}

func identStart(c byte) bool {
	return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c == '_' || c == '$' || c == '%' || c == '.'
}

func identChar(c byte) bool {
	return identStart(c) && c != '.' || isDigit(c)
}

func isDigit(c byte) bool { return c >= '0' && c <= '9' }
