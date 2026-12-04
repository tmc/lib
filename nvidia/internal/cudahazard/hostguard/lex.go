package hostguard

import (
	"fmt"
	"strings"
)

// A token is one C++ token. String and character literals are kept as a
// single token of kind tokString, so their contents never match a name.
type token struct {
	kind tokKind
	text string
	line int
}

type tokKind uint8

const (
	tokIdent tokKind = iota + 1
	tokNumber
	tokString
	tokPunct
)

// puncts lists multi-character punctuators, longest first.
var puncts = []string{
	"<<=", ">>=", "...", "->*",
	"::", "->", "<=", ">=", "==", "!=", "&&", "||", "<<", ">>",
	"++", "--", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
}

// lex splits C++ source into tokens. It drops comments and preprocessor
// lines, including their backslash continuations.
func lex(src string) ([]token, error) {
	var toks []token
	line := 1
	bol := true // only whitespace since the last newline
	for i := 0; i < len(src); {
		c := src[i]
		switch {
		case c == '\n':
			line++
			bol = true
			i++
			continue
		case c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v':
			i++
			continue
		case c == '#' && bol:
			for i < len(src) && src[i] != '\n' {
				if src[i] == '\\' && i+1 < len(src) && src[i+1] == '\n' {
					line++
					i++
				}
				i++
			}
			continue
		}
		bol = false
		start, startLine := i, line
		switch {
		case strings.HasPrefix(src[i:], "//"):
			for i < len(src) && src[i] != '\n' {
				i++
			}
			continue
		case strings.HasPrefix(src[i:], "/*"):
			end := strings.Index(src[i+2:], "*/")
			if end < 0 {
				return nil, fmt.Errorf("line %d: unterminated comment", line)
			}
			line += strings.Count(src[i:i+2+end+2], "\n")
			i += 2 + end + 2
			continue
		case c == 'R' && strings.HasPrefix(src[i:], `R"`):
			open := strings.IndexByte(src[i+2:], '(')
			if open < 0 {
				return nil, fmt.Errorf("line %d: bad raw string", line)
			}
			delim := ")" + src[i+2:i+2+open] + `"`
			end := strings.Index(src[i+2+open:], delim)
			if end < 0 {
				return nil, fmt.Errorf("line %d: unterminated raw string", line)
			}
			i += 2 + open + end + len(delim)
			line += strings.Count(src[start:i], "\n")
			toks = append(toks, token{tokString, src[start:i], startLine})
			continue
		case c == '"' || c == '\'':
			i++
			for i < len(src) && src[i] != c {
				if src[i] == '\\' {
					i++
				}
				if i < len(src) && src[i] == '\n' {
					return nil, fmt.Errorf("line %d: newline in literal", line)
				}
				i++
			}
			if i >= len(src) {
				return nil, fmt.Errorf("line %d: unterminated literal", startLine)
			}
			i++
			toks = append(toks, token{tokString, src[start:i], startLine})
			continue
		case isIdentStart(c):
			for i < len(src) && isIdentByte(src[i]) {
				i++
			}
			toks = append(toks, token{tokIdent, src[start:i], startLine})
			continue
		case c >= '0' && c <= '9' || c == '.' && i+1 < len(src) && src[i+1] >= '0' && src[i+1] <= '9':
			for i < len(src) {
				b := src[i]
				if isIdentByte(b) || b == '.' || b == '\'' {
					i++
					continue
				}
				if (b == '+' || b == '-') && strings.ContainsRune("eEpP", rune(src[i-1])) {
					i++
					continue
				}
				break
			}
			toks = append(toks, token{tokNumber, src[start:i], startLine})
			continue
		}
		p := string(c)
		for _, q := range puncts {
			if strings.HasPrefix(src[i:], q) {
				p = q
				break
			}
		}
		i += len(p)
		toks = append(toks, token{tokPunct, p, startLine})
	}
	return toks, nil
}

func isIdentStart(c byte) bool {
	return c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
}

func isIdentByte(c byte) bool {
	return isIdentStart(c) || c >= '0' && c <= '9'
}

// match returns the index of the token that closes the bracket at
// toks[i], or -1.
func match(toks []token, i int) int {
	open := toks[i].text
	var close string
	switch open {
	case "(":
		close = ")"
	case "[":
		close = "]"
	case "{":
		close = "}"
	default:
		return -1
	}
	depth := 0
	for j := i; j < len(toks); j++ {
		if toks[j].kind != tokPunct {
			continue
		}
		switch toks[j].text {
		case open:
			depth++
		case close:
			depth--
			if depth == 0 {
				return j
			}
		}
	}
	return -1
}

// split splits toks at each top-level occurrence of sep, outside
// parentheses, brackets and braces.
func split(toks []token, sep string) [][]token {
	var parts [][]token
	depth, last := 0, 0
	for j, t := range toks {
		if t.kind != tokPunct {
			continue
		}
		switch t.text {
		case "(", "[", "{":
			depth++
		case ")", "]", "}":
			depth--
		case sep:
			if depth == 0 {
				parts = append(parts, toks[last:j])
				last = j + 1
			}
		}
	}
	return append(parts, toks[last:])
}

// text joins toks without spaces, except between two words.
func text(toks []token) string {
	var b strings.Builder
	for j, t := range toks {
		if j > 0 && t.kind != tokPunct && toks[j-1].kind != tokPunct {
			b.WriteByte(' ')
		}
		b.WriteString(t.text)
	}
	return b.String()
}
