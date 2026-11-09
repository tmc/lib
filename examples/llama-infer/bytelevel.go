package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"unicode/utf8"
)

// A byteLevel is the pre-tokenizer of a Hugging Face byte-level BPE
// tokenizer.json, such as Llama 3's: an optional Split on a regular
// expression, followed by ByteLevel, which maps each byte of each piece
// to a printable rune.
type byteLevel struct {
	split          *splitter // nil for no Split
	addPrefixSpace bool
}

// gpt2Pattern is the pattern a ByteLevel pre-tokenizer splits on when
// its use_regex is true. Hugging Face tokenizers builds it in rather than
// reading it from tokenizer.json.
const gpt2Pattern = `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`

type hfPreTokenizer struct {
	Type           string            `json:"type"`
	PreTokenizers  []hfPreTokenizer  `json:"pretokenizers"`
	Pattern        map[string]string `json:"pattern"`
	Behavior       string            `json:"behavior"`
	Invert         bool              `json:"invert"`
	AddPrefixSpace bool              `json:"add_prefix_space"`
	UseRegex       bool              `json:"use_regex"`
}

// parseByteLevel returns the byte-level pre-tokenizer that the
// pre_tokenizer of a tokenizer.json describes. It returns nil and no
// error if the pre-tokenizer has no ByteLevel step.
func parseByteLevel(raw json.RawMessage) (*byteLevel, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var pt hfPreTokenizer
	if err := json.Unmarshal(raw, &pt); err != nil {
		return nil, fmt.Errorf("pre_tokenizer: %w", err)
	}
	steps := []hfPreTokenizer{pt}
	if pt.Type == "Sequence" {
		steps = pt.PreTokenizers
	}
	last := len(steps) - 1
	if last < 0 || steps[last].Type != "ByteLevel" {
		for _, s := range steps {
			if s.Type == "ByteLevel" {
				return nil, errors.New("pre_tokenizer: ByteLevel must be the last step")
			}
		}
		return nil, nil
	}
	bl := steps[last]
	b := &byteLevel{addPrefixSpace: bl.AddPrefixSpace}
	switch {
	case last == 0 && bl.UseRegex:
		sp, err := newSplitter(gpt2Pattern)
		if err != nil {
			return nil, err
		}
		b.split = sp
	case last == 0:
	case last == 1 && !bl.UseRegex:
		s := steps[0]
		if s.Type != "Split" || s.Behavior != "Isolated" || s.Invert {
			return nil, fmt.Errorf("pre_tokenizer: unsupported %s step before ByteLevel", s.Type)
		}
		pat, ok := s.Pattern["Regex"]
		if !ok {
			str, ok := s.Pattern["String"]
			if !ok {
				return nil, errors.New("pre_tokenizer: Split has no pattern")
			}
			pat = regexp.QuoteMeta(str)
		}
		sp, err := newSplitter(pat)
		if err != nil {
			return nil, err
		}
		b.split = sp
	default:
		return nil, errors.New("pre_tokenizer: unsupported sequence")
	}
	return b, nil
}

// preTokenize splits text into the pieces that BPE encodes separately
// and maps each piece's bytes to runes, as Hugging Face's
// pre_tokenize_str does. add_prefix_space applies to each piece,
// because ByteLevel runs once per piece of the Split before it.
func (b *byteLevel) preTokenize(text string) []string {
	pieces := []string{text}
	if b.split != nil {
		pieces = b.split.split(text)
	}
	for i, p := range pieces {
		if b.addPrefixSpace && !strings.HasPrefix(p, " ") {
			p = " " + p
		}
		pieces[i] = byteLevelEncode(p)
	}
	return pieces
}

// byteRunes maps each byte to the rune that represents it in a
// byte-level vocabulary: printable Latin-1 bytes map to themselves and
// the rest to U+0100 onward, in byte order (GPT-2's bytes_to_unicode).
var byteRunes, runeBytes = func() ([256]rune, map[rune]byte) {
	var enc [256]rune
	dec := make(map[rune]byte, 256)
	n := rune(0)
	for b := range 256 {
		r := rune(b)
		if b < '!' || b > '~' && b < '¡' || b == '­' {
			r = 256 + n
			n++
		}
		enc[b] = r
		dec[r] = byte(b)
	}
	return enc, dec
}()

func byteLevelEncode(s string) string {
	var sb strings.Builder
	for i := 0; i < len(s); i++ {
		sb.WriteRune(byteRunes[s[i]])
	}
	return sb.String()
}

// A splitter finds the matches of a Hugging Face Split regular
// expression. Hugging Face compiles the pattern with Oniguruma; Go's
// regexp differs in two ways the splitter accounts for.
//
// First, \s and \S are Unicode White_Space in Oniguruma but ASCII in Go,
// so the splitter spells them out (see translatePattern).
//
// Second, Go has no lookahead. The one lookahead the splitter accepts is
// a top-level alternative \s+(?!\S), as in the Llama 3 and GPT-2
// patterns. It compiles that alternative as a capture of \s+ and adjusts
// the match by hand. The two are equivalent: at a position where every
// earlier alternative has failed and the capture matched, the greedy \s+
// matched the whole run of n white-space runes there, so the run is
// followed by the end of the text or by a non-space rune. Backtracking
// \s+(?!\S) over that run accepts n runes at the end of the text,
// otherwise n-1 runes (the last space is not \S), and fails for n = 1,
// whereupon the alternatives after it decide the match at that position.
// The rewritten alternative matches at every position the original
// does, so the leftmost match is found at the same position. The test
// TestByteLevelPreTokenizeHF checks this against Hugging Face on every
// string of up to four runes over an alphabet of spaces, newlines,
// letters, digits and punctuation.
type splitter struct {
	re    *regexp.Regexp // pattern with \s+(?!\S) as a capture of \s+
	ws    int            // index of that capture, or -1
	after *regexp.Regexp // anchored alternatives after it, or nil
}

const lookaheadAlt = `\s+(?!\S)`

func newSplitter(pattern string) (*splitter, error) {
	alts, err := topLevelAlternatives(pattern)
	if err != nil {
		return nil, fmt.Errorf("split pattern %q: %w", pattern, err)
	}
	sp := &splitter{ws: -1}
	var rewritten []string
	lookahead := false
	for i, alt := range alts {
		if alt == lookaheadAlt {
			if lookahead {
				return nil, fmt.Errorf("split pattern %q: repeated %s", pattern, lookaheadAlt)
			}
			lookahead = true
			rewritten = append(rewritten, `(?P<lookahead>`+whiteSpace+`+)`)
			if rest := alts[i+1:]; len(rest) > 0 {
				after, err := translatePattern(strings.Join(rest, "|"))
				if err != nil {
					return nil, fmt.Errorf("split pattern %q: %w", pattern, err)
				}
				if sp.after, err = regexp.Compile(`^(?:` + after + `)`); err != nil {
					return nil, fmt.Errorf("split pattern %q: %w", pattern, err)
				}
			}
			continue
		}
		t, err := translatePattern(alt)
		if err != nil {
			return nil, fmt.Errorf("split pattern %q: %w", pattern, err)
		}
		rewritten = append(rewritten, t)
	}
	re, err := regexp.Compile(strings.Join(rewritten, "|"))
	if err != nil {
		return nil, fmt.Errorf("split pattern %q: %w", pattern, err)
	}
	sp.re = re
	if lookahead {
		sp.ws = re.SubexpIndex("lookahead")
	}
	return sp, nil
}

// split returns the matches of the pattern in s and the text between
// them, in order, as Split with the Isolated behavior does.
func (sp *splitter) split(s string) []string {
	var pieces []string
	for s != "" {
		i, j := sp.next(s)
		if i < 0 {
			pieces = append(pieces, s)
			break
		}
		if i > 0 {
			pieces = append(pieces, s[:i])
		}
		pieces = append(pieces, s[i:j])
		s = s[j:]
	}
	return pieces
}

// next returns the bounds of the leftmost non-empty match in s, or -1, -1.
func (sp *splitter) next(s string) (int, int) {
	for off := 0; off < len(s); {
		m := sp.re.FindStringSubmatchIndex(s[off:])
		if m == nil {
			return -1, -1
		}
		i, j := off+m[0], off+m[1]
		if sp.ws >= 0 && m[2*sp.ws] >= 0 && j < len(s) {
			if _, size := utf8.DecodeLastRuneInString(s[i:j]); j-size > i {
				return i, j - size
			}
			if sp.after != nil {
				if a := sp.after.FindStringIndex(s[i:]); a != nil && a[1] > 0 {
					return i, i + a[1]
				}
			}
			j = i // no match at i
		}
		if i == j {
			_, size := utf8.DecodeRuneInString(s[i:])
			off = i + size
			continue
		}
		return i, j
	}
	return -1, -1
}

// topLevelAlternatives splits pattern at the | operators outside any
// group or character class.
func topLevelAlternatives(pattern string) ([]string, error) {
	var alts []string
	depth, start, class := 0, 0, false
	for i := 0; i < len(pattern); i++ {
		switch c := pattern[i]; {
		case c == '\\':
			i++
		case class:
			if c == ']' {
				class = false
			}
		case c == '[':
			class = true
			if strings.HasPrefix(pattern[i+1:], "^") {
				i++
			}
			if strings.HasPrefix(pattern[i+1:], "]") {
				i++
			}
		case c == '(':
			depth++
		case c == ')':
			depth--
		case c == '|' && depth == 0:
			alts = append(alts, pattern[start:i])
			start = i + 1
		}
	}
	if depth != 0 || class {
		return nil, errors.New("unbalanced group or class")
	}
	return append(alts, pattern[start:]), nil
}

// whiteSpaceRunes is Unicode White_Space, which Oniguruma matches with \s.
const whiteSpaceRunes = `\t-\r\x{20}\x{85}\x{A0}\x{1680}\x{2000}-\x{200A}\x{2028}\x{2029}\x{202F}\x{205F}\x{3000}`

const whiteSpace = `[` + whiteSpaceRunes + `]`

// translatePattern rewrites an Oniguruma pattern as a Go pattern that
// matches the same text, or reports why it cannot. It spells out \s and
// \S and rejects the constructs whose meaning differs or that Go lacks:
// lookaround, anchors and word boundaries (a match is sought in the
// remaining text, not the whole), and the ASCII-only Go classes \d and \w.
func translatePattern(pattern string) (string, error) {
	var sb strings.Builder
	class := false
	for i := 0; i < len(pattern); i++ {
		c := pattern[i]
		switch {
		case c == '\\' && i+1 < len(pattern):
			i++
			switch e := pattern[i]; e {
			case 's':
				if class {
					sb.WriteString(whiteSpaceRunes)
				} else {
					sb.WriteString(whiteSpace)
				}
			case 'S':
				if class {
					return "", errors.New(`\S inside a character class`)
				}
				sb.WriteString(`[^` + whiteSpaceRunes + `]`)
			case 'd', 'D', 'w', 'W', 'b', 'B', 'A', 'z', 'Z', 'G':
				return "", fmt.Errorf(`unsupported escape \%c`, e)
			default:
				sb.WriteByte('\\')
				sb.WriteByte(e)
			}
			continue
		case class:
			if c == ']' {
				class = false
			} else if c == '[' && strings.HasPrefix(pattern[i:], "[:") {
				if n := strings.Index(pattern[i:], ":]"); n > 0 {
					sb.WriteString(pattern[i : i+n+2])
					i += n + 1
					continue
				}
			}
		case c == '[':
			class = true
			sb.WriteByte(c)
			if strings.HasPrefix(pattern[i+1:], "^") {
				sb.WriteByte('^')
				i++
			}
			if strings.HasPrefix(pattern[i+1:], "]") {
				sb.WriteByte(']')
				i++
			}
			continue
		case c == '(' && (strings.HasPrefix(pattern[i:], "(?=") || strings.HasPrefix(pattern[i:], "(?!") || strings.HasPrefix(pattern[i:], "(?<")):
			return "", errors.New("unsupported lookaround")
		case c == '^' || c == '$':
			return "", fmt.Errorf("unsupported anchor %c", c)
		}
		sb.WriteByte(c)
	}
	return sb.String(), nil
}
