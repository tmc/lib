package hftokenizer

import (
	"encoding/json"
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
)

// These are the ordered, isolated splits in the Trinity-Mini checkpoint.
var trinityPatterns = [...]string{
	`\p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510}`,
	`\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)`,
	`\A\p{Nd}{3}|\G\p{Nd}{3}`,
	`(?:[\u4E00-\u9FFF\u3040-\u309F\u30A0-\u30FF\u3400-\u4DBF\uf900-\uFAFF\uFF65-\uFF9F\u2F00-\u2FDF]+|[\u0E00-\u0E7F]+|[\u0E80-\u0EFF]+|[\u1780-\u17FF]+|[\u1000-\u109F\uAA60-\uAA7F\uA9E0-\uA9FF]+|[\uAC00-\uD7AF\u1100-\u11FF]+)`,
	`[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_` + "`" + `{|}~][A-Za-z]+|[^` + "\r\n" + `\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[` + "\r\n" + `]*|\s*[` + "\r\n" + `]+|\s+(?!\S)|\s+`,
}

func emptyNormalizerSequence(raw json.RawMessage) bool {
	var seq struct {
		Type        string             `json:"type"`
		Normalizers *[]json.RawMessage `json:"normalizers"`
	}
	return strictJSON(raw, &seq) == nil && seq.Type == "Sequence" &&
		seq.Normalizers != nil && len(*seq.Normalizers) == 0
}

func parseTrinityPreTokenizer(parts []json.RawMessage) error {
	var digits struct {
		Type             string `json:"type"`
		IndividualDigits *bool  `json:"individual_digits"`
	}
	if err := strictJSON(parts[0], &digits); err != nil || digits.Type != "Digits" ||
		digits.IndividualDigits == nil || *digits.IndividualDigits {
		return fmt.Errorf("invalid Trinity digits pre-tokenizer")
	}
	for i, pattern := range trinityPatterns {
		var split struct {
			Type     string                 `json:"type"`
			Pattern  struct{ Regex string } `json:"pattern"`
			Behavior string                 `json:"behavior"`
			Invert   bool                   `json:"invert"`
		}
		if err := strictJSON(parts[i+1], &split); err != nil || split.Type != "Split" ||
			split.Pattern.Regex != pattern || split.Behavior != "Isolated" || split.Invert {
			return fmt.Errorf("unsupported Trinity split at member %d", i+1)
		}
	}
	var b byteLevel
	if err := strictJSON(parts[len(parts)-1], &b); err != nil || b.Type != "ByteLevel" ||
		b.AddPrefixSpace == nil || *b.AddPrefixSpace || b.UseRegex == nil || *b.UseRegex {
		return fmt.Errorf("invalid Trinity byte-level pre-tokenizer")
	}
	return nil
}

func splitTrinityText(s string) []string {
	var out []string
	for s != "" {
		r, _ := utf8.DecodeRuneInString(s)
		if unicode.IsDigit(r) {
			n := scanRun(s, 0, unicode.IsDigit)
			digits := s[:n]
			s = s[n:]
			// The initial split limits chunks to 510 digits, a multiple
			// of three. The next two splits group from the right.
			width := utf8.RuneCountInString(digits) % 3
			for digits != "" {
				if width == 0 {
					width = 3
				}
				end := 0
				for range width {
					_, size := utf8.DecodeRuneInString(digits[end:])
					end += size
				}
				out = append(out, digits[:end])
				digits = digits[end:]
				width = 3
			}
			continue
		}
		// Digits first isolates all Unicode numeric runs. The later
		// decimal splits leave the remaining numeric spans intact.
		number, script := isNumber(r), trinityScript(r)
		n := scanRun(s, 0, func(r rune) bool {
			return !unicode.IsDigit(r) && isNumber(r) == number && trinityScript(r) == script
		})
		out = splitTrinityWords(out, s[:n])
		s = s[n:]
	}
	return out
}

func trinityScript(r rune) int {
	switch {
	case r >= 0x4e00 && r <= 0x9fff, r >= 0x3040 && r <= 0x30ff, r >= 0x3400 && r <= 0x4dbf,
		r >= 0xf900 && r <= 0xfaff, r >= 0xff65 && r <= 0xff9f, r >= 0x2f00 && r <= 0x2fdf:
		return 1
	case r >= 0x0e00 && r <= 0x0e7f:
		return 2
	case r >= 0x0e80 && r <= 0x0eff:
		return 3
	case r >= 0x1780 && r <= 0x17ff:
		return 4
	case r >= 0x1000 && r <= 0x109f, r >= 0xaa60 && r <= 0xaa7f, r >= 0xa9e0 && r <= 0xa9ff:
		return 5
	case r >= 0xac00 && r <= 0xd7af, r >= 0x1100 && r <= 0x11ff:
		return 6
	default:
		return 0
	}
}

func splitTrinityWords(out []string, s string) []string {
	for s != "" {
		n := trinityWordLength(s)
		if n == 0 {
			// Isolated preserves unmatched spans as separate pieces.
			for n < len(s) {
				_, size := utf8.DecodeRuneInString(s[n:])
				n += size
				if n == len(s) || trinityWordLength(s[n:]) != 0 {
					break
				}
			}
		}
		out = append(out, s[:n])
		s = s[n:]
	}
	return out
}

func trinityWordLength(s string) int {
	r, size := utf8.DecodeRuneInString(s)
	if strings.ContainsRune("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~", r) {
		if n := scanRun(s, size, func(r rune) bool { return r >= 'A' && r <= 'Z' || r >= 'a' && r <= 'z' }); n > size {
			return n
		}
	}
	if r != '\r' && r != '\n' && !isLetter(r) && !trinityPunct(r) {
		if n := scanRun(s, size, isLetterOrMark); n > size {
			return n
		}
	}
	if n := scanRun(s, 0, isLetterOrMark); n != 0 {
		return n
	}
	punctStart := 0
	if r == ' ' {
		punctStart = size
	}
	if n := scanRun(s, punctStart, trinityPunct); n > punctStart {
		return scanRun(s, n, func(r rune) bool { return r == '\r' || r == '\n' })
	}
	n := scanRun(s, 0, isSpace)
	if n != 0 {
		if end := strings.LastIndexAny(s[:n], "\r\n"); end >= 0 {
			return end + 1
		}
		if n < len(s) {
			_, last := utf8.DecodeLastRuneInString(s[:n])
			if n > last {
				return n - last
			}
		}
	}
	return n
}

func trinityPunct(r rune) bool { return unicode.IsPunct(r) || unicode.IsSymbol(r) }
