package cudalsp

import (
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"unicode/utf16"
)

func lineAt(text string, line int) string {
	if line < 0 {
		return ""
	}
	lines := strings.Split(text, "\n")
	if line >= len(lines) {
		return ""
	}
	return strings.TrimSuffix(lines[line], "\r")
}

func lineRange(text string, line int) Range {
	if line < 0 {
		line = 0
	}
	l := lineAt(text, line)
	end := utf16Column(l, len(l))
	return Range{
		Start: Position{Line: line, Character: 0},
		End:   Position{Line: line, Character: end},
	}
}

func fullDocumentRange(text string) Range {
	lines := strings.Split(text, "\n")
	lastLine := max(0, len(lines)-1)
	return Range{
		Start: Position{Line: 0, Character: 0},
		End:   Position{Line: lastLine, Character: utf16Column(lineAt(text, lastLine), len(lines[lastLine]))},
	}
}

func isIdentifierByte(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') ||
		b == '_' || b == '.' || b == '%' || b == '$'
}

func tokenAt(line string, col int) string {
	return strings.Trim(identifierAt(line, col), ".")
}

func identifierAt(line string, col int) string {
	if len(line) == 0 {
		return ""
	}
	if col < 0 {
		col = 0
	}
	if col >= len(line) {
		col = len(line) - 1
	}
	if !isIdentifierByte(line[col]) && col > 0 && isIdentifierByte(line[col-1]) {
		col--
	}
	if !isIdentifierByte(line[col]) {
		return ""
	}
	start := col
	for start > 0 && isIdentifierByte(line[start-1]) {
		start--
	}
	end := col + 1
	for end < len(line) && isIdentifierByte(line[end]) {
		end++
	}
	return line[start:end]
}

func prefixAt(line string, col int) string {
	if col <= 0 || len(line) == 0 {
		return ""
	}
	if col > len(line) {
		col = len(line)
	}
	start := col
	for start > 0 {
		b := line[start-1]
		if (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') ||
			b == '_' || b == '.' || b == '%' {
			start--
		} else {
			break
		}
	}
	return line[start:col]
}

var reLineNum = regexp.MustCompile(`line\s+(\d+)`)

func extractLineNumber(msg string, fallback int) int {
	if m := reLineNum.FindStringSubmatch(msg); len(m) == 2 {
		if n, err := strconv.Atoi(m[1]); err == nil && n > 0 {
			return n
		}
	}
	return fallback
}

func shortDigest(d string) string {
	if len(d) > 12 {
		return d[:12]
	}
	return d
}

func sameBase(a, b string) bool {
	if a == "" || b == "" {
		return false
	}
	return filepath.Base(filepath.ToSlash(a)) == filepath.Base(filepath.ToSlash(b))
}

func dedupLocations(in []Location) []Location {
	seen := make(map[Location]bool, len(in))
	out := make([]Location, 0, len(in))
	for _, loc := range in {
		if !seen[loc] {
			seen[loc] = true
			out = append(out, loc)
		}
	}
	return out
}

// utf16Column maps a byte offset into a line to its LSP column.
func utf16Column(line string, offset int) int {
	column := 0
	for i, r := range line {
		if i >= offset {
			break
		}
		column += utf16.RuneLen(r)
	}
	return column
}

func byteColumn(line string, column int) int {
	offset := 0
	for i, r := range line {
		if column <= 0 {
			return i
		}
		offset = i
		column -= utf16.RuneLen(r)
		if column < 0 {
			return offset
		}
	}
	return len(line)
}

func byteRange(line string, number, start, end int) Range {
	return Range{
		Start: Position{Line: number, Character: utf16Column(line, start)},
		End:   Position{Line: number, Character: utf16Column(line, end)},
	}
}

func lineWidth(text string, number int) int {
	line := lineAt(text, number)
	return utf16Column(line, len(line))
}
