package cudaview

import (
	"fmt"
	"path"
	"regexp"
	"strconv"
	"strings"
	"unicode"
)

// SourceLocation is a leaf in an MLIR location, in callee-before-caller or
// fused operand order. File retains the path recorded by the compiler.
type SourceLocation struct {
	File  string `json:"file"`
	Line  int    `json:"line"`
	Col   int    `json:"col,omitempty"`
	Frame string `json:"frame,omitempty"`
}

var mlirAlias = regexp.MustCompile(`^\s*(#loc[[:alnum:]_.$-]*)\s*=\s*loc\(`)
var mlirFunction = regexp.MustCompile(`(?:^|\s)(?:func\.func|gpu\.func|llvm\.func|cuda_tile\.entry)\s+(?:(?:private|public|nested)\s+)?@"?([\w.$-]+)`)

// MLIRFunctionName reports a function definition in a textual MLIR listing.
func MLIRFunctionName(line string) (string, bool) {
	if m := mlirFunction.FindStringSubmatch(line); m != nil {
		return m[1], true
	}
	return "", false
}

type mlirLocation struct {
	first   int
	last    int
	points  []SourceLocation
	op      int
	unknown bool
}

func mlirLocations(lines []string) ([]mlirLocation, []bool) {
	aliases := make(map[string]string)
	ambiguous := make(map[string]bool)
	definition := make([]bool, len(lines))
	for i := 0; i < len(lines); i++ {
		line := lines[i]
		m := mlirAlias.FindStringSubmatchIndex(line)
		if m == nil {
			continue
		}
		name := line[m[2]:m[3]]
		start := m[1] - 4
		end := mlirBalanced(line, start+3, '(', ')')
		last := i
		for end == 0 && last+1 < len(lines) && last-i < 128 && len(line) < 65536 {
			if mlirAlias.MatchString(lines[last+1]) {
				break
			}
			last++
			line += " " + lines[last]
			end = mlirBalanced(line, start+3, '(', ')')
		}
		if end == 0 {
			continue
		}
		if _, exists := aliases[name]; exists {
			ambiguous[name] = true
		}
		aliases[name] = line[start+4 : end-1]
		for ; i < last; i++ {
			definition[i] = true
		}
		definition[i] = true
	}
	for name := range ambiguous {
		delete(aliases, name)
	}
	out := make([]mlirLocation, len(lines))
	anchors := mlirOperationAnchors(lines, definition)
	for i, line := range lines {
		if definition[i] {
			continue
		}
		start, end := mlirTrailingLoc(line)
		if end == 0 {
			continue
		}
		p := mlirLocParser{aliases: aliases, visiting: make(map[string]bool), budget: 1024}
		if start == len(line)-len(strings.TrimLeft(line, " \t")) && i > 0 && !definition[i-1] {
			anchors[i] = anchors[i-1]
		}
		body := strings.TrimSpace(line[start+4 : end-1])
		p.resolve(body, 0, "")
		out[i] = mlirLocation{first: start, last: end, points: p.points, op: anchors[i], unknown: body == "unknown"}
		if a := anchors[i]; a < i && len(out[a].points) == 0 && len(p.points) > 0 {
			out[a].points = p.points
			out[a].op = a
		}
	}
	return out, definition
}

// mlirOperationAnchors associates a trailing location on a closing line
// with the operation that opened that group. Inner operations retain their
// own locations. Aliases and quoted strings cannot open a group.
func mlirOperationAnchors(lines []string, definitions []bool) []int {
	type group struct {
		close byte
		line  int
	}
	var stack []group
	out := make([]int, len(lines))
	for i, line := range lines {
		out[i] = i
		if definitions[i] {
			continue
		}
		start, end := mlirTrailingLoc(line)
		if end != 0 {
			line = line[:start]
		}
		trim := strings.TrimSpace(line)
		if strings.HasPrefix(trim, "!") || strings.HasPrefix(trim, "#") {
			continue
		}
		for j := 0; j < len(line); j++ {
			if strings.HasPrefix(line[j:], "//") {
				break
			}
			switch line[j] {
			case '"':
				end := mlirQuoteEnd(line, j)
				if end == 0 {
					j = len(line)
				} else {
					j = end - 1
				}
			case '(', '[', '{':
				close := byte(')')
				if line[j] == '[' {
					close = ']'
				} else if line[j] == '{' {
					close = '}'
				}
				op := i
				if out[i] != i {
					op = out[i]
				}
				stack = append(stack, group{close, op})
			case ')', ']', '}':
				if n := len(stack); n > 0 && stack[n-1].close == line[j] {
					if end != 0 || j == len(line)-1 || strings.TrimSpace(line[j+1:]) == "" {
						out[i] = stack[n-1].line
					}
					stack = stack[:n-1]
				}
			}
		}
	}
	return out
}

func mlirTrailingLoc(line string) (int, int) {
	for i := 0; i < len(line); i++ {
		if line[i] == '"' {
			end := mlirQuoteEnd(line, i)
			if end == 0 {
				break
			}
			i = end - 1
			continue
		}
		if strings.HasPrefix(line[i:], "//") {
			break
		}
		if !strings.HasPrefix(line[i:], "loc(") || (i > 0 && !unicode.IsSpace(rune(line[i-1]))) {
			continue
		}
		end := mlirBalanced(line, i+3, '(', ')')
		if end == 0 {
			break
		}
		tail := strings.TrimSpace(line[end:])
		if tail == "" || strings.HasPrefix(tail, "//") {
			return i, end
		}
		i = end - 1
	}
	return 0, 0
}

func mlirQuoteEnd(s string, first int) int {
	for i := first + 1; i < len(s); i++ {
		switch s[i] {
		case '\\':
			i++
		case '"':
			return i + 1
		}
	}
	return 0
}

func mlirBalanced(s string, first int, open, close byte) int {
	level := 0
	for i := first; i < len(s); i++ {
		switch s[i] {
		case '"':
			end := mlirQuoteEnd(s, i)
			if end == 0 {
				return 0
			}
			i = end - 1
		case open:
			level++
		case close:
			level--
			if level == 0 {
				return i + 1
			}
		}
	}
	return 0
}

type mlirLocParser struct {
	aliases  map[string]string
	visiting map[string]bool
	budget   int
	points   []SourceLocation
}

func (p *mlirLocParser) resolve(s string, depth int, frame string) {
	if depth >= 64 || p.budget == 0 || len(p.points) >= 256 {
		return
	}
	p.budget--
	s = strings.TrimSpace(s)
	switch {
	case strings.HasPrefix(s, "#"):
		body, ok := p.aliases[s]
		if ok && !p.visiting[s] {
			p.visiting[s] = true
			p.resolve(body, depth+1, frame)
			delete(p.visiting, s)
		}
	case strings.HasPrefix(s, "callsite("):
		if end := mlirBalanced(s, 8, '(', ')'); end == len(s) {
			n := 0
			mlirParts(s[9:end-1], " at ", func(part string) {
				role := "callee"
				if n > 0 {
					role = "caller"
				}
				n++
				p.resolve(part, depth+1, locationFrame(frame, role))
			})
		}
	case strings.HasPrefix(s, "fused"):
		s = strings.TrimSpace(s[len("fused"):])
		if strings.HasPrefix(s, "<") {
			end := mlirBalanced(s, 0, '<', '>')
			if end == 0 {
				return
			}
			s = strings.TrimSpace(s[end:])
		}
		if strings.HasPrefix(s, "[") {
			if end := mlirBalanced(s, 0, '[', ']'); end == len(s) {
				n := 0
				mlirParts(s[1:end-1], ",", func(part string) {
					p.resolve(part, depth+1, locationFrame(frame, fmt.Sprintf("fused[%d]", n)))
					n++
				})
			}
		}
	case strings.HasPrefix(s, `"`):
		end := mlirQuoteEnd(s, 0)
		if end == 0 {
			return
		}
		tail := strings.TrimSpace(s[end:])
		if strings.HasPrefix(tail, "(") {
			if end := mlirBalanced(tail, 0, '(', ')'); end == len(tail) {
				p.resolve(tail[1:end-1], depth+1, frame)
			}
			return
		}
		coord := strings.Split(tail, ":")
		file, err := strconv.Unquote(s[:end])
		if err != nil || file == "" || len(coord) < 3 || len(coord) > 5 || coord[0] != "" {
			return
		}
		line, err1 := strconv.Atoi(coord[1])
		col, err2 := strconv.Atoi(coord[2])
		if err1 == nil && err2 == nil && line > 0 && col >= 0 {
			p.points = append(p.points, SourceLocation{File: file, Line: line, Col: col, Frame: frame})
		}
	}
}

func locationFrame(parent, frame string) string {
	if parent == "" {
		return frame
	}
	return parent + "/" + frame
}

// mlirParts splits only at the outer level, keeping quoted metadata intact.
func mlirParts(s, sep string, part func(string)) {
	start := 0
	for i := 0; i < len(s); i++ {
		var close byte
		switch s[i] {
		case '"':
			end := mlirQuoteEnd(s, i)
			if end == 0 {
				return
			}
			i = end - 1
			continue
		case '(':
			close = ')'
		case '[':
			close = ']'
		case '<':
			close = '>'
		}
		if close != 0 {
			end := mlirBalanced(s, i, s[i], close)
			if end == 0 {
				return
			}
			i = end - 1
		} else if strings.HasPrefix(s[i:], sep) {
			part(s[start:i])
			i += len(sep) - 1
			start = i + 1
		}
	}
	part(s[start:])
}

// CleanMLIR removes location definitions and contracts trailing annotations.
// The returned slice maps each clean line to its one-based raw line number.
func CleanMLIR(raw string) (string, []int) {
	_, clean := MLIRTiers("", raw)
	lines := make([]string, len(clean.Lines))
	mapping := make([]int, len(lines))
	for i, line := range clean.Lines {
		lines[i], mapping[i] = line.Text, line.RawLine
	}
	return strings.Join(lines, "\n"), mapping
}

// MLIRTiers builds raw and clean views of a single textual MLIR artifact.
func MLIRTiers(file, text string) (PipelineTier, PipelineTier) {
	raw := PipelineTier{Name: "Raw MLIR", FileName: file, Language: "mlir-raw"}
	clean := PipelineTier{Name: "Clean MLIR", FileName: file, Language: "mlir-clean"}
	lines := strings.Split(text, "\n")
	locs, defs := mlirLocations(lines)
	kernel := ""
	for i, text := range lines {
		if m := mlirFunction.FindStringSubmatch(text); m != nil {
			kernel = m[1]
		}
		line := PipelineLine{Num: i + 1, Text: text, Kernel: kernel}
		loc := locs[i]
		if !defs[i] {
			line.RawLine = i + 1
			line.Locations = loc.points
			if len(loc.points) > 0 {
				line.OperationLine = loc.op + 1
			}
			if len(loc.points) > 0 {
				line.SourceFile = sourceName(loc.points[0].File)
				line.SourceLine = loc.points[0].Line
			}
			if file != "" {
				line.ArtifactLocation = SourceLocation{File: file, Line: i + 1}
			}
		}
		raw.Lines = append(raw.Lines, line)
		if defs[i] {
			continue
		}
		line.Num = len(clean.Lines) + 1
		if loc.last != 0 {
			label := "loc unresolved"
			if loc.unknown {
				label = "loc unknown"
			}
			if len(loc.points) > 0 {
				point := loc.points[0]
				label = fmt.Sprintf("%s:%d:%d", path.Base(point.File), point.Line, point.Col)
				if len(loc.points) > 1 {
					label += fmt.Sprintf(" +%d", len(loc.points)-1)
				}
			}
			line.Text = strings.TrimRight(text[:loc.first]+text[loc.last:], " \t") + "  // " + label
		}
		clean.Lines = append(clean.Lines, line)
	}
	return raw, clean
}
