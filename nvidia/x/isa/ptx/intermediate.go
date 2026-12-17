package ptx

import (
	"regexp"
	"strconv"
)

// IntermediateSource is one embedded intermediate-language source file.
// Lines[0] is line 1, the first line after .source_begin. Lines preserve
// spaces and blank lines but omit line endings and the two delimiters.
// A block may survive in compiler debug text even when its .file entry
// is absent. In that case [Module.IntermediateLine] cannot resolve it.
type IntermediateSource struct {
	IRName    string
	FileIndex int // index in [Module.Files]
	Lines     []string
}

// IntermediateLine looks up an instruction's [Instruction.IntermediateLoc]
// in the module's embedded TileIR source. It reports false for primary
// locations, missing or ambiguous sources and out-of-range lines.
func (m *Module) IntermediateLine(loc Location) (string, bool) {
	if !loc.Intermediate || loc.Line <= 0 || loc.Column < 0 {
		return "", false
	}
	i, ok := m.intermediateIndex[loc.FileIndex]
	if !ok || i < 0 || i >= len(m.IntermediateSources) {
		return "", false
	}
	src := m.IntermediateSources[i]
	// PTX ISA 9.4 specifies "TileIR". CUDA 13.4 and 13.5 emit "tile ir".
	if src.IRName != "TileIR" && src.IRName != "tile ir" {
		return "", false
	}
	if src.FileIndex != loc.FileIndex || loc.Line > len(src.Lines) {
		return "", false
	}
	if loc.File != "" && loc.File != m.Files[loc.FileIndex] {
		return "", false
	}
	return src.Lines[loc.Line-1], true
}

const intermediateDirective = ".nv_intermediate_source_section"

// The only tokens outside the heredoc are names, file indices, quoted
// language identifiers, braces and colons (PTX ISA 9.4, section 11).
var intermediateToken = regexp.MustCompile(`"[^"]*"|[{}:"]|[^\s{}:"]+`)

type intermediateSection struct {
	start    int
	depth    int
	inSource bool
	header   []string
	lines    []string
}

// scan consumes a line outside the heredoc. It reports whether the section
// has ended. Keep incomplete headers opaque, as for other unknown directives.
func (s *intermediateSection) scan(m *Module, line string) bool {
	tokens := intermediateToken.FindAllString(line, -1)
	for i, tok := range tokens {
		switch tok {
		case "{":
			s.depth++
			if s.depth == 1 {
				continue
			}
		case "}":
			s.depth--
			if s.depth <= 0 {
				return true
			}
			if s.depth == 1 {
				m.addIntermediateSource(s.header, s.lines)
				s.header = nil
				s.lines = nil
				continue
			}
		case ".source_begin":
			// Only .source_end on its own line can end the heredoc.
			// Extra header tokens make the block ineligible for lookup.
			s.inSource = true
			s.header = append(s.header, tokens[i:]...)
			return false
		}
		s.header = append(s.header, tok)
	}
	return false
}

func (m *Module) addIntermediateSource(h, lines []string) {
	if len(h) != 9 || h[0] != ".code_block" || h[1] != "{" ||
		h[2] != ".ir_name" || h[3] != ":" ||
		h[5] != ".sourceFileName" || h[6] != ":" || h[8] != ".source_begin" {
		return
	}
	name, err := strconv.Unquote(h[4])
	if err != nil || h[4][0] != '"' || name == "" {
		return
	}
	n, err := strconv.ParseUint(h[7], 10, strconv.IntSize-1)
	file := int(n)
	if err != nil || file == 0 {
		return
	}
	m.indexIntermediate(file, len(m.IntermediateSources))
	m.IntermediateSources = append(m.IntermediateSources, IntermediateSource{name, file, lines})
}

// A file index with conflicting names or multiple source blocks cannot
// identify a single source. Keep the blocks but do not pick a winner.
func (m *Module) indexIntermediate(file, index int) {
	if m.intermediateIndex == nil {
		m.intermediateIndex = make(map[int]int)
	}
	if _, exists := m.intermediateIndex[file]; exists || m.Files[file] == "" {
		index = -1
	}
	m.intermediateIndex[file] = index
}
