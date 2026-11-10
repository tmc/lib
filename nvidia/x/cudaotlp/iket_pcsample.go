package cudaotlp

import (
	"cmp"
	"fmt"
	"maps"
	"path"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// A StageLineRange is the source lines one IKET stage region covers in the
// function whose body holds its markers. StartLine and EndLine are the first
// and last lines holding the region's own code, numbered as the compiler
// numbers them (after #line directives), so they compare directly with the
// lines line information reports for a sampled program counter. A line that
// also holds code outside the region, at the region's depth, belongs to
// neither range: line information cannot tell the two apart.
type StageLineRange struct {
	Function  string
	StageID   uint32
	Depth     int // 0 for a stage, 1 for a sub-stage
	StartLine int
	EndLine   int
}

// ParseIKETSourceStageLineRanges scans CUDA C++ source for IKET stage
// markers and returns the line range of every stage and sub-stage region,
// ordered by function, then start line.
//
// A marker is a call of a macro whose name is, or ends in _ followed by,
// IKET_BEGIN, IKET_END, IKET_SUB_BEGIN or IKET_SUB_END, as in
// SERVE_IKET_BEGIN(SERVE_IKET_RMSNORM). A begin marker's argument is a key of
// stageIDBySymbol or an unsigned integer literal. An end marker nested in a
// deeper block than its begin marker, such as one before an early return,
// does not end the region: the code after the block is still inside it.
// Preprocessor directives are not evaluated, so markers in both arms of an
// #if are reported as an error rather than one arm being chosen.
func ParseIKETSourceStageLineRanges(src []byte, stageIDBySymbol map[string]uint32) ([]StageLineRange, error) {
	text, lines, err := cleanCUDASource(src)
	if err != nil {
		return nil, err
	}
	p := &stageParser{text: text, lines: lines, symbols: stageIDBySymbol}
	if err := p.scan(); err != nil {
		return nil, err
	}
	return p.ranges()
}

var lineDirective = regexp.MustCompile(`^#\s*line\s+(\d+)\s*(\S.*)?$`)

// cleanCUDASource returns src with comments, string and character literals,
// and preprocessor directives replaced by spaces, newlines kept, and the
// logical line number of every physical line.
func cleanCUDASource(src []byte) ([]byte, []int, error) {
	out := make([]byte, len(src))
	copy(out, src)
	n := strings.Count(string(src), "\n") + 1
	lines := make([]int, n)
	next := 1   // logical number of the current physical line
	phys := 0   // physical line index
	bol := true // only whitespace seen since the start of the line
	inFunc := 0 // brace depth, to reject #line inside a body
	blank := func(i int) {
		if out[i] != '\n' {
			out[i] = ' '
		}
	}
	lines[0] = next
	newline := func() {
		phys++
		next++
		lines[phys] = next
		bol = true
	}
	for i := 0; i < len(src); i++ {
		c := src[i]
		switch {
		case c == '\n':
			newline()
		case bol && c == '#':
			// A directive runs to an unescaped newline.
			j := i
			for j < len(src) && src[j] != '\n' {
				if src[j] == '\\' && j+1 < len(src) && src[j+1] == '\n' {
					j += 2
					continue
				}
				j++
			}
			directive := strings.TrimSpace(string(src[i:j]))
			for k := i; k < j; k++ {
				blank(k)
				if src[k] == '\n' {
					// A continued directive still advances the line.
					newline()
				}
			}
			if m := lineDirective.FindStringSubmatch(directive); m != nil {
				if m[2] != "" {
					return nil, nil, fmt.Errorf("cudaotlp: line %d: #line naming a file is unsupported", phys+1)
				}
				if inFunc > 0 {
					return nil, nil, fmt.Errorf("cudaotlp: line %d: #line inside a function body", phys+1)
				}
				v, err := strconv.Atoi(m[1])
				if err != nil {
					return nil, nil, fmt.Errorf("cudaotlp: line %d: parse #line: %w", phys+1, err)
				}
				// The directive names the number of the line after it.
				next = v - 1
			}
			i = j - 1
		case c == '/' && i+1 < len(src) && src[i+1] == '/':
			j := i
			for j < len(src) && src[j] != '\n' {
				blank(j)
				j++
			}
			i = j - 1
		case c == '/' && i+1 < len(src) && src[i+1] == '*':
			j := i + 2
			for j+1 < len(src) && !(src[j] == '*' && src[j+1] == '/') {
				j++
			}
			if j+1 >= len(src) {
				return nil, nil, fmt.Errorf("cudaotlp: line %d: unterminated comment", phys+1)
			}
			for k := i; k <= j+1; k++ {
				blank(k)
				if src[k] == '\n' {
					newline()
				}
			}
			bol = false
			i = j + 1
		case c == '"' || c == '\'':
			j := i + 1
			for j < len(src) && src[j] != c && src[j] != '\n' {
				if src[j] == '\\' {
					j++
				}
				j++
			}
			if j >= len(src) || src[j] != c {
				return nil, nil, fmt.Errorf("cudaotlp: line %d: unterminated literal", phys+1)
			}
			// Keep the quotes so the literal still separates tokens and
			// counts as code; drop its contents, which may hold braces.
			for k := i + 1; k < j; k++ {
				blank(k)
			}
			bol = false
			i = j
		default:
			if c == '{' {
				inFunc++
			} else if c == '}' {
				inFunc--
			}
			if c != ' ' && c != '\t' && c != '\r' {
				bol = false
			}
		}
	}
	return out, lines, nil
}

type stageRegion struct {
	function   string
	stageID    uint32
	depth      int
	braceDepth int
}

type stageParser struct {
	text    []byte
	lines   []int
	symbols map[string]uint32

	regions []*stageRegion
	// owners[depth][line] holds the regions with code on a line at that
	// depth; a nil entry stands for code outside every region.
	owners [2]map[int]map[*stageRegion]bool
	// physical holds, for each line number with code in a function body,
	// the physical lines that carry it. More than one means a #line
	// directive gave two lines one number.
	physical map[int]map[int]bool
}

func (p *stageParser) scan() error {
	p.owners = [2]map[int]map[*stageRegion]bool{{}, {}}
	p.physical = make(map[int]map[int]bool)
	var (
		depth    int
		header   int // start of the declaration before a top-level brace
		function string
		inBody   bool
		open     [2]*stageRegion
		phys     int
	)
	line := func() int { return p.lines[phys] }
	code := func() {
		p.code(line(), open)
		set := p.physical[line()]
		if set == nil {
			set = make(map[int]bool)
			p.physical[line()] = set
		}
		set[phys+1] = true
	}
	for i := 0; i < len(p.text); i++ {
		c := p.text[i]
		switch {
		case c == '\n':
			phys++
		case c == ' ' || c == '\t' || c == '\r':
		case c == '{':
			if depth == 0 {
				function = functionName(p.text[header:i])
				inBody = true
			}
			depth++
		case c == '}':
			depth--
			if depth < 0 {
				return fmt.Errorf("cudaotlp: line %d: unbalanced brace", line())
			}
			for d := range open {
				if r := open[d]; r != nil && depth < r.braceDepth {
					return fmt.Errorf("cudaotlp: line %d: stage %d in %s left open at the end of its block", line(), r.stageID, r.function)
				}
			}
			if depth == 0 {
				inBody = false
				header = i + 1
			}
		case c == ';':
			if depth == 0 {
				header = i + 1
			}
		case isIdentStart(c):
			j := i + 1
			for j < len(p.text) && isIdentChar(p.text[j]) {
				j++
			}
			kind := markerKind(string(p.text[i:j]))
			if kind == "" || !inBody {
				if inBody {
					code()
				}
				i = j - 1
				continue
			}
			arg, end, ok := markerArg(p.text, j)
			if !ok {
				return fmt.Errorf("cudaotlp: line %d: %s is not a call with a plain argument", line(), p.text[i:j])
			}
			for k := i; k < end; k++ {
				if p.text[k] == '\n' {
					phys++
				}
			}
			if function == "" {
				return fmt.Errorf("cudaotlp: line %d: %s outside a function", line(), kind)
			}
			if err := p.marker(kind, arg, function, depth, &open, line()); err != nil {
				return err
			}
			i = end - 1
		default:
			if inBody {
				code()
			}
			if isDigit(c) {
				for i+1 < len(p.text) && isIdentChar(p.text[i+1]) {
					i++
				}
			}
		}
	}
	if depth != 0 {
		return fmt.Errorf("cudaotlp: unbalanced brace at end of source")
	}
	return nil
}

// code records code on line, owned at each depth by the open region there.
func (p *stageParser) code(line int, open [2]*stageRegion) {
	for d, r := range open {
		set := p.owners[d][line]
		if set == nil {
			set = make(map[*stageRegion]bool)
			p.owners[d][line] = set
		}
		set[r] = true
	}
}

func (p *stageParser) marker(kind, arg, function string, depth int, open *[2]*stageRegion, line int) error {
	switch kind {
	case "IKET_BEGIN", "IKET_SUB_BEGIN":
		d := 0
		if kind == "IKET_SUB_BEGIN" {
			d = 1
			if open[0] == nil {
				return fmt.Errorf("cudaotlp: line %d: sub-stage outside a stage", line)
			}
		}
		if open[d] != nil {
			return fmt.Errorf("cudaotlp: line %d: %s inside stage %d", line, kind, open[d].stageID)
		}
		id, err := p.stageID(arg)
		if err != nil {
			return fmt.Errorf("cudaotlp: line %d: %w", line, err)
		}
		r := &stageRegion{function: function, stageID: id, depth: d, braceDepth: depth}
		p.regions = append(p.regions, r)
		open[d] = r
	case "IKET_END", "IKET_SUB_END":
		if arg != "" {
			return fmt.Errorf("cudaotlp: line %d: %s takes no argument", line, kind)
		}
		d := 0
		if kind == "IKET_SUB_END" {
			d = 1
		}
		r := open[d]
		if r == nil {
			return fmt.Errorf("cudaotlp: line %d: %s without a begin", line, kind)
		}
		if depth > r.braceDepth {
			// An early exit; the region continues after this block.
			return nil
		}
		if d == 0 && open[1] != nil {
			return fmt.Errorf("cudaotlp: line %d: stage %d ends inside sub-stage %d", line, r.stageID, open[1].stageID)
		}
		open[d] = nil
	}
	return nil
}

func (p *stageParser) stageID(arg string) (uint32, error) {
	if id, ok := p.symbols[arg]; ok {
		return id, nil
	}
	v, err := strconv.ParseUint(strings.TrimRight(arg, "uU"), 0, 32)
	if err != nil {
		return 0, fmt.Errorf("unknown stage symbol %q", arg)
	}
	return uint32(v), nil
}

func (p *stageParser) ranges() ([]StageLineRange, error) {
	out := make([]StageLineRange, 0, len(p.regions))
	for _, r := range p.regions {
		var start, end int
		for _, line := range slices.Sorted(maps.Keys(p.owners[r.depth])) {
			set := p.owners[r.depth][line]
			if !set[r] {
				continue
			}
			if phys := p.physical[line]; len(phys) > 1 {
				return nil, fmt.Errorf("cudaotlp: line %d of stage %d in %s numbers physical lines %v: a #line directive made it ambiguous", line, r.stageID, r.function, slices.Sorted(maps.Keys(phys)))
			}
			if len(set) != 1 {
				continue
			}
			if start == 0 || line < start {
				start = line
			}
			if line > end {
				end = line
			}
		}
		if start == 0 {
			return nil, fmt.Errorf("cudaotlp: stage %d in %s has no line of its own", r.stageID, r.function)
		}
		out = append(out, StageLineRange{Function: r.function, StageID: r.stageID, Depth: r.depth, StartLine: start, EndLine: end})
	}
	slices.SortFunc(out, func(a, b StageLineRange) int {
		return cmp.Or(cmp.Compare(a.Function, b.Function), cmp.Compare(a.StartLine, b.StartLine), cmp.Compare(a.Depth, b.Depth))
	})
	return out, nil
}

// functionName returns the name of the function a declaration declares: the
// identifier before its last parenthesized group, or "" for a declaration
// with none, such as a struct.
func functionName(decl []byte) string {
	close := -1
	for i := len(decl) - 1; i >= 0; i-- {
		if decl[i] == ')' {
			close = i
			break
		}
	}
	if close < 0 {
		return ""
	}
	level := 0
	i := close
	for ; i >= 0; i-- {
		if decl[i] == ')' {
			level++
		} else if decl[i] == '(' {
			level--
			if level == 0 {
				break
			}
		}
	}
	j := i - 1
	for j >= 0 && (decl[j] == ' ' || decl[j] == '\t' || decl[j] == '\n' || decl[j] == '\r') {
		j--
	}
	k := j
	for k >= 0 && isIdentChar(decl[k]) {
		k--
	}
	return string(decl[k+1 : j+1])
}

// markerKind returns the marker suffix name ends in, or "".
func markerKind(name string) string {
	for _, kind := range []string{"IKET_SUB_BEGIN", "IKET_SUB_END", "IKET_BEGIN", "IKET_END"} {
		if name == kind || strings.HasSuffix(name, "_"+kind) {
			return kind
		}
	}
	return ""
}

// markerArg returns the argument text of the call whose name ends at i and
// the offset after its closing parenthesis.
func markerArg(text []byte, i int) (string, int, bool) {
	for i < len(text) && (text[i] == ' ' || text[i] == '\t') {
		i++
	}
	if i >= len(text) || text[i] != '(' {
		return "", 0, false
	}
	j := i + 1
	for j < len(text) && text[j] != ')' {
		if text[j] == '(' {
			return "", 0, false
		}
		j++
	}
	if j >= len(text) {
		return "", 0, false
	}
	return strings.TrimSpace(string(text[i+1 : j])), j + 1, true
}

func isIdentStart(c byte) bool { return c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' }
func isIdentChar(c byte) bool  { return isIdentStart(c) || isDigit(c) }
func isDigit(c byte) bool      { return c >= '0' && c <= '9' }

// A SourceLine is one line of one source file.
type SourceLine struct {
	File string
	Line int
}

// A PCSampleLine is the program counter samples one kernel took at one
// source line, as line information resolves them (see
// [github.com/tmc/lib/nvidia/x/cudalineinfo]). Function is the kernel symbol
// CUPTI reported. File and Line are the innermost location; InlinedAt lists
// the call sites that location was inlined into, innermost first. Reasons maps
// each native stall reason name to its samples, and its counts, leaving out
// _not_issued companions, sum to Samples.
type PCSampleLine struct {
	Function  string
	File      string
	Line      int
	InlinedAt []SourceLine
	Samples   uint64
	Reasons   map[string]uint64
}

// An IKETSourceMap says which IKET stage each line of one source file is in.
// File is the name line information reports for the source the ranges were
// parsed from; it is compared by base name. StageNames maps stage IDs to the
// stage_name the stage spans carry.
type IKETSourceMap struct {
	File       string
	Ranges     []StageLineRange
	StageNames map[uint32]string
}

// A PCSampleReport counts what [AttachIKETPCSamples] joined. Samples is every
// sample it was given; Unmatched were taken in kernels no kernel or stage span
// names, such as library GEMMs. Spans counts the spans it annotated.
type PCSampleReport struct {
	Samples   uint64
	Unmatched uint64
	Spans     int
}

// AttachIKETPCSamples adds program counter sampling attributes to the
// kernel and IKET stage spans that samples were taken in. A kernel span is
// matched by kernel.name or kernel_name, a stage span by kernel_name,
// stage_name and iket_depth; a sample is charged to the stage whose range
// holds its innermost line in m.File, or, if none does, the innermost call
// site that one does.
//
// Every attribute is a distribution of samples, aggregated over the whole
// sampling run, not a property of the one launch or warp a span records: a
// PC sample says where a warp was when the sampler fired, never how long
// anything took. The attributes are pcsamp.total_samples;
// pcsamp.top_stall_reason, the reason with the most samples, and
// pcsamp.top_stall_pct, its share in percent; pcsamp.stall_<reason>_pct for
// long_scoreboard, barrier, math_pipe_throttle and mio_throttle and for every
// other reason with a sample; and pcsamp.top_source_line. Reasons are named
// as CUPTI names them without the smsp__pcsamp_warps_issue_stalled_ prefix,
// so "selected" counts warps issuing, not stalled. Kernel spans, and stage
// spans with sub-stages, also carry pcsamp.unstaged_samples: the samples on
// lines in none of their child regions. A kernel with no samples gets no
// attributes; a stage of a sampled kernel with none gets only
// pcsamp.total_samples of 0.
func AttachIKETPCSamples(spans []Span, m IKETSourceMap, samples []PCSampleLine) (PCSampleReport, error) {
	var report PCSampleReport
	idx, err := newStageLineIndex(m)
	if err != nil {
		return report, err
	}
	type stageKey struct {
		function string
		depth    int
		stage    string
	}
	kernels := make(map[string]*pcSampleTally)
	stages := make(map[stageKey]*pcSampleTally)
	staged := make(map[string]bool, len(m.StageNames))
	for _, name := range m.StageNames {
		staged[name] = true
	}
	for _, s := range samples {
		reasons, err := baseReasons(s)
		if err != nil {
			return report, err
		}
		report.Samples += s.Samples
		line, ranges := idx.locate(s)
		kt := kernels[s.Function]
		if kt == nil {
			kt = newPCSampleTally()
			kernels[s.Function] = kt
		}
		kt.add(s.Samples, reasons, line)
		if ranges[0] == nil {
			kt.unstaged += s.Samples
			continue
		}
		var parent *pcSampleTally
		for d, r := range ranges {
			if r == nil {
				if d == 1 && idx.hasChildren[ranges[0]] {
					parent.unstaged += s.Samples
				}
				continue
			}
			k := stageKey{s.Function, d, m.StageNames[r.StageID]}
			t := stages[k]
			if t == nil {
				t = newPCSampleTally()
				stages[k] = t
			}
			t.children = idx.hasChildren[r]
			t.add(s.Samples, reasons, line)
			parent = t
		}
	}
	matched := make(map[string]bool)
	for i := range spans {
		attrs := spans[i].Attrs
		switch attrString(attrs, "span_kind") {
		case SpanKindKernel:
			name := attrString(attrs, "kernel.name")
			if name == "" {
				name = attrString(attrs, "kernel_name")
			}
			t := kernels[name]
			if t == nil {
				continue
			}
			matched[name] = true
			t.attach(attrs, true)
			report.Spans++
		case SpanKindIKETStage:
			name := attrString(attrs, "kernel_name")
			if kernels[name] == nil || !staged[attrString(attrs, "stage_name")] {
				continue
			}
			matched[name] = true
			depth, ok := attrInt(attrs, "iket_depth")
			if !ok {
				continue
			}
			t := stages[stageKey{name, depth, attrString(attrs, "stage_name")}]
			if t == nil {
				attrs["pcsamp.total_samples"] = int64(0)
			} else {
				t.attach(attrs, t.children)
			}
			report.Spans++
		}
	}
	for name, t := range kernels {
		if !matched[name] {
			report.Unmatched += t.total
		}
	}
	return report, nil
}

// pcSampleReasonPrefix is the prefix CUPTI's native stall reason names share.
const pcSampleReasonPrefix = "smsp__pcsamp_warps_issue_stalled_"

// pcSampleNamedReasons are the reasons every annotated span reports, at zero
// when none was sampled.
var pcSampleNamedReasons = []string{"long_scoreboard", "barrier", "math_pipe_throttle", "mio_throttle"}

// baseReasons returns s's reason counts by short name, without _not_issued
// companions, which count a subset of their base reason's samples.
func baseReasons(s PCSampleLine) (map[string]uint64, error) {
	out := make(map[string]uint64, len(s.Reasons))
	var sum uint64
	for name, n := range s.Reasons {
		short := strings.TrimPrefix(strings.ToLower(name), pcSampleReasonPrefix)
		if strings.HasSuffix(short, "_not_issued") {
			continue
		}
		out[short] += n
		sum += n
	}
	if len(out) > 0 && sum != s.Samples {
		return nil, fmt.Errorf("cudaotlp: pc samples of %s at %s:%d: reasons sum to %d, want %d", s.Function, s.File, s.Line, sum, s.Samples)
	}
	return out, nil
}

type pcSampleTally struct {
	total, unstaged uint64
	reasons         map[string]uint64
	lines           map[int]uint64
	children        bool
}

func newPCSampleTally() *pcSampleTally {
	return &pcSampleTally{reasons: map[string]uint64{}, lines: map[int]uint64{}}
}

func (t *pcSampleTally) add(n uint64, reasons map[string]uint64, line int) {
	t.total += n
	for r, c := range reasons {
		t.reasons[r] += c
	}
	if line > 0 {
		t.lines[line] += n
	}
}

func (t *pcSampleTally) attach(attrs map[string]any, unstaged bool) {
	attrs["pcsamp.total_samples"] = int64(t.total)
	if unstaged {
		attrs["pcsamp.unstaged_samples"] = int64(t.unstaged)
	}
	if line := maxKey(t.lines); line > 0 {
		attrs["pcsamp.top_source_line"] = int64(line)
	}
	var reasonTotal uint64
	for _, n := range t.reasons {
		reasonTotal += n
	}
	if reasonTotal == 0 {
		return
	}
	pct := func(n uint64) float64 { return 100 * float64(n) / float64(reasonTotal) }
	for _, r := range pcSampleNamedReasons {
		attrs["pcsamp.stall_"+r+"_pct"] = pct(t.reasons[r])
	}
	for r, n := range t.reasons {
		if n > 0 {
			attrs["pcsamp.stall_"+r+"_pct"] = pct(n)
		}
	}
	top := maxKey(t.reasons)
	attrs["pcsamp.top_stall_reason"] = top
	attrs["pcsamp.top_stall_pct"] = pct(t.reasons[top])
}

// maxKey returns the key with the largest value, the least such key on a
// tie, or the zero key of an empty map.
func maxKey[K cmp.Ordered](m map[K]uint64) K {
	var best K
	var bestN uint64
	first := true
	for k, n := range m {
		if first || n > bestN || n == bestN && k < best {
			best, bestN, first = k, n, false
		}
	}
	return best
}

// stageLineIndex maps lines of one file to the ranges holding them.
type stageLineIndex struct {
	file        string
	byLine      map[int]*[2]*StageLineRange
	hasChildren map[*StageLineRange]bool
}

func newStageLineIndex(m IKETSourceMap) (*stageLineIndex, error) {
	idx := &stageLineIndex{file: path.Base(m.File), byLine: map[int]*[2]*StageLineRange{}, hasChildren: map[*StageLineRange]bool{}}
	for i := range m.Ranges {
		r := &m.Ranges[i]
		if r.Depth < 0 || r.Depth > 1 || r.StartLine < 1 || r.EndLine < r.StartLine {
			return nil, fmt.Errorf("cudaotlp: invalid stage line range %+v", *r)
		}
		if _, ok := m.StageNames[r.StageID]; !ok {
			return nil, fmt.Errorf("cudaotlp: stage %d has no name", r.StageID)
		}
		for line := r.StartLine; line <= r.EndLine; line++ {
			slot := idx.byLine[line]
			if slot == nil {
				slot = new([2]*StageLineRange)
				idx.byLine[line] = slot
			}
			if slot[r.Depth] != nil {
				return nil, fmt.Errorf("cudaotlp: line %d is in stages %d and %d at depth %d", line, slot[r.Depth].StageID, r.StageID, r.Depth)
			}
			slot[r.Depth] = r
		}
	}
	for line, slot := range idx.byLine {
		if slot[1] == nil {
			continue
		}
		if slot[0] == nil {
			return nil, fmt.Errorf("cudaotlp: line %d is in sub-stage %d but no stage", line, slot[1].StageID)
		}
		idx.hasChildren[slot[0]] = true
	}
	return idx, nil
}

// locate returns the line of m.File a sample is charged to and the ranges at
// each depth holding it.
func (idx *stageLineIndex) locate(s PCSampleLine) (int, [2]*StageLineRange) {
	first := 0
	frames := append([]SourceLine{{s.File, s.Line}}, s.InlinedAt...)
	for _, f := range frames {
		if path.Base(f.File) != idx.file || f.Line <= 0 {
			continue
		}
		if first == 0 {
			first = f.Line
		}
		if slot := idx.byLine[f.Line]; slot != nil {
			return f.Line, *slot
		}
	}
	return first, [2]*StageLineRange{}
}
