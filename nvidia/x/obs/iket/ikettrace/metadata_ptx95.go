package ikettrace

import (
	"errors"
	"fmt"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// PTX 9.5 trace.mark limits (PTX ISA 9.5, sections 9.7.21.6 and 11.2.1).
const (
	// TraceMarkDomain is the .metadata_domain of trace.mark metadata.
	TraceMarkDomain = 1
	// MaxTraceMarkEventID is the largest trace.mark event-id (12 bits).
	MaxTraceMarkEventID = 4095
)

// ErrNoPTXMetadataSection is returned by [ParsePTXMetadataSection] when the
// module has no .metadata_section directive.
var ErrNoPTXMetadataSection = errors.New("iket: no .metadata_section in ptx")

// PTXMetadataLabel returns the .metadata_label that
// [FormatPTXMetadataSection] assigns to stage id: "iket_stage_<id>".
// It is the event-label operand of trace.mark and of the
// iket_hw_trace_mark_b32 and iket_hw_trace_mark_b64 macros in [Header].
func PTXMetadataLabel(id int) string {
	return "iket_stage_" + strconv.Itoa(id)
}

// FormatPTXMetadataSection returns a PTX 9.5 .metadata_section directive in
// the given domain with one .metadata element per stage, in increasing
// stage ID order. The element index is the stage ID, and the element is
//
//	.metadata <id> { "<name>", .b32 <id>, .metadata_label "iket_stage_<id>" }
//
// Stage IDs must be trace.mark event-ids in [0, [MaxTraceMarkEventID]].
// Names must be valid event names (see [Names]) in printable ASCII
// without '"' or '\'.
// Only domain [TraceMarkDomain] is defined by PTX ISA 9.5, and only
// sm_107f-family targets accept it.
func FormatPTXMetadataSection(domain int, stages map[int]string) (string, error) {
	if domain < 0 || int64(domain) > math.MaxUint32 {
		return "", fmt.Errorf("iket: metadata domain %d out of range", domain)
	}
	if len(stages) == 0 {
		return "", errors.New("iket: metadata section needs at least one stage")
	}
	ids := make([]int, 0, len(stages))
	for id, name := range stages {
		if id < 0 || id > MaxTraceMarkEventID {
			return "", fmt.Errorf("iket: stage id %d outside trace.mark event-id range [0, %d]", id, MaxTraceMarkEventID)
		}
		if err := validateName("stage", name); err != nil {
			return "", err
		}
		for i := 0; i < len(name); i++ {
			if c := name[i]; c > 0x7e || c == '"' || c == '\\' {
				return "", fmt.Errorf("iket: stage name %q is not printable ASCII without quote or backslash", name)
			}
		}
		ids = append(ids, id)
	}
	slices.Sort(ids)
	var b strings.Builder
	fmt.Fprintf(&b, ".metadata_section {\n\t.metadata_domain %d\n", domain)
	for _, id := range ids {
		fmt.Fprintf(&b, "\t.metadata %d { \"%s\", .b32 %d, .metadata_label \"%s\" }\n", id, stages[id], id, PTXMetadataLabel(id))
	}
	b.WriteString("}\n")
	return b.String(), nil
}

// traceMarkLabelRE matches a trace.mark instruction whose event-label is a
// [PTXMetadataLabel] and captures the stage ID.
var traceMarkLabelRE = regexp.MustCompile(`\btrace\.mark[.a-z0-9]*[ \t][^;]*\biket_stage_([0-9]+)[ \t]*;`)

// InsertPTXMetadataSection returns a copy of ptx with a .metadata_section in
// domain [TraceMarkDomain] naming the stages its trace.mark instructions
// label ([PTXMetadataLabel]), formatted by [FormatPTXMetadataSection] and
// placed after the module's .address_size directive, or after its .target
// directive when it has none. It is how a module compiled from [Header]
// gets the section its trace.mark labels name: nvcc and NVRTC 13.5 accept
// a file-scope asm() holding the section but drop it from the device PTX.
//
// Stages that no trace.mark labels are left out: ptxas 13.5 crashes on a
// .metadata_label that no instruction references. A module without
// trace.mark is returned unchanged.
//
// It reports an error if a trace.mark label has no entry in stages, if ptx
// already has a .metadata_section, or if ptx has no .target directive.
func InsertPTXMetadataSection(ptx []byte, stages map[int]string) ([]byte, error) {
	switch _, err := ParsePTXMetadataSection(ptx); {
	case err == nil:
		return nil, errors.New("iket: insert metadata section: ptx already has a .metadata_section")
	case !errors.Is(err, ErrNoPTXMetadataSection):
		return nil, fmt.Errorf("iket: insert metadata section: %w", err)
	}
	used := make(map[int]string)
	for _, m := range traceMarkLabelRE.FindAllSubmatch(ptx, -1) {
		id, err := strconv.Atoi(string(m[1]))
		if err != nil {
			return nil, fmt.Errorf("iket: insert metadata section: label %s: %w", m[0], err)
		}
		name, ok := stages[id]
		if !ok {
			return nil, fmt.Errorf("iket: insert metadata section: trace.mark label %s has no stage name", PTXMetadataLabel(id))
		}
		used[id] = name
	}
	if len(used) == 0 {
		return slices.Clone(ptx), nil
	}
	section, err := FormatPTXMetadataSection(TraceMarkDomain, used)
	if err != nil {
		return nil, fmt.Errorf("iket: insert metadata section: %w", err)
	}
	at, off := -1, 0
	for line := range strings.Lines(string(ptx)) {
		off += len(line)
		switch f := strings.Fields(line); {
		case len(f) == 0:
		case f[0] == ".target" && at < 0, f[0] == ".address_size":
			at = off
		}
	}
	if at < 0 {
		return nil, errors.New("iket: insert metadata section: no .target directive in ptx")
	}
	out := make([]byte, 0, len(ptx)+len(section)+2)
	out = append(out, ptx[:at]...)
	if at > 0 && ptx[at-1] != '\n' {
		out = append(out, '\n')
	}
	out = append(out, '\n')
	out = append(out, section...)
	return append(out, ptx[at:]...), nil
}

// ParsePTXMetadataSection parses the .metadata_section directive of a PTX
// module and returns each element's index mapped to its element string, the
// first string in the element. For a section written by
// [FormatPTXMetadataSection] that is the stage ID to stage name table, which
// can be used as [LaunchInfo.Names] for the fallback path of
// iket_hw_trace_mark_b32.
//
// Parsing is strict: it reports a missing domain, an element without values,
// a duplicate element index, a duplicate label, a .metadata_index that does
// not refer to an earlier element, and a second .metadata_section.
// A module without a section yields [ErrNoPTXMetadataSection].
func ParsePTXMetadataSection(ptx []byte) (map[int]string, error) {
	p := &ptxParser{src: string(ptx)}
	var out map[int]string
	for {
		tok, err := p.next()
		if err != nil {
			return nil, err
		}
		if tok.kind == tokEOF {
			break
		}
		if tok.kind != tokWord || tok.text != ".metadata_section" {
			continue
		}
		if out != nil {
			return nil, errors.New("iket: more than one .metadata_section")
		}
		if out, err = p.section(); err != nil {
			return nil, fmt.Errorf("iket: parse .metadata_section: %w", err)
		}
	}
	if out == nil {
		return nil, ErrNoPTXMetadataSection
	}
	return out, nil
}

// section parses the body of a .metadata_section after the directive name.
func (p *ptxParser) section() (map[int]string, error) {
	if err := p.expect("{"); err != nil {
		return nil, err
	}
	if err := p.expect(".metadata_domain"); err != nil {
		return nil, err
	}
	if _, err := p.uint(); err != nil {
		return nil, fmt.Errorf("domain: %w", err)
	}
	elems := make(map[int]string)
	labels := make(map[string]int)
	for {
		tok, err := p.next()
		if err != nil {
			return nil, err
		}
		if tok.kind == tokPunct && tok.text == "}" {
			break
		}
		if tok.kind != tokWord || tok.text != ".metadata" {
			return nil, fmt.Errorf("line %d: got %q, want .metadata or }", tok.line, tok.text)
		}
		idx, err := p.uint()
		if err != nil {
			return nil, fmt.Errorf("element index: %w", err)
		}
		if _, ok := elems[idx]; ok {
			return nil, fmt.Errorf("line %d: duplicate element index %d", tok.line, idx)
		}
		if err := p.expect("{"); err != nil {
			return nil, err
		}
		name, err := p.str()
		if err != nil {
			return nil, fmt.Errorf("element %d string: %w", idx, err)
		}
		nvalues := 0
		for {
			tok, err := p.next()
			if err != nil {
				return nil, err
			}
			if tok.kind == tokPunct && tok.text == "}" {
				break
			}
			if tok.kind != tokPunct || tok.text != "," {
				return nil, fmt.Errorf("line %d: element %d: got %q, want , or }", tok.line, idx, tok.text)
			}
			if err := p.value(idx, elems, labels); err != nil {
				return nil, fmt.Errorf("element %d: %w", idx, err)
			}
			nvalues++
		}
		if nvalues == 0 {
			return nil, fmt.Errorf("element %d has no values", idx)
		}
		elems[idx] = name
	}
	if len(elems) == 0 {
		return nil, errors.New("no .metadata elements")
	}
	return elems, nil
}

// value parses one value of element idx.
func (p *ptxParser) value(idx int, elems map[int]string, labels map[string]int) error {
	tok, err := p.next()
	if err != nil {
		return err
	}
	switch {
	case tok.kind == tokString:
		return nil
	case tok.kind == tokWord && tok.text == ".b32":
		neg := false
		if t, err := p.peek(); err == nil && t.kind == tokPunct && t.text == "-" {
			p.next()
			neg = true
		}
		v, err := p.uint()
		if err != nil {
			return fmt.Errorf(".b32: %w", err)
		}
		if neg && v > 1<<31 {
			return fmt.Errorf(".b32: -%d out of range", v)
		}
		return nil
	case tok.kind == tokWord && tok.text == ".metadata_index":
		ref, err := p.uint()
		if err != nil {
			return fmt.Errorf(".metadata_index: %w", err)
		}
		if _, ok := elems[ref]; !ok {
			return fmt.Errorf("line %d: .metadata_index %d does not refer to an earlier element", tok.line, ref)
		}
		return nil
	case tok.kind == tokWord && tok.text == ".metadata_label":
		label, err := p.str()
		if err != nil {
			return fmt.Errorf(".metadata_label: %w", err)
		}
		if label == "" {
			return fmt.Errorf("line %d: empty .metadata_label", tok.line)
		}
		if prev, ok := labels[label]; ok {
			return fmt.Errorf("line %d: label %q already defined by element %d", tok.line, label, prev)
		}
		labels[label] = idx
		return nil
	}
	return fmt.Errorf("line %d: unexpected value %q", tok.line, tok.text)
}

type ptxTokKind int

const (
	tokEOF ptxTokKind = iota
	tokWord
	tokString
	tokPunct
)

type ptxTok struct {
	kind ptxTokKind
	text string // unquoted for tokString
	line int
}

// ptxParser tokenizes PTX source, skipping white space and comments.
type ptxParser struct {
	src    string
	pos    int
	line   int
	peeked *ptxTok
}

func (p *ptxParser) peek() (ptxTok, error) {
	if p.peeked == nil {
		t, err := p.scan()
		if err != nil {
			return ptxTok{}, err
		}
		p.peeked = &t
	}
	return *p.peeked, nil
}

func (p *ptxParser) next() (ptxTok, error) {
	if p.peeked != nil {
		t := *p.peeked
		p.peeked = nil
		return t, nil
	}
	return p.scan()
}

func (p *ptxParser) expect(text string) error {
	t, err := p.next()
	if err != nil {
		return err
	}
	if t.kind == tokString || t.text != text {
		return fmt.Errorf("line %d: got %q, want %q", t.line, t.text, text)
	}
	return nil
}

func (p *ptxParser) str() (string, error) {
	t, err := p.next()
	if err != nil {
		return "", err
	}
	if t.kind != tokString {
		return "", fmt.Errorf("line %d: got %q, want string", t.line, t.text)
	}
	return t.text, nil
}

// uint parses an unsigned PTX integer immediate: decimal, 0x hex, 0b
// binary or leading-zero octal, with an optional U suffix.
func (p *ptxParser) uint() (int, error) {
	t, err := p.next()
	if err != nil {
		return 0, err
	}
	if t.kind != tokWord {
		return 0, fmt.Errorf("line %d: got %q, want integer", t.line, t.text)
	}
	s := strings.TrimSuffix(strings.TrimSuffix(t.text, "U"), "u")
	if len(s) > 1 && s[0] == '0' && s[1] >= '0' && s[1] <= '7' {
		s = "0o" + s[1:]
	}
	v, err := strconv.ParseUint(s, 0, 32)
	if err != nil || strings.Contains(s, "_") {
		return 0, fmt.Errorf("line %d: bad integer %q", t.line, t.text)
	}
	return int(v), nil
}

func (p *ptxParser) scan() (ptxTok, error) {
	if p.line == 0 {
		p.line = 1
	}
	s := p.src
	for p.pos < len(s) {
		c := s[p.pos]
		switch {
		case c == '\n':
			p.line++
			p.pos++
		case c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v':
			p.pos++
		case strings.HasPrefix(s[p.pos:], "//"):
			if i := strings.IndexByte(s[p.pos:], '\n'); i >= 0 {
				p.pos += i
			} else {
				p.pos = len(s)
			}
		case strings.HasPrefix(s[p.pos:], "/*"):
			i := strings.Index(s[p.pos+2:], "*/")
			if i < 0 {
				return ptxTok{}, fmt.Errorf("iket: line %d: unterminated comment", p.line)
			}
			p.line += strings.Count(s[p.pos:p.pos+2+i], "\n")
			p.pos += i + 4
		case c == '"':
			start, line := p.pos+1, p.line
			for i := start; i < len(s); i++ {
				switch s[i] {
				case '"':
					p.pos = i + 1
					return ptxTok{kind: tokString, text: s[start:i], line: line}, nil
				case '\n':
					return ptxTok{}, fmt.Errorf("iket: line %d: newline in string", line)
				case '\\':
					return ptxTok{}, fmt.Errorf("iket: line %d: escape in string not supported", line)
				}
			}
			return ptxTok{}, fmt.Errorf("iket: line %d: unterminated string", line)
		case isPTXWordByte(c):
			start := p.pos
			for p.pos < len(s) && isPTXWordByte(s[p.pos]) {
				p.pos++
			}
			return ptxTok{kind: tokWord, text: s[start:p.pos], line: p.line}, nil
		default:
			p.pos++
			return ptxTok{kind: tokPunct, text: string(c), line: p.line}, nil
		}
	}
	return ptxTok{kind: tokEOF, line: p.line}, nil
}

func isPTXWordByte(c byte) bool {
	return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' ||
		c == '_' || c == '.' || c == '$' || c == '%'
}
