// SPDX-License-Identifier: Apache-2.0

package grammar

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

type symKind uint8

const (
	symByte        symKind = iota // exact single byte (val = 0..255)
	symByteSet                    // index into CFG.byteSets
	symNonTerminal                // index into CFG.rules
)

type cfgSymbol struct {
	kind symKind
	val  uint32
}

type cfgProd struct {
	lhs uint32
	rhs []cfgSymbol
}

type cfgRule struct {
	name  string
	prods []uint32 // indices into CFG.prods
}

// byteSet is a 256-bit set of byte values.
type byteSet [4]uint64

func (bs *byteSet) set(b byte) {
	bs[b>>6] |= 1 << (b & 63)
}

func (bs *byteSet) setRange(lo, hi byte) {
	for c := int(lo); c <= int(hi); c++ {
		bs[c>>6] |= 1 << uint(c&63)
	}
}

func (bs byteSet) has(b byte) bool {
	return (bs[b>>6] & (1 << (b & 63))) != 0
}

func (bs byteSet) empty() bool {
	return (bs[0] | bs[1] | bs[2] | bs[3]) == 0
}

func (bs *byteSet) orWith(other byteSet) {
	bs[0] |= other[0]
	bs[1] |= other[1]
	bs[2] |= other[2]
	bs[3] |= other[3]
}

// CFG is a compiled, immutable byte-level context-free grammar.
//
// A CFG is safe for concurrent use and can start any number of independent
// [CFGMatcher] instances via [CFG.Match].
type CFG struct {
	rules    []cfgRule  // rule 0 is always the augmented start rule "$start"
	prods    []cfgProd  // prod 0 is always "$start -> startRule"
	byteSets []byteSet  // deduplicated 256-bit byte classes
	nullable []bool     // nullable[ruleID] reports whether ruleID derives empty string
	startID  uint32     // user start rule ID (>= 1)
	initCol  *earleyCol // precomputed initial Earley column at pos 0
}

// StartRule returns the name of the grammar's start rule.
func (g *CFG) StartRule() string {
	if g == nil || int(g.startID) >= len(g.rules) {
		return ""
	}
	return g.rules[g.startID].name
}

// NumRules returns the number of user-defined and synthesized rules in g,
// excluding the internal augmented start rule.
func (g *CFG) NumRules() int {
	if g == nil || len(g.rules) <= 1 {
		return 0
	}
	return len(g.rules) - 1
}

// NumProductions returns the total number of productions in g, excluding the
// internal augmented start production.
func (g *CFG) NumProductions() int {
	if g == nil || len(g.prods) <= 1 {
		return 0
	}
	return len(g.prods) - 1
}

// RuleNames returns the names of user-defined rules in g (excluding internal
// synthetic rules starting with "$").
func (g *CFG) RuleNames() []string {
	if g == nil {
		return nil
	}
	var names []string
	for i := 1; i < len(g.rules); i++ {
		name := g.rules[i].name
		if !strings.HasPrefix(name, "$") {
			names = append(names, name)
		}
	}
	return names
}

func (g *CFG) matchesByte(sym cfgSymbol, b byte) bool {
	switch sym.kind {
	case symByte:
		return b == byte(sym.val)
	case symByteSet:
		return g.byteSets[sym.val].has(b)
	default:
		return false
	}
}

func (g *CFG) addSymbolBytes(dst *byteSet, sym cfgSymbol) {
	switch sym.kind {
	case symByte:
		dst.set(byte(sym.val))
	case symByteSet:
		dst.orWith(g.byteSets[sym.val])
	}
}

// cfgBuilder accumulates rules, productions, and deduplicated byte sets before
// finalizing and validating a CFG.
type cfgBuilder struct {
	rules        []cfgRule
	prods        []cfgProd
	ruleByName   map[string]uint32
	defined      map[uint32]bool
	byteSets     []byteSet
	byteSetIndex map[byteSet]uint32
	synthSeq     int
	utf8NonASCII uint32 // lazy shared rule ID for all valid 2..4 byte UTF-8
}

func newCFGBuilder() *cfgBuilder {
	b := &cfgBuilder{
		ruleByName:   make(map[string]uint32),
		defined:      make(map[uint32]bool),
		byteSetIndex: make(map[byteSet]uint32),
	}
	// Reserve rule 0 ("$start") and prod 0 ("$start -> <start>").
	b.rules = append(b.rules, cfgRule{name: "$start"})
	b.prods = append(b.prods, cfgProd{lhs: 0})
	b.rules[0].prods = []uint32{0}
	b.defined[0] = true
	return b
}

func (b *cfgBuilder) internRule(name string) uint32 {
	if id, ok := b.ruleByName[name]; ok {
		return id
	}
	id := uint32(len(b.rules))
	b.rules = append(b.rules, cfgRule{name: name})
	b.ruleByName[name] = id
	return id
}

func (b *cfgBuilder) newSynthRule(prefix string) uint32 {
	b.synthSeq++
	name := fmt.Sprintf("$%s_%d", prefix, b.synthSeq)
	id := b.internRule(name)
	b.defined[id] = true
	return id
}

func (b *cfgBuilder) addByteSet(bs byteSet) cfgSymbol {
	// Collapse singleton byteSet into symByte for speed.
	var single byte
	count := 0
	for w := 0; w < 4; w++ {
		if bs[w] == 0 {
			continue
		}
		for bit := 0; bit < 64; bit++ {
			if bs[w]&(1<<uint(bit)) != 0 {
				single = byte(w*64 + bit)
				count++
				if count > 1 {
					break
				}
			}
		}
		if count > 1 {
			break
		}
	}
	if count == 1 {
		return cfgSymbol{kind: symByte, val: uint32(single)}
	}
	if idx, ok := b.byteSetIndex[bs]; ok {
		return cfgSymbol{kind: symByteSet, val: idx}
	}
	idx := uint32(len(b.byteSets))
	b.byteSets = append(b.byteSets, bs)
	b.byteSetIndex[bs] = idx
	return cfgSymbol{kind: symByteSet, val: idx}
}

func (b *cfgBuilder) byteSym(c byte) cfgSymbol {
	return cfgSymbol{kind: symByte, val: uint32(c)}
}

func (b *cfgBuilder) byteRangeSym(lo, hi byte) cfgSymbol {
	if lo == hi {
		return b.byteSym(lo)
	}
	var bs byteSet
	bs.setRange(lo, hi)
	return b.addByteSet(bs)
}

func (b *cfgBuilder) ruleSym(id uint32) cfgSymbol {
	return cfgSymbol{kind: symNonTerminal, val: id}
}

func (b *cfgBuilder) literalSyms(s string) []cfgSymbol {
	syms := make([]cfgSymbol, len(s))
	for i := 0; i < len(s); i++ {
		syms[i] = b.byteSym(s[i])
	}
	return syms
}

func (b *cfgBuilder) addProd(lhs uint32, rhs ...cfgSymbol) uint32 {
	copied := make([]cfgSymbol, len(rhs))
	copy(copied, rhs)
	pid := uint32(len(b.prods))
	b.prods = append(b.prods, cfgProd{lhs: lhs, rhs: copied})
	b.rules[lhs].prods = append(b.rules[lhs].prods, pid)
	return pid
}

// utf8NonASCIIRule returns a shared rule matching any single valid 2-, 3-, or
// 4-byte UTF-8 sequence (U+0080..U+10FFFF excluding UTF-16 surrogates).
func (b *cfgBuilder) utf8NonASCIIRule() uint32 {
	if b.utf8NonASCII != 0 {
		return b.utf8NonASCII
	}
	id := b.newSynthRule("utf8")
	cont := b.byteRangeSym(0x80, 0xBF)

	// 2-byte: U+0080..U+07FF
	b.addProd(id, b.byteRangeSym(0xC2, 0xDF), cont)

	// 3-byte: U+0800..U+D7FF and U+E000..U+FFFF
	b.addProd(id, b.byteSym(0xE0), b.byteRangeSym(0xA0, 0xBF), cont)
	b.addProd(id, b.byteRangeSym(0xE1, 0xEC), cont, cont)
	b.addProd(id, b.byteSym(0xED), b.byteRangeSym(0x80, 0x9F), cont)
	b.addProd(id, b.byteRangeSym(0xEE, 0xEF), cont, cont)

	// 4-byte: U+10000..U+10FFFF
	b.addProd(id, b.byteSym(0xF0), b.byteRangeSym(0x90, 0xBF), cont, cont)
	b.addProd(id, b.byteRangeSym(0xF1, 0xF3), cont, cont, cont)
	b.addProd(id, b.byteSym(0xF4), b.byteRangeSym(0x80, 0x8F), cont, cont)

	b.utf8NonASCII = id
	return id
}

// runeRange represents an inclusive range of Unicode scalar values [lo, hi].
type runeRange struct {
	lo, hi rune
}

// byteRangeSeq represents a fixed-length sequence of inclusive byte ranges.
type byteRangeSeq [][2]byte

// emitRuneRanges compiles a sorted, non-overlapping slice of Unicode scalar
// ranges into a single cfgSymbol (an inline symByte/symByteSet if ASCII-only,
// or a synthetic non-terminal rule emitting exact valid UTF-8 byte sequences).
func (b *cfgBuilder) emitRuneRanges(ranges []runeRange) (cfgSymbol, error) {
	if len(ranges) == 0 {
		return cfgSymbol{}, fmt.Errorf("cudagrammar: empty character class")
	}
	var ascii byteSet
	hasASCII := false
	var nonASCII []runeRange
	for _, r := range ranges {
		lo, hi := r.lo, r.hi
		if lo < 0 {
			lo = 0
		}
		if hi > utf8.MaxRune {
			hi = utf8.MaxRune
		}
		if lo > hi {
			continue
		}
		if lo <= 0x7F {
			ahi := hi
			if ahi > 0x7F {
				ahi = 0x7F
			}
			ascii.setRange(byte(lo), byte(ahi))
			hasASCII = true
		}
		if hi >= 0x80 {
			nlo := lo
			if nlo < 0x80 {
				nlo = 0x80
			}
			// Exclude UTF-16 surrogates [0xD800, 0xDFFF].
			if nlo <= 0xD7FF {
				nhi := hi
				if nhi > 0xD7FF {
					nhi = 0xD7FF
				}
				if nlo <= nhi {
					nonASCII = append(nonASCII, runeRange{nlo, nhi})
				}
			}
			if hi >= 0xE000 {
				nlo2 := nlo
				if nlo2 < 0xE000 {
					nlo2 = 0xE000
				}
				if nlo2 <= hi {
					nonASCII = append(nonASCII, runeRange{nlo2, hi})
				}
			}
		}
	}
	if !hasASCII && len(nonASCII) == 0 {
		return cfgSymbol{}, fmt.Errorf("cudagrammar: empty character class")
	}
	if len(nonASCII) == 0 {
		return b.addByteSet(ascii), nil
	}

	// Fast path: full non-ASCII range (U+0080..U+D7FF, U+E000..U+10FFFF), which
	// occurs for every ASCII-only negated character class like [^"\\\x00-\x1f].
	isFullNonASCII := len(nonASCII) == 2 &&
		nonASCII[0].lo == 0x80 && nonASCII[0].hi == 0xD7FF &&
		nonASCII[1].lo == 0xE000 && nonASCII[1].hi == utf8.MaxRune

	if !hasASCII && isFullNonASCII {
		return b.ruleSym(b.utf8NonASCIIRule()), nil
	}

	rid := b.newSynthRule("cclass")
	if hasASCII {
		b.addProd(rid, b.addByteSet(ascii))
	}
	if isFullNonASCII {
		b.addProd(rid, b.ruleSym(b.utf8NonASCIIRule()))
	} else {
		for _, rr := range nonASCII {
			for _, seq := range utf8RangeSeqs(rr.lo, rr.hi) {
				syms := make([]cfgSymbol, len(seq))
				for i, br := range seq {
					syms[i] = b.byteRangeSym(br[0], br[1])
				}
				b.addProd(rid, syms...)
			}
		}
	}
	return b.ruleSym(rid), nil
}

// utf8RangeSeqs decomposes [lo, hi] (valid non-surrogate Unicode scalar values)
// into exact byte-range sequences matching the UTF-8 encoding of [lo, hi].
func utf8RangeSeqs(lo, hi rune) []byteRangeSeq {
	var out []byteRangeSeq
	var split func(a, b rune)
	split = func(a, b rune) {
		if a > b {
			return
		}
		// Split at UTF-8 byte-length boundaries.
		for _, maxR := range []rune{0x7F, 0x7FF, 0xFFFF} {
			if a <= maxR && b > maxR {
				split(a, maxR)
				split(maxR+1, b)
				return
			}
		}
		// Now a and b have the same UTF-8 encoded length.
		var abuf, bbuf [4]byte
		n := utf8.EncodeRune(abuf[:], a)
		utf8.EncodeRune(bbuf[:], b)
		out = append(out, splitUTF8Bytes(abuf[:n], bbuf[:n])...)
	}
	split(lo, hi)
	return out
}

// splitUTF8Bytes decomposes the byte-lexicographic interval [a, b] (same length)
// into disjoint Cartesian products of per-position byte ranges.
func splitUTF8Bytes(a, b []byte) []byteRangeSeq {
	n := len(a)
	if n == 1 {
		return []byteRangeSeq{{{a[0], b[0]}}}
	}
	if a[0] == b[0] {
		subs := splitUTF8Bytes(a[1:], b[1:])
		res := make([]byteRangeSeq, len(subs))
		for i, s := range subs {
			seq := make(byteRangeSeq, n)
			seq[0] = [2]byte{a[0], a[0]}
			copy(seq[1:], s)
			res[i] = seq
		}
		return res
	}
	// Check if a[1:] is all 0x80 and b[1:] is all 0xBF.
	aMin, bMax := true, true
	for i := 1; i < n; i++ {
		if a[i] != 0x80 {
			aMin = false
		}
		if b[i] != 0xBF {
			bMax = false
		}
	}
	if aMin && bMax {
		seq := make(byteRangeSeq, n)
		seq[0] = [2]byte{a[0], b[0]}
		for i := 1; i < n; i++ {
			seq[i] = [2]byte{0x80, 0xBF}
		}
		return []byteRangeSeq{seq}
	}

	var res []byteRangeSeq
	midLo := a[0]
	midHi := b[0]

	if !aMin {
		hiTail := make([]byte, n-1)
		for i := range hiTail {
			hiTail[i] = 0xBF
		}
		for _, s := range splitUTF8Bytes(a[1:], hiTail) {
			seq := make(byteRangeSeq, n)
			seq[0] = [2]byte{a[0], a[0]}
			copy(seq[1:], s)
			res = append(res, seq)
		}
		midLo++
	}
	if !bMax {
		midHi--
	}
	if midLo <= midHi {
		seq := make(byteRangeSeq, n)
		seq[0] = [2]byte{midLo, midHi}
		for i := 1; i < n; i++ {
			seq[i] = [2]byte{0x80, 0xBF}
		}
		res = append(res, seq)
	}
	if !bMax {
		loTail := make([]byte, n-1)
		for i := range loTail {
			loTail[i] = 0x80
		}
		for _, s := range splitUTF8Bytes(loTail, b[1:]) {
			seq := make(byteRangeSeq, n)
			seq[0] = [2]byte{b[0], b[0]}
			copy(seq[1:], s)
			res = append(res, seq)
		}
	}
	return res
}

func normalizeRuneRanges(ranges []runeRange) []runeRange {
	if len(ranges) == 0 {
		return nil
	}
	sort.Slice(ranges, func(i, j int) bool {
		if ranges[i].lo != ranges[j].lo {
			return ranges[i].lo < ranges[j].lo
		}
		return ranges[i].hi < ranges[j].hi
	})
	merged := ranges[:0]
	for _, r := range ranges {
		if len(merged) == 0 || r.lo > merged[len(merged)-1].hi+1 {
			merged = append(merged, r)
		} else if r.hi > merged[len(merged)-1].hi {
			merged[len(merged)-1].hi = r.hi
		}
	}
	return merged
}

func invertRuneRanges(excluded []runeRange) []runeRange {
	excl := normalizeRuneRanges(excluded)
	var out []runeRange
	cur := rune(0)
	for _, r := range excl {
		if cur < r.lo {
			out = append(out, runeRange{cur, r.lo - 1})
		}
		if r.hi >= utf8.MaxRune {
			cur = utf8.MaxRune + 1
			break
		}
		if r.hi+1 > cur {
			cur = r.hi + 1
		}
	}
	if cur <= utf8.MaxRune {
		out = append(out, runeRange{cur, utf8.MaxRune})
	}
	return out
}

// build validates all rules in b, computes nullability, checks for undefined
// non-terminals, empty rules, unguarded empty cycles, and unproductive rules,
// and returns the immutable CFG.
func (b *cfgBuilder) build(startID uint32) (*CFG, error) {
	if int(startID) <= 0 || int(startID) >= len(b.rules) {
		return nil, fmt.Errorf("cudagrammar: invalid start rule")
	}

	// Check undefined non-terminals and empty rules.
	for i := 1; i < len(b.rules); i++ {
		rid := uint32(i)
		if !b.defined[rid] {
			return nil, fmt.Errorf("cudagrammar: undefined non-terminal %q", b.rules[rid].name)
		}
		if len(b.rules[rid].prods) == 0 {
			return nil, fmt.Errorf("cudagrammar: empty rule %q", b.rules[rid].name)
		}
	}

	// Wire augmented start rule: $start -> startID.
	b.prods[0] = cfgProd{lhs: 0, rhs: []cfgSymbol{{kind: symNonTerminal, val: startID}}}

	numRules := len(b.rules)

	// 1. Compute nullable fixpoint.
	nullable := make([]bool, numRules)
	for changed := true; changed; {
		changed = false
		for _, p := range b.prods {
			if nullable[p.lhs] {
				continue
			}
			allNull := true
			for _, sym := range p.rhs {
				if sym.kind != symNonTerminal || !nullable[sym.val] {
					allNull = false
					break
				}
			}
			if allNull {
				nullable[p.lhs] = true
				changed = true
			}
		}
	}

	// 2. Detect unguarded empty cycles (A =>+ A consuming zero bytes).
	// Edge A -> B exists if A has a production containing B where all sibling
	// symbols in that production are nullable.
	adj := make([][]uint32, numRules)
	for _, p := range b.prods {
		if p.lhs == 0 {
			continue
		}
		// Count non-nullable symbols in rhs.
		nonNullCount := 0
		nonNullIdx := -1
		for i, sym := range p.rhs {
			if sym.kind != symNonTerminal || !nullable[sym.val] {
				nonNullCount++
				nonNullIdx = i
			}
		}
		if nonNullCount == 0 {
			// Every symbol in rhs is a nullable non-terminal: all siblings of
			// each symbol are nullable.
			for _, sym := range p.rhs {
				if sym.kind == symNonTerminal {
					adj[p.lhs] = append(adj[p.lhs], sym.val)
				}
			}
		} else if nonNullCount == 1 {
			// Only rhs[nonNullIdx] is non-nullable; if it is a non-terminal,
			// all its siblings are nullable.
			sym := p.rhs[nonNullIdx]
			if sym.kind == symNonTerminal {
				adj[p.lhs] = append(adj[p.lhs], sym.val)
			}
		}
	}
	// DFS 3-color cycle detection.
	color := make([]uint8, numRules) // 0=unvisited, 1=visiting, 2=done
	var dfsCycle func(u uint32) error
	dfsCycle = func(u uint32) error {
		color[u] = 1
		for _, v := range adj[u] {
			if color[v] == 1 {
				return fmt.Errorf("cudagrammar: unguarded empty cycle involving rule %q", b.rules[v].name)
			}
			if color[v] == 0 {
				if err := dfsCycle(v); err != nil {
					return err
				}
			}
		}
		color[u] = 2
		return nil
	}
	for i := 1; i < numRules; i++ {
		if color[i] == 0 {
			if err := dfsCycle(uint32(i)); err != nil {
				return nil, err
			}
		}
	}

	// 3. Check productivity (can derive at least one finite byte string).
	productive := make([]bool, numRules)
	for changed := true; changed; {
		changed = false
		for _, p := range b.prods {
			if productive[p.lhs] {
				continue
			}
			ok := true
			for _, sym := range p.rhs {
				if sym.kind == symNonTerminal && !productive[sym.val] {
					ok = false
					break
				}
			}
			if ok {
				productive[p.lhs] = true
				changed = true
			}
		}
	}
	if !productive[startID] {
		return nil, fmt.Errorf("cudagrammar: start rule %q cannot derive any finite string", b.rules[startID].name)
	}
	// Check reachable rules are productive.
	reachable := make([]bool, numRules)
	queue := []uint32{startID}
	reachable[startID] = true
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		if !productive[u] {
			return nil, fmt.Errorf("cudagrammar: rule %q cannot derive any finite string", b.rules[u].name)
		}
		for _, pid := range b.rules[u].prods {
			for _, sym := range b.prods[pid].rhs {
				if sym.kind == symNonTerminal && !reachable[sym.val] {
					reachable[sym.val] = true
					queue = append(queue, sym.val)
				}
			}
		}
	}

	g := &CFG{
		rules:    b.rules,
		prods:    b.prods,
		byteSets: b.byteSets,
		nullable: nullable,
		startID:  startID,
	}
	initCol, err := g.buildInitialCol()
	if err != nil {
		return nil, err
	}
	g.initCol = initCol
	return g, nil
}

// CompileCFG parses a GBNF/EBNF context-free grammar into an immutable [CFG].
//
// Supported syntax:
//   - Rules: `name ::= alt1 | alt2` (rules may span multiple lines)
//   - Quoted string literals `"..."` with escapes (`\"`, `\\`, `\n`, `\r`, `\t`,
//     `\b`, `\f`, `\/`, `\xNN`, `\uNNNN`, `\UNNNNNNNN`); `""` denotes epsilon
//   - Positive and negated character classes `[a-z0-9_]`, `[^"\\]`
//   - Grouping `(...)` and quantifiers `?`, `*`, `+`
//   - Line comments `# ...`
//
// If a rule named "root" is defined it is used as the start rule; otherwise the
// first defined rule is the start rule. Undefined non-terminals, empty rules,
// malformed syntax, unproductive rules, and unguarded empty cycles are rejected
// with an error.
func CompileCFG(gbnf string) (*CFG, error) {
	p := &gbnfParser{
		src: gbnf,
		b:   newCFGBuilder(),
	}
	return p.parse()
}

type gbnfParser struct {
	src        string
	pos        int
	b          *cfgBuilder
	firstRule  uint32
	hasRoot    bool
	rootRuleID uint32
}

func (p *gbnfParser) eof() bool { return p.pos >= len(p.src) }

func (p *gbnfParser) peek() byte {
	if p.pos >= len(p.src) {
		return 0
	}
	return p.src[p.pos]
}

func (p *gbnfParser) errf(format string, args ...any) error {
	line, col := 1, 1
	for i := 0; i < p.pos && i < len(p.src); i++ {
		if p.src[i] == '\n' {
			line++
			col = 1
		} else {
			col++
		}
	}
	return fmt.Errorf("cudagrammar: gbnf %d:%d: %s", line, col, fmt.Sprintf(format, args...))
}

func (p *gbnfParser) skipWSAndComments() {
	for !p.eof() {
		c := p.src[p.pos]
		if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
			p.pos++
			continue
		}
		if c == '#' {
			for !p.eof() && p.src[p.pos] != '\n' {
				p.pos++
			}
			continue
		}
		break
	}
}

func (p *gbnfParser) skipHorizSpace() {
	for !p.eof() && (p.src[p.pos] == ' ' || p.src[p.pos] == '\t') {
		p.pos++
	}
}

func isIdentStart(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
}

func isIdentCont(c byte) bool {
	return isIdentStart(c) || (c >= '0' && c <= '9') || c == '-'
}

// isRuleStartAt reports whether p.pos begins a `<ident> ::=` rule header.
func (p *gbnfParser) isRuleStartAt() bool {
	i := p.pos
	if i >= len(p.src) || !isIdentStart(p.src[i]) {
		return false
	}
	i++
	for i < len(p.src) && isIdentCont(p.src[i]) {
		i++
	}
	for i < len(p.src) && (p.src[i] == ' ' || p.src[i] == '\t') {
		i++
	}
	return i+3 <= len(p.src) && p.src[i:i+3] == "::="
}

func (p *gbnfParser) parseIdent() (string, error) {
	if p.eof() || !isIdentStart(p.src[p.pos]) {
		return "", p.errf("expected rule identifier")
	}
	start := p.pos
	p.pos++
	for !p.eof() && isIdentCont(p.src[p.pos]) {
		p.pos++
	}
	return p.src[start:p.pos], nil
}

func (p *gbnfParser) parse() (*CFG, error) {
	p.skipWSAndComments()
	if p.eof() {
		return nil, fmt.Errorf("cudagrammar: empty gbnf grammar")
	}

	for !p.eof() {
		name, err := p.parseIdent()
		if err != nil {
			return nil, err
		}
		p.skipHorizSpace()
		if p.pos+3 > len(p.src) || p.src[p.pos:p.pos+3] != "::=" {
			return nil, p.errf("expected '::=' after rule %q", name)
		}
		p.pos += 3

		rid := p.b.internRule(name)
		if p.b.defined[rid] {
			return nil, p.errf("duplicate rule %q", name)
		}
		p.b.defined[rid] = true
		if p.firstRule == 0 {
			p.firstRule = rid
		}
		if name == "root" {
			p.hasRoot = true
			p.rootRuleID = rid
		}

		p.skipWSAndComments()
		if p.eof() || p.isRuleStartAt() {
			return nil, p.errf("empty rule %q", name)
		}

		alts, err := p.parseAlts(false)
		if err != nil {
			return nil, err
		}
		if len(alts) == 0 {
			return nil, p.errf("empty rule %q", name)
		}
		for _, seq := range alts {
			p.b.addProd(rid, seq...)
		}
		p.skipWSAndComments()
	}

	startID := p.firstRule
	if p.hasRoot {
		startID = p.rootRuleID
	}
	return p.b.build(startID)
}

func (p *gbnfParser) parseAlts(inGroup bool) ([][]cfgSymbol, error) {
	var alts [][]cfgSymbol
	for {
		seq, hasTerms, err := p.parseSeq(inGroup)
		if err != nil {
			return nil, err
		}
		if !hasTerms {
			return nil, p.errf("empty alternative")
		}
		alts = append(alts, seq)

		p.skipWSAndComments()
		if !p.eof() && p.src[p.pos] == '|' {
			p.pos++
			p.skipWSAndComments()
			if p.eof() || (inGroup && p.src[p.pos] == ')') || (!inGroup && p.isRuleStartAt()) {
				return nil, p.errf("trailing '|' with empty alternative")
			}
			continue
		}
		break
	}
	return alts, nil
}

func (p *gbnfParser) parseSeq(inGroup bool) ([]cfgSymbol, bool, error) {
	var syms []cfgSymbol
	hasTerms := false
	for {
		p.skipWSAndComments()
		if p.eof() {
			break
		}
		c := p.src[p.pos]
		if c == '|' {
			break
		}
		if c == ')' {
			if !inGroup {
				return nil, false, p.errf("unexpected ')'")
			}
			break
		}
		if !inGroup && p.isRuleStartAt() {
			break
		}

		atomSyms, err := p.parseTerm()
		if err != nil {
			return nil, false, err
		}
		hasTerms = true
		syms = append(syms, atomSyms...)
	}
	return syms, hasTerms, nil
}

func (p *gbnfParser) parseTerm() ([]cfgSymbol, error) {
	atomSyms, err := p.parseAtom()
	if err != nil {
		return nil, err
	}
	// Quantifiers immediately follow the atom (no newline required; optional space not allowed in strict GBNF,
	// wait: check immediate next char for ?, *, +).
	if !p.eof() {
		q := p.src[p.pos]
		if q == '?' || q == '*' || q == '+' {
			p.pos++
			// Reject stacked quantifiers like a** or a+?.
			if !p.eof() && (p.src[p.pos] == '?' || p.src[p.pos] == '*' || p.src[p.pos] == '+') {
				return nil, p.errf("unexpected repeated quantifier %q", p.src[p.pos])
			}
			return p.applyQuantifier(atomSyms, q), nil
		}
	}
	return atomSyms, nil
}

func (p *gbnfParser) applyQuantifier(atom []cfgSymbol, q byte) []cfgSymbol {
	switch q {
	case '?':
		rid := p.b.newSynthRule("opt")
		p.b.addProd(rid) // epsilon
		p.b.addProd(rid, atom...)
		return []cfgSymbol{p.b.ruleSym(rid)}
	case '*':
		// Left-recursive: R ::= ε | R atom (O(1) items per byte in Earley!)
		rid := p.b.newSynthRule("star")
		p.b.addProd(rid) // epsilon
		rhs := make([]cfgSymbol, 0, 1+len(atom))
		rhs = append(rhs, p.b.ruleSym(rid))
		rhs = append(rhs, atom...)
		p.b.addProd(rid, rhs...)
		return []cfgSymbol{p.b.ruleSym(rid)}
	case '+':
		// Left-recursive: R ::= atom | R atom (O(1) items per byte in Earley!)
		rid := p.b.newSynthRule("plus")
		p.b.addProd(rid, atom...)
		rhs := make([]cfgSymbol, 0, 1+len(atom))
		rhs = append(rhs, p.b.ruleSym(rid))
		rhs = append(rhs, atom...)
		p.b.addProd(rid, rhs...)
		return []cfgSymbol{p.b.ruleSym(rid)}
	}
	return atom
}

func (p *gbnfParser) parseAtom() ([]cfgSymbol, error) {
	if p.eof() {
		return nil, p.errf("unexpected end of input")
	}
	c := p.src[p.pos]
	switch {
	case c == '"':
		s, err := p.parseStringLiteral()
		if err != nil {
			return nil, err
		}
		return p.b.literalSyms(s), nil
	case c == '[':
		sym, err := p.parseCharClass()
		if err != nil {
			return nil, err
		}
		return []cfgSymbol{sym}, nil
	case c == '(':
		p.pos++
		p.skipWSAndComments()
		if !p.eof() && p.src[p.pos] == ')' {
			return nil, p.errf("empty group '()'")
		}
		alts, err := p.parseAlts(true)
		if err != nil {
			return nil, err
		}
		p.skipWSAndComments()
		if p.eof() || p.src[p.pos] != ')' {
			return nil, p.errf("expected ')' to close group")
		}
		p.pos++
		if len(alts) == 1 {
			return alts[0], nil
		}
		rid := p.b.newSynthRule("grp")
		for _, seq := range alts {
			p.b.addProd(rid, seq...)
		}
		return []cfgSymbol{p.b.ruleSym(rid)}, nil
	case isIdentStart(c):
		name, err := p.parseIdent()
		if err != nil {
			return nil, err
		}
		rid := p.b.internRule(name)
		return []cfgSymbol{p.b.ruleSym(rid)}, nil
	default:
		return nil, p.errf("unexpected character %q", c)
	}
}

func (p *gbnfParser) parseStringLiteral() (string, error) {
	p.pos++ // skip opening '"'
	var sb strings.Builder
	for !p.eof() {
		c := p.src[p.pos]
		if c == '"' {
			p.pos++
			return sb.String(), nil
		}
		if c == '\n' || c == '\r' {
			return "", p.errf("unterminated string literal")
		}
		if c == '\\' {
			r, rawByte, isRawByte, err := p.parseEscape(false)
			if err != nil {
				return "", err
			}
			if isRawByte {
				sb.WriteByte(rawByte)
			} else {
				sb.WriteRune(r)
			}
			continue
		}
		r, sz := utf8.DecodeRuneInString(p.src[p.pos:])
		if r == utf8.RuneError && sz == 1 {
			return "", p.errf("invalid UTF-8 byte 0x%02x in string literal", p.src[p.pos])
		}
		sb.WriteRune(r)
		p.pos += sz
	}
	return "", p.errf("unterminated string literal")
}

func (p *gbnfParser) parseEscape(inClass bool) (r rune, rawByte byte, isRawByte bool, err error) {
	p.pos++ // skip '\\'
	if p.eof() {
		return 0, 0, false, p.errf("unterminated escape sequence")
	}
	c := p.src[p.pos]
	p.pos++
	switch c {
	case '"':
		return '"', 0, false, nil
	case '\\':
		return '\\', 0, false, nil
	case '/':
		return '/', 0, false, nil
	case 'n':
		return '\n', 0, false, nil
	case 'r':
		return '\r', 0, false, nil
	case 't':
		return '\t', 0, false, nil
	case 'b':
		return '\b', 0, false, nil
	case 'f':
		return '\f', 0, false, nil
	case ']', '-', '^':
		if inClass {
			return rune(c), 0, false, nil
		}
		return 0, 0, false, p.errf("unknown escape '\\%c'", c)
	case 'x':
		v, err := p.parseHex(2)
		if err != nil {
			return 0, 0, false, err
		}
		if inClass {
			return rune(v), 0, false, nil
		}
		return 0, byte(v), true, nil
	case 'u':
		v, err := p.parseHex(4)
		if err != nil {
			return 0, 0, false, err
		}
		if v >= 0xD800 && v <= 0xDFFF {
			return 0, 0, false, p.errf("invalid surrogate escape \\u%04x", v)
		}
		return rune(v), 0, false, nil
	case 'U':
		v, err := p.parseHex(8)
		if err != nil {
			return 0, 0, false, err
		}
		if v > utf8.MaxRune || (v >= 0xD800 && v <= 0xDFFF) {
			return 0, 0, false, p.errf("invalid Unicode scalar value \\U%08x", v)
		}
		return rune(v), 0, false, nil
	default:
		return 0, 0, false, p.errf("unknown escape '\\%c'", c)
	}
}

func (p *gbnfParser) parseHex(n int) (uint64, error) {
	if p.pos+n > len(p.src) {
		return 0, p.errf("truncated hex escape")
	}
	hexStr := p.src[p.pos : p.pos+n]
	v, err := strconv.ParseUint(hexStr, 16, 32)
	if err != nil {
		return 0, p.errf("invalid hex escape %q", hexStr)
	}
	p.pos += n
	return v, nil
}

func (p *gbnfParser) parseCharClass() (cfgSymbol, error) {
	p.pos++ // skip '['
	negated := false
	if !p.eof() && p.src[p.pos] == '^' {
		negated = true
		p.pos++
	}
	if !p.eof() && p.src[p.pos] == ']' {
		return cfgSymbol{}, p.errf("empty character class")
	}

	var ranges []runeRange
	for !p.eof() && p.src[p.pos] != ']' {
		lo, err := p.parseClassRune()
		if err != nil {
			return cfgSymbol{}, err
		}
		if !p.eof() && p.src[p.pos] == '-' && p.pos+1 < len(p.src) && p.src[p.pos+1] != ']' {
			p.pos++ // skip '-'
			hi, err := p.parseClassRune()
			if err != nil {
				return cfgSymbol{}, err
			}
			if lo > hi {
				return cfgSymbol{}, p.errf("reversed character range %q-%q", lo, hi)
			}
			ranges = append(ranges, runeRange{lo, hi})
		} else {
			ranges = append(ranges, runeRange{lo, lo})
		}
	}
	if p.eof() || p.src[p.pos] != ']' {
		return cfgSymbol{}, p.errf("unterminated character class")
	}
	p.pos++ // skip ']'

	if len(ranges) == 0 {
		return cfgSymbol{}, p.errf("empty character class")
	}
	if negated {
		ranges = invertRuneRanges(ranges)
	} else {
		ranges = normalizeRuneRanges(ranges)
	}
	return p.b.emitRuneRanges(ranges)
}

func (p *gbnfParser) parseClassRune() (rune, error) {
	if p.eof() {
		return 0, p.errf("unterminated character class")
	}
	if p.src[p.pos] == '\\' {
		r, _, _, err := p.parseEscape(true)
		return r, err
	}
	r, sz := utf8.DecodeRuneInString(p.src[p.pos:])
	if r == utf8.RuneError && sz == 1 {
		return 0, p.errf("invalid UTF-8 byte 0x%02x in character class", p.src[p.pos])
	}
	p.pos += sz
	return r, nil
}
