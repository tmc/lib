// SPDX-License-Identifier: Apache-2.0

package grammar

import (
	"encoding/binary"
	"fmt"
	"sort"
)

// maxEarleyColumnItems bounds the number of deduplicated Earley items allowed
// in a single chart column so pathological ambiguous inputs fail closed rather
// than exhausting memory.
const maxEarleyColumnItems = 65536

type earleyItem struct {
	prod   uint32
	dot    uint32
	origin uint32
}

// earleyCol holds the closed Earley state set at a single byte offset.
// Once constructed and placed into a CFGMatcher's chart, an earleyCol is
// immutable and safely shared across clones and checkpoints.
type earleyCol struct {
	items     []earleyItem
	scanItems []earleyItem
	waiters   map[uint32][]earleyItem // awaited non-terminal rule ID -> items in this column
	waitKeys  []uint32                // keys with non-empty slices in waiters (for scratch reuse)
	nextBytes byteSet
	canFinish bool
}

func newEarleyCol() *earleyCol {
	return &earleyCol{
		waiters: make(map[uint32][]earleyItem),
	}
}

func (c *earleyCol) reset() {
	for _, k := range c.waitKeys {
		c.waiters[k] = c.waiters[k][:0]
	}
	c.waitKeys = c.waitKeys[:0]
	c.items = c.items[:0]
	c.scanItems = c.scanItems[:0]
	c.nextBytes = byteSet{}
	c.canFinish = false
}

// earleyWorkspace holds reusable scratch buffers for building one Earley
// column without repeated heap allocations.
type earleyWorkspace struct {
	seen      map[earleyItem]struct{}
	completed map[uint64]struct{}
	predicted []uint64
}

func newEarleyWorkspace(numRules int) *earleyWorkspace {
	words := (numRules + 63) / 64
	if words < 1 {
		words = 1
	}
	return &earleyWorkspace{
		seen:      make(map[earleyItem]struct{}, 64),
		completed: make(map[uint64]struct{}, 16),
		predicted: make([]uint64, words),
	}
}

func (w *earleyWorkspace) reset(numRules int) {
	clear(w.seen)
	clear(w.completed)
	words := (numRules + 63) / 64
	if words < 1 {
		words = 1
	}
	if len(w.predicted) < words {
		w.predicted = make([]uint64, words)
	} else {
		clear(w.predicted[:words])
	}
}

func (g *CFG) buildInitialCol() (*earleyCol, error) {
	col := newEarleyCol()
	ws := newEarleyWorkspace(len(g.rules))
	chart := []*earleyCol{col}
	ws.seen[earleyItem{prod: 0, dot: 0, origin: 0}] = struct{}{}
	col.items = append(col.items, earleyItem{prod: 0, dot: 0, origin: 0})
	if err := g.closeCol(chart, col, 0, ws); err != nil {
		return nil, err
	}
	return col, nil
}

// stepCol scans byte b from chart[len(chart)-1] and populates dst as column
// curPos = len(chart). Returns false if b is not accepted by the grammar.
func (g *CFG) stepCol(chart []*earleyCol, b byte, dst *earleyCol, ws *earleyWorkspace) (bool, error) {
	prev := chart[len(chart)-1]
	if !prev.nextBytes.has(b) {
		return false, nil
	}
	dst.reset()
	ws.reset(len(g.rules))

	for _, it := range prev.scanItems {
		sym := g.prods[it.prod].rhs[it.dot]
		if g.matchesByte(sym, b) {
			nextIt := earleyItem{prod: it.prod, dot: it.dot + 1, origin: it.origin}
			if _, dup := ws.seen[nextIt]; !dup {
				ws.seen[nextIt] = struct{}{}
				dst.items = append(dst.items, nextIt)
			}
		}
	}
	if len(dst.items) == 0 {
		return false, nil
	}
	curPos := uint32(len(chart))
	if err := g.closeCol(chart, dst, curPos, ws); err != nil {
		return false, err
	}
	return true, nil
}

// closeCol runs Earley prediction (with Aycock-Horspool nullable advancement)
// and completion on col at offset curPos.
func (g *CFG) closeCol(chart []*earleyCol, col *earleyCol, curPos uint32, ws *earleyWorkspace) error {
	addItem := func(it earleyItem) error {
		if _, dup := ws.seen[it]; dup {
			return nil
		}
		if len(col.items) >= maxEarleyColumnItems {
			return fmt.Errorf("cudagrammar: earley state limit (%d items) exceeded at offset %d", maxEarleyColumnItems, curPos)
		}
		ws.seen[it] = struct{}{}
		col.items = append(col.items, it)
		return nil
	}

	for i := 0; i < len(col.items); i++ {
		it := col.items[i]
		prod := g.prods[it.prod]

		if int(it.dot) == len(prod.rhs) {
			// Completed production.
			if it.prod == 0 && it.origin == 0 {
				col.canFinish = true
				continue
			}
			// Zero-length completions (it.origin == curPos) are already handled
			// eagerly by the Aycock-Horspool nullable rule during prediction.
			if it.origin < curPos {
				compKey := (uint64(prod.lhs) << 32) | uint64(it.origin)
				if _, done := ws.completed[compKey]; !done {
					ws.completed[compKey] = struct{}{}
					for _, w := range chart[it.origin].waiters[prod.lhs] {
						if err := addItem(earleyItem{
							prod:   w.prod,
							dot:    w.dot + 1,
							origin: w.origin,
						}); err != nil {
							return err
						}
					}
				}
			}
			continue
		}

		sym := prod.rhs[it.dot]
		if sym.kind != symNonTerminal {
			col.scanItems = append(col.scanItems, it)
			g.addSymbolBytes(&col.nextBytes, sym)
			continue
		}

		// Non-terminal after dot: register waiter, predict once, and advance
		// immediately if the non-terminal is nullable (Aycock & Horspool).
		nt := sym.val
		wslice := col.waiters[nt]
		if len(wslice) == 0 {
			col.waitKeys = append(col.waitKeys, nt)
		}
		col.waiters[nt] = append(wslice, it)

		word := nt >> 6
		bit := uint64(1) << (nt & 63)
		if ws.predicted[word]&bit == 0 {
			ws.predicted[word] |= bit
			for _, pid := range g.rules[nt].prods {
				if len(g.prods[pid].rhs) == 0 {
					continue
				}
				if err := addItem(earleyItem{
					prod:   pid,
					dot:    0,
					origin: curPos,
				}); err != nil {
					return err
				}
			}
		}

		if g.nullable[nt] {
			if err := addItem(earleyItem{
				prod:   it.prod,
				dot:    it.dot + 1,
				origin: it.origin,
			}); err != nil {
				return err
			}
		}
	}
	return nil
}

// CFGMatcher is an incremental byte-level Earley parser enforcing a [CFG].
//
// It supports arbitrary context-free recursion, atomic multi-byte acceptance,
// O(1) rollback via [CFGMatcher.Rollback], snapshotting via [CFGMatcher.Save]
// and [CFGMatcher.Restore], and fast trie-pruned token bitmask generation via
// [CFGMatcher.FillBitmask].
//
// A CFGMatcher is not safe for concurrent mutation; use [CFGMatcher.Clone] to
// explore independent branches.
type CFGMatcher struct {
	cfg      *CFG
	chart    []*earleyCol // chart[i] is the Earley state set after i bytes
	history  []int        // previous chart lengths (pos+1) before each accepted step
	finished bool
	ws       *earleyWorkspace
}

// Match starts a new incremental [CFGMatcher] at offset 0.
func (g *CFG) Match() *CFGMatcher {
	if g == nil || g.initCol == nil {
		return nil
	}
	return &CFGMatcher{
		cfg:   g,
		chart: []*earleyCol{g.initCol},
		ws:    newEarleyWorkspace(len(g.rules)),
	}
}

// CFG returns the compiled grammar enforced by m.
func (m *CFGMatcher) CFG() *CFG {
	if m == nil {
		return nil
	}
	return m.cfg
}

// Pos returns the number of bytes accepted so far.
func (m *CFGMatcher) Pos() int {
	if m == nil || len(m.chart) == 0 {
		return 0
	}
	return len(m.chart) - 1
}

// CanFinish reports whether the start rule has a complete parse at the current
// position, even if additional bytes (such as trailing whitespace or more array
// items) could still be accepted.
func (m *CFGMatcher) CanFinish() bool {
	if m == nil || len(m.chart) == 0 {
		return false
	}
	return m.chart[len(m.chart)-1].canFinish
}

// Done reports whether matching is complete: either [CFGMatcher.Finish] has
// been called, or [CFGMatcher.CanFinish] is true and no further byte can be
// accepted.
func (m *CFGMatcher) Done() bool {
	if m == nil || len(m.chart) == 0 {
		return false
	}
	if m.finished {
		return true
	}
	cur := m.chart[len(m.chart)-1]
	return cur.canFinish && cur.nextBytes.empty()
}

// Finish marks matching as cleanly finished if [CFGMatcher.CanFinish] is true,
// or returns an error if the current input is incomplete.
func (m *CFGMatcher) Finish() error {
	if m == nil || len(m.chart) == 0 {
		return fmt.Errorf("cudagrammar: nil matcher")
	}
	if !m.CanFinish() {
		return fmt.Errorf("cudagrammar: incomplete input at offset %d", m.Pos())
	}
	m.finished = true
	return nil
}

// Clone returns an independent copy of m. Because committed Earley chart
// columns are immutable, Clone only copies the column pointer slice.
func (m *CFGMatcher) Clone() *CFGMatcher {
	if m == nil {
		return nil
	}
	chart := make([]*earleyCol, len(m.chart))
	copy(chart, m.chart)
	var hist []int
	if len(m.history) > 0 {
		hist = make([]int, len(m.history))
		copy(hist, m.history)
	}
	return &CFGMatcher{
		cfg:      m.cfg,
		chart:    chart,
		history:  hist,
		finished: m.finished,
		ws:       newEarleyWorkspace(len(m.cfg.rules)),
	}
}

// Save captures the current parser state and transition history of m into a
// [Checkpoint] that can later be passed to [CFGMatcher.Restore].
func (m *CFGMatcher) Save() Checkpoint {
	if m == nil || len(m.chart) == 0 {
		return Checkpoint{}
	}
	chart := make([]*earleyCol, len(m.chart))
	copy(chart, m.chart)
	var hist []int
	if len(m.history) > 0 {
		hist = make([]int, len(m.history))
		copy(hist, m.history)
	}
	return Checkpoint{
		state:       m.Pos(),
		history:     hist,
		valid:       true,
		isCFG:       true,
		cfgChart:    chart,
		cfgFinished: m.finished,
	}
}

// Restore resets m to the state and transition history captured in cp.
func (m *CFGMatcher) Restore(cp Checkpoint) error {
	if m == nil {
		return fmt.Errorf("cudagrammar: restore on nil matcher")
	}
	if !cp.valid || !cp.isCFG || len(cp.cfgChart) == 0 || cp.cfgChart[0] != m.cfg.initCol {
		return fmt.Errorf("cudagrammar: invalid checkpoint")
	}
	chart := make([]*earleyCol, len(cp.cfgChart))
	copy(chart, cp.cfgChart)
	var hist []int
	if len(cp.history) > 0 {
		hist = make([]int, len(cp.history))
		copy(hist, cp.history)
	}
	m.chart = chart
	m.history = hist
	m.finished = cp.cfgFinished
	return nil
}

// Rollback rewinds steps accepted transitions along m's transition history in O(1).
func (m *CFGMatcher) Rollback(steps int) error {
	if m == nil {
		return fmt.Errorf("cudagrammar: rollback on nil matcher")
	}
	if steps < 0 {
		return fmt.Errorf("cudagrammar: negative rollback steps %d", steps)
	}
	if steps == 0 {
		return nil
	}
	if steps > len(m.history) {
		return fmt.Errorf("cudagrammar: rollback %d steps exceeds history length %d", steps, len(m.history))
	}
	targetIdx := len(m.history) - steps
	targetChartLen := m.history[targetIdx]
	m.chart = m.chart[:targetChartLen:targetChartLen]
	m.history = m.history[:targetIdx:targetIdx]
	m.finished = false
	return nil
}

func (m *CFGMatcher) stepByteNoHistory(b byte) error {
	if m.finished {
		return fmt.Errorf("cudagrammar: matcher already finished at offset %d", m.Pos())
	}
	if m.ws == nil {
		m.ws = newEarleyWorkspace(len(m.cfg.rules))
	}
	col := newEarleyCol()
	ok, err := m.cfg.stepCol(m.chart, b, col, m.ws)
	if err != nil {
		return err
	}
	if !ok {
		return fmt.Errorf("cudagrammar: unexpected byte 0x%02x (%q) at offset %d", b, string(rune(b)), m.Pos())
	}
	m.chart = append(m.chart, col)
	return nil
}

// AcceptByte advances m by one byte. On error m is left unchanged.
func (m *CFGMatcher) AcceptByte(b byte) error {
	if m == nil || len(m.chart) == 0 {
		return fmt.Errorf("cudagrammar: nil matcher")
	}
	prevLen := len(m.chart)
	if err := m.stepByteNoHistory(b); err != nil {
		m.chart = m.chart[:prevLen:prevLen]
		return err
	}
	m.history = append(m.history, prevLen)
	return nil
}

// Accept atomically advances m over all bytes in p as a single history step.
// If any byte fails to match, m is rolled back completely and left unchanged.
func (m *CFGMatcher) Accept(p []byte) error {
	if m == nil || len(m.chart) == 0 {
		return fmt.Errorf("cudagrammar: nil matcher")
	}
	if len(p) == 0 {
		return nil
	}
	if m.finished {
		return fmt.Errorf("cudagrammar: matcher already finished at offset %d", m.Pos())
	}
	prevLen := len(m.chart)
	for _, b := range p {
		if err := m.stepByteNoHistory(b); err != nil {
			m.chart = m.chart[:prevLen:prevLen]
			return err
		}
	}
	m.history = append(m.history, prevLen)
	return nil
}

// AcceptString is [CFGMatcher.Accept] for a string.
func (m *CFGMatcher) AcceptString(s string) error {
	if len(s) == 0 {
		if m == nil || len(m.chart) == 0 {
			return fmt.Errorf("cudagrammar: nil matcher")
		}
		return nil
	}
	return m.Accept([]byte(s))
}

// AcceptToken validates and atomically advances m by the decoded bytes of token
// id from v as a single history step. If v is nil, token id decodes to empty
// bytes, or any byte is rejected by the grammar, m is left unchanged.
func (m *CFGMatcher) AcceptToken(v Vocab, id int) error {
	if m == nil || len(m.chart) == 0 {
		return fmt.Errorf("cudagrammar: nil matcher")
	}
	if v == nil {
		return fmt.Errorf("cudagrammar: nil vocab")
	}
	b := v(id)
	if len(b) == 0 {
		return fmt.Errorf("cudagrammar: invalid or empty token id %d", id)
	}
	return m.Accept(b)
}

// Admits reports whether every byte of token id in v can be accepted from m's
// current state without advancing m. Empty/control tokens return false.
func (m *CFGMatcher) Admits(v Vocab, id int) bool {
	if m == nil || v == nil || m.finished || len(m.chart) == 0 {
		return false
	}
	b := v(id)
	if len(b) == 0 {
		return false
	}
	if !m.chart[len(m.chart)-1].nextBytes.has(b[0]) {
		return false
	}
	probe := m.Clone()
	return probe.Accept(b) == nil
}

// stateKey computes a canonical, collision-free fingerprint of m's semantic
// parser state by capturing the active items at the current column together
// with the reachable ancestor waiter graph under canonicalized origin IDs.
// Two states with equal stateKey accept the exact same set of future byte
// suffixes and have identical CanFinish() values.
func (m *CFGMatcher) stateKey() string {
	if m == nil || len(m.chart) == 0 {
		return ""
	}
	if m.finished {
		return "F"
	}
	pos := uint32(len(m.chart) - 1)
	cur := m.chart[pos]
	g := m.cfg

	type colRule struct {
		col  uint32
		rule uint32
	}
	visited := make(map[uint64]struct{}, 16)
	reachableCols := make(map[uint32]struct{}, 8)
	reachableCols[pos] = struct{}{}
	rulesByCol := make(map[uint32][]uint32, 8)
	var queue []colRule

	enqueue := func(c, rule uint32) {
		k := (uint64(c) << 32) | uint64(rule)
		if _, ok := visited[k]; ok {
			return
		}
		visited[k] = struct{}{}
		reachableCols[c] = struct{}{}
		rulesByCol[c] = append(rulesByCol[c], rule)
		queue = append(queue, colRule{col: c, rule: rule})
	}

	// Collect active items in cur and seed ancestor waiter reachability.
	active := make([]earleyItem, 0, len(cur.items))
	for _, it := range cur.items {
		p := g.prods[it.prod]
		if int(it.dot) < len(p.rhs) {
			active = append(active, it)
			if it.prod != 0 && it.origin < pos {
				enqueue(it.origin, p.lhs)
			}
		}
	}

	for len(queue) > 0 {
		cr := queue[0]
		queue = queue[1:]
		for _, w := range m.chart[cr.col].waiters[cr.rule] {
			if w.prod != 0 {
				p := g.prods[w.prod]
				if w.origin < pos {
					enqueue(w.origin, p.lhs)
				}
			}
		}
	}

	// Canonicalize reachable column indices in descending offset order (pos -> 0).
	cols := make([]uint32, 0, len(reachableCols))
	for c := range reachableCols {
		cols = append(cols, c)
	}
	sort.Slice(cols, func(i, j int) bool { return cols[i] > cols[j] })
	canonID := make(map[uint32]uint32, len(cols))
	for idx, c := range cols {
		canonID[c] = uint32(idx)
	}

	type canonItem struct {
		prod uint32
		dot  uint32
		orig uint32
	}
	sortCanon := func(items []canonItem) {
		sort.Slice(items, func(i, j int) bool {
			if items[i].prod != items[j].prod {
				return items[i].prod < items[j].prod
			}
			if items[i].dot != items[j].dot {
				return items[i].dot < items[j].dot
			}
			return items[i].orig < items[j].orig
		})
	}

	var buf []byte
	if cur.canFinish {
		buf = append(buf, '1')
	} else {
		buf = append(buf, '0')
	}

	// Encode active items of current column (canonID 0).
	curCanon := make([]canonItem, len(active))
	for i, it := range active {
		curCanon[i] = canonItem{prod: it.prod, dot: it.dot, orig: canonID[it.origin]}
	}
	sortCanon(curCanon)
	buf = binary.AppendUvarint(buf, uint64(len(curCanon)))
	for _, ci := range curCanon {
		buf = binary.AppendUvarint(buf, uint64(ci.prod))
		buf = binary.AppendUvarint(buf, uint64(ci.dot))
		buf = binary.AppendUvarint(buf, uint64(ci.orig))
	}

	// Encode reachable ancestor columns (cid 1..len(cols)-1).
	buf = binary.AppendUvarint(buf, uint64(len(cols)-1))
	for cid := 1; cid < len(cols); cid++ {
		c := cols[cid]
		rules := rulesByCol[c]
		sort.Slice(rules, func(i, j int) bool { return rules[i] < rules[j] })
		buf = binary.AppendUvarint(buf, uint64(len(rules)))
		for _, r := range rules {
			buf = binary.AppendUvarint(buf, uint64(r))
			ws := m.chart[c].waiters[r]
			wc := make([]canonItem, len(ws))
			for i, w := range ws {
				wc[i] = canonItem{prod: w.prod, dot: w.dot, orig: canonID[w.origin]}
			}
			sortCanon(wc)
			buf = binary.AppendUvarint(buf, uint64(len(wc)))
			for _, ci := range wc {
				buf = binary.AppendUvarint(buf, uint64(ci.prod))
				buf = binary.AppendUvarint(buf, uint64(ci.dot))
				buf = binary.AppendUvarint(buf, uint64(ci.orig))
			}
		}
	}

	return string(buf)
}
