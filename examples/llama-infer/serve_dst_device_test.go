//go:build !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"slices"
	"sync"
	"time"

	"github.com/tmc/fuzztape/budget"
	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
	"github.com/tmc/lib/nvidia/x/nn/sample"
)

// A dstDevice is a stepDevice that runs serving steps on the host for the
// deterministic simulation tests in serve_dst_test.go.
//
// It keeps a model of the device's KV memory: for each slot and position,
// whether the position holds keys and values, and a provenance hash of the
// tokens they were computed from. A row at position pos computes its KV
// from the KV at pos-1 of the same slot and the row's token, as attention
// would, so the hash at pos is a hash of whatever the slot actually holds
// at positions 0..pos. The token after a row is derived from that hash.
// Any KV the step reads that was not computed from the request's own
// tokens, whether stale, another request's, or never written, changes the
// token, and the tests compare every token with dstNext of the request's
// own tokens.
//
// The prefix block pool is modeled the same way. The host side of the
// prefix cache is the real servePrefixCacheState and cudakv.PrefixBlockCache;
// the device side mirrors servePrefixGPU: preparePromptLocked queues
// restores, queuePrefixStores queues stores, and run applies restores before
// it computes the rows and stores after, on one stream. That mirror is
// cuda-only code (serve_prefix_cache_cuda.go) copied, not called, as
// isoServer in prefix_isolation_test.go copies it; TestPrefixIsolationPins
// fails when the functions it mirrors change.
type dstDevice struct {
	maxSeq int

	mu   sync.Mutex
	loop *serveLoop
	snap *servesettings.Snapshot
	// generic makes the device stand for the generic serving backend,
	// which has no prefix cache and writes no step log; see
	// newDSTSystem.
	generic bool

	kv     [][]dstKV // [slot][pos]
	prefix *servePrefixCacheState
	pool   [][servePrefixBlockTokens]dstKV // [pool slot][block pos]

	pendingRestores []dstTransfer
	pendingStores   []dstTransfer

	// fault is armed for the next step that runs.
	fault dstFault
	// detokFail makes the next Detokenize return io.EOF.
	detokFail bool

	// cur is the label of the step being packed.
	cur stepLabel
	// seqs records the sequence each prepared prompt holds.
	seqs map[*continuousbatch.State]serveSequence
	// steps records every step run, in order.
	steps []dstStep
	// logged is the step log.
	logged []*serveStepRecord
	// ended counts endPrompt calls per request state.
	ended map[*continuousbatch.State]int
	// prepared counts preparePromptLocked calls per request state.
	prepared map[*continuousbatch.State]int
	// busy is the number of steps in run.
	busy int
	// idle counts begin calls of prefill-only steps since the last run.
	idle int
	// spun is set when a drain ran dstSpinLimit prefill-only steps
	// without running one.
	spun string
	// ledger, if set, is released once for each prompt endPrompt ends.
	ledger *budget.Ledger
	// epoch is the weights epoch: a reload of weights or an adapter
	// changes every token KV computes, so KV of an older epoch is stale.
	epoch int
	// bySeq maps each prepared sequence to its request.
	bySeq map[dstSeqKey]*continuousbatch.State
	// emitted records, per sequence, the token the device returned
	// after each position: the sequence's token at the next position.
	emitted map[dstSeqKey]map[int]int32
	// inflight is the step whose finished result a dstHold fault holds
	// back from the loop, or nil.
	inflight *dstStep
	// violations are the invariants a step broke.
	violations []string
}

// dstCoverage counts what the machine exercised, across every input of
// a test, so a test can fail when an event it relies on never happens.
var dstCoverage struct {
	mu sync.Mutex
	n  map[string]int
}

func dstCover(event string) {
	dstCoverage.mu.Lock()
	if dstCoverage.n == nil {
		dstCoverage.n = make(map[string]int)
	}
	dstCoverage.n[event]++
	dstCoverage.mu.Unlock()
}

// dstCovered returns the coverage counts and resets them.
func dstCovered() map[string]int {
	dstCoverage.mu.Lock()
	defer dstCoverage.mu.Unlock()
	n := dstCoverage.n
	dstCoverage.n = nil
	return n
}

// dstSpinLimit is the number of consecutive prefill-only steps a drain may
// begin without running a row before the device stops it as spinning.
const dstSpinLimit = 256

// A dstKV is the model of one position's keys and values.
type dstKV struct {
	valid bool
	hash  uint64
	epoch int
}

// A dstSeqKey names a sequence by its slot and generation.
type dstSeqKey struct {
	slot int
	gen  uint64
}

type dstTransfer struct {
	slot  int
	pairs [][2]int // seq block, pool slot
}

// A dstStep is a step the device ran.
type dstStep struct {
	label   stepLabel
	rows    []serveRow
	outputs []int
	// fault is the fault the step failed with, if any.
	fault dstFaultKind
	err   error
	// logged reports whether the step log was on when the step ended,
	// so that its record is due.
	logged bool
}

type dstFaultKind int

const (
	dstNoFault dstFaultKind = iota
	// dstFailRestore fails the step's restores, before any row runs.
	dstFailRestore
	// dstFailCompute fails the step after its rows ran, before stores,
	// as an out-of-memory or launch failure in the layer loop does.
	dstFailCompute
	// dstFailStore fails the store flush after copying some of the
	// step's stores.
	dstFailStore
	// dstFailAfter fails the step after its stores completed, as a
	// failed device-to-host copy of the tokens does.
	dstFailAfter
	// dstSlow makes the step take delay of virtual time.
	dstSlow
	// dstHold holds a finished step's result back from the loop until
	// release is closed: the result is in flight, computed on the
	// device and not yet reported.
	dstHold
)

func (k dstFaultKind) String() string {
	return [...]string{"none", "fail-restore", "fail-compute", "fail-store", "fail-after", "slow", "hold"}[k]
}

type dstFault struct {
	kind dstFaultKind
	// stores is how many store transfers dstFailStore copies.
	stores int
	delay  time.Duration
	// release ends a dstHold.
	release chan struct{}
}

var (
	errDSTRestore = errors.New("dst: restore flush failed")
	errDSTCompute = errors.New("dst: out of memory in layer loop")
	errDSTStore   = errors.New("dst: store flush failed")
	errDSTAfter   = errors.New("dst: copy of next tokens failed")
)

// Mutants of the mirrored device-side prefix code. Each is MODELED: it
// changes the mirror, not the cuda code it mirrors.
var (
	// dstNoFlushReset leaves the pool's host state as stored after a
	// failed store flush: the bug d9cd1207db fixed in
	// flushPrefixStoresAsync, as isoNoFlushReset plants it in isoServer.
	dstNoFlushReset bool
	// dstHashOnly restores pool blocks found by hash alone, without the
	// token comparison MatchPrompt makes.
	dstHashOnly bool
	// dstStoreFirst flushes a step's stores before its restores and
	// rows, which the servePrefixGPU comment forbids: blocks are stored
	// before the rows that fill them run, and a block matched for a
	// restore and evicted for a store in the same step is restored with
	// its new occupant.
	dstStoreFirst bool
	// dstDropLog drops every other step record, as a step log writer
	// that loses records would.
	dstDropLog bool
	// dstRestoreShift restores each pool block one position late, so
	// that the restored KV is misaligned with the prompt's positions.
	dstRestoreShift bool
)

func newDSTDevice(slots, maxSeq, poolBlocks int, snap *servesettings.Snapshot) *dstDevice {
	d := &dstDevice{
		maxSeq:   maxSeq,
		snap:     snap,
		kv:       make([][]dstKV, slots),
		prefix:   newServePrefixCacheState(poolBlocks, 1),
		pool:     make([][servePrefixBlockTokens]dstKV, poolBlocks),
		ended:    make(map[*continuousbatch.State]int),
		prepared: make(map[*continuousbatch.State]int),
		seqs:     make(map[*continuousbatch.State]serveSequence),
		bySeq:    make(map[dstSeqKey]*continuousbatch.State),
		emitted:  make(map[dstSeqKey]map[int]int32),
	}
	for i := range d.kv {
		d.kv[i] = make([]dstKV, maxSeq)
	}
	return d
}

// dstChain is the provenance hash of KV computed from token tok at a
// position whose predecessor's hash is prev.
func dstChain(prev uint64, tok int32) uint64 {
	x := prev ^ (uint64(uint32(tok)) * 0x9e3779b97f4a7c15)
	x ^= x >> 30
	x *= 0xbf58476d1ce4e5b9
	x ^= x >> 27
	x *= 0x94d049bb133111eb
	x ^= x >> 31
	return x
}

const (
	// dstRoot is the hash before position 0.
	dstRoot uint64 = 0x5e7e5e7e
	// dstPoison is the hash a row computes from KV that was never
	// written.
	dstPoison uint64 = 0xdeadbeef
	// dstEOS is the end-of-sequence token.
	dstEOS int32 = 1
)

// dstToken is the token after KV with hash h.
func dstToken(h uint64) int32 {
	if h%41 == 0 {
		return dstEOS
	}
	return 2 + int32(h%4093)
}

// dstRootAt is the hash before position 0 under weights epoch e.
func dstRootAt(e int) uint64 {
	if e == 0 {
		return dstRoot
	}
	return dstChain(dstRoot, int32(-e))
}

// dstHash is the hash of KV computed from tokens under weights epoch e.
func dstHash(e int, tokens []int32) uint64 {
	h := dstRootAt(e)
	for _, t := range tokens {
		h = dstChain(h, t)
	}
	return h
}

// dstNext is the reference: the token a correct step under weights epoch
// e returns after tokens.
func dstNext(e int, tokens []int32) int32 { return dstToken(dstHash(e, tokens)) }

func (d *dstDevice) violate(format string, args ...any) {
	d.violations = append(d.violations, fmt.Sprintf(format, args...))
}

func (d *dstDevice) begin(ctx context.Context, decodeRows int) *servesettings.Snapshot {
	d.mu.Lock()
	snap := d.snap
	spin := false
	if decodeRows == 0 && ctx == d.loop.work {
		d.idle++
		spin = d.idle > dstSpinLimit
	}
	d.mu.Unlock()
	if !spin {
		return snap
	}
	d.loop.mu.Lock()
	pending, live := len(d.loop.pending), d.loop.live
	d.loop.mu.Unlock()
	d.mu.Lock()
	d.spun = fmt.Sprintf("drain began %d prefill-only steps without running a row (pending %d, live %d)", dstSpinLimit, pending, live)
	d.idle = 0
	d.mu.Unlock()
	// Stop the spinning drain; its deferred stepMu unlock runs.
	runtime.Goexit()
	panic("unreachable")
}

func (d *dstDevice) label(l stepLabel) {
	d.mu.Lock()
	if l.id != 0 {
		d.cur = l
	}
	d.mu.Unlock()
}

func (d *dstDevice) promptRows(limit int) int { return limit }

func (d *dstDevice) prefixCache() bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return !d.generic && d.snap.Prefill.PrefixCache
}

// preparePromptLocked mirrors serveBackend.preparePromptPrefixLocked.
func (d *dstDevice) preparePromptLocked(p *servePrompt, enabled bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.prepared[p.state]++
	d.seqs[p.state] = p.seq
	d.bySeq[dstSeqKey{p.seq.slot, p.seq.gen}] = p.state
	p.prefixChecked = true
	if !enabled || d.generic {
		p.slotMatched = 0
		d.loop.slotKV.invalidateSlot(p.seq.slot)
		return
	}
	d.prefix.attachBranch(p.ctx, p.tokens)
	slotCached := min(p.slotMatched, d.loop.slotKV.matchedPrefix(p.seq.slot, p.tokens))
	before := d.prefix.hitsTokens.Load()
	cachedTokens, usePool, match := d.prefix.observePromptWithSlot(p.tokens, slotCached, true)
	if dstHashOnly {
		cachedTokens, usePool, match = d.hashOnlyMatch(p.tokens, slotCached)
	}
	defer func() {
		if got := d.prefix.hitsTokens.Load() - before; !dstHashOnly && got != uint64(p.next) {
			d.violate("%s: prefix_cache_hits_tokens counts %d tokens for a prompt that reused %d", p.state.ID, got, p.next)
		}
	}()
	if cachedTokens <= 0 {
		p.slotMatched = 0
		d.loop.slotKV.invalidateSlot(p.seq.slot)
		return
	}
	if !usePool {
		dstCover("slot-reuse")
		p.slotMatched = cachedTokens
		p.next = cachedTokens
		return
	}
	dstCover("pool-restore")
	p.slotMatched = 0
	d.loop.slotKV.invalidateSlot(p.seq.slot)
	tr := dstTransfer{slot: p.seq.slot}
	for seqBlk, poolBlk := range match.Blocks {
		tr.pairs = append(tr.pairs, [2]int{seqBlk, poolBlk})
	}
	d.pendingRestores = append(d.pendingRestores, tr)
	p.next = match.SuffixStart
}

// hashOnlyMatch is the dstHashOnly mutant's match: the longest run of
// prompt blocks whose cumulative hash is resident, trusted without
// comparing tokens.
func (d *dstDevice) hashOnlyMatch(tokens []int32, slotCached int) (int, bool, cudakv.PrefixBlockMatch) {
	var m cudakv.PrefixBlockMatch
	hashes := cudakv.HashPrefixBlocks(tokens, servePrefixBlockTokens)
	for i, h := range hashes {
		if (i+1)*servePrefixBlockTokens >= len(tokens) {
			break
		}
		slot, ok := d.prefix.cache.LookupBlock(h)
		if !ok {
			break
		}
		m.Blocks = append(m.Blocks, slot)
		m.Hashes = append(m.Hashes, h)
	}
	m.CachedTokens = len(m.Blocks) * servePrefixBlockTokens
	m.SuffixStart = m.CachedTokens
	if m.CachedTokens > slotCached && len(m.Blocks) > 0 {
		return m.CachedTokens, true, m
	}
	return slotCached, false, m
}

// queuePrefixStores mirrors serveBackend.queuePromptPrefixStores.
func (d *dstDevice) queuePrefixStores(p *servePrompt, enabled bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if !enabled || d.generic {
		return
	}
	writes := d.prefix.storeBlocks(p.tokens, p.next)
	if len(writes) == 0 {
		return
	}
	tr := dstTransfer{slot: p.seq.slot}
	for _, w := range writes {
		tr.pairs = append(tr.pairs, [2]int{w.BlockIndex, w.PoolSlot})
	}
	d.pendingStores = append(d.pendingStores, tr)
}

func (d *dstDevice) endPrompt(p *servePrompt) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.ended[p.state]++
	if d.ledger != nil {
		d.ledger.Release("prompt")
	}
	if !d.generic {
		d.prefix.endBranch(p.ctx)
	}
}

// coverSharedSlots counts a step that restores from a pool slot it also
// stores to: a block matched for a restore and evicted for a store, which
// the one-stream order makes safe.
func (d *dstDevice) coverSharedSlots() {
	for _, rt := range d.pendingRestores {
		for _, rp := range rt.pairs {
			for _, st := range d.pendingStores {
				for _, sp := range st.pairs {
					if rp[1] == sp[1] {
						dstCover("restore-evicted-same-step")
						return
					}
				}
			}
		}
	}
}

// abort mirrors serveStep.abortPrefixStep.
func (d *dstDevice) abort() {
	d.pendingRestores = d.pendingRestores[:0]
	if len(d.pendingStores) > 0 {
		d.pendingStores = d.pendingStores[:0]
		d.prefix.reset()
	}
}

func (d *dstDevice) flushRestores() {
	for _, tr := range d.pendingRestores {
		for _, pr := range tr.pairs {
			off := pr[0] * servePrefixBlockTokens
			if dstRestoreShift {
				off++
			}
			copy(d.kv[tr.slot][off:], d.pool[pr[1]][:])
		}
	}
	d.pendingRestores = d.pendingRestores[:0]
}

// flushStores mirrors flushPrefixStoresAsync, copying the first n
// transfers; a negative n copies all of them.
func (d *dstDevice) flushStores(n int) {
	for i, tr := range d.pendingStores {
		if n >= 0 && i >= n {
			break
		}
		for _, pr := range tr.pairs {
			if d.pool[pr[1]][0].valid {
				dstCover("pool-overwrite")
			}
			copy(d.pool[pr[1]][:], d.kv[tr.slot][pr[0]*servePrefixBlockTokens:])
		}
	}
	d.pendingStores = d.pendingStores[:0]
}

func (d *dstDevice) run(ctx context.Context, rows []serveRow, outputs []int, _ []sample.SampleRowParams, _ *serveStepTrace) ([]int32, error) {
	d.mu.Lock()
	d.idle = 0
	fault := d.fault
	d.fault = dstFault{}
	step := dstStep{label: d.cur, rows: slices.Clone(rows), outputs: slices.Clone(outputs), fault: fault.kind}
	d.busy++
	d.mu.Unlock()

	if fault.kind == dstSlow {
		time.Sleep(fault.delay)
	}

	d.loop.mu.Lock()
	gens := slices.Clone(d.loop.gen)
	d.loop.mu.Unlock()

	d.mu.Lock()
	defer d.mu.Unlock()
	defer func() { d.busy-- }()
	next, err := d.runLocked(rows, outputs, gens, fault)
	step.err = err
	step.logged = !d.generic && d.snap.Tracing.StepLogPath != ""
	d.steps = append(d.steps, step)
	if fault.kind != dstNoFault {
		dstCover("fault-" + fault.kind.String())
	}
	decode, prompt := 0, 0
	for _, r := range rows {
		if r.prompt {
			prompt++
		} else {
			decode++
		}
	}
	switch {
	case decode > 0 && prompt > 0:
		dstCover("step-mixed")
	case decode > 0:
		dstCover("step-decode")
	default:
		dstCover("step-prefill")
	}
	if fault.kind == dstHold {
		d.inflight = &step
		d.mu.Unlock()
		<-fault.release
		d.mu.Lock()
		d.inflight = nil
	}
	return next, err
}

// inflightFor returns the number of tokens for st that the held step has
// computed and not reported, and whether a step is held.
func (d *dstDevice) inflightFor(st *continuousbatch.State) (int, bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.inflight == nil || d.inflight.err != nil {
		return 0, d.inflight != nil
	}
	seq, ok := d.seqs[st]
	if !ok {
		return 0, true
	}
	n := 0
	for _, o := range d.inflight.outputs {
		if r := d.inflight.rows[o]; r.slot == seq.slot && r.seq == seq.gen {
			n++
		}
	}
	return n, true
}

// disarm clears an armed fault no step took.
func (d *dstDevice) disarm() {
	d.mu.Lock()
	d.fault = dstFault{}
	d.mu.Unlock()
}

// checkRecord checks a computing row against its sequence's token record:
// the prompt, then the tokens the device returned for it. The row must
// carry the record's token at its position, and the KV it attends to, at
// positions before it, must have been computed from the record's tokens
// under the current weights. A position or mask off by one, KV restored
// misaligned, or KV kept across a weights reload breaks it even when
// every token the step returns is a valid one.
func (d *dstDevice) checkRecord(i int, r serveRow) {
	key := dstSeqKey{r.slot, r.seq}
	st := d.bySeq[key]
	if st == nil {
		return
	}
	dstCover("record-checked")
	prompt := st.PromptTokenIDs
	record := make([]int32, 0, r.pos+1)
	for pos := 0; pos <= r.pos; pos++ {
		if pos < len(prompt) {
			record = append(record, prompt[pos])
			continue
		}
		tok, ok := d.emitted[key][pos]
		if !ok {
			d.violate("step %d row %d: %s has a row at position %d, past its record of %d tokens", d.cur.id, i, st.ID, r.pos, pos)
			return
		}
		record = append(record, tok)
	}
	if record[r.pos] != r.token {
		d.violate("step %d row %d: %s carries token %d at position %d; its record has %d", d.cur.id, i, st.ID, r.token, r.pos, record[r.pos])
		return
	}
	if r.pos == 0 {
		return
	}
	kv := d.kv[r.slot][r.pos-1]
	switch {
	case !kv.valid:
		d.violate("step %d row %d: %s at position %d attends to KV other than its own tokens: position %d was never computed", d.cur.id, i, st.ID, r.pos, r.pos-1)
	case kv.epoch != d.epoch:
		d.violate("step %d row %d: %s at position %d attends to KV other than its own tokens: stale KV from weights epoch %d under epoch %d", d.cur.id, i, st.ID, r.pos, kv.epoch, d.epoch)
	case kv.hash != dstHash(d.epoch, record[:r.pos]):
		d.violate("step %d row %d: %s at position %d attends to KV other than its own tokens 0..%d", d.cur.id, i, st.ID, r.pos, r.pos-1)
	}
}

func (d *dstDevice) runLocked(rows []serveRow, outputs []int, gens []uint64, fault dstFault) ([]int32, error) {
	for i, r := range rows {
		switch {
		case r.slot < 0 || r.slot >= len(d.kv):
			d.violate("step %d row %d: slot %d out of range", d.cur.id, i, r.slot)
			return nil, errors.New("dst: bad slot")
		case r.pos < 0 || r.pos >= d.maxSeq:
			d.violate("step %d row %d: position %d outside slot %d's %d positions", d.cur.id, i, r.pos, r.slot, d.maxSeq)
			return nil, errors.New("dst: bad position")
		case r.seq != gens[r.slot]:
			d.violate("step %d row %d: row of sequence %d runs on slot %d, held by sequence %d", d.cur.id, i, r.seq, r.slot, gens[r.slot])
		}
	}
	d.coverSharedSlots()
	if dstStoreFirst {
		d.flushStores(-1)
	}
	if fault.kind == dstFailRestore {
		d.abort()
		return nil, errDSTRestore
	}
	d.flushRestores()
	for i, r := range rows {
		d.checkRecord(i, r)
		prev := dstRootAt(d.epoch)
		if r.pos > 0 {
			prev = dstPoison
			if kv := d.kv[r.slot][r.pos-1]; kv.valid {
				prev = kv.hash
			}
		}
		d.kv[r.slot][r.pos] = dstKV{valid: true, hash: dstChain(prev, r.token), epoch: d.epoch}
	}
	if fault.kind == dstFailCompute {
		d.abort()
		return nil, errDSTCompute
	}
	if fault.kind == dstFailStore {
		d.flushStores(fault.stores)
		d.pendingRestores = d.pendingRestores[:0]
		if !dstNoFlushReset {
			d.prefix.reset()
		}
		return nil, errDSTStore
	}
	d.flushStores(-1)
	if fault.kind == dstFailAfter {
		return nil, errDSTAfter
	}
	next := make([]int32, len(outputs))
	for i, o := range outputs {
		r := rows[o]
		next[i] = dstToken(d.kv[r.slot][r.pos].hash)
		key := dstSeqKey{r.slot, r.seq}
		if d.emitted[key] == nil {
			d.emitted[key] = make(map[int]int32)
		}
		d.emitted[key][r.pos+1] = next[i]
	}
	return next, nil
}

func (d *dstDevice) timed() bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return !d.generic && d.snap.Tracing.StepLogPath != ""
}

func (d *dstDevice) exec() (*serveStepExecStats, serveGraphWarmStats) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.generic || d.snap.Tracing.StepLogPath == "" {
		return nil, serveGraphWarmStats{}
	}
	now := time.Now()
	return &serveStepExecStats{wallStart: now, wallEnd: now, graphOrEager: "eager"}, serveGraphWarmStats{}
}

func (d *dstDevice) noteHost(int, time.Duration, time.Duration, time.Duration) {}

func (d *dstDevice) logStep(rec *serveStepRecord) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if dstDropLog && rec.StepID%2 == 0 {
		return
	}
	d.logged = append(d.logged, rec)
}

func (d *dstDevice) speculate(context.Context, []*continuousbatch.State, []continuousbatch.Result, []int, time.Time, time.Duration) bool {
	return false
}

// arm arms f for the next step.
func (d *dstDevice) arm(f dstFault) {
	d.mu.Lock()
	d.fault = f
	d.mu.Unlock()
}

// inStep reports whether a step is running.
func (d *dstDevice) inStep() bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.busy > 0
}
