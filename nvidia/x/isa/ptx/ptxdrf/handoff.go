package ptxdrf

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// MemScope is the PTX memory synchronization scope of an instruction.
type MemScope uint8

const (
	ScopeNone MemScope = iota
	ScopeCTA
	ScopeCluster
	ScopeGPU
	ScopeSys
)

func (s MemScope) String() string {
	switch s {
	case ScopeCTA:
		return "cta"
	case ScopeCluster:
		return "cluster"
	case ScopeGPU:
		return "gpu"
	case ScopeSys:
		return "sys"
	default:
		return "none"
	}
}

// MemSem is the PTX memory ordering semantic of an instruction.
type MemSem uint8

const (
	SemWeak MemSem = iota
	SemRelaxed
	SemAcquire
	SemRelease
	SemAcqRel
	SemSC
	SemVolatile
)

func (s MemSem) String() string {
	switch s {
	case SemRelaxed:
		return "relaxed"
	case SemAcquire:
		return "acquire"
	case SemRelease:
		return "release"
	case SemAcqRel:
		return "acq_rel"
	case SemSC:
		return "sc"
	case SemVolatile:
		return "volatile"
	default:
		return "weak"
	}
}

// HandoffFindingKind classifies a missing or invalid ordering edge in a
// cross-CTA tile-semaphore handoff.
type HandoffFindingKind string

const (
	FindingMissingRelease    HandoffFindingKind = "missing-release"
	FindingUnderscopedSync   HandoffFindingKind = "underscoped-sync"
	FindingMissingGather     HandoffFindingKind = "missing-gather"
	FindingWeakConsumerPoll  HandoffFindingKind = "weak-consumer-poll"
	FindingMissingBroadcast  HandoffFindingKind = "missing-broadcast"
	FindingStoreAfterSignal  HandoffFindingKind = "store-after-signal"
	FindingLoadBeforeAcquire HandoffFindingKind = "load-before-acquire"
	FindingMissingAsyncProxy HandoffFindingKind = "missing-async-proxy"
	FindingSemaphoreMismatch HandoffFindingKind = "semaphore-mismatch"
	FindingNoTileAccess      HandoffFindingKind = "no-tile-access"

	// FindingUnknownProvenance is a generic ld or st whose address
	// the checker cannot trace to a kernel parameter, placed where a
	// tile access would race. It makes the verdict unknown.
	FindingUnknownProvenance HandoffFindingKind = "unknown-provenance"

	// FindingNoWaiter is a lane-selective poll that the checker cannot
	// show some thread of the CTA executes: the lane predicate may
	// select no thread of a CTA of .reqntid or .maxntid threads, or
	// the entry declares neither. It makes the verdict unknown.
	FindingNoWaiter HandoffFindingKind = "no-waiter"

	// FindingNoWait is a tile load that the checker cannot show is
	// reached only after a poll reads a value other than the
	// semaphore's initial one (HandoffOptions.SemInit): a single read
	// with no wait loop, or a loop whose exit does not test the value
	// that iteration's poll read against a constant. It makes the
	// verdict unknown.
	FindingNoWait HandoffFindingKind = "no-wait"

	// FindingSemaphoreRace is an access to the semaphore that is not
	// morally strong with the other side's accesses: a weak access, or
	// one whose scope is narrower than MinScope (PTX 8.7.1).
	FindingSemaphoreRace HandoffFindingKind = "semaphore-race"

	// FindingNoncoherentLoad is a tile load through ld.global.nc. The
	// memory consistency model does not apply to it (PTX 8.1), and CUDA
	// caches such loads only for data that is read-only for the entire
	// lifetime of the kernel (CUDA C++ Programming Guide, Global
	// Memory), which a tile another thread writes is not.
	FindingNoncoherentLoad HandoffFindingKind = "noncoherent-load"
)

// HandoffFinding describes one ordering defect found during tile-semaphore
// handoff verification.
type HandoffFinding struct {
	Side   string             // "producer", "consumer", or "handoff"
	Kind   HandoffFindingKind // structured defect kind
	Line   int                // PTX source line, or 0 if not tied to one instruction
	Reason string             // human-readable explanation
}

// HandoffOptions configures [CheckTileHandoff] and [CheckTileHandoffFuncs].
type HandoffOptions struct {
	// ProducerEntry and ConsumerEntry select the kernel entry functions.
	// When empty, ProducerEntry selects the first .entry in producerPTX,
	// and ConsumerEntry selects the first .entry in consumerPTX (or the
	// second .entry in producerPTX when consumerPTX is nil).
	ProducerEntry string
	ConsumerEntry string

	// MinScope is the minimum required cross-CTA synchronization scope.
	// Zero defaults to ScopeGPU.
	MinScope MemScope

	// MultiThreadProducer requires a CTA gather barrier (bar.sync,
	// barrier.sync or bar.red, with no thread count or one covering the
	// .reqntid or .maxntid of the entry) on every path from producer tile stores to the
	// semaphore signal.
	MultiThreadProducer bool

	// MultiThreadConsumer requires a CTA broadcast barrier (as for
	// MultiThreadProducer) on every path from a single-lane consumer semaphore
	// acquire to peer-lane tile loads.
	MultiThreadConsumer bool

	// SemParam optionally names the kernel parameter carrying the semaphore
	// address. When empty, semaphore operations are inferred from global
	// atom/red/release/acquire/volatile instructions.
	SemParam string

	// DataParam optionally names the kernel parameter carrying the tile
	// data address. When empty, non-semaphore global stores/loads are
	// treated as tile accesses.
	DataParam string

	// SemInit is the value the semaphore holds before the producer
	// signals, assumed and not checked: a poll that reads it has
	// observed no signal. The default is 0.
	SemInit uint64
}

func (o HandoffOptions) minScope() MemScope {
	if o.MinScope == ScopeNone {
		return ScopeGPU
	}
	return o.MinScope
}

// HandoffReport is the result of checking a producer-to-consumer cross-CTA
// tile-semaphore handoff.
type HandoffReport struct {
	Verdict             Verdict
	ProducerEntry       string
	ConsumerEntry       string
	ProducerSignalLine  int
	ConsumerAcquireLine int
	ProducerScope       MemScope
	ConsumerScope       MemScope
	Findings            []HandoffFinding
}

// CheckTileHandoff verifies cross-CTA tile-semaphore happens-before ordering
// between a producer PTX kernel and a consumer PTX kernel. If consumerPTX is
// nil, both entries are looked up in producerPTX. The verdict is vacuous
// when the only findings are sides with no tile access.
func CheckTileHandoff(producerPTX, consumerPTX []byte, opt HandoffOptions) (HandoffReport, error) {
	pm, err := ptxast.Parse(producerPTX)
	if err != nil {
		return HandoffReport{}, fmt.Errorf("parse producer ptx: %w", err)
	}
	cm := pm
	sameModule := consumerPTX == nil
	if !sameModule {
		cm, err = ptxast.Parse(consumerPTX)
		if err != nil {
			return HandoffReport{}, fmt.Errorf("parse consumer ptx: %w", err)
		}
	}

	prod, err := findEntry(pm, opt.ProducerEntry, 0)
	if err != nil {
		return HandoffReport{}, fmt.Errorf("producer entry: %w", err)
	}
	consIdx := 0
	if sameModule && opt.ConsumerEntry == "" {
		consIdx = 1
	}
	cons, err := findEntry(cm, opt.ConsumerEntry, consIdx)
	if err != nil {
		return HandoffReport{}, fmt.Errorf("consumer entry: %w", err)
	}
	return CheckTileHandoffFuncs(prod, cons, opt), nil
}

// CheckTileHandoffFuncs verifies cross-CTA tile-semaphore happens-before
// ordering between already-parsed producer and consumer kernel functions.
func CheckTileHandoffFuncs(producer, consumer *ptxast.Func, opt HandoffOptions) HandoffReport {
	r := HandoffReport{}
	if producer != nil {
		r.ProducerEntry = producer.Name
	}
	if consumer != nil {
		r.ConsumerEntry = consumer.Name
	}
	if producer == nil || producer.Body == nil {
		r.Verdict = Unknown
		r.Findings = append(r.Findings, HandoffFinding{
			Side:   "producer",
			Kind:   FindingNoTileAccess,
			Reason: "producer function has no body",
		})
		return r
	}
	if consumer == nil || consumer.Body == nil {
		r.Verdict = Unknown
		r.Findings = append(r.Findings, HandoffFinding{
			Side:   "consumer",
			Kind:   FindingNoTileAccess,
			Reason: "consumer function has no body",
		})
		return r
	}

	minScope := opt.minScope()
	pg := buildInstCFG(producer)
	cg := buildInstCFG(consumer)

	pRes := checkProducer(pg, opt, minScope)
	cRes := checkConsumer(cg, opt, minScope)

	r.ProducerSignalLine = pRes.signalLine
	r.ProducerScope = pRes.effectiveScope
	r.ConsumerAcquireLine = cRes.acquireLine
	r.ConsumerScope = cRes.effectiveScope
	r.Findings = append(r.Findings, pRes.findings...)
	r.Findings = append(r.Findings, cRes.findings...)

	// The two sides must use one semaphore. A .global symbol is named
	// alike in both modules, as when they are linked.
	if pRes.semSymbol != "" && cRes.semSymbol != "" && pRes.semSymbol != cRes.semSymbol {
		r.Findings = append(r.Findings, HandoffFinding{
			Side: "handoff",
			Kind: FindingSemaphoreMismatch,
			Line: cRes.acquireLine,
			Reason: fmt.Sprintf("producer signals semaphore %s but consumer polls %s",
				pRes.semSymbol, cRes.semSymbol),
		})
	}

	// Cross-kernel semaphore address offset consistency check (M8).
	if pRes.hasSemOffset && cRes.hasSemOffset && !overlap(pRes.semOffset, pRes.semBytes, cRes.semOffset, cRes.semBytes) {
		r.Findings = append(r.Findings, HandoffFinding{
			Side: "handoff",
			Kind: FindingSemaphoreMismatch,
			Line: cRes.acquireLine,
			Reason: fmt.Sprintf("producer signals semaphore at offset %+d but consumer polls offset %+d",
				pRes.semOffset, cRes.semOffset),
		})
	}

	r.Verdict = Proved
	if len(r.Findings) > 0 {
		// A side with no tile access has nothing to order. An access
		// of unknown provenance may or may not be a tile access.
		r.Verdict = Vacuous
		for _, f := range r.Findings {
			switch f.Kind {
			case FindingNoTileAccess:
			case FindingUnknownProvenance, FindingNoWaiter, FindingNoWait:
				if r.Verdict != Racy {
					r.Verdict = Unknown
				}
			default:
				r.Verdict = Racy
			}
		}
	}
	return r
}

func findEntry(m *ptxast.Module, name string, fallbackIndex int) (*ptxast.Func, error) {
	var entries []*ptxast.Func
	for _, d := range m.Decls {
		f, ok := d.(*ptxast.Func)
		if !ok || !f.Entry || f.Body == nil {
			continue
		}
		if name != "" {
			if f.Name == name {
				return f, nil
			}
			continue
		}
		entries = append(entries, f)
	}
	if name != "" {
		return nil, fmt.Errorf("entry %q not found", name)
	}
	if fallbackIndex < len(entries) {
		return entries[fallbackIndex], nil
	}
	if len(entries) > 0 {
		return entries[0], nil
	}
	return nil, fmt.Errorf("no .entry function found")
}

// parseMemOp extracts the memory state space, ordering semantic, and scope
// from a PTX memory or fence instruction.
func parseMemOp(in *ptxast.Instr) (space string, sem MemSem, scope MemScope) {
	if in.Mnemonic == "membar" {
		sem = SemSC
		switch {
		case in.HasMod("cta"):
			scope = ScopeCTA
		case in.HasMod("gl"):
			scope = ScopeGPU
		case in.HasMod("sys"):
			scope = ScopeSys
		}
		return "", sem, scope
	}
	for _, m := range in.Mods {
		switch m {
		case "global":
			if space == "" {
				space = "global"
			}
		case "shared", "shared::cta", "shared::cluster":
			if space == "" {
				space = "shared"
			}
		case "param":
			if space == "" {
				space = "param"
			}
		case "local":
			if space == "" {
				space = "local"
			}
		case "const":
			if space == "" {
				space = "const"
			}
		case "cta":
			scope = ScopeCTA
		case "cluster":
			scope = ScopeCluster
		case "gpu":
			scope = ScopeGPU
		case "sys":
			scope = ScopeSys
		case "relaxed":
			sem = SemRelaxed
		case "acquire":
			sem = SemAcquire
		case "release":
			sem = SemRelease
		case "acq_rel":
			sem = SemAcqRel
		case "sc":
			sem = SemSC
		case "volatile":
			sem = SemVolatile
		}
	}
	if scope == ScopeNone && (in.Mnemonic == "atom" || in.Mnemonic == "red") {
		// An atom or red with no .scope is .gpu (PTX 9.7.15.5,
		// 9.7.15.6).
		scope = ScopeGPU
	}
	return space, sem, scope
}

func isReleaseSem(s MemSem) bool {
	return s == SemRelease || s == SemAcqRel || s == SemSC
}

func isAcquireSem(s MemSem) bool {
	return s == SemAcquire || s == SemAcqRel || s == SemSC
}

// strongScope reports whether in is a strong access to memory, and its
// scope. Only a strong access forms a release or acquire pattern with a
// fence, and only with an access whose thread its scope includes (PTX
// 8.7, 8.8). An atom or red is strong, .gpu when it has no .scope; a
// volatile access is relaxed at system scope (PTX 8.4.2); an ld or st
// with no .sem is weak.
func strongScope(in *ptxast.Instr) (MemScope, bool) {
	_, sem, scope := parseMemOp(in)
	switch {
	case in.Mnemonic == "atom" || in.Mnemonic == "red":
		return scope, true
	case sem == SemVolatile:
		return ScopeSys, true
	case sem == SemWeak:
		return ScopeNone, false
	}
	return scope, true
}

func isOrderFence(in *ptxast.Instr) (MemSem, MemScope, bool) {
	switch in.Mnemonic {
	case "membar":
		// membar is fence.sc (PTX 9.7.15.4).
		_, _, scope := parseMemOp(in)
		return SemSC, scope, scope != ScopeNone
	case "fence":
		if in.HasMod("proxy") || in.HasMod("mbarrier_init") {
			return SemWeak, ScopeNone, false
		}
		for _, m := range in.Mods {
			if strings.HasPrefix(m, "sync_restrict") {
				return SemWeak, ScopeNone, false
			}
		}
		_, sem, scope := parseMemOp(in)
		if sem == SemWeak {
			// fence with no .sem is fence.acq_rel (PTX 9.7.15.4).
			sem = SemAcqRel
		}
		return sem, scope, scope != ScopeNone
	}
	return SemWeak, ScopeNone, false
}

// isGlobalAsyncProxyFence reports whether in is an async proxy fence that
// orders global-memory async-proxy accesses (fence.proxy.async.global or
// fence.proxy.async, excluding shared::cta-only proxy fences).
func isGlobalAsyncProxyFence(in *ptxast.Instr) bool {
	if in.Mnemonic != "fence" || !in.HasMod("proxy") {
		return false
	}
	if in.HasMod("async::shared::cta") || in.HasMod("shared::cta") {
		return false
	}
	return in.HasMod("async") || in.HasMod("async::global")
}

// isFullCTABarrier reports whether in is a CTA-wide barrier: bar.sync,
// barrier.sync or bar.red (PTX 9.7.15.1) with no guard, and with no
// thread count or one that covers the cta threads of the CTA (0 if
// unknown).
func isFullCTABarrier(in *ptxast.Instr, cta int) bool {
	if in.Mnemonic != "bar" && in.Mnemonic != "barrier" {
		return false
	}
	if !in.HasMod("sync") && !in.HasMod("red") || in.HasMod("warp") || in.HasMod("cluster") || in.HasMod("arrive") {
		return false
	}
	if in.Guard != nil {
		return false
	}
	// bar.sync a{, b}; bar.red.op d, a{, b}, {!}c.
	args := in.Args
	if in.HasMod("red") {
		if len(args) < 3 {
			return false
		}
		args = args[1 : len(args)-1]
	}
	if len(args) < 2 {
		return true
	}
	b, ok := args[1].(*ptxast.Imm)
	if !ok {
		return false
	}
	n, ok := b.Int()
	return ok && cta > 0 && n >= int64(cta)
}

// isAsyncBulkGlobalWrite reports whether in is a cp.async.bulk (including
// cp.async.bulk.tensor) writing into global memory.
func isAsyncBulkGlobalWrite(in *ptxast.Instr) bool {
	if in.Mnemonic != "cp" || !in.HasMod("async") || !in.HasMod("bulk") {
		return false
	}
	if in.HasMod("commit_group") || in.HasMod("wait_group") || in.HasMod("prefetch") {
		return false
	}
	for _, m := range in.Mods {
		if m == "global" {
			return true
		}
		if m == "shared" || m == "shared::cta" || m == "shared::cluster" {
			return false
		}
	}
	return false
}

// isAsyncGlobalRead reports whether in is a cp.async, cp.async.bulk or
// cp.async.bulk.tensor reading from global memory into shared memory.
func isAsyncGlobalRead(in *ptxast.Instr) bool {
	if in.Mnemonic != "cp" || !in.HasMod("async") {
		return false
	}
	if in.HasMod("commit_group") || in.HasMod("wait_group") || in.HasMod("prefetch") {
		return false
	}
	seenShared := false
	for _, m := range in.Mods {
		if m == "shared" || m == "shared::cta" || m == "shared::cluster" {
			seenShared = true
			continue
		}
		if m == "global" && seenShared {
			return true
		}
	}
	return false
}

// regOrigin tracks the kernel parameter origin and constant byte offset of a
// register, along with whether it depends on thread/lane identity.
type regOrigin struct {
	param       string
	hasConstOff bool
	constOff    int64
	ambiguous   bool
	isTid       bool
}

func (a regOrigin) equal(b regOrigin) bool {
	return a.param == b.param &&
		a.hasConstOff == b.hasConstOff &&
		a.constOff == b.constOff &&
		a.ambiguous == b.ambiguous &&
		a.isTid == b.isTid
}

func mergeOrigin(a, b regOrigin) regOrigin {
	out := regOrigin{isTid: a.isTid || b.isTid}
	if a.ambiguous || b.ambiguous {
		out.ambiguous = true
		return out
	}
	switch {
	case a.param == "":
		out.param = b.param
		out.hasConstOff = b.hasConstOff
		out.constOff = b.constOff
	case b.param == "":
		out.param = a.param
		out.hasConstOff = a.hasConstOff
		out.constOff = a.constOff
	case a.param == b.param:
		out.param = a.param
		if a.hasConstOff && b.hasConstOff && a.constOff == b.constOff {
			out.hasConstOff = true
			out.constOff = a.constOff
		}
	default:
		out.ambiguous = true
	}
	return out
}

// instCFG is an instruction-level control-flow graph with dominators,
// back-edge classification, register provenance, and single-lane region info.
type instCFG struct {
	f          *ptxast.Func
	ins        []*ptxast.Instr
	succs      [][]int
	preds      [][]int
	dagSuccs   [][]int // succs with dominator back-edges removed
	dom        [][]bool
	origins    []map[string]regOrigin // register origins at entry to each instruction
	laneGuard  []bool                 // instruction's guard predicate depends only on lane identity
	singleLane []bool                 // true if instruction runs only on a subset of lanes
	pdom       [][]bool               // pdom[i][j]: j post-dominates i
	cta        int                    // threads per CTA from .reqntid or .maxntid, or 0
}

func buildInstCFG(f *ptxast.Func) *instCFG {
	scopeRegs(f)
	g := ptxpass.NewCFG(f)
	ic := &instCFG{f: f}
	ic.cta, _ = blockThreads(f)
	first := make([]int, len(g.Blocks))
	for bi, b := range g.Blocks {
		first[bi] = len(ic.ins)
		ic.ins = append(ic.ins, b.Instrs...)
	}
	n := len(ic.ins)
	ic.succs = make([][]int, n)
	ic.preds = make([][]int, n)
	for bi, b := range g.Blocks {
		if len(b.Instrs) == 0 {
			continue
		}
		start := first[bi]
		for k := 0; k < len(b.Instrs)-1; k++ {
			u, v := start+k, start+k+1
			ic.succs[u] = append(ic.succs[u], v)
			ic.preds[v] = append(ic.preds[v], u)
		}
		last := start + len(b.Instrs) - 1
		for _, sb := range b.Succs {
			if len(sb.Instrs) == 0 {
				continue
			}
			v := first[sb.Index]
			if !slices.Contains(ic.succs[last], v) {
				ic.succs[last] = append(ic.succs[last], v)
				ic.preds[v] = append(ic.preds[v], last)
			}
		}
	}

	if n == 0 {
		return ic
	}

	ic.dom = computeDominators(n, ic.preds)
	ic.dagSuccs = make([][]int, n)
	for u := range n {
		for _, v := range ic.succs[u] {
			// u -> v is a back-edge iff v dominates u.
			if ic.dom[u][v] {
				continue
			}
			ic.dagSuccs[u] = append(ic.dagSuccs[u], v)
		}
	}

	ic.computeOrigins()
	ic.computeLaneGuards()
	ic.computeSingleLane()
	return ic
}

func computeDominators(n int, preds [][]int) [][]bool {
	dom := make([][]bool, n)
	for i := range n {
		dom[i] = make([]bool, n)
		if i == 0 {
			dom[i][0] = true
		} else {
			for j := range n {
				dom[i][j] = true
			}
		}
	}
	for changed := true; changed; {
		changed = false
		for i := 1; i < n; i++ {
			if len(preds[i]) == 0 {
				// Unreachable node: dominated only by itself.
				next := make([]bool, n)
				next[i] = true
				if !slices.Equal(next, dom[i]) {
					dom[i] = next
					changed = true
				}
				continue
			}
			next := make([]bool, n)
			for j := range n {
				next[j] = true
			}
			for _, p := range preds[i] {
				for j := range n {
					next[j] = next[j] && dom[p][j]
				}
			}
			next[i] = true
			if !slices.Equal(next, dom[i]) {
				dom[i] = next
				changed = true
			}
		}
	}
	return dom
}

func (ic *instCFG) computeOrigins() {
	n := len(ic.ins)
	ic.origins = make([]map[string]regOrigin, n)
	out := make([]map[string]regOrigin, n)
	for i := range n {
		ic.origins[i] = make(map[string]regOrigin)
		out[i] = make(map[string]regOrigin)
	}

	for changed := true; changed; {
		changed = false
		for i := range n {
			inState := make(map[string]regOrigin)
			for _, p := range ic.preds[i] {
				for k, v := range out[p] {
					if prev, ok := inState[k]; ok {
						inState[k] = mergeOrigin(prev, v)
					} else {
						inState[k] = v
					}
				}
			}
			ic.origins[i] = inState

			nextOut := make(map[string]regOrigin, len(inState))
			for k, v := range inState {
				nextOut[k] = v
			}
			ic.transferOrigin(ic.ins[i], nextOut)
			if !originMapsEqual(out[i], nextOut) {
				out[i] = nextOut
				changed = true
			}
		}
	}
}

func originMapsEqual(a, b map[string]regOrigin) bool {
	if len(a) != len(b) {
		return false
	}
	for k, va := range a {
		vb, ok := b[k]
		if !ok || !va.equal(vb) {
			return false
		}
	}
	return true
}

func (ic *instCFG) transferOrigin(in *ptxast.Instr, state map[string]regOrigin) {
	if len(in.Args) == 0 {
		return
	}
	switch in.Mnemonic {
	case "ld":
		if in.HasMod("param") && len(in.Args) >= 2 {
			if dst, ok := in.Args[0].(*ptxast.Reg); ok {
				if addr, ok := in.Args[1].(*ptxast.Addr); ok {
					if sym, ok := addr.Base.(*ptxast.Sym); ok {
						state[dst.Name] = regOrigin{
							param:       sym.Name,
							hasConstOff: true,
							constOff:    sym.Offset + addr.Offset,
						}
						return
					}
				}
			}
		}
		// Non-param load clobbers destination register.
		if dst, ok := in.Args[0].(*ptxast.Reg); ok {
			delete(state, dst.Name)
		}
	case "mov", "cvta", "cvt":
		if len(in.Args) >= 2 {
			if dst, ok := in.Args[0].(*ptxast.Reg); ok {
				if src, ok := in.Args[1].(*ptxast.Sym); ok && in.Mnemonic == "mov" {
					state[dst.Name] = regOrigin{param: src.Name, hasConstOff: true, constOff: src.Offset}
					return
				}
				if src, ok := in.Args[1].(*ptxast.Reg); ok {
					if isTidReg(src.Name) {
						state[dst.Name] = regOrigin{isTid: true}
						return
					}
					if o, ok := state[src.Name]; ok {
						state[dst.Name] = o
						return
					}
				}
				delete(state, dst.Name)
			}
		}
	case "add", "sub":
		if len(in.Args) >= 3 {
			if dst, ok := in.Args[0].(*ptxast.Reg); ok {
				o1, has1 := regOriginOf(in.Args[1], state)
				o2, has2 := regOriginOf(in.Args[2], state)
				imm1, isImm1 := immInt(in.Args[1])
				imm2, isImm2 := immInt(in.Args[2])
				sign := int64(1)
				if in.Mnemonic == "sub" {
					sign = -1
				}
				switch {
				case has1 && o1.param != "" && isImm2:
					res := o1
					if res.hasConstOff {
						res.constOff += sign * imm2
					}
					state[dst.Name] = res
				case has2 && o2.param != "" && isImm1 && in.Mnemonic == "add":
					res := o2
					if res.hasConstOff {
						res.constOff += imm1
					}
					state[dst.Name] = res
				case has1 && o1.param != "":
					state[dst.Name] = regOrigin{param: o1.param, isTid: o1.isTid || o2.isTid}
				case has2 && o2.param != "" && in.Mnemonic == "add":
					state[dst.Name] = regOrigin{param: o2.param, isTid: o1.isTid || o2.isTid}
				case o1.isTid || o2.isTid:
					state[dst.Name] = regOrigin{isTid: true}
				default:
					delete(state, dst.Name)
				}
			}
		}
	case "mad", "fma":
		if len(in.Args) >= 4 {
			if dst, ok := in.Args[0].(*ptxast.Reg); ok {
				o3, has3 := regOriginOf(in.Args[3], state)
				if has3 && o3.param != "" {
					state[dst.Name] = regOrigin{param: o3.param}
				} else {
					delete(state, dst.Name)
				}
			}
		}
	case "or", "and", "xor", "shl", "shr":
		if len(in.Args) >= 3 {
			if dst, ok := in.Args[0].(*ptxast.Reg); ok {
				o1, _ := regOriginOf(in.Args[1], state)
				o2, _ := regOriginOf(in.Args[2], state)
				if o1.isTid || o2.isTid {
					state[dst.Name] = regOrigin{isTid: true}
				} else {
					delete(state, dst.Name)
				}
			}
		}
	case "setp", "elect":
		for _, r := range destRegs(in.Args[0]) {
			delete(state, r)
		}
	default:
		for _, r := range writtenRegs(in) {
			delete(state, r)
		}
	}
}

func isTidReg(name string) bool {
	return strings.HasPrefix(name, "%tid") || name == "%laneid"
}

func regOriginOf(op ptxast.Operand, state map[string]regOrigin) (regOrigin, bool) {
	r, ok := op.(*ptxast.Reg)
	if !ok {
		return regOrigin{}, false
	}
	if isTidReg(r.Name) {
		return regOrigin{isTid: true}, true
	}
	o, ok := state[r.Name]
	return o, ok
}

func immInt(op ptxast.Operand) (int64, bool) {
	im, ok := op.(*ptxast.Imm)
	if !ok {
		return 0, false
	}
	return im.Int()
}

// laneOps are the instructions whose result is a function of their
// operands alone, so a lane-only operand set gives a lane-only result.
var laneOps = map[string]bool{
	"mov": true, "cvt": true, "add": true, "sub": true, "mul": true,
	"mad": true, "and": true, "or": true, "xor": true, "not": true,
	"shl": true, "shr": true, "min": true, "max": true, "rem": true,
	"div": true, "neg": true, "abs": true, "selp": true, "setp": true,
}

// computeLaneGuards sets laneGuard for each instruction whose guard
// predicate is, on every path to it, a function of lane identity
// alone: computed from %tid, %laneid or elect.sync by laneOps, through
// registers that hold such values and immediates. A predicate that
// also depends on anything else, such as loaded data, is not: it may
// select every lane or none.
func (ic *instCFG) computeLaneGuards() {
	n := len(ic.ins)
	ic.laneGuard = make([]bool, n)
	// out[i] is the set of lane-only registers after i; nil is the
	// universal set, the start of a must analysis.
	out := make([]map[string]bool, n)
	in := func(i int) map[string]bool {
		var m map[string]bool
		if i == 0 {
			m = map[string]bool{}
		}
		for _, p := range ic.preds[i] {
			if out[p] == nil {
				continue
			}
			if m == nil {
				m = maps.Clone(out[p])
				continue
			}
			for r := range m {
				if !out[p][r] {
					delete(m, r)
				}
			}
		}
		return m
	}
	for changed := true; changed; {
		changed = false
		for i := range n {
			m := in(i)
			if m == nil {
				continue
			}
			laneTransfer(ic.ins[i], m)
			if out[i] == nil || !maps.Equal(out[i], m) {
				out[i] = m
				changed = true
			}
		}
	}
	for i, x := range ic.ins {
		if x.Guard == nil {
			continue
		}
		if m := in(i); m != nil && m[x.Guard.Pred] {
			ic.laneGuard[i] = true
		}
	}
}

// laneTransfer updates the lane-only register set lane across in.
func laneTransfer(in *ptxast.Instr, lane map[string]bool) {
	if len(in.Args) == 0 {
		return
	}
	dst := writtenRegs(in)
	ok := false
	switch {
	case in.Guard != nil:
		// A guarded write keeps the old value in the lanes it skips.
	case in.Mnemonic == "elect":
		ok = true
	case laneOps[in.Mnemonic]:
		ok = laneOperands(in.Args[1:], lane)
	}
	for _, r := range dst {
		if ok {
			lane[r] = true
		} else {
			delete(lane, r)
		}
	}
}

// laneOperands reports whether every operand is an immediate or a
// lane-only register, and at least one is a register.
func laneOperands(args []ptxast.Operand, lane map[string]bool) bool {
	reg := false
	for _, a := range args {
		if x, ok := a.(*ptxast.Not); ok {
			a = x.X
		}
		switch x := a.(type) {
		case *ptxast.Imm:
		case *ptxast.Reg:
			if !isTidReg(x.Name) && !lane[x.Name] {
				return false
			}
			reg = true
		default:
			return false
		}
	}
	return reg
}

func destRegsOf(ops []ptxast.Operand) []string {
	var out []string
	for _, e := range ops {
		out = append(out, destRegs(e)...)
	}
	return out
}

// writtenRegs returns the registers in writes through its first
// operand: none for an instruction whose first operand is a source or
// an address, as for st, red and a bar without .red.
func writtenRegs(in *ptxast.Instr) []string {
	if len(in.Args) == 0 {
		return nil
	}
	switch in.Mnemonic {
	case "st", "red", "bra", "fence", "membar", "cp", "ret", "exit", "trap":
		return nil
	case "bar", "barrier":
		if !in.HasMod("red") {
			return nil
		}
	}
	return destRegs(in.Args[0])
}

// destRegs returns the registers op names as a destination.
func destRegs(op ptxast.Operand) []string {
	switch x := op.(type) {
	case *ptxast.Reg:
		return []string{x.Name}
	case *ptxast.Pair:
		return append(destRegs(x.A), destRegs(x.B)...)
	case *ptxast.Vec:
		return destRegsOf(x.Elems)
	case *ptxast.List:
		return destRegsOf(x.Elems)
	}
	return nil
}

// computeSingleLane marks instructions that execute only on a lane subset:
// either directly guarded by a lane predicate, or reachable from entry only
// through one arm of a lane-predicate conditional branch (before reconverging
// at a post-dominator).
func (ic *instCFG) computeSingleLane() {
	n := len(ic.ins)
	ic.singleLane = make([]bool, n)
	if n == 0 {
		return
	}

	// Compute post-dominators to find reconvergence points of lane branches.
	pdom := computePostDominators(n, ic.succs)
	ic.pdom = pdom

	for i, in := range ic.ins {
		if ic.laneGuard[i] && in.Mnemonic != "bra" {
			ic.singleLane[i] = true
		}
		if in.Mnemonic == "bra" && ic.laneGuard[i] && len(ic.succs[i]) == 2 {
			// Every node strictly between branch i and its post-dominators
			// (reachable from i without passing through a post-dominator of i)
			// executes under the lane-selective branch.
			visited := make([]bool, n)
			queue := append([]int(nil), ic.succs[i]...)
			for len(queue) > 0 {
				u := queue[0]
				queue = queue[1:]
				if visited[u] || (u != i && pdom[i][u]) {
					continue
				}
				visited[u] = true
				ic.singleLane[u] = true
				queue = append(queue, ic.succs[u]...)
			}
		}
	}
}

func computePostDominators(n int, succs [][]int) [][]bool {
	exit := n
	pdom := make([][]bool, n+1)
	for i := range pdom {
		pdom[i] = make([]bool, n+1)
		for j := range pdom[i] {
			pdom[i][j] = true
		}
	}
	pdom[exit] = make([]bool, n+1)
	pdom[exit][exit] = true
	for changed := true; changed; {
		changed = false
		for i := n - 1; i >= 0; i-- {
			ss := succs[i]
			if len(ss) == 0 {
				ss = []int{exit}
			}
			next := make([]bool, n+1)
			for j := range next {
				next[j] = true
			}
			for _, s := range ss {
				for j := range next {
					next[j] = next[j] && pdom[s][j]
				}
			}
			next[i] = true
			if !slices.Equal(next, pdom[i]) {
				pdom[i] = next
				changed = true
			}
		}
	}
	return pdom
}

// addrOrigin resolves the parameter name and optional constant byte offset of
// a memory operand at instruction idx.
func (ic *instCFG) addrOrigin(idx int, op ptxast.Operand) (param string, hasOff bool, off int64) {
	a, ok := op.(*ptxast.Addr)
	if !ok {
		return "", false, 0
	}
	switch b := a.Base.(type) {
	case *ptxast.Sym:
		return b.Name, true, b.Offset + a.Offset
	case *ptxast.Reg:
		if o, ok := ic.origins[idx][b.Name]; ok && !o.ambiguous && o.param != "" {
			return o.param, o.hasConstOff, o.constOff + a.Offset
		}
	}
	return "", false, 0
}

func (ic *instCFG) isGlobalMemOp(idx int, in *ptxast.Instr, addrArg int) bool {
	space, _, _ := parseMemOp(in)
	if space == "global" {
		return true
	}
	if space != "" {
		return false
	}
	if addrArg >= 0 && addrArg < len(in.Args) {
		param, _, _ := ic.addrOrigin(idx, in.Args[addrArg])
		if param != "" {
			return true
		}
	}
	return false
}

// reachable reports the set of nodes reachable from starts using edges,
// without expanding outgoing edges of any node in stop (nodes in stop are not
// marked reached unless they are in starts, and traversal halts at stop).
func reachable(n int, edges [][]int, starts []int, stop []bool) []bool {
	vis := make([]bool, n)
	queue := make([]int, 0, len(starts))
	for _, s := range starts {
		if s < 0 || s >= n || vis[s] {
			continue
		}
		vis[s] = true
		queue = append(queue, s)
	}
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		for _, v := range edges[u] {
			if vis[v] {
				continue
			}
			if stop != nil && stop[v] {
				continue
			}
			vis[v] = true
			queue = append(queue, v)
		}
	}
	return vis
}

// reachableStrict is like reachable, but starts are NOT marked visited unless
// reached via at least one edge (and stop blocks traversal through stop nodes).
func reachableStrict(n int, edges [][]int, starts []int, stop []bool) []bool {
	vis := make([]bool, n)
	queue := make([]int, 0, len(starts))
	for _, s := range starts {
		if s < 0 || s >= n {
			continue
		}
		for _, v := range edges[s] {
			if vis[v] || (stop != nil && stop[v]) {
				continue
			}
			vis[v] = true
			queue = append(queue, v)
		}
	}
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		for _, v := range edges[u] {
			if vis[v] || (stop != nil && stop[v]) {
				continue
			}
			vis[v] = true
			queue = append(queue, v)
		}
	}
	return vis
}

type producerResult struct {
	semBytes       int64
	semSymbol      string
	signalLine     int
	effectiveScope MemScope
	hasSemOffset   bool
	semOffset      int64
	findings       []HandoffFinding
}

func checkProducer(ic *instCFG, opt HandoffOptions, minScope MemScope) producerResult {
	var res producerResult
	n := len(ic.ins)

	var signals []int
	var tileStores []int
	var asyncStores []int
	var maybeStores []int

	// First pass: classify semaphore signals.
	for i, in := range ic.ins {
		switch in.Mnemonic {
		case "atom":
			if len(in.Args) >= 2 && ic.isGlobalMemOp(i, in, 1) {
				param, _, _ := ic.addrOrigin(i, in.Args[1])
				if (opt.SemParam == "" || param == opt.SemParam) && !isDataParam(opt, param) {
					signals = append(signals, i)
				}
			}
		case "red":
			if len(in.Args) >= 1 && ic.isGlobalMemOp(i, in, 0) {
				param, _, _ := ic.addrOrigin(i, in.Args[0])
				if (opt.SemParam == "" || param == opt.SemParam) && !isDataParam(opt, param) {
					signals = append(signals, i)
				}
			}
		case "st":
			if len(in.Args) >= 1 && ic.isGlobalMemOp(i, in, 0) {
				param, _, _ := ic.addrOrigin(i, in.Args[0])
				_, sem, _ := parseMemOp(in)
				if opt.SemParam != "" && param == opt.SemParam {
					signals = append(signals, i)
				} else if opt.SemParam == "" && isReleaseSem(sem) {
					signals = append(signals, i)
				}
			}
		}
	}

	signalSet := make([]bool, n)
	for _, s := range signals {
		signalSet[s] = true
	}

	// Second pass: classify tile stores (generic and async-proxy).
	for i, in := range ic.ins {
		if signalSet[i] {
			continue
		}
		if isAsyncBulkGlobalWrite(in) {
			tileStores = append(tileStores, i)
			asyncStores = append(asyncStores, i)
			continue
		}
		if in.Mnemonic == "st" && len(in.Args) >= 1 && ic.isGlobalMemOp(i, in, 0) {
			param, _, _ := ic.addrOrigin(i, in.Args[0])
			if opt.DataParam == "" || param == opt.DataParam {
				tileStores = append(tileStores, i)
			}
			continue
		}
		// An atom or red on the data parameter writes the tile.
		if a := memAddrArg(in); (in.Mnemonic == "atom" || in.Mnemonic == "red") && a >= 0 && ic.isGlobalMemOp(i, in, a) {
			if param, _, _ := ic.addrOrigin(i, in.Args[a]); isDataParam(opt, param) {
				tileStores = append(tileStores, i)
			}
			continue
		}
		// A generic st whose address has no traced parameter origin
		// may write the tile (PTX 6.4.1.1 generic addressing).
		if in.Mnemonic == "st" && len(in.Args) >= 1 {
			if space, _, _ := parseMemOp(in); space == "" {
				if param, _, _ := ic.addrOrigin(i, in.Args[0]); param == "" {
					maybeStores = append(maybeStores, i)
				}
			}
		}
	}

	if len(signals) == 0 {
		reason := "producer has no global semaphore signal"
		if opt.SemParam != "" {
			reason = fmt.Sprintf("producer has no global semaphore signal on parameter %q", opt.SemParam)
		}
		res.findings = append(res.findings, HandoffFinding{
			Side:   "producer",
			Kind:   FindingSemaphoreMismatch,
			Line:   ic.f.Line,
			Reason: reason,
		})
		return res
	}
	res.signalLine = ic.ins[signals[0]].Line
	res.semSymbol = ic.semSymbol(signals)
	res.findings = append(res.findings, ic.semaphoreRaces("producer", signals, signals, minScope)...)

	// Record semaphore offset if all signals share one constant offset.
	for idx, s := range signals {
		addrArg := 0
		if ic.ins[s].Mnemonic == "atom" {
			addrArg = 1
		}
		_, hasOff, off := ic.addrOrigin(s, ic.ins[s].Args[addrArg])
		if idx == 0 {
			res.hasSemOffset, res.semOffset = hasOff, off
			res.semBytes = memBytes(ic.ins[s])
		} else if !hasOff || off != res.semOffset {
			res.hasSemOffset = false
		} else if memBytes(ic.ins[s]) != res.semBytes {
			res.semBytes = 0
		}
	}

	afterSig := reachableStrict(n, ic.dagSuccs, signals, nil)
	for _, st := range maybeStores {
		if afterSig[st] {
			in := ic.ins[st]
			res.findings = append(res.findings, HandoffFinding{
				Side:   "producer",
				Kind:   FindingUnknownProvenance,
				Line:   in.Line,
				Reason: fmt.Sprintf("%s at line %d: generic address of unknown provenance; if it is a tile access, it is reachable after semaphore signal at line %d", in.Opcode(), in.Line, res.signalLine),
			})
		}
	}

	if len(tileStores) == 0 {
		reason := "producer has no global tile store"
		if opt.DataParam != "" {
			reason = fmt.Sprintf("producer has no global tile store on parameter %q", opt.DataParam)
		}
		res.findings = append(res.findings, HandoffFinding{
			Side:   "producer",
			Kind:   FindingNoTileAccess,
			Line:   ic.f.Line,
			Reason: reason,
		})
		return res
	}

	// Check M5/M6: any tile store reachable after a semaphore signal in the DAG.
	for _, st := range tileStores {
		if afterSig[st] {
			res.findings = append(res.findings, HandoffFinding{
				Side:   "producer",
				Kind:   FindingStoreAfterSignal,
				Line:   ic.ins[st].Line,
				Reason: fmt.Sprintf("tile store at line %d is reachable after semaphore signal at line %d", ic.ins[st].Line, res.signalLine),
			})
		}
	}

	// Build stop-sets for fences, CTA barriers, and async proxy fences.
	validRelFence := make([]bool, n)
	anyRelFence := make([]bool, n)
	ctaBar := make([]bool, n)
	asyncProxyFence := make([]bool, n)
	for i, in := range ic.ins {
		if sem, scope, ok := isOrderFence(in); ok && isReleaseSem(sem) {
			anyRelFence[i] = true
			if scope >= minScope {
				validRelFence[i] = true
			}
		}
		if isFullCTABarrier(in, ic.cta) {
			ctaBar[i] = true
		}
		if isGlobalAsyncProxyFence(in) {
			asyncProxyFence[i] = true
		}
	}

	// Check M1 & M2: release ordering and scope on every path from tile stores to each signal.
	reachNoValidFence := reachableStrict(n, ic.succs, tileStores, validRelFence)
	reachNoAnyFence := reachableStrict(n, ic.succs, tileStores, anyRelFence)

	minEffective := ScopeSys
	for _, s := range signals {
		in := ic.ins[s]
		_, sem, scope := parseMemOp(in)
		if isReleaseSem(sem) && scope >= minScope {
			if scope < minEffective {
				minEffective = scope
			}
			continue
		}
		if !reachNoValidFence[s] {
			// Every path from tile stores to this signal passes through a
			// valid release fence at >= minScope. The fence and the signal
			// form a release pattern only if the signal is strong.
			if sc, ok := strongScope(in); !ok {
				minEffective = ScopeNone
				res.findings = append(res.findings, HandoffFinding{
					Side:   "producer",
					Kind:   FindingMissingRelease,
					Line:   in.Line,
					Reason: fmt.Sprintf("semaphore signal %s is a weak write, so the release fence before it forms no release pattern", in.Opcode()),
				})
			} else if sc < minScope {
				minEffective = min(minEffective, sc)
				res.findings = append(res.findings, HandoffFinding{
					Side:   "producer",
					Kind:   FindingUnderscopedSync,
					Line:   in.Line,
					Reason: fmt.Sprintf("semaphore signal %s after the release fence uses .%s scope, requires at least .%s", in.Opcode(), sc, minScope),
				})
			} else {
				minEffective = min(minEffective, minScope)
			}
			continue
		}
		// Path from tile store to signal lacks a valid >= minScope release.
		if isReleaseSem(sem) && scope > ScopeNone && scope < minScope {
			if scope < minEffective {
				minEffective = scope
			}
			res.findings = append(res.findings, HandoffFinding{
				Side:   "producer",
				Kind:   FindingUnderscopedSync,
				Line:   in.Line,
				Reason: fmt.Sprintf("producer semaphore release %s uses .%s scope, requires at least .%s", in.Opcode(), scope, minScope),
			})
		} else if !reachNoAnyFence[s] {
			// An under-scoped fence covered the paths.
			fenceScope := findUnderscopedFenceScope(ic, tileStores, s, minScope)
			if fenceScope < minEffective {
				minEffective = fenceScope
			}
			res.findings = append(res.findings, HandoffFinding{
				Side:   "producer",
				Kind:   FindingUnderscopedSync,
				Line:   in.Line,
				Reason: fmt.Sprintf("producer release fence before %s uses .%s scope, requires at least .%s", in.Opcode(), fenceScope, minScope),
			})
		} else {
			minEffective = ScopeNone
			res.findings = append(res.findings, HandoffFinding{
				Side:   "producer",
				Kind:   FindingMissingRelease,
				Line:   in.Line,
				Reason: fmt.Sprintf("tile store reaches semaphore signal %s without a .%s release or fence", in.Opcode(), minScope),
			})
		}
	}
	res.effectiveScope = minEffective

	// Check M3: multi-thread producer CTA gather barrier before signal.
	if opt.MultiThreadProducer {
		reachNoBar := reachableStrict(n, ic.succs, tileStores, ctaBar)
		for _, s := range signals {
			if reachNoBar[s] {
				res.findings = append(res.findings, HandoffFinding{
					Side:   "producer",
					Kind:   FindingMissingGather,
					Line:   ic.ins[s].Line,
					Reason: fmt.Sprintf("multi-thread producer tile store reaches signal %s without CTA gather bar.sync", ic.ins[s].Opcode()),
				})
			}
		}
	}

	// Check M7: async-proxy global write (cp.async.bulk / cp.async.bulk.tensor)
	// requires fence.proxy.async.global before semaphore signal.
	if len(asyncStores) > 0 {
		reachNoProxy := reachableStrict(n, ic.succs, asyncStores, asyncProxyFence)
		for _, s := range signals {
			if reachNoProxy[s] {
				res.findings = append(res.findings, HandoffFinding{
					Side:   "producer",
					Kind:   FindingMissingAsyncProxy,
					Line:   ic.ins[s].Line,
					Reason: fmt.Sprintf("async-proxy global tile store reaches signal %s without fence.proxy.async.global", ic.ins[s].Opcode()),
				})
			}
		}
	}

	return res
}

type consumerResult struct {
	semBytes       int64
	semSymbol      string
	acquireLine    int
	effectiveScope MemScope
	hasSemOffset   bool
	semOffset      int64
	findings       []HandoffFinding
}

func checkConsumer(ic *instCFG, opt HandoffOptions, minScope MemScope) consumerResult {
	var res consumerResult
	n := len(ic.ins)

	var polls []int
	var tileLoads []int

	// First pass: classify semaphore polls.
	for i, in := range ic.ins {
		switch in.Mnemonic {
		case "ld":
			if len(in.Args) >= 2 && ic.isGlobalMemOp(i, in, 1) {
				param, _, _ := ic.addrOrigin(i, in.Args[1])
				_, sem, _ := parseMemOp(in)
				if opt.SemParam != "" {
					if param == opt.SemParam {
						polls = append(polls, i)
					}
				} else if sem == SemAcquire || sem == SemAcqRel || sem == SemSC || sem == SemRelaxed || sem == SemVolatile {
					polls = append(polls, i)
				}
			}
		case "atom":
			if len(in.Args) >= 2 && ic.isGlobalMemOp(i, in, 1) {
				param, _, _ := ic.addrOrigin(i, in.Args[1])
				if (opt.SemParam == "" || param == opt.SemParam) && !isDataParam(opt, param) {
					polls = append(polls, i)
				}
			}
		}
	}

	pollSet := make([]bool, n)
	for _, p := range polls {
		pollSet[p] = true
	}

	// Second pass: classify tile loads.
	for i, in := range ic.ins {
		if pollSet[i] {
			continue
		}
		if isAsyncGlobalRead(in) {
			tileLoads = append(tileLoads, i)
			continue
		}
		if in.Mnemonic == "ld" && len(in.Args) >= 2 && ic.isGlobalMemOp(i, in, 1) {
			param, _, _ := ic.addrOrigin(i, in.Args[1])
			if opt.DataParam == "" || param == opt.DataParam {
				tileLoads = append(tileLoads, i)
			}
		}
		// An atom or red on the data parameter accesses the tile.
		if a := memAddrArg(in); (in.Mnemonic == "atom" || in.Mnemonic == "red") && a >= 0 && ic.isGlobalMemOp(i, in, a) {
			if param, _, _ := ic.addrOrigin(i, in.Args[a]); isDataParam(opt, param) {
				tileLoads = append(tileLoads, i)
			}
		}
	}

	// A generic ld or st whose address has no traced parameter origin
	// may access the tile (PTX 6.4.1.1 generic addressing).
	var maybeLoads []int
	maybeIdx := make(map[int]int)
	for i, in := range ic.ins {
		if pollSet[i] || in.Mnemonic != "ld" && in.Mnemonic != "st" || len(in.Args) < 2 {
			continue
		}
		if space, _, _ := parseMemOp(in); space != "" {
			continue
		}
		addr := in.Args[1]
		if in.Mnemonic == "st" {
			addr = in.Args[0]
		}
		if param, _, _ := ic.addrOrigin(i, addr); param == "" {
			maybeLoads = append(maybeLoads, i)
			maybeIdx[in.Line] = i
		}
	}

	if len(polls) == 0 {
		reason := "consumer has no global semaphore poll"
		if opt.SemParam != "" {
			reason = fmt.Sprintf("consumer has no global semaphore poll on parameter %q", opt.SemParam)
		}
		res.findings = append(res.findings, HandoffFinding{
			Side:   "consumer",
			Kind:   FindingSemaphoreMismatch,
			Line:   ic.f.Line,
			Reason: reason,
		})
		return res
	}
	res.acquireLine = ic.ins[polls[0]].Line
	res.semSymbol = ic.semSymbol(polls)
	res.findings = append(res.findings, ic.semaphoreRaces("consumer", polls, ic.waitPolls(polls, pollSet), minScope)...)

	// Record semaphore offset if all polls share one constant offset.
	for idx, p := range polls {
		_, hasOff, off := ic.addrOrigin(p, ic.ins[p].Args[1])
		if idx == 0 {
			res.hasSemOffset, res.semOffset = hasOff, off
			res.semBytes = memBytes(ic.ins[p])
		} else if !hasOff || off != res.semOffset {
			res.hasSemOffset = false
		} else if memBytes(ic.ins[p]) != res.semBytes {
			res.semBytes = 0
		}
	}

	if len(tileLoads) == 0 {
		reason := "consumer has no global tile load"
		if opt.DataParam != "" {
			reason = fmt.Sprintf("consumer has no global tile load on parameter %q", opt.DataParam)
		}
		res.findings = append(res.findings, HandoffFinding{
			Side:   "consumer",
			Kind:   FindingNoTileAccess,
			Line:   ic.f.Line,
			Reason: reason,
		})
		if len(maybeLoads) == 0 {
			return res
		}
	}

	// Build stop-sets for fences and CTA barriers.
	validAcqFence := make([]bool, n)
	anyAcqFence := make([]bool, n)
	ctaBar := make([]bool, n)
	for i, in := range ic.ins {
		if sem, scope, ok := isOrderFence(in); ok && isAcquireSem(sem) {
			anyAcqFence[i] = true
			if scope >= minScope {
				validAcqFence[i] = true
			}
		}
		if isFullCTABarrier(in, ic.cta) {
			ctaBar[i] = true
		}
	}

	// Determine whether the consumer polls on a single lane (e.g. tid == 0).
	singleLanePoll := false
	for _, p := range polls {
		if ic.singleLane[p] {
			singleLanePoll = true
			break
		}
	}
	// A lane predicate may select no thread: then no thread waits.
	for _, p := range polls {
		if ic.singleLane[p] && !ic.waiterLanes(p) {
			shape := "a CTA of unknown size (no .reqntid or .maxntid)"
			if ic.cta > 0 {
				shape = fmt.Sprintf("a CTA of %d threads", ic.cta)
			}
			res.findings = append(res.findings, HandoffFinding{
				Side:   "consumer",
				Kind:   FindingNoWaiter,
				Line:   ic.ins[p].Line,
				Reason: fmt.Sprintf("poll %s at line %d: cannot show that its lane predicate selects a thread of %s", ic.ins[p].Opcode(), ic.ins[p].Line, shape),
			})
		}
	}

	// No synchronization orders a non-coherent load after the producer.
	for _, i := range tileLoads {
		if in := ic.ins[i]; in.Mnemonic == "ld" && slices.Contains(in.Mods, "nc") {
			res.findings = append(res.findings, HandoffFinding{
				Side:   "consumer",
				Kind:   FindingNoncoherentLoad,
				Line:   in.Line,
				Reason: fmt.Sprintf("tile load %s at line %d is non-coherent: the memory model does not apply to ld.global.nc (PTX 8.1), so no acquire orders it after the producer's stores", in.Opcode(), in.Line),
			})
		}
	}

	// A tile load must follow a poll that read a signaled value.
	for _, i := range ic.noWait(polls, pollSet, tileLoads, singleLanePoll, opt.SemInit) {
		what := "tile load"
		if !slices.Contains(tileLoads, i) {
			what = "CTA barrier before a tile load"
		}
		res.findings = append(res.findings, HandoffFinding{
			Side:   "consumer",
			Kind:   FindingNoWait,
			Line:   ic.ins[i].Line,
			Reason: fmt.Sprintf("%s at line %d is reachable while every poll reads the semaphore's initial value %d: no wait loop or guard on the polled value excludes it", what, ic.ins[i].Line, opt.SemInit),
		})
	}

	// Check M6 (load before acquire) and M3/M5 (missing CTA broadcast):
	//
	// In a single-lane consumer (C1/C2: if (tid==0) spin; bar.sync 0; ld.global),
	// non-waiter lanes bypass the spin block and join at bar.sync 0.
	// - If a tile load can reach a poll in the DAG, it was hoisted before the
	//   semaphore wait (M6).
	// - Otherwise, any path from entry to a tile load that bypasses polls MUST
	//   pass through a CTA barrier that is itself reachable from a poll (which
	//   establishes the single-lane acquire -> bar.sync -> peer-lane load edge).
	order := func(loads []int) []HandoffFinding {
		var out []HandoffFinding
		afterLoadsDAG := reachableStrict(n, ic.dagSuccs, loads, nil)
		loadBeforePoll := false
		for _, p := range polls {
			if afterLoadsDAG[p] {
				loadBeforePoll = true
				break
			}
		}
		if loadBeforePoll {
			for _, ld := range loads {
				r := reachableStrict(n, ic.dagSuccs, []int{ld}, nil)
				for _, p := range polls {
					if r[p] {
						out = append(out, HandoffFinding{
							Side:   "consumer",
							Kind:   FindingLoadBeforeAcquire,
							Line:   ic.ins[ld].Line,
							Reason: fmt.Sprintf("tile load at line %d executes before semaphore poll at line %d", ic.ins[ld].Line, ic.ins[p].Line),
						})
						break
					}
				}
			}
		} else if !singleLanePoll {
			// All-thread consumer: every path from entry to a tile load must pass
			// through a semaphore poll.
			// A poll under a data guard may not execute.
			unguarded := make([]bool, n)
			for _, p := range polls {
				unguarded[p] = ic.ins[p].Guard == nil
			}
			reachNoPoll := reachable(n, ic.succs, []int{0}, unguarded)
			for _, ld := range loads {
				if reachNoPoll[ld] {
					out = append(out, HandoffFinding{
						Side:   "consumer",
						Kind:   FindingLoadBeforeAcquire,
						Line:   ic.ins[ld].Line,
						Reason: fmt.Sprintf("tile load at line %d is reachable from entry without polling semaphore", ic.ins[ld].Line),
					})
				}
			}
		} else {
			// Single-lane consumer: check CTA broadcast barrier.
			fromPolls := reachableStrict(n, ic.succs, polls, nil)
			joinedBar := make([]bool, n)
			for i := range n {
				if ctaBar[i] && fromPolls[i] {
					joinedBar[i] = true
				}
			}
			// Non-waiter lanes bypassing polls must hit a joined CTA barrier.
			stopPollOrBar := make([]bool, n)
			for i := range n {
				stopPollOrBar[i] = pollSet[i] || joinedBar[i]
			}
			// Some thread that polls must not skip its poll: a load
			// that every single-lane poll's threads can reach without
			// polling is reached with no acquire.
			var skip []bool
			first := -1
			for _, p := range polls {
				if !ic.singleLane[p] {
					continue
				}
				r := ic.skipsPoll(p, pollSet)
				if skip == nil {
					skip, first = r, p
					continue
				}
				for i := range skip {
					skip[i] = skip[i] && r[i]
				}
			}
			for _, ld := range loads {
				if skip != nil && skip[ld] {
					out = append(out, HandoffFinding{
						Side:   "consumer",
						Kind:   FindingLoadBeforeAcquire,
						Line:   ic.ins[ld].Line,
						Reason: fmt.Sprintf("a thread that polls at line %d can reach tile load at line %d without executing poll %s", ic.ins[first].Line, ic.ins[ld].Line, ic.ins[first].Opcode()),
					})
				}
			}
			reachBypass := reachable(n, ic.succs, []int{0}, stopPollOrBar)
			reachPollNoBar := reachableStrict(n, ic.succs, polls, ctaBar)
			reportedBroadcast := false
			for _, ld := range loads {
				if opt.MultiThreadConsumer && (reachPollNoBar[ld] || reachBypass[ld]) {
					if !reportedBroadcast {
						reportedBroadcast = true
						out = append(out, HandoffFinding{
							Side:   "consumer",
							Kind:   FindingMissingBroadcast,
							Line:   ic.ins[ld].Line,
							Reason: fmt.Sprintf("single-lane consumer semaphore acquire reaches tile load at line %d without CTA broadcast bar.sync", ic.ins[ld].Line),
						})
					}
				} else if !opt.MultiThreadConsumer && reachBypass[ld] && !reachPollNoBar[ld] {
					out = append(out, HandoffFinding{
						Side:   "consumer",
						Kind:   FindingLoadBeforeAcquire,
						Line:   ic.ins[ld].Line,
						Reason: fmt.Sprintf("tile load at line %d is reachable without polling semaphore", ic.ins[ld].Line),
					})
				}
			}
		}

		return out
	}
	res.findings = append(res.findings, order(tileLoads)...)
	maybeSeen := make(map[int]bool)
	for _, f := range order(maybeLoads) {
		in := ic.ins[maybeIdx[f.Line]]
		maybeSeen[f.Line] = true
		f.Kind = FindingUnknownProvenance
		f.Reason = fmt.Sprintf("%s at line %d: generic address of unknown provenance; if it is a tile access, %s", in.Opcode(), f.Line, f.Reason)
		res.findings = append(res.findings, f)
	}

	// Check M4 & M2: acquire semantics and scope on every path from each poll to tile loads.
	minEffective := ScopeSys
	for _, p := range polls {
		in := ic.ins[p]
		// A volatile poll is a relaxed read at system scope (PTX 8.4.2):
		// not an acquire, but followed by an acquire fence it forms an
		// acquire pattern (PTX 8.8), so it takes the fence checks below.
		_, sem, scope := parseMemOp(in)
		if isAcquireSem(sem) && scope >= minScope {
			if scope < minEffective {
				minEffective = scope
			}
			continue
		}
		reachNoValidFence := reachableStrict(n, ic.succs, []int{p}, validAcqFence)
		for _, ld := range maybeLoads {
			x := ic.ins[ld]
			if reachNoValidFence[ld] && !maybeSeen[x.Line] {
				maybeSeen[x.Line] = true
				res.findings = append(res.findings, HandoffFinding{
					Side:   "consumer",
					Kind:   FindingUnknownProvenance,
					Line:   x.Line,
					Reason: fmt.Sprintf("%s at line %d: generic address of unknown provenance; if it is a tile access, it follows poll %s at line %d before an acquire fence of .%s", x.Opcode(), x.Line, in.Opcode(), in.Line, minScope),
				})
			}
		}
		if len(tileLoads) == 0 {
			continue
		}
		reachesLoadNoValid := false
		for _, ld := range tileLoads {
			if reachNoValidFence[ld] {
				reachesLoadNoValid = true
				break
			}
		}
		if !reachesLoadNoValid {
			// The poll and the fence form an acquire pattern only if the
			// poll is strong.
			if sc, ok := strongScope(in); !ok {
				minEffective = ScopeNone
				res.findings = append(res.findings, HandoffFinding{
					Side:   "consumer",
					Kind:   FindingWeakConsumerPoll,
					Line:   in.Line,
					Reason: fmt.Sprintf("consumer semaphore poll %s is a weak read, so the acquire fence after it forms no acquire pattern", in.Opcode()),
				})
			} else if sc < minScope {
				minEffective = min(minEffective, sc)
				res.findings = append(res.findings, HandoffFinding{
					Side:   "consumer",
					Kind:   FindingUnderscopedSync,
					Line:   in.Line,
					Reason: fmt.Sprintf("consumer semaphore poll %s before the acquire fence uses .%s scope, requires at least .%s", in.Opcode(), sc, minScope),
				})
			} else {
				minEffective = min(minEffective, minScope)
			}
			continue
		}
		// Path from poll to tile load lacks a valid >= minScope acquire.
		reachNoAnyFence := reachableStrict(n, ic.succs, []int{p}, anyAcqFence)
		reachesLoadNoAny := false
		for _, ld := range tileLoads {
			if reachNoAnyFence[ld] {
				reachesLoadNoAny = true
				break
			}
		}
		if isAcquireSem(sem) && scope > ScopeNone && scope < minScope {
			if scope < minEffective {
				minEffective = scope
			}
			res.findings = append(res.findings, HandoffFinding{
				Side:   "consumer",
				Kind:   FindingUnderscopedSync,
				Line:   in.Line,
				Reason: fmt.Sprintf("consumer semaphore acquire %s uses .%s scope, requires at least .%s", in.Opcode(), scope, minScope),
			})
		} else if !reachesLoadNoAny {
			fenceScope := findUnderscopedFenceScopeFrom(ic, p, tileLoads, minScope)
			if fenceScope < minEffective {
				minEffective = fenceScope
			}
			res.findings = append(res.findings, HandoffFinding{
				Side:   "consumer",
				Kind:   FindingUnderscopedSync,
				Line:   in.Line,
				Reason: fmt.Sprintf("consumer acquire fence after %s uses .%s scope, requires at least .%s", in.Opcode(), fenceScope, minScope),
			})
		} else {
			minEffective = ScopeNone
			reason := fmt.Sprintf("consumer semaphore poll %s reaches tile load without a .%s acquire or fence", in.Opcode(), minScope)
			if sem == SemVolatile {
				reason = fmt.Sprintf("consumer semaphore poll %s is a volatile (relaxed) read and reaches tile load without a .%s acquire fence", in.Opcode(), minScope)
			}
			res.findings = append(res.findings, HandoffFinding{
				Side:   "consumer",
				Kind:   FindingWeakConsumerPoll,
				Line:   in.Line,
				Reason: reason,
			})
		}
	}
	res.effectiveScope = minEffective

	return res
}

func findUnderscopedFenceScope(ic *instCFG, starts []int, target int, minScope MemScope) MemScope {
	best := ScopeNone
	fromStarts := reachableStrict(len(ic.ins), ic.succs, starts, nil)
	for i, in := range ic.ins {
		if !fromStarts[i] {
			continue
		}
		if _, scope, ok := isOrderFence(in); ok && scope < minScope {
			toTarget := reachableStrict(len(ic.ins), ic.succs, []int{i}, nil)
			if toTarget[target] && scope > best {
				best = scope
			}
		}
	}
	return best
}

func findUnderscopedFenceScopeFrom(ic *instCFG, start int, targets []int, minScope MemScope) MemScope {
	best := ScopeNone
	fromStart := reachableStrict(len(ic.ins), ic.succs, []int{start}, nil)
	for i, in := range ic.ins {
		if !fromStart[i] {
			continue
		}
		if _, scope, ok := isOrderFence(in); ok && scope < minScope {
			toTargets := reachableStrict(len(ic.ins), ic.succs, []int{i}, nil)
			for _, t := range targets {
				if toTargets[t] && scope > best {
					best = scope
				}
			}
		}
	}
	return best
}

// isDataParam reports whether param is the named data parameter.
func isDataParam(opt HandoffOptions, param string) bool {
	return opt.DataParam != "" && param == opt.DataParam
}
