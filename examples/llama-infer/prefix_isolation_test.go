//go:build !tpu

package main

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	_ "unsafe" // for go:linkname

	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

// The Lean model in lean/ (PrefixIsolation/Model.lean) mirrors the slot
// ledger, the block pool and the serve step that drives them, and proves
// that a request reuses only KV rows computed from its own tokens. The
// tests here tie the model to the Go code: TestPrefixIsolationModel runs a
// trace through the Go code and through lean/'s prefixtrace and compares
// every decision; TestPrefixIsolationPins fails when Go code the model
// mirrors, rather than calls, changes.

// isoNoFlushReset plants, in isoServer, the bug fixed in
// flushPrefixStoresAsync: a failed store flush left the pool as stored.
// prefixtrace models it with -noflushreset.
var isoNoFlushReset = false

// kvHashMask is kv's block hash mask, which kv's collision tests also
// set: with it 0xff, block hashes take 255 values.
//
//go:linkname kvHashMask github.com/tmc/lib/nvidia/x/nn/kv.hashTokenBlockMask
var kvHashMask uint64

// isoReq is a request holding a slot: a servePrompt and its sequence.
type isoReq struct {
	id, slot          int
	tokens, gen       []int32
	next, slotMatched int
	checked, failed   bool
}

type isoPlan struct {
	id, slot, start, k           int
	seq                          []int32
	first, last, commit, enabled bool
	prompt                       bool
	cached, hits                 int
	usePool                      bool
	blocks                       []int
	restores                     [][2]int
	prepared                     bool
}

// isoServer drives serveSlotKV and servePrefixCacheState as serveLoop and
// the CUDA backend do (acquireForPrompt, stepLocked,
// preparePromptPrefixLocked, queuePromptPrefixStores, abortPrefixStep,
// finishPrompt, release), without a device.
type isoServer struct {
	kv    *serveSlotKV
	state *servePrefixCacheState
	free  []int
	reqs  []*isoReq
	stats isoStats
}

// isoStats counts what a trace exercised.
type isoStats struct {
	slotReuse, poolReuse, writes int
	rejected                     int            // prompts with a resident block hash past their match
	failed                       map[string]int // failed steps by outcome
}

func (s *isoServer) req(id int) *isoReq {
	for _, r := range s.reqs {
		if r.id == id {
			return r
		}
	}
	return nil
}

func (s *isoServer) init(slots, capacity int) {
	*s = isoServer{kv: newServeSlotKV(slots), state: newServePrefixCacheState(capacity, 1)}
	for i := slots - 1; i >= 0; i-- {
		s.free = append(s.free, i)
	}
}

func (s *isoServer) admit(id int, tokens []int32, enabled bool) string {
	if s.req(id) != nil || len(s.free) == 0 {
		return fmt.Sprintf("admit %d none", id)
	}
	idx, matched := s.kv.selectFreeSlot(s.free, tokens, enabled)
	slot := s.free[idx]
	s.free = append(s.free[:idx], s.free[idx+1:]...)
	s.kv.onAcquire(slot, matched)
	s.reqs = append(s.reqs, &isoReq{id: id, slot: slot, tokens: tokens, slotMatched: matched})
	return fmt.Sprintf("admit %d %d %d", id, slot, matched)
}

func (s *isoServer) release(id int) {
	r := s.req(id)
	if r == nil {
		return
	}
	s.reqs = slices.DeleteFunc(s.reqs, func(q *isoReq) bool { return q.id == id })
	s.free = append(s.free, r.slot)
}

// prepare is preparePromptPrefixLocked.
func (s *isoServer) prepare(r *isoReq, pl *isoPlan, enabled bool) {
	r.checked = true
	pl.prepared = true
	if !enabled {
		r.slotMatched = 0
		s.kv.invalidateSlot(r.slot)
		return
	}
	slotCached := min(r.slotMatched, s.kv.matchedPrefix(r.slot, r.tokens))
	before, _, _ := s.state.counters()
	cached, usePool, match := s.state.observePromptWithSlot(r.tokens, slotCached, true)
	after, _, _ := s.state.counters()
	pl.cached, pl.usePool, pl.blocks, pl.hits = cached, usePool, match.Blocks, int(after-before)
	for _, h := range cudakv.HashPrefixBlocks(r.tokens, servePrefixBlockTokens)[len(match.Blocks):] {
		if _, ok := s.state.cache.LookupBlock(h); ok {
			s.stats.rejected++
			break
		}
	}
	switch {
	case cached <= 0:
		r.slotMatched = 0
		s.kv.invalidateSlot(r.slot)
	case !usePool:
		r.slotMatched = cached
		r.next = cached
		s.stats.slotReuse++
	default:
		r.slotMatched = 0
		s.kv.invalidateSlot(r.slot)
		for seqBlk, poolBlk := range match.Blocks {
			pl.restores = append(pl.restores, [2]int{seqBlk, poolBlk})
		}
		r.next = match.SuffixStart
		s.stats.poolReuse++
	}
}

// step runs one step's host side: the prompt rows of stepLocked, the
// stores, and on failure abortPrefixStep and the invalidations.
func (s *isoServer) step(out string, parts []string) ([]string, error) {
	var plans []*isoPlan
	seen := make(map[int]bool) // serveLoop gives a request one part per step
	for len(parts) > 0 {
		switch parts[0] {
		case "P":
			if len(parts) < 5 {
				return nil, fmt.Errorf("short part %q", parts)
			}
			id, k := atoi(parts[1]), atoi(parts[2])
			enabled, commit := parts[3] == "1", parts[4] == "1"
			parts = parts[5:]
			r := s.req(id)
			if seen[id] {
				continue
			}
			seen[id] = true
			if r == nil || r.failed || len(r.tokens) <= r.next || k == 0 {
				continue
			}
			pl := &isoPlan{id: id, slot: r.slot, seq: r.tokens, prompt: true, first: !r.checked, commit: commit, enabled: enabled}
			if pl.first {
				s.prepare(r, pl, enabled)
			}
			pl.k = min(k, len(r.tokens)-r.next)
			pl.start = r.next
			r.next += pl.k
			pl.last = r.next == len(r.tokens)
			plans = append(plans, pl)
		case "D":
			if len(parts) < 3 {
				return nil, fmt.Errorf("short part %q", parts)
			}
			id, tok := atoi(parts[1]), int32(atoi(parts[2]))
			parts = parts[3:]
			r := s.req(id)
			if seen[id] {
				continue
			}
			seen[id] = true
			if r == nil || r.failed || !r.checked || r.next < len(r.tokens) || r.next != len(r.tokens)+len(r.gen) {
				continue
			}
			r.gen = append(r.gen, tok)
			plans = append(plans, &isoPlan{id: id, slot: r.slot, start: r.next, k: 1})
			r.next++
		default:
			return nil, fmt.Errorf("bad part %q", parts[0])
		}
	}
	type store struct {
		slot   int
		writes []cudakv.PrefixBlockWrite
	}
	var stores []store
	for _, pl := range plans {
		if !pl.prompt || !pl.enabled {
			continue
		}
		if ws := s.state.storeBlocks(pl.seq, pl.start+pl.k); len(ws) > 0 {
			stores = append(stores, store{pl.slot, ws})
			s.stats.writes += len(ws)
		}
	}
	switch out {
	case "ok":
		for _, pl := range plans {
			if pl.prompt && pl.last {
				if pl.enabled && pl.commit {
					s.kv.commitPrompt(pl.slot, pl.seq)
				} else {
					s.kv.invalidateSlot(pl.slot)
				}
			}
		}
	case "failRestore", "failCompute", "failStore", "failAfter":
		pending := out == "failRestore" || out == "failCompute" || out == "failStore" && !isoNoFlushReset
		if pending && len(stores) > 0 {
			s.state.reset()
		}
		for _, pl := range plans {
			s.kv.invalidateSlot(pl.slot)
			if r := s.req(pl.id); r != nil {
				r.failed = true
			}
		}
		if s.stats.failed == nil {
			s.stats.failed = make(map[string]int)
		}
		s.stats.failed[out]++
	default:
		return nil, fmt.Errorf("bad outcome %q", out)
	}
	var lines []string
	for _, pl := range plans {
		l := fmt.Sprintf("plan %d slot=%d start=%d k=%d first=%s last=%s", pl.id, pl.slot, pl.start, pl.k, bit(pl.first), bit(pl.last))
		if pl.prepared {
			l += fmt.Sprintf(" cached=%d pool=%s hits=%d blocks=%s", pl.cached, bit(pl.usePool), pl.hits, joinInts(pl.blocks))
		}
		lines = append(lines, l)
	}
	for _, st := range stores {
		var ws []string
		for _, w := range st.writes {
			ws = append(ws, fmt.Sprintf("%d:%d", w.BlockIndex, w.PoolSlot))
		}
		lines = append(lines, fmt.Sprintf("store %d %s", st.slot, strings.Join(ws, " ")))
	}
	ledger := []string{fmt.Sprintf("ledger clock=%d", s.kv.clock)}
	for _, e := range s.kv.slots {
		ledger = append(ledger, fmt.Sprintf("%d/%d", e.validLen, e.lastUsed))
	}
	hits, total := s.state.hitsTokens.Load(), s.state.totalTokens.Load()
	lines = append(lines, strings.Join(ledger, " "),
		fmt.Sprintf("pool entries=%d", s.state.cache.Entries()),
		fmt.Sprintf("ctr %d %d %d %d", hits, total, s.state.hitsPrompts.Load(), s.state.missPrompts.Load()))
	return lines, nil
}

// exec applies one trace line, in prefixtrace's input format, and returns
// the lines prefixtrace prints for it.
func (s *isoServer) exec(line string) ([]string, error) {
	f := strings.Fields(line)
	if len(f) == 0 {
		return nil, nil
	}
	switch f[0] {
	case "init":
		s.init(atoi(f[1]), atoi(f[2]))
	case "admit":
		id, enabled := atoi(f[1]), f[2] == "1"
		n := atoi(f[3])
		tokens := make([]int32, n)
		for i := range tokens {
			tokens[i] = int32(atoi(f[4+i]))
		}
		return []string{s.admit(id, tokens, enabled)}, nil
	case "step":
		return s.step(f[1], f[2:])
	case "release":
		s.release(atoi(f[1]))
	case "cancel":
		if r := s.req(atoi(f[1])); r != nil {
			s.kv.invalidateSlot(r.slot)
			s.release(r.id)
		}
	case "resetslots":
		s.kv.reset()
	default:
		return nil, fmt.Errorf("bad event %q", f[0])
	}
	return nil, nil
}

func atoi(s string) int {
	n, err := strconv.Atoi(s)
	if err != nil {
		panic(err)
	}
	return n
}

func bit(b bool) string {
	if b {
		return "1"
	}
	return "0"
}

func joinInts(xs []int) string {
	var b strings.Builder
	for i, x := range xs {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.Itoa(x))
	}
	return b.String()
}

// isoTrace schedules prompts on a few slots as a serving loop might,
// running them through the Go code to decide what comes next, and returns
// the trace in prefixtrace's input format. Steps carry several requests'
// prefill chunks and decode rows; some steps fail at each point a step
// can, some prompts run with the prefix cache off or end after a settings
// change, and some are cancelled.
func isoTrace(t *testing.T, prompts [][]int32, seed uint64, slots, capacity int) ([]string, isoStats) {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 0))
	var s isoServer
	var trace []string
	run := func(line string) {
		if _, err := s.exec(line); err != nil {
			t.Fatal(err)
		}
		trace = append(trace, line)
	}
	run(fmt.Sprintf("init %d %d", slots, capacity))
	decodes := make(map[int]int)
	nextID := 1
	for len(prompts) > 0 || len(s.reqs) > 0 {
		for len(prompts) > 0 && len(s.free) > 0 {
			p := prompts[0]
			prompts = prompts[1:]
			var b strings.Builder
			fmt.Fprintf(&b, "admit %d %s %d", nextID, bit(rng.IntN(20) != 0), len(p))
			for _, tok := range p {
				fmt.Fprintf(&b, " %d", tok)
			}
			hashes := cudakv.HashPrefixBlocks(p, servePrefixBlockTokens)
			fmt.Fprintf(&b, " %d", len(hashes))
			for _, h := range hashes {
				fmt.Fprintf(&b, " %d", h)
			}
			run(b.String())
			decodes[nextID] = rng.IntN(4)
			nextID++
		}
		if rng.IntN(100) == 0 {
			run("resetslots")
		}
		step := []string{"step", "ok"}
		switch n := rng.IntN(100); {
		case n < 3:
			step[1] = "failRestore"
		case n < 6:
			step[1] = "failCompute"
		case n < 9:
			step[1] = "failStore"
		case n < 12:
			step[1] = "failAfter"
		}
		for _, r := range s.reqs {
			if r.next < len(r.tokens) {
				k := []int{16, 100, 256, len(r.tokens)}[rng.IntN(4)]
				step = append(step, "P", strconv.Itoa(r.id), strconv.Itoa(k), bit(rng.IntN(20) != 0), bit(rng.IntN(10) != 0))
			} else {
				step = append(step, "D", strconv.Itoa(r.id), strconv.Itoa(2+rng.IntN(4096)))
			}
		}
		run(strings.Join(step, " "))
		for _, r := range slices.Clone(s.reqs) {
			switch {
			case r.failed:
				run(fmt.Sprintf("release %d", r.id))
			case r.next < len(r.tokens) && rng.IntN(50) == 0:
				run(fmt.Sprintf("cancel %d", r.id))
			case r.next >= len(r.tokens) && len(r.gen) >= decodes[r.id]:
				run(fmt.Sprintf("release %d", r.id))
			}
		}
	}
	return trace, s.stats
}

// replay runs trace through the Go code and returns what it printed.
func replay(t *testing.T, trace []string) []string {
	t.Helper()
	var s isoServer
	var out []string
	for _, line := range trace {
		lines, err := s.exec(line)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, lines...)
	}
	return out
}

// prefixtrace builds lean/'s prefixtrace and returns a function that runs
// it on a trace with flags. It skips the test when lake is not installed.
func prefixtrace(t *testing.T) func(trace []string, flags ...string) []string {
	t.Helper()
	lake, err := exec.LookPath("lake")
	if err != nil {
		t.Skip("lake not found; install Lean (elan) to run the model")
	}
	build := exec.Command(lake, "build", "prefixtrace")
	build.Dir = "lean"
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("lake build prefixtrace: %v\n%s", err, out)
	}
	bin, err := filepath.Abs(filepath.Join("lean", ".lake", "build", "bin", "prefixtrace"))
	if err != nil {
		t.Fatal(err)
	}
	return func(trace []string, flags ...string) []string {
		cmd := exec.Command(bin, flags...)
		cmd.Stdin = strings.NewReader(strings.Join(trace, "\n") + "\n")
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		out, err := cmd.Output()
		if err != nil {
			t.Fatalf("prefixtrace %v: %v\n%s", flags, err, stderr.Bytes())
		}
		return strings.Split(strings.TrimSuffix(string(out), "\n"), "\n")
	}
}

// firstDiff returns the index of the first line where got and want differ,
// or -1 if they are equal.
func firstDiff(got, want []string) int {
	for i := range max(len(got), len(want)) {
		if i >= len(got) || i >= len(want) || got[i] != want[i] {
			return i
		}
	}
	return -1
}

// TestPrefixIsolationModel runs long-session traces through the Go slot
// ledger and block pool and through the Lean model, and compares every
// slot choice, match, restore, store, ledger and counter. With a planted
// mutant the Go code must differ from the model, and agree with the
// model's own copy of that mutant.
func TestPrefixIsolationModel(t *testing.T) {
	model := prefixtrace(t)
	prompts := longSessionPromptsOf(t, 10, 12, 384)
	tests := []struct {
		name   string
		mutant *bool
		flag   string // the model's copy of the mutant
	}{
		{"none", nil, ""},
		{"reuse", &servePrefixReuseMutant, "-trust"},
		{"counter", &servePrefixCounterMutant, "-inflate"},
		{"noflushreset", &isoNoFlushReset, "-noflushreset"},
	}
	failed := make(map[string]int)
	killed := make(map[string]bool)
	var total isoStats
	for _, run := range []struct {
		seed            uint64
		slots, capacity int
		mask            uint64 // block hash mask; below ^0, hashes collide
	}{
		{1, 4, 128, ^uint64(0)}, {2, 4, 128, ^uint64(0)}, {3, 4, 128, ^uint64(0)},
		{1, 6, 256, ^uint64(0)}, {2, 6, 256, ^uint64(0)}, {3, 6, 256, ^uint64(0)},
		{1, 4, 128, 0xff}, {2, 6, 256, 0xff}, {3, 4, 128, 3}, {1, 4, 128, 0},
	} {
		seed := run.seed
		kvHashMask = run.mask
		t.Cleanup(func() { kvHashMask = ^uint64(0) })
		trace, stats := isoTrace(t, prompts, seed, run.slots, run.capacity)
		if stats.writes <= run.capacity || len(stats.failed) == 0 {
			t.Fatalf("%+v: trace exercised %+v; want eviction and failures", run, stats)
		}
		if run.mask != ^uint64(0) && stats.rejected == 0 {
			t.Fatalf("%+v: trace exercised %+v; want colliding hashes rejected", run, stats)
		}
		t.Logf("%+v: %+v", run, stats)
		total.slotReuse += stats.slotReuse
		total.poolReuse += stats.poolReuse
		for k, n := range stats.failed {
			failed[k] += n
		}
		honest := model(trace)
		for _, tt := range tests {
			t.Run(fmt.Sprintf("%s/seed%d/slots%d/mask%x", tt.name, seed, run.slots, run.mask), func(t *testing.T) {
				if tt.mutant != nil {
					t.Cleanup(func() { *tt.mutant = false })
					*tt.mutant = true
				}
				got := replay(t, trace)
				i := firstDiff(got, honest)
				if tt.mutant == nil {
					if i >= 0 {
						t.Fatalf("line %d: Go and the model differ\ngo:    %s\nmodel: %s", i+1, at(got, i), at(honest, i))
					}
					return
				}
				killed[tt.name] = killed[tt.name] || i >= 0
				if i := firstDiff(got, model(trace, tt.flag)); i >= 0 {
					t.Fatalf("line %d: the Go %s mutant and the model's (%s) differ\ngo: %s", i+1, tt.name, tt.flag, at(got, i))
				}
			})
		}
	}
	for _, tt := range tests[1:] {
		if !killed[tt.name] {
			t.Errorf("the Go code with the %s mutant agrees with the model on every trace", tt.name)
		}
	}
	if total.slotReuse == 0 || total.poolReuse == 0 {
		t.Errorf("traces exercised %+v; want slot and pool reuse", total)
	}
	for _, out := range []string{"failRestore", "failCompute", "failStore", "failAfter"} {
		if failed[out] == 0 {
			t.Errorf("no step failed with %s", out)
		}
	}
}

func at(lines []string, i int) string {
	if i < len(lines) {
		return lines[i]
	}
	return "(end)"
}

// TestPrefixIsolationPins fails when a Go function the model mirrors,
// rather than calls, changes. On a change, check lean/PrefixIsolation/Model.lean
// and isoServer against the new code, then update lean/pins.txt with the
// line this test prints.
func TestPrefixIsolationPins(t *testing.T) {
	data, err := os.ReadFile("lean/pins.txt")
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	files := make(map[string]*ast.File)
	src := make(map[string][]byte)
	n := 0
	for _, line := range strings.Split(string(data), "\n") {
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		f := strings.Fields(line)
		if len(f) != 3 {
			t.Fatalf("bad pin %q", line)
		}
		file, name, want := f[0], f[1], f[2]
		if files[file] == nil {
			b, err := os.ReadFile(filepath.FromSlash(file))
			if err != nil {
				t.Fatal(err)
			}
			af, err := parser.ParseFile(fset, file, b, 0)
			if err != nil {
				t.Fatal(err)
			}
			files[file], src[file] = af, b
		}
		got := ""
		for _, d := range files[file].Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || funcName(fd) != name {
				continue
			}
			sum := sha256.Sum256(src[file][fset.Position(fd.Pos()).Offset:fset.Position(fd.End()).Offset])
			got = fmt.Sprintf("%x", sum[:8])
		}
		if got != want {
			t.Errorf("%s %s changed; check the model, then pin:\n%s %s %s", file, name, file, name, got)
		}
		n++
	}
	if n == 0 {
		t.Fatal("no pins")
	}
}

// funcName is fd's name, prefixed with its receiver's type name.
func funcName(fd *ast.FuncDecl) string {
	if fd.Recv == nil || len(fd.Recv.List) == 0 {
		return fd.Name.Name
	}
	typ := fd.Recv.List[0].Type
	if s, ok := typ.(*ast.StarExpr); ok {
		typ = s.X
	}
	if id, ok := typ.(*ast.Ident); ok {
		return id.Name + "." + fd.Name.Name
	}
	return fd.Name.Name
}
