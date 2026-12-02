//go:build !darwin && !tpu

package main

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"sort"
	"sync"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

// sandboxLogitTolerance bounds the difference between a candidate's
// logits and the serving kernels' on the probe. It is serveLogitTolerance,
// the bound between the bfloat16 serving step and float32 transformers.
var sandboxLogitTolerance = hotswap.Tolerance{Abs: 0.14}

// sandboxProbe is a probe workload: prompts of synthetic tokens, each
// followed by greedy decode steps.
type sandboxProbe struct {
	prompts, promptLen, decode int
}

// positions is the longest context the probe attends.
func (p sandboxProbe) positions() int { return p.promptLen + p.decode }

// sandboxShortProbe is the workload Check runs. One decode step per prompt
// is the fewest that launches the decode-only entries; it attends only the
// first 25 positions.
var sandboxShortProbe = sandboxProbe{prompts: 2, promptLen: 24, decode: 1}

// sandboxTimings is the number of steps Time takes per arm and shape.
const sandboxTimings = 22

// deepProbe is the workload CheckDeep runs on s: prompts longer than
// serveMaxSplits times the positions one decode attention pass covers,
// so every split of every decode step loops more than once, then decode
// steps past them.
func deepProbe(s *serveStep) sandboxProbe {
	pass := serveAttentionThreads / (s.cfg.HeadDim() / 8)
	return sandboxProbe{prompts: 2, promptLen: serveMaxSplits*pass + 8, decode: 4}
}

// kernelSandbox installs, checks and promotes edited serve.cu sources in
// the serve steps of a running server without reloading weights.
//
// It holds the original generation, loaded at startup and never unloaded,
// the serving generation, and at most one installed candidate. Install
// compiles and binds a candidate that nothing serves. Check runs it beside
// the serving generation on a private probe step. Promote swaps every step
// to it between steps, all or none, and Reset promotes the original. A
// device error during Check or a swap that cannot be undone poisons the
// sandbox: every later call returns it while the steps keep serving the
// generation in place.
//
// A sandbox refuses steps it cannot swap whole: fp8, nvfp4 KV,
// tensor-parallel, partial-layer or megakernel steps, and steps whose
// module globals the host has handed to a trace.
type kernelSandbox struct {
	mu       sync.Mutex
	live     []*serveStep
	newProbe func() (*serveStep, error)
	probe    *serveStep

	// source is the serve.cu the original generation was compiled from,
	// and physicalLines reports whether its #line directives were
	// blanked (servePhysicalLines). Both are read once, when the sandbox
	// is built, so that no sandbox method reads the environment or
	// serveKernelsCUDA.
	source        string
	physicalLines bool

	original  *sandboxGen
	serving   *sandboxGen
	installed *sandboxGen
	version   uint64
	poisoned  error
	last      sandboxState

	// swapHook, if set, runs before step i swaps; only tests set it.
	swapHook func(i int) error
}

// sandboxGen is one serve.cu source loaded into every live step and,
// once checked, into the probe step.
type sandboxGen struct {
	cand     sandboxCandidate
	compiled *nvrtc.CompiledModule // nil for the original
	ptxText  string
	ptx      servePTXModule
	live     []*serveKernelGen
	probe    *serveKernelGen
	report   *sandboxReport
}

// newKernelSandbox records the steps' loaded serve.cu modules as the
// original generation. The steps were compiled from src, with its #line
// directives blanked if physicalLines is set; the sandbox compiles every
// candidate the same way. newProbe builds the probe step, on the first
// Check; it must compile serve.cu as the steps do.
func newKernelSandbox(steps []*serveStep, src string, physicalLines bool, newProbe func() (*serveStep, error)) (*kernelSandbox, error) {
	if len(steps) == 0 {
		return nil, errors.New("kernel sandbox: no steps")
	}
	g := &sandboxGen{cand: sandboxCandidate{Label: "original"}}
	for _, s := range steps {
		if err := sandboxRefuses(s); err != nil {
			return nil, fmt.Errorf("kernel sandbox: %w", err)
		}
		if s.dev != steps[0].dev || s.serveRecipe() != steps[0].serveRecipe() {
			return nil, errors.New("kernel sandbox: steps differ in device or serve.cu build")
		}
		g.live = append(g.live, s.kgen)
	}
	return &kernelSandbox{live: steps, newProbe: newProbe, source: src, physicalLines: physicalLines, original: g, serving: g}, nil
}

// sandboxRefuses reports why s cannot swap its serve.cu module whole.
func sandboxRefuses(s *serveStep) error {
	switch {
	case s.kgen == nil:
		return errors.New("step has no serve.cu generation")
	case s.fp8:
		return errors.New("fp8 steps are not supported")
	case s.nvfp4KV:
		return errors.New("nvfp4 KV steps are not supported")
	case s.tp != nil:
		return errors.New("tensor-parallel steps are not supported")
	case s.isPartialLayers():
		return errors.New("partial-layer steps are not supported")
	case s.mega != nil:
		return errors.New("the megakernel is bound separately")
	case s.reqTrace != nil:
		return errors.New("request tracing holds the address of serve_iket_prof")
	case s.iket != nil:
		return errors.New("iket tracing holds the module")
	}
	return nil
}

// serveRecipe is how a step compiles serve.cu.
type serveRecipe struct{ pdl, iket, noSubStages bool }

func (s *serveStep) serveRecipe() serveRecipe {
	return serveRecipe{pdl: s.pdl, iket: s.iketKernels, noSubStages: s.iketNoSubStages}
}

// compileServeSource compiles src, a serve.cu, as s's kernels were
// compiled, with its #line directives blanked if physicalLines is set.
func (s *serveStep) compileServeSource(src string, physicalLines bool) (*nvrtc.CompiledModule, error) {
	if physicalLines {
		src = servePhysicalLines(src)
	}
	arch := nvrtc.WithDeviceArch(s.dev)
	if s.pdl {
		return nvrtc.Compile(src, servePDLKernelOptions(arch)...)
	}
	src, err := serveFaultSource(src)
	if err != nil {
		return nil, err
	}
	return nvrtc.Compile(src, serveKernelOptions(arch, !s.iketKernels, s.iketNoSubStages)...)
}

// servePTX returns the parsed PTX of g, compiling b.source for the
// original generation, which may have come from a precompiled image.
func (b *kernelSandbox) servePTX(g *sandboxGen) (servePTXModule, error) {
	if g.ptx.entries != nil {
		return g.ptx, nil
	}
	ptx := g.ptxText
	if ptx == "" {
		cm, err := b.live[0].compileServeSource(b.source, b.physicalLines)
		if err != nil {
			return servePTXModule{}, fmt.Errorf("compile serving serve.cu: %w", err)
		}
		ptx = cm.PTX()
	}
	m, err := parseServePTX(ptx)
	if err != nil {
		return m, fmt.Errorf("serving serve.cu: %w", err)
	}
	g.ptxText, g.ptx = ptx, m
	return m, nil
}

// Install compiles src once, loads it into every step and binds the
// serve.cu kernels. It refuses a module that lacks an entry, changes an
// entry's parameters (hotswap.CheckABI), or whose module-scope variables
// differ from the serving module's (checkServeGlobals). A compile error
// leaves no candidate installed. Installing replaces an installed
// candidate.
func (b *kernelSandbox) Install(ctx context.Context, src []byte, label string) (sandboxCandidate, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.poisoned != nil {
		return sandboxCandidate{}, b.poisoned
	}
	if err := b.uninstallLocked(); err != nil {
		return sandboxCandidate{}, err
	}
	start := time.Now()
	serving, err := b.servePTX(b.serving)
	if err != nil {
		return sandboxCandidate{}, err
	}
	cm, err := b.live[0].compileServeSource(string(src), b.physicalLines)
	if err != nil {
		return sandboxCandidate{}, fmt.Errorf("install: %w", err)
	}
	ptx, err := parseServePTX(cm.PTX())
	if err != nil {
		return sandboxCandidate{}, fmt.Errorf("install: %w", err)
	}
	if err := checkServeABI(b.serving.ptxText, cm.PTX()); err != nil {
		return sandboxCandidate{}, fmt.Errorf("install: %w", err)
	}
	if err := checkServeGlobals(serving, ptx); err != nil {
		return sandboxCandidate{}, fmt.Errorf("install: %w", err)
	}
	b.version++
	g := &sandboxGen{
		cand:     sandboxCandidate{Version: b.version, Label: label, Source: fmt.Sprintf("%x", sha256.Sum256(src))},
		compiled: cm,
		ptxText:  cm.PTX(),
		ptx:      ptx,
		report:   &sandboxReport{Compile: time.Since(start)},
	}
	for i, s := range b.live {
		kg, err := loadServeGen(s.dev, s.pdl, cm)
		if err == nil {
			err = checkServeGlobalSizes(b.serving.live[i].mod, kg.mod)
			if err != nil {
				err = errors.Join(err, kg.mod.Close())
			}
		}
		if err != nil {
			for _, kg := range g.live {
				err = errors.Join(err, kg.mod.Close())
			}
			return sandboxCandidate{}, fmt.Errorf("install: step %d: %w", i, err)
		}
		g.live = append(g.live, kg)
	}
	b.installed = g
	return g.cand, nil
}

// loadServeGen loads cm on dev and binds its serve.cu kernels.
func loadServeGen(dev *cuda.Device, pdl bool, cm *nvrtc.CompiledModule) (*serveKernelGen, error) {
	mod, err := loadCUDAProgram(dev, cm)
	if err != nil {
		return nil, err
	}
	g, err := newServeKernelGen(mod, pdl, cm)
	if err != nil {
		return nil, errors.Join(err, mod.Close())
	}
	return g, nil
}

// checkServeABI refuses a candidate that lacks a serve.cu entry point or
// changes one's parameters.
func checkServeABI(serving, candidate string) error {
	want, err := cuda.ExtractSignaturesFromPTX(serving)
	if err != nil {
		return fmt.Errorf("serving signatures: %w", err)
	}
	got, err := cuda.ExtractSignaturesFromPTX(candidate)
	if err != nil {
		return fmt.Errorf("candidate signatures: %w", err)
	}
	for _, name := range serveEntryNames() {
		g, ok := got[name]
		if !ok {
			return fmt.Errorf("candidate lacks entry %s", name)
		}
		if err := hotswap.CheckABI(want[name], g); err != nil {
			return fmt.Errorf("entry %s: %w", name, err)
		}
	}
	return nil
}

// serveEntryNames returns the serve.cu entry points serveKernels binds,
// from its fields' cuda tags.
func serveEntryNames() []string {
	var names []string
	t := reflect.TypeFor[serveKernels]()
	for i := range t.NumField() {
		if name := t.Field(i).Tag.Get("cuda"); name != "" {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	return names
}

// checkServeGlobalSizes refuses a module whose host-written globals have
// sizes other than the serving module's.
func checkServeGlobalSizes(serving, candidate *cuda.Module) error {
	for _, name := range serveSandboxGlobals {
		was, werr := serveGlobalSize(serving, name)
		got, gerr := serveGlobalSize(candidate, name)
		switch {
		case werr != nil && gerr != nil:
			continue // in neither module
		case werr != nil || gerr != nil:
			return fmt.Errorf("global %s: in one module only", name)
		case was != got:
			return fmt.Errorf("global %s: %d bytes, serving module has %d", name, got, was)
		}
	}
	return nil
}

func serveGlobalSize(mod *cuda.Module, name string) (uint, error) {
	var size uint
	err := mod.WithGlobal(name, func(_ driver.DevicePtr, n uint) error {
		size = n
		return nil
	})
	return size, err
}

// carryServeGlobals copies the host-written globals of from into to.
func carryServeGlobals(from, to *cuda.Module) error {
	for _, name := range serveSandboxGlobals {
		var buf []byte
		err := from.WithGlobal(name, func(d driver.DevicePtr, n uint) error {
			buf = make([]byte, n)
			return d.CopyToHostPtr(unsafe.Pointer(&buf[0]), n)
		})
		if err != nil {
			if _, terr := serveGlobalSize(to, name); terr != nil {
				continue // in neither module
			}
			return fmt.Errorf("read %s: %w", name, err)
		}
		err = to.WithGlobal(name, func(d driver.DevicePtr, n uint) error {
			if n != uint(len(buf)) {
				return fmt.Errorf("%d bytes, want %d", n, len(buf))
			}
			return d.CopyFromHostPtr(unsafe.Pointer(&buf[0]), n)
		})
		if err != nil {
			return fmt.Errorf("write %s: %w", name, err)
		}
	}
	return nil
}

// swapGen makes s serve g between steps: it waits for s's stream, carries
// the host-written globals into g's module, and recaptures every graph s
// holds under g. On error s keeps its generation and graphs. It returns
// the generation s served before, which no graph or launch of s still
// references, and how many graphs it recaptured.
func (s *serveStep) swapGen(ctx context.Context, g *serveKernelGen) (old *serveKernelGen, recaptured int, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	old = s.kgen
	if old == g {
		return old, 0, nil
	}
	oldGraphs := s.graphs
	err = s.dev.WithContext(func() error {
		if err := s.stream.Synchronize(ctx); err != nil {
			return fmt.Errorf("drain step: %w", err)
		}
		if err := carryServeGlobals(old.mod, g.mod); err != nil {
			return err
		}
		s.graphs = make(map[serveCaptureKey]*graph.Exec, len(oldGraphs))
		s.useGen(g)
		for k := range oldGraphs {
			if _, err := s.graph(k.shape); err != nil {
				return fmt.Errorf("recapture: %w", err)
			}
		}
		return nil
	})
	if err != nil {
		if s.kgen == g {
			for _, e := range s.graphs {
				err = errors.Join(err, e.Close())
			}
			s.graphs = oldGraphs
			s.useGen(old)
		}
		return nil, 0, err
	}
	for _, e := range oldGraphs {
		_ = e.Close() // g is already live
	}
	if err := s.inspectKernelResources(); err != nil {
		s.recordRooflineError(err)
	}
	return old, len(s.graphs), nil
}

// Check runs sandboxShortProbe on the serving generation and on c and
// records the report Promote requires. It compares the greedy tokens of
// every probe step and their logits within sandboxLogitTolerance. A nil
// error with Passed false means c ran and disagreed.
//
// Check attends only the first 25 positions: a candidate wrong only at
// longer context, past a prefill tile or once decode attention loops
// within a split, passes it. CheckDeep covers those.
func (b *kernelSandbox) Check(ctx context.Context, c sandboxCandidate) (sandboxReport, error) {
	return b.check(ctx, c, false)
}

// CheckDeep is Check with deepProbe's workload, which attends past every
// split threshold of decode attention.
func (b *kernelSandbox) CheckDeep(ctx context.Context, c sandboxCandidate) (sandboxReport, error) {
	return b.check(ctx, c, true)
}

func (b *kernelSandbox) check(ctx context.Context, c sandboxCandidate, deep bool) (sandboxReport, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.poisoned != nil {
		return sandboxReport{}, b.poisoned
	}
	g := b.installed
	if g == nil || g.cand != c {
		return sandboxReport{}, fmt.Errorf("check: candidate %d is not installed", c.Version)
	}
	start := time.Now()
	if err := b.ensureProbe(g); err != nil {
		return sandboxReport{}, fmt.Errorf("check: %w", err)
	}
	r := g.report
	r.Candidate = c
	serving, err := b.servePTX(b.serving)
	if err != nil {
		return sandboxReport{}, fmt.Errorf("check: %w", err)
	}
	r.Changed = changedServeEntries(serving, g.ptx, serveEntryNames())
	probe := sandboxShortProbe
	if deep {
		probe = deepProbe(b.probe)
	}
	if n, held := probe.positions(), b.probe.cfg.MaxSeqLen; n > held {
		return sandboxReport{}, fmt.Errorf("check: probe attends %d positions, the probe step holds %d", n, held)
	}
	r.Deep, r.Positions = deep, probe.positions()
	want, err := b.probeRun(ctx, b.serving.probe, probe)
	if err != nil {
		return sandboxReport{}, b.poison(fmt.Errorf("check: serving probe: %w", err))
	}
	got, err := b.probeRun(ctx, g.probe, probe)
	if err != nil {
		return sandboxReport{}, b.poison(fmt.Errorf("check: candidate probe: %w", err))
	}
	r.Passed, r.Reason, r.Worst = compareProbe(want, got)
	r.Probe = time.Since(start)
	return *r, nil
}

// Time times, on the probe step, each probe shape that launches an entry
// c changes, on the serving generation and on c, and returns c's report
// with the timings. c must have passed Check.
func (b *kernelSandbox) Time(ctx context.Context, c sandboxCandidate) (sandboxReport, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.poisoned != nil {
		return sandboxReport{}, b.poisoned
	}
	g := b.installed
	if g == nil || g.cand != c {
		return sandboxReport{}, fmt.Errorf("time: candidate %d is not installed", c.Version)
	}
	if !g.report.Passed || g.report.Candidate != c {
		return sandboxReport{}, fmt.Errorf("time: candidate %d has not passed check", c.Version)
	}
	start := time.Now()
	shapes, err := b.probeTimings(ctx, g, g.report.Changed)
	if err != nil {
		return sandboxReport{}, b.poison(fmt.Errorf("time: %w", err))
	}
	g.report.Shapes = shapes
	g.report.Timing = time.Since(start)
	return *g.report, nil
}

// ensureProbe builds the probe step and loads the serving generation and
// g into it.
func (b *kernelSandbox) ensureProbe(g *sandboxGen) error {
	if b.probe == nil {
		p, err := b.newProbe()
		if err != nil {
			return fmt.Errorf("probe step: %w", err)
		}
		if p.serveRecipe() != b.live[0].serveRecipe() {
			return errors.Join(errors.New("probe step compiles serve.cu differently from the serving steps"), p.close())
		}
		if err := sandboxRefuses(p); err != nil {
			return errors.Join(fmt.Errorf("probe step: %w", err), p.close())
		}
		b.probe = p
		b.original.probe = p.kgen
	}
	for _, x := range []*sandboxGen{b.serving, g} {
		if x.probe != nil {
			continue
		}
		pg, err := loadServeGen(b.probe.dev, b.probe.pdl, x.compiled)
		if err != nil {
			return fmt.Errorf("probe load: %w", err)
		}
		x.probe = pg
	}
	return nil
}

// probeResult is the greedy tokens and the logits of every probe step.
type probeResult struct {
	tokens []int32
	logits [][]float32
}

// probeRun runs the probe workload w on the probe step serving g. The
// probe step serves the serving generation again when it returns.
func (b *kernelSandbox) probeRun(ctx context.Context, g *serveKernelGen, w sandboxProbe) (_ probeResult, err error) {
	p := b.probe
	if _, _, err := p.swapGen(ctx, g); err != nil {
		return probeResult{}, err
	}
	defer func() {
		if _, _, serr := p.swapGen(ctx, b.serving.probe); serr != nil {
			err = errors.Join(err, serr)
		}
	}()
	var res probeResult
	vocab := p.cfg.VocabSize
	step := func(rows []serveRow) error {
		out, err := p.run(ctx, rows, []int{len(rows) - 1})
		if err != nil {
			return err
		}
		logits := make([]float32, vocab)
		if err := p.dev.WithContext(func() error { return p.logits.Slice(0, vocab).CopyToHost(logits) }); err != nil {
			return err
		}
		res.tokens = append(res.tokens, out[0])
		res.logits = append(res.logits, logits)
		return nil
	}
	chunk := max(1, p.prefillRows)
	for prompt := range w.prompts {
		n := w.promptLen
		for lo := 0; lo < n; lo += chunk {
			hi := min(n, lo+chunk)
			rows := make([]serveRow, hi-lo)
			for i := range rows {
				rows[i] = serveRow{token: sandboxProbeToken(prompt, lo+i), slot: 0, pos: lo + i, prompt: true}
			}
			if err := step(rows); err != nil {
				return res, err
			}
		}
		for i := range w.decode {
			if err := step([]serveRow{{token: res.tokens[len(res.tokens)-1], slot: 0, pos: n + i}}); err != nil {
				return res, err
			}
		}
	}
	return res, nil
}

// sandboxProbeToken is token i of probe prompt p.
func sandboxProbeToken(p, i int) int32 { return int32(1000 + (p*977+i*7)%5000) }

// compareProbe reports whether got matches want, why not, and the largest
// logit difference.
func compareProbe(want, got probeResult) (ok bool, reason string, worst float64) {
	if len(got.tokens) != len(want.tokens) {
		return false, fmt.Sprintf("%d probe steps, want %d", len(got.tokens), len(want.tokens)), 0
	}
	for i := range want.tokens {
		c, err := hotswap.Compare(got.logits[i], want.logits[i], sandboxLogitTolerance)
		if c.Worst != nil {
			worst = max(worst, c.Worst.AbsErr)
		}
		switch {
		case err != nil:
			return false, fmt.Sprintf("probe step %d: %v", i, err), worst
		case !c.OK():
			return false, fmt.Sprintf("probe step %d: %d of %d logits outside %+v (%d non-finite)", i, c.Mismatches, c.Elements, sandboxLogitTolerance, c.NonFinite), worst
		case got.tokens[i] != want.tokens[i]:
			return false, fmt.Sprintf("probe step %d: token %d, want %d", i, got.tokens[i], want.tokens[i]), worst
		}
	}
	return true, "", worst
}

// probeTimings times, on the probe step, each probe shape that launches a
// changed entry: a decode step and a prompt chunk. The arms alternate in
// blocks, ABAB, and each reports its median.
func (b *kernelSandbox) probeTimings(ctx context.Context, g *sandboxGen, changed []string) (_ []sandboxShapeTiming, err error) {
	p := b.probe
	defer func() {
		if _, _, serr := p.swapGen(ctx, b.serving.probe); serr != nil {
			err = errors.Join(err, serr)
		}
	}()
	n := sandboxShortProbe.promptLen
	chunk := min(n, max(1, p.prefillRows))
	shapes := [][]serveRow{{{token: sandboxProbeToken(0, 0), slot: 0, pos: n}}}
	prompt := make([]serveRow, chunk)
	for i := range prompt {
		prompt[i] = serveRow{token: sandboxProbeToken(0, i), slot: 0, pos: i, prompt: true}
	}
	shapes = append(shapes, prompt)
	var out []sandboxShapeTiming
	for _, rows := range shapes {
		outputs := []int{len(rows) - 1}
		launched, err := p.launchedKernels(rows, outputs)
		if err != nil {
			return nil, err
		}
		var hit []string
		for _, name := range changed {
			if launched[name] {
				hit = append(hit, name)
			}
		}
		if len(hit) == 0 {
			continue
		}
		var arms [2][]time.Duration
		for block := range 4 {
			arm := block % 2
			if _, _, err := p.swapGen(ctx, [2]*serveKernelGen{b.serving.probe, g.probe}[arm]); err != nil {
				return nil, err
			}
			for range sandboxTimings / 2 {
				t0 := time.Now()
				if _, err := p.run(ctx, rows, outputs); err != nil {
					return nil, err
				}
				arms[arm] = append(arms[arm], time.Since(t0))
			}
		}
		out = append(out, sandboxShapeTiming{Rows: len(rows), Kernels: hit, Serving: medianDuration(arms[0]), Candidate: medianDuration(arms[1])})
	}
	return out, nil
}

func medianDuration(d []time.Duration) time.Duration {
	d = slices.Clone(d)
	slices.Sort(d)
	return d[len(d)/2]
}

// launchedKernels returns the serve.cu entries a step of rows launches,
// recorded without running them.
func (s *serveStep) launchedKernels(rows []serveRow, outputs []int) (map[string]bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	launched := map[string]bool{}
	err := s.dev.WithContext(func() error {
		sh, err := s.layout(rows, outputs)
		if err != nil {
			return err
		}
		t := &serveTrace{}
		s.trace = t
		defer func() { s.trace = nil }()
		for _, op := range s.ops(sh) {
			if err := op.run(); err != nil && !errors.Is(err, errServeTraced) {
				return fmt.Errorf("%s: %w", op.name, err)
			}
		}
		for _, l := range t.launches {
			launched[l.name] = true
		}
		return nil
	})
	return launched, err
}

// Promote swaps every step to c, which must have passed Check, one step at
// a time between its steps. If a step fails, every step already swapped
// is swapped back. The generation the steps served before is unloaded
// once no step references it, unless it is the original.
func (b *kernelSandbox) Promote(ctx context.Context, c sandboxCandidate) (sandboxState, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.poisoned != nil {
		return sandboxState{}, b.poisoned
	}
	g := b.installed
	switch {
	case g == nil || g.cand != c:
		return sandboxState{}, fmt.Errorf("promote: candidate %d is not installed", c.Version)
	case g.report == nil || !g.report.Passed || g.report.Candidate != c:
		return sandboxState{}, fmt.Errorf("promote: candidate %d has not passed check", c.Version)
	}
	if err := b.promoteLocked(ctx, g); err != nil {
		return b.last, err
	}
	b.installed = nil
	return b.last, nil
}

// Reset promotes the original generation.
func (b *kernelSandbox) Reset(ctx context.Context) (sandboxState, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.poisoned != nil {
		return sandboxState{}, b.poisoned
	}
	err := b.promoteLocked(ctx, b.original)
	return b.last, err
}

func (b *kernelSandbox) promoteLocked(ctx context.Context, g *sandboxGen) error {
	prev := b.serving
	st := sandboxState{Serving: g.cand}
	var swapped []int
	var err error
	for i, s := range b.live {
		if b.swapHook != nil {
			if err = b.swapHook(i); err != nil {
				break
			}
		}
		t0 := time.Now()
		var n int
		if _, n, err = s.swapGen(ctx, g.live[i]); err != nil {
			break
		}
		st.SwapPause = max(st.SwapPause, time.Since(t0))
		st.Recaptured += n
		swapped = append(swapped, i)
	}
	if err == nil {
		err = b.postCheck(g)
	}
	if err != nil {
		st = sandboxState{Serving: prev.cand, RolledBack: true}
		var rerr error
		for _, i := range swapped {
			if _, _, e := b.live[i].swapGen(ctx, prev.live[i]); e != nil {
				rerr = errors.Join(rerr, fmt.Errorf("step %d: %w", i, e))
			}
		}
		if rerr != nil {
			st.RollbackErr = rerr.Error()
			b.last = st
			return b.poison(errors.Join(err, fmt.Errorf("roll back: %w", rerr)))
		}
		b.last = st
		return fmt.Errorf("promote: %w", err)
	}
	b.serving = g
	if b.probe != nil && g.probe != nil {
		if _, _, err := b.probe.swapGen(ctx, g.probe); err != nil {
			return b.poison(fmt.Errorf("probe step: %w", err))
		}
	}
	if prev != b.original {
		err = b.unload(prev)
	}
	if b.installed != nil && b.installed != g {
		st.Installed = &b.installed.cand
	}
	b.last = st
	return err
}

// postCheck confirms every step launches g's kernels: each serve.cu
// launch of a decode step resolves to an entry of g's module.
func (b *kernelSandbox) postCheck(g *sandboxGen) error {
	for i, s := range b.live {
		if s.kgen != g.live[i] {
			return fmt.Errorf("step %d serves another generation", i)
		}
		launched, err := s.launchedKernels([]serveRow{{token: 0, slot: 0, pos: 0}}, []int{0})
		if err != nil {
			return fmt.Errorf("step %d: %w", i, err)
		}
		if launched["kernel outside serve.cu"] {
			return fmt.Errorf("step %d launches a kernel outside the promoted module", i)
		}
	}
	return nil
}

// unload closes g's modules. Module.Close waits for the context's work.
func (b *kernelSandbox) unload(g *sandboxGen) error {
	var err error
	for _, kg := range g.live {
		err = errors.Join(err, kg.mod.Close())
	}
	if g.probe != nil {
		err = errors.Join(err, g.probe.mod.Close())
	}
	return err
}

// Uninstall unloads the installed candidate, if any.
func (b *kernelSandbox) Uninstall() error {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.uninstallLocked()
}

func (b *kernelSandbox) uninstallLocked() error {
	g := b.installed
	if g == nil {
		return nil
	}
	b.installed = nil
	return b.unload(g)
}

// Status reports the serving and installed generations and the last
// swap.
func (b *kernelSandbox) Status() sandboxState {
	b.mu.Lock()
	defer b.mu.Unlock()
	st := b.last
	st.Serving = b.serving.cand
	st.Installed = nil
	if b.installed != nil {
		c := b.installed.cand
		st.Installed = &c
	}
	return st
}

func (b *kernelSandbox) poison(err error) error {
	b.poisoned = fmt.Errorf("kernel sandbox poisoned: %w", err)
	return b.poisoned
}

// Close unloads every generation the steps do not serve and closes the
// probe step.
func (b *kernelSandbox) Close() error {
	b.mu.Lock()
	defer b.mu.Unlock()
	err := b.uninstallLocked()
	if b.serving != b.original {
		err = errors.Join(err, b.unload(b.original))
	}
	if b.probe != nil {
		err = errors.Join(err, b.probe.close())
		b.probe = nil
	}
	return err
}
