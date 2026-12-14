package hotswap

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"math"
	"reflect"
	"sort"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// StepChecker checks a candidate generation before it is published. The step
// resolves every Handle to the candidate's entries, so the application can run
// one whole step against it, launching with Step.Launch or Step.Function. A
// nil error admits the candidate. The checker must establish completion of
// the work it submits before returning, and must not retain the step: Push
// ends it.
//
// Push holds the service's mutation gate and one request lease while the
// checker runs. Steps of the serving generation proceed concurrently, but the
// checker must not call Service or Module methods that mutate, pin through
// Service.Pin or launch through Service.Launch.
type StepChecker func(ctx context.Context, candidate *Step) error

// ModuleCheck selects the checks a candidate module must pass before it is
// published. Fixtures are per-entry replay fixtures recorded with
// Module.RecordFixture, keyed by entry; each replays its entry of the
// candidate against the recorded baseline. Step then runs once against the
// whole candidate. Every configured check must pass. At least one check is
// required: a module with neither is refused by Push.
type ModuleCheck struct {
	Step     StepChecker
	Fixtures map[string]*Fixture
}

// SetCheck copies the module's check settings and advances ConfigRevision
// without changing selected code. Each fixture must have been recorded for
// the named entry of this module and must stay open while configured.
func (m *Module) SetCheck(check ModuleCheck, label string) (State, error) {
	if m == nil {
		return State{}, errors.New("set module check: nil module")
	}
	if check.Step == nil && len(check.Fixtures) == 0 {
		return State{}, errors.New("set module check: no replay or step check")
	}
	fixtures := make(map[string]*Fixture, len(check.Fixtures))
	for entry, f := range check.Fixtures {
		i, ok := m.index[entry]
		if !ok || f == nil || f.module != m || f.entry != i {
			return State{}, fmt.Errorf("set module check: fixture was not recorded for entry %q of this module", entry)
		}
		fixtures[entry] = f
	}
	check.Fixtures = fixtures
	s := m.service
	s.mutations.Lock()
	defer s.mutations.Unlock()
	for entry, f := range fixtures {
		if err := f.available(); err != nil {
			return State{}, fmt.Errorf("set module check: entry %q: %w", entry, err)
		}
	}
	return s.setSettingsLocked(m.name, label, func(*kernelSettings) { m.check = &check })
}

// available reports whether the fixture can still replay.
func (f *Fixture) available() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.replay == nil {
		return errors.New("fixture is closed")
	}
	f.replay.mu.Lock()
	defer f.replay.mu.Unlock()
	if !f.replay.ready || f.replay.closed || f.replay.cleanupStarted {
		return errors.New("fixture is unavailable")
	}
	return nil
}

type preparedModule struct {
	sel         *moduleSelection
	config      uint64
	source      ModuleSource
	compiled    Source
	digest      string
	signatures  []cuda.Signature
	contracts   []Contract
	compilation *Compilation
	cubinVet    *CubinVetReceipt
}

// Push compiles source as one unit and replaces every entry of the module
// together, or none. In order: the unit is compiled and each entry's PTX
// signature is compared with the serving generation's, without a lease; the
// image is loaded under one request lease; each configured Fixture replays
// its entry; the StepChecker runs against the candidate; and the candidate is
// published with one store. A compile error, a missing entry, a signature
// change or a failed check returns an error and leaves the previous
// generation selected. No rollback is involved: a refused candidate was never
// visible to Begin.
//
// A nonnil result with an error must not be read as a successful check.
// Pushes of one module are serialized; one that finds the selection or
// settings changed during its compilation is refused.
func (m *Module) Push(ctx context.Context, source ModuleSource, label string) (*PushResult, error) {
	if ctx == nil || m == nil {
		return nil, errors.New("push module: module and context are required")
	}
	s := m.service
	result := &PushResult{Report: Report{Task: m.name, Candidate: label, Entry: m.entries[0], Outcome: OutcomeOK, Recognized: true, Unmeasured: []string{"application end-to-end timing", "CUPTI kernel activity"}}}
	result.State, _ = s.Status(m.name)
	result.Selected = result.State
	result.State.Label = label
	p, err := m.prepare(ctx, source, result)
	if err != nil {
		return result, s.finishPush(result, err, false)
	}
	app, err := m.pushGPU(ctx, p, label, result)
	return result, s.finishPush(result, err, app)
}

// prepare does only host work against a snapshot of the selection.
func (m *Module) prepare(ctx context.Context, source ModuleSource, result *PushResult) (*preparedModule, error) {
	s := m.service
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := source.validate(); err != nil {
		return nil, fmt.Errorf("push module: %w", err)
	}
	if source.Entries != nil && !reflect.DeepEqual(source.Entries, m.entries) {
		return nil, errors.New("push module: entries differ from the registered module")
	}
	source = cloneModuleSource(source)
	source.Entries = m.entries
	s.requests.RLock()
	defer s.requests.RUnlock()
	if err := s.available(); err != nil {
		return nil, err
	}
	sel := m.current.Load()
	if sel == nil {
		return nil, errors.New("push module: module is closed")
	}
	if source.Flags == nil {
		source.Flags = append([]string(nil), sel.gen.flags...)
	}
	code, digest := source.unit()
	result.Report.Compile = &CompileReport{SourceSHA256: fmt.Sprintf("%x", sha256.Sum256([]byte(code))), SourceBytes: len(code)}
	s.mu.Lock()
	config := s.states[m.name].ConfigRevision
	s.mu.Unlock()
	start := time.Now()
	c, signatures, compiled, err := s.compileModule(ctx, source, m.entries)
	result.Report.Compile.WallNanos = time.Since(start).Nanoseconds()
	if c != nil {
		result.Report.Compile.PTXSHA256, result.Report.Compile.PTXBytes = fmt.Sprintf("%x", sha256.Sum256([]byte(c.PTX))), len(c.PTX)
		// A compilation whose entries are then refused still defines the
		// include closure a watcher must follow to see the repair.
		s.mu.Lock()
		s.rememberWatchInputLocked(m.name, compiled, c)
		s.mu.Unlock()
	}
	if err != nil {
		var compile *candidateCompileError
		if errors.As(err, &compile) {
			compile.wall = result.Report.Compile.WallNanos
			result.Report.Compile.Log = err.Error()
		}
		return nil, err
	}
	contracts := make([]Contract, len(m.entries))
	for i := range signatures {
		if err := CheckABI(sel.gen.signatures[i], signatures[i]); err != nil {
			return nil, fmt.Errorf("push module entry %q: %w", m.entries[i], err)
		}
		contract, err := DeriveContract(c.PTX, m.entries[i])
		if err != nil {
			return nil, fmt.Errorf("push module entry %q: %w", m.entries[i], err)
		}
		contracts[i] = contract
	}
	if err := admitLoadEntries(c, m.entries); err != nil {
		return nil, err
	}
	vetReceipt, err := s.vetCompilation(ctx, c)
	if err != nil {
		var vetErr *CubinVetError
		if errors.As(err, &vetErr) && vetErr.Receipt != nil {
			result.Report.CubinVet = cloneCubinVetReceipt(vetErr.Receipt)
		}
		return nil, err
	}
	result.Report.CubinVet = cloneCubinVetReceipt(vetReceipt)
	return &preparedModule{sel: sel, config: config, source: source, compiled: compiled, digest: digest, signatures: signatures, contracts: contracts, compilation: c, cubinVet: vetReceipt}, nil
}

func (m *Module) pushGPU(ctx context.Context, p *preparedModule, label string, result *PushResult) (app bool, err error) {
	s := m.service
	s.requests.RLock()
	defer s.requests.RUnlock()
	s.mutations.Lock()
	defer s.mutations.Unlock()
	if err := s.available(); err != nil {
		return false, err
	}
	s.mu.Lock()
	state := s.states[m.name]
	check := m.check
	s.mu.Unlock()
	if m.current.Load() != p.sel || state.ConfigRevision != p.config {
		return false, errors.New("push module: module or settings changed during compilation")
	}
	if check == nil || (check.Step == nil && len(check.Fixtures) == 0) {
		return false, errors.New("push module: no replay or step check configured")
	}
	if p.sel.state.Generation == math.MaxUint64 {
		return false, errors.New("push module: generation counter exhausted")
	}
	entries := make([]string, 0, len(check.Fixtures))
	for entry := range check.Fixtures {
		entries = append(entries, entry)
	}
	sort.Strings(entries)
	for _, entry := range entries {
		if err := check.Fixtures[entry].available(); err != nil {
			return false, fmt.Errorf("push module: entry %q: %w", entry, err)
		}
	}
	lease, err := s.acquire(ctx, m.name)
	cleanup := s.retainCleanup(lease) // A nonnil lease on error remains owned.
	defer func() { err = errors.Join(err, cleanup.close(ctx)); s.observeError(err) }()
	if err != nil {
		return false, err
	}
	if lease == nil {
		return false, errors.New("push module: acquire returned no lease")
	}
	if err := ctx.Err(); err != nil {
		return false, err
	}
	image, functions, err := s.loadModule(ctx, cleanup, p.compilation, m.entries)
	if err != nil {
		return false, err
	}
	candidate := &moduleGeneration{digest: p.digest, key: p.compilation.Key, flags: p.source.Flags, signatures: p.signatures, functions: functions, image: image}
	for _, entry := range entries {
		f := check.Fixtures[entry]
		f.mu.Lock()
		// Check owns Release even on a later error. The unpublished image
		// must not close until the engine has established completion.
		released := false
		replayCtx := context.WithValue(ctx, pushLeaseKey{}, pushLeaseCapability{s, m.name, cleanup})
		r, checkErr := f.replay.Check(replayCtx, replayArm{Kernel: moduleKernel{image, m.index[entry]}, Release: func() error { released = true; return nil }})
		if !released || checkErr != nil {
			f.parent = cleanup
			cleanup.drain = f.close
		}
		f.mu.Unlock()
		setPushReplay(&result.Report, r)
		if checkErr != nil {
			return false, fmt.Errorf("push module entry %q: %w", entry, checkErr)
		}
		if !r.Pass {
			return false, fmt.Errorf("push module entry %q: %w", entry, errPushReplayMismatch)
		}
	}
	r := &s.modules
	r.mu.RLock()
	version := m.versions + 1
	r.mu.RUnlock()
	state.Generation, state.Version, state.Label = p.sel.state.Generation+1, version, label
	state.SourceDigest, state.CompilerKey = p.digest, p.compilation.Key
	if check.Step != nil {
		// The candidate step holds an ordinary pin, so a checker that ends
		// it does no harm. Nothing else can acquire an unpublished image.
		candidate.pins.Store(1)
		step := &Step{module: m, sel: &moduleSelection{gen: candidate, state: state}}
		err := check.Step(ctx, step)
		if !step.ended.Swap(true) {
			candidate.pins.Add(-1)
		}
		if err == nil {
			err = ctx.Err()
		}
		if err != nil {
			return true, err
		}
	}
	r.mu.Lock()
	if r.closed || m.current.Load() != p.sel || candidate.pins.Load() != 0 {
		r.mu.Unlock()
		return false, errors.New("push module: module changed or candidate retained during check")
	}
	m.versions = version
	candidate.version = version
	m.loaded = append(m.loaded, candidate)
	m.selectLocked(candidate, state)
	cleanup.owners = nil // The module now owns the image.
	collectErr := r.collectLocked()
	r.mu.Unlock()
	s.mu.Lock()
	s.states[m.name] = state
	m.source = p.source
	s.rememberWatchInputLocked(m.name, p.compiled, p.compilation)
	s.mu.Unlock()
	result.State, result.Selected, result.Published = state, state, true
	return false, collectErr
}
