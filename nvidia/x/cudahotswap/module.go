package cudahotswap

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"math"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
)

// ModuleFile is one source file of a compile unit. Name identifies the file in
// the source digest; the first file's name is the compiler's name for the
// unit. A Name need not be a path: SetWatchFiles names the files on disk.
type ModuleFile struct {
	Name string
	Code string
}

// ModuleSource describes one compile unit and the kernel entries it defines.
// Files are joined in order, each followed by a newline, into a single
// translation unit, so a later file may use the inline functions and templates
// of an earlier one. Compiler diagnostics therefore count lines from the first
// file. Headers reached with #include are tracked as for Source.
//
// Entries is fixed at RegisterModule. A nil Entries passed to Push keeps the
// registered list; any other list must equal it. A nil Flags passed to Push
// keeps the selected generation's flags.
type ModuleSource struct {
	Files   []ModuleFile
	Entries []string
	Flags   []string
}

// unit returns the translation unit and its digest. The digest covers file
// boundaries and names, so moving text between files changes it.
func (src ModuleSource) unit() (code, digest string) {
	var b strings.Builder
	h := sha256.New()
	for _, f := range src.Files {
		b.WriteString(f.Code)
		b.WriteByte('\n')
		fmt.Fprintf(h, "%q %x\n", f.Name, sha256.Sum256([]byte(f.Code)))
	}
	return b.String(), fmt.Sprintf("%x", h.Sum(nil))
}

func (src ModuleSource) validate() error {
	if len(src.Files) == 0 || len(src.Files) > 64 {
		return errors.New("module source requires 1..64 files")
	}
	total := 0
	for _, f := range src.Files {
		if f.Name == "" || f.Code == "" || len(f.Code) > (8<<20)-total {
			return errors.New("module source file requires a name and bounded code")
		}
		total += len(f.Code)
	}
	return nil
}

func validateModuleEntries(entries []string) error {
	if len(entries) == 0 || len(entries) > 256 {
		return errors.New("module requires 1..256 entries")
	}
	seen := make(map[string]bool, len(entries))
	for _, entry := range entries {
		if entry == "" || len(entry) > 256 || strings.ContainsRune(entry, 0) || seen[entry] {
			return fmt.Errorf("module entry %q is empty, oversized or repeated", entry)
		}
		seen[entry] = true
	}
	return nil
}

// ModuleLoader is a Loader that can bind several entries of one compiled
// image. RegisterModule requires it. LoadModule runs under the service's
// request lease. A nonnil image returned with an error is still owned by the
// caller, and cleanup errors follow the Loader contract.
type ModuleLoader interface {
	Loader
	LoadModule(ctx context.Context, c *Compilation, entries []string) (ModuleImage, error)
}

// ModuleImage is one loaded image and its bound entries, addressed by their
// position in the entries given to LoadModule. Wait and Close follow the
// Kernel contract; Close unloads every entry at once.
type ModuleImage interface {
	Raw(entry int) driver.Function
	Launch(entry int, cfg cudalaunch.Config, args ...any) error
	Wait(context.Context, *cuda.Stream) error
	Close() error
}

func nilImage(image ModuleImage) bool {
	if image == nil {
		return true
	}
	v := reflect.ValueOf(image)
	return v.Kind() == reflect.Pointer && v.IsNil()
}

// A moduleGeneration owns one loaded image: every entry of one compilation.
// Fields other than pins and retired are immutable once published. The
// registry lock protects retired and image.
type moduleGeneration struct {
	version    uint64
	digest     string
	key        string
	flags      []string
	signatures []cudalaunch.Signature
	functions  []driver.Function
	image      ModuleImage
	pins       atomic.Int64
	retired    bool
}

// A moduleSelection is what a Step acquires: one image and the State under
// which it was selected. Revert reselects the original image under a new
// Generation, so the selection, not the image, carries the State.
type moduleSelection struct {
	gen   *moduleGeneration
	state State
}

type moduleRegistry struct {
	mu      sync.RWMutex
	entries map[string]*Module
	closed  bool
}

// Module is a registered compile unit: several kernel entries compiled,
// loaded, checked, published and reverted together. A module generation is one
// loaded image holding every entry. Push publishes all entries of a candidate
// image with one pointer store, or none.
//
// The module keeps its original and its selected image loaded. Any other
// image is retired when it is superseded and unloaded when the last Step or
// Fixture that acquired it ends; it is never unloaded under one.
//
// Module entries are not registered kernels: Service.Launch, Pin, Push and
// the graph and stage bindings do not accept them. Established on NVIDIA GB10
// with NVRTCLoader; any other device runs the same host logic unmeasured.
type Module struct {
	service *Service
	name    string
	entries []string
	index   map[string]int
	current atomic.Pointer[moduleSelection]

	// The registry lock protects these.
	original *moduleGeneration
	loaded   []*moduleGeneration
	versions uint64

	// Service.mu protects these.
	check      *ModuleCheck
	source     ModuleSource
	watchFiles []string
}

// Name returns the registered module name.
func (m *Module) Name() string { return m.name }

// Entries returns a copy of the module's entry names in handle order.
func (m *Module) Entries() []string { return append([]string(nil), m.entries...) }

// State returns the module's current selection and settings stamp.
func (m *Module) State() State {
	state, _ := m.service.Status(m.name)
	return state
}

// Handle identifies one entry of a module in every generation. Bind it once;
// a Step resolves it by index, with no lookup by name. The zero Handle is
// invalid.
type Handle struct {
	module *Module
	index  int
}

// Handle binds entry, which must be one of the registered entries.
func (m *Module) Handle(entry string) (Handle, error) {
	i, ok := m.index[entry]
	if !ok {
		return Handle{}, fmt.Errorf("module handle: %q is not an entry of %q", entry, m.name)
	}
	return Handle{m, i}, nil
}

// compileModule does only host work: it compiles the unit and reads every
// entry's signature from the resulting PTX.
func (s *Service) compileModule(ctx context.Context, src ModuleSource, entries []string) (*Compilation, []cudalaunch.Signature, Source, error) {
	code, _ := src.unit()
	source := Source{Code: code, Filename: src.Files[0].Name, Entry: entries[0], Flags: src.Flags}
	c, err := s.loader.Compile(ctx, source)
	if err != nil {
		var owner io.Closer
		if errors.As(err, &owner) {
			s.mutations.Lock()
			cleanup := s.retainCleanup(nil)
			cleanup.adopt(owner)
			err = errors.Join(err, cleanup.Close())
			s.mutations.Unlock()
		}
		return nil, nil, source, &candidateCompileError{error: err}
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, source, err
	}
	if c == nil || c.Entry != source.Entry {
		return nil, nil, source, errors.New("compile module: missing or mismatched compilation")
	}
	signatures := make([]cudalaunch.Signature, len(entries))
	for i, entry := range entries {
		sig, err := cudalaunch.SignatureFromPTX(c.PTX, entry)
		if err != nil {
			return c, nil, source, fmt.Errorf("compile module entry %q: %w", entry, err)
		}
		if err := CheckABI(sig, sig); err != nil {
			return c, nil, source, err
		}
		signatures[i] = sig
	}
	return c, signatures, source, nil
}

// loadModule loads c under the caller's lease and adopts the image into
// cleanup, which owns it until publication.
func (s *Service) loadModule(ctx context.Context, cleanup *requestCleanup, c *Compilation, entries []string) (ModuleImage, []driver.Function, error) {
	loader, ok := s.loader.(ModuleLoader)
	if !ok {
		return nil, nil, errors.New("load module: loader does not implement ModuleLoader")
	}
	image, err := loader.LoadModule(ctx, c, entries)
	if !nilImage(image) {
		cleanup.adopt(image)
	}
	if err != nil {
		var owner io.Closer
		if errors.As(err, &owner) {
			cleanup.adopt(owner)
		}
		return nil, nil, err
	}
	if nilImage(image) {
		return nil, nil, errors.New("load module: missing loaded image")
	}
	functions := make([]driver.Function, len(entries))
	for i, entry := range entries {
		if functions[i] = image.Raw(i); functions[i] == 0 {
			return nil, nil, fmt.Errorf("load module: entry %q has no loaded function", entry)
		}
	}
	return image, functions, nil
}

// RegisterModule compiles one compile unit and registers every entry of the
// loaded image as the module's original generation. The name shares the
// namespace of registered kernels and stages. The service's loader must
// implement ModuleLoader. Compilation happens before a GPU lease is acquired.
//
// It is a function, not a Service method: a Module is used in process, through
// handles and steps, and has no transport endpoint.
func RegisterModule(ctx context.Context, s *Service, name string, source ModuleSource, label string) (m *Module, err error) {
	if ctx == nil {
		return nil, errors.New("register module: nil context")
	}
	if s == nil || s.loader == nil || name == "" {
		return nil, errors.New("register module: service and name are required")
	}
	if _, ok := s.loader.(ModuleLoader); !ok {
		return nil, errors.New("register module: loader does not implement ModuleLoader")
	}
	if err := source.validate(); err != nil {
		return nil, fmt.Errorf("register module: %w", err)
	}
	if err := validateModuleEntries(source.Entries); err != nil {
		return nil, fmt.Errorf("register module: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	source = cloneModuleSource(source)
	s.requests.RLock()
	defer s.requests.RUnlock()
	if err := s.available(); err != nil {
		return nil, err
	}
	c, signatures, compiled, err := s.compileModule(ctx, source, source.Entries)
	if err != nil {
		return nil, err
	}
	if err := admitLoad(c); err != nil {
		return nil, err
	}
	s.mutations.Lock()
	defer s.mutations.Unlock()
	if err := s.available(); err != nil {
		return nil, err
	}
	s.mu.Lock()
	_, exists := s.states[name]
	s.mu.Unlock()
	if exists {
		return nil, errors.New("register module: name already exists")
	}
	lease, err := s.acquire(ctx, name)
	if err != nil {
		return nil, err
	}
	cleanup := s.retainCleanup(lease)
	defer func() { err = errors.Join(err, cleanup.Close()); s.observeError(err) }()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	image, functions, err := s.loadModule(ctx, cleanup, c, source.Entries)
	if err != nil {
		return nil, err
	}
	_, digest := source.unit()
	g := &moduleGeneration{version: 1, digest: digest, key: c.Key, flags: source.Flags, signatures: signatures, functions: functions, image: image}
	m = &Module{service: s, name: name, entries: source.Entries, index: make(map[string]int, len(source.Entries)), original: g, loaded: []*moduleGeneration{g}, versions: 1, source: source}
	for i, entry := range source.Entries {
		m.index[entry] = i
	}
	state := State{Name: name, Kind: "module", Generation: 1, Version: 1, Label: label, SourceDigest: digest, CompilerKey: c.Key}
	r := &s.modules
	r.mu.Lock()
	if r.closed {
		r.mu.Unlock()
		return nil, errors.New("register module: module table is closed")
	}
	if r.entries == nil {
		r.entries = make(map[string]*Module)
	}
	r.entries[name] = m
	m.current.Store(&moduleSelection{gen: g, state: state})
	r.mu.Unlock()
	cleanup.owners = nil // The module now owns the image.
	s.mu.Lock()
	s.states[name] = state
	s.rememberWatchInputLocked(name, compiled, c)
	s.mu.Unlock()
	return m, nil
}

func cloneModuleSource(src ModuleSource) ModuleSource {
	src.Files = append([]ModuleFile(nil), src.Files...)
	src.Entries = append([]string(nil), src.Entries...)
	src.Flags = append([]string(nil), src.Flags...)
	return src
}

// Step is one generation of a module, acquired for a whole step. Every Handle
// resolves to that generation's entries until End, whatever is pushed
// meanwhile. A Step may be used by several goroutines; End must follow the
// completion of all work submitted through it.
type Step struct {
	mu      sync.Mutex
	module  *Module
	sel     *moduleSelection
	ended   atomic.Bool
	cleanup *requestCleanup
	done    bool
}

// Begin acquires the module's selected generation without GPU work and
// without waiting for a Push in progress. It allocates one Step.
func (m *Module) Begin() (*Step, error) {
	if m == nil {
		return nil, errors.New("begin step: nil module")
	}
	if err := m.service.available(); err != nil {
		return nil, err
	}
	r := &m.service.modules
	r.mu.RLock()
	sel := m.current.Load()
	if sel == nil {
		r.mu.RUnlock()
		return nil, errors.New("begin step: module is closed")
	}
	sel.gen.pins.Add(1)
	r.mu.RUnlock()
	return &Step{module: m, sel: sel}, nil
}

// State identifies the generation this step acquired.
func (p *Step) State() State {
	if p == nil || p.sel == nil {
		return State{}
	}
	return p.sel.state
}

// Function returns h's function in this step's generation. It returns zero
// after End, and for a Handle of another module. It neither allocates nor
// takes a lock.
func (p *Step) Function(h Handle) driver.Function {
	if p == nil || p.sel == nil || h.module != p.module || p.ended.Load() {
		return 0
	}
	return p.sel.gen.functions[h.index]
}

// Launch submits h's entry of this step's generation, checking args against
// that generation's signature. Like a function obtained from Pin, it takes no
// request lease: the caller keeps its buffers live and establishes completion
// with Wait before End.
func (p *Step) Launch(h Handle, cfg cudalaunch.Config, args ...any) error {
	if p == nil || p.sel == nil || h.module != p.module || p.ended.Load() {
		return errors.New("launch step: ended step or foreign handle")
	}
	err := p.sel.gen.image.Launch(h.index, cfg, args...)
	if err != nil {
		p.module.service.observeError(err)
	}
	return err
}

// Wait confirms completion of stream, or of the whole owning context for a
// nil stream, as Kernel.Wait does.
func (p *Step) Wait(ctx context.Context, stream *cuda.Stream) error {
	if ctx == nil {
		return errors.New("wait for step: nil context")
	}
	if p == nil || p.sel == nil || p.ended.Load() {
		return errors.New("wait for step: ended step")
	}
	err := p.sel.gen.image.Wait(ctx, stream)
	if err != nil {
		p.module.service.observeError(err)
	}
	return err
}

// End releases the step's generation. Ending a step on the original or the
// selected generation takes no lock on the GPU. Ending the last step on a
// retired generation unloads its image under a request lease; if the lease
// cannot be acquired the step stays acquired and End may be retried. Once the
// step has ended, Function returns zero even if unloading fails; the failed
// cleanup is retained for another End or for Service.Close.
func (p *Step) End(ctx context.Context) error {
	if ctx == nil {
		return errors.New("end step: nil context")
	}
	if p == nil || p.sel == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.done {
		return nil
	}
	s := p.module.service
	r := &s.modules
	g := p.sel.gen
	if p.cleanup == nil {
		r.mu.Lock()
		if !g.retired || g.pins.Load() != 1 {
			g.pins.Add(-1)
			p.ended.Store(true)
			p.done = true
			r.mu.Unlock()
			return nil
		}
		r.mu.Unlock()
	}
	s.mutations.RLock()
	defer s.mutations.RUnlock()
	if p.cleanup == nil {
		var lease io.Closer
		// Close may hold its lease because this generation was pinned.
		if s.closing == nil || s.closing.lease == nil {
			var err error
			lease, err = s.acquire(ctx, "release")
			if err != nil {
				return err
			}
		}
		p.cleanup = s.retainCleanup(lease)
		p.cleanup.collect = func() error {
			r.mu.Lock()
			defer r.mu.Unlock()
			if !p.ended.Swap(true) {
				g.pins.Add(-1)
			}
			return r.collectLocked()
		}
	}
	if err := p.cleanup.Close(); err != nil {
		return err
	}
	p.cleanup = nil
	p.done = true
	return nil
}

// collectLocked unloads retired images that nothing has acquired. The caller
// holds the registry lock and a GPU lease.
func (r *moduleRegistry) collectLocked() error {
	var result error
	for name, m := range r.entries {
		kept := m.loaded[:0]
		for _, g := range m.loaded {
			if g.retired && g.pins.Load() == 0 {
				if err := g.image.Close(); err != nil {
					result = errors.Join(result, fmt.Errorf("close module %q version %d: %w", name, g.version, err))
				} else {
					g.image = nil
					continue
				}
			}
			kept = append(kept, g)
		}
		for i := len(kept); i < len(m.loaded); i++ {
			m.loaded[i] = nil
		}
		m.loaded = kept
		if len(m.loaded) == 0 {
			delete(r.entries, name)
		}
	}
	return result
}

func (r *moduleRegistry) empty() bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return len(r.entries) == 0
}

// close retires every image. Images still acquired by a Step remain loaded
// and are reported with errGenerationPinned for a later retry.
func (r *moduleRegistry) close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.closed = true
	pinned := false
	for _, m := range r.entries {
		m.current.Store(nil)
		for _, g := range m.loaded {
			g.retired = true
			pinned = pinned || g.pins.Load() != 0
		}
	}
	err := r.collectLocked()
	if pinned {
		err = errors.Join(err, errGenerationPinned)
	}
	return err
}

// Revert selects the module's original image for every entry at once and
// advances Generation. Steps already begun keep the generation they acquired.
// The superseded image is unloaded once nothing has acquired it.
func (m *Module) Revert(ctx context.Context, label string) (state State, err error) {
	if ctx == nil {
		return State{}, errors.New("revert module: nil context")
	}
	if m == nil {
		return State{}, errors.New("revert module: nil module")
	}
	s := m.service
	s.requests.RLock()
	defer s.requests.RUnlock()
	s.mutations.Lock()
	defer s.mutations.Unlock()
	if err := s.available(); err != nil {
		return State{}, err
	}
	lease, err := s.acquire(ctx, m.name)
	if err != nil {
		return State{}, err
	}
	cleanup := s.retainCleanup(lease)
	defer func() { err = errors.Join(err, cleanup.Close()); s.observeError(err) }()
	s.mu.Lock()
	state = s.states[m.name]
	s.mu.Unlock()
	r := &s.modules
	r.mu.Lock()
	sel := m.current.Load()
	if r.closed || sel == nil {
		r.mu.Unlock()
		return State{}, errors.New("revert module: module is closed")
	}
	if sel.state.Generation == math.MaxUint64 {
		r.mu.Unlock()
		return State{}, errors.New("revert module: generation counter exhausted")
	}
	state.Generation, state.Version, state.Label = sel.state.Generation+1, m.original.version, label
	state.SourceDigest, state.CompilerKey = m.original.digest, m.original.key
	m.selectLocked(m.original, state)
	r.mu.Unlock()
	s.mu.Lock()
	s.states[m.name] = state
	s.mu.Unlock()
	cleanup.collect = s.modules.collect
	return state, nil
}

// selectLocked publishes g for every entry with one store and retires the
// superseded image unless it is the original. The caller holds the mutation
// gate and the registry lock, and records state in Service.states once it
// has released the registry lock: Service.mu is never acquired under it.
func (m *Module) selectLocked(g *moduleGeneration, state State) {
	prior := m.current.Load()
	m.current.Store(&moduleSelection{gen: g, state: state})
	if prior != nil && prior.gen != g && prior.gen != m.original {
		prior.gen.retired = true
	}
}

func (r *moduleRegistry) collect() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.collectLocked()
}
