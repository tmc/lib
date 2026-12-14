package hotswap

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/ptxcubin"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/sasslint"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

// PTXSource describes raw or agent-patched PTX and its target entry point.
// Contract holds optional declared clauses (such as Overlap, Identity, and
// Yield) merged with clauses derived from PTX by [DeriveContract] and
// [DeriveYield].
type PTXSource struct {
	PTX      string
	Entry    string
	Arch     string
	Options  ptxcubin.Options
	Contract Contract
}

// PTXCompiler assembles PTX into a native CUBIN image.
type PTXCompiler interface {
	CompilePTX(ctx context.Context, ptx []byte, opt ptxcubin.Options) (*ptxcubin.Result, error)
}

// PTXCompileFunc adapts a function to [PTXCompiler].
type PTXCompileFunc func(ctx context.Context, ptx []byte, opt ptxcubin.Options) (*ptxcubin.Result, error)

// CompilePTX calls f(ctx, ptx, opt).
func (f PTXCompileFunc) CompilePTX(ctx context.Context, ptx []byte, opt ptxcubin.Options) (*ptxcubin.Result, error) {
	return f(ctx, ptx, opt)
}

// PTXCandidate is a host-validated PTX-to-CUBIN candidate ready for admission
// and hot-swap publication. It owns no loaded CUDA module.
type PTXCandidate struct {
	Source      PTXSource
	Signature   cuda.Signature
	Contract    Contract
	Compilation *Compilation
	Arch        string
	Tool        string
	CompileWall int64
	Digest      string
}

// CandidateFromPTX validates raw or patched PTX, derives its [Contract] and
// optional [YieldClause], checks static PTX safety with [kernelcheck.CheckPTX],
// and assembles a native CUBIN into a [*Compilation] without acquiring a GPU
// lease. If compiler is nil, [ptxcubin.Compile] is used.
func CandidateFromPTX(ctx context.Context, src PTXSource, compiler PTXCompiler) (*PTXCandidate, error) {
	if ctx == nil {
		return nil, errors.New("ptx candidate: nil context")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if strings.TrimSpace(src.PTX) == "" || src.Entry == "" {
		return nil, errors.New("ptx candidate: ptx and entry are required")
	}
	sig, err := cuda.SignatureFromPTX(src.PTX, src.Entry)
	if err != nil {
		return nil, fmt.Errorf("ptx candidate signature: %w", err)
	}
	if err := CheckABI(sig, sig); err != nil {
		return nil, err
	}
	contract, err := DeriveContract(src.PTX, src.Entry)
	if err != nil {
		return nil, err
	}
	if contract, err = contract.declare(src.Contract); err != nil {
		return nil, err
	}
	if contract, err = contract.requireYield(src.PTX, src.Contract.Yield); err != nil {
		return nil, err
	}
	if err := kernelcheck.CheckPTX([]byte(src.PTX), src.Entry); err != nil {
		return nil, fmt.Errorf("ptx candidate static check: %w", err)
	}
	opt := src.Options
	if opt.Arch == "" {
		opt.Arch = src.Arch
	}
	if compiler == nil {
		compiler = PTXCompileFunc(ptxcubin.Compile)
	}
	start := time.Now()
	res, err := compiler.CompilePTX(ctx, []byte(src.PTX), opt)
	compileWall := time.Since(start).Nanoseconds()
	if err != nil {
		return nil, &candidateCompileError{error: fmt.Errorf("ptx candidate compile: %w", err), wall: compileWall}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if res == nil || len(res.CUBIN) == 0 {
		return nil, &candidateCompileError{error: errors.New("ptx candidate compile: empty cubin"), wall: compileWall}
	}
	digest := fmt.Sprintf("%x", sha256.Sum256([]byte(src.PTX)))
	arch := res.Arch
	if arch == "" {
		arch = opt.Arch
	}
	key := ptxCompilerKey(arch, opt.MaxRegisters, digest)
	comp := NewCompilationWithCUBIN(src.PTX, key, src.Entry, res.CUBIN)
	return &PTXCandidate{
		Source:      src,
		Signature:   sig,
		Contract:    contract,
		Compilation: comp,
		Arch:        arch,
		Tool:        res.Tool,
		CompileWall: compileWall,
		Digest:      digest,
	}, nil
}

func ptxCompilerKey(arch string, maxRegs int, digest string) string {
	short := digest
	if len(short) > 16 {
		short = short[:16]
	}
	if maxRegs > 0 {
		return "ptx:" + arch + ":r" + strconv.Itoa(maxRegs) + ":" + short
	}
	return "ptx:" + arch + ":" + short
}

// PTXLoader compiles raw PTX with ptxas/nvJitLink and loads CUBIN images
// through [cuda.LoadModule] (cuModuleLoadDataEx with CU_JIT_ERROR_LOG_BUFFER).
// Its zero value is not usable.
type PTXLoader struct {
	dev      *cuda.Device
	opts     ptxcubin.Options
	compiler PTXCompiler
	fallback Loader
}

// NewPTXLoader returns a [Loader] that assembles PTX via [ptxcubin.Compile]
// and loads native CUBINs into dev via [cuda.LoadModule]. It takes no GPU
// lease until Load is called.
func NewPTXLoader(dev *cuda.Device, opts ptxcubin.Options) (*PTXLoader, error) {
	if dev == nil {
		return nil, errors.New("create ptx loader: nil device")
	}
	return &PTXLoader{dev: dev, opts: opts}, nil
}

// WithCompiler overrides the PTX-to-CUBIN compiler used by l. A nil compiler
// restores the default [ptxcubin.Compile].
func (l *PTXLoader) WithCompiler(compiler PTXCompiler) *PTXLoader {
	if l != nil {
		l.compiler = compiler
	}
	return l
}

// WithFallback sets an optional fallback [Loader] (such as [*NVRTCLoader]) for
// non-PTX CUDA C++ sources passed to Compile.
func (l *PTXLoader) WithFallback(fallback Loader) *PTXLoader {
	if l != nil {
		l.fallback = fallback
	}
	return l
}

// CompilePTX implements [PTXCompiler] using l's configured compiler and default
// options.
func (l *PTXLoader) CompilePTX(ctx context.Context, ptx []byte, opt ptxcubin.Options) (*ptxcubin.Result, error) {
	merged := opt
	if merged.Arch == "" {
		merged.Arch = l.opts.Arch
	}
	if merged.Tool == "" {
		merged.Tool = l.opts.Tool
	}
	if merged.PTXAS == "" {
		merged.PTXAS = l.opts.PTXAS
	}
	if merged.MaxRegisters == 0 {
		merged.MaxRegisters = l.opts.MaxRegisters
	}
	if !merged.LineInfo {
		merged.LineInfo = l.opts.LineInfo
	}
	if l != nil && l.compiler != nil {
		return l.compiler.CompilePTX(ctx, ptx, merged)
	}
	return ptxcubin.Compile(ctx, ptx, merged)
}

// Compile assembles raw PTX directly to a CUBIN when source.Code contains PTX
// directives (or when no fallback loader is configured), and otherwise
// delegates to the fallback loader.
func (l *PTXLoader) Compile(ctx context.Context, source Source) (*Compilation, error) {
	if l == nil || l.dev == nil {
		return nil, errors.New("compile ptx: nil loader device")
	}
	if l.fallback != nil && !looksLikePTX(source.Code) {
		return l.fallback.Compile(ctx, source)
	}
	cand, err := CandidateFromPTX(ctx, PTXSource{
		PTX:      source.Code,
		Entry:    source.Entry,
		Options:  l.opts,
		Contract: source.Contract,
	}, l)
	if err != nil {
		return nil, err
	}
	return cand.Compilation, nil
}

// Load loads c's native CUBIN into l's device via [cuda.LoadModule]
// (cuModuleLoadDataEx) and binds c.Entry.
func (l *PTXLoader) Load(ctx context.Context, c *Compilation) (Kernel, error) {
	if l == nil || l.dev == nil {
		return nil, errors.New("load ptx kernel: nil loader device")
	}
	if ctx == nil {
		return nil, errors.New("load ptx kernel: nil context")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if c == nil || c.Entry == "" {
		return nil, errors.New("load ptx kernel: missing compilation or entry")
	}
	if c.loader != nil && l.fallback != nil {
		return l.fallback.Load(ctx, c)
	}
	if err := kernelcheck.CheckPTX([]byte(c.PTX), c.Entry); err != nil {
		return nil, fmt.Errorf("load ptx kernel: %w", err)
	}
	cubin, err := c.CUBIN()
	if err != nil {
		return nil, fmt.Errorf("load ptx kernel: %w", err)
	}
	sig, err := cuda.SignatureFromPTX(c.PTX, c.Entry)
	if err != nil {
		return nil, fmt.Errorf("load ptx kernel signature: %w", err)
	}
	module, err := cuda.LoadModule(l.dev, cubin)
	if err != nil {
		return nil, fmt.Errorf("load ptx kernel: %w", err)
	}
	result := &nativeKernel{
		module:      module,
		dev:         l.dev,
		signature:   sig,
		entry:       c.Entry,
		cubinSHA256: fmt.Sprintf("%x", sha256.Sum256(cubin)),
	}
	result.function, err = module.Function(c.Entry)
	if err != nil {
		return result, fmt.Errorf("bind ptx kernel: %w", err)
	}
	return result, nil
}

// NewPTXService creates an idle [Service] backed by [PTXLoader] and wires
// native replay fixtures for dev. It takes no GPU lease until a request
// performs loading, launching, or cleanup.
func NewPTXService(dev *cuda.Device, opts ptxcubin.Options) (*Service, error) {
	loader, err := NewPTXLoader(dev, opts)
	if err != nil {
		return nil, err
	}
	s, err := NewService(loader)
	if err != nil {
		return nil, err
	}
	s.newReplay = func(name string, spec replaySpec, policy replayPolicy, bindings []replayDeviceBinding) (replayBackend, error) {
		b, err := newCUDAReplayBackend(dev, spec, policy, bindings)
		if err != nil {
			return nil, err
		}
		b.acquire = func(ctx context.Context) (io.Closer, error) { return s.replayLease(ctx, name) }
		return b, nil
	}
	return s, nil
}

func looksLikePTX(code string) bool {
	return strings.Contains(code, ".version") && strings.Contains(code, ".entry")
}

// PushPTX compiles raw or agent-patched PTX directly to a CUBIN, validates its
// ABI against the serving generation, checks its derived [Contract] and
// [YieldClause], runs static PTX and cubin_vet checks without a GPU lease, and
// then loads, checks, and atomically publishes the new generation.
//
// A bad PTX ABI, misaligned vector contract, failed yield check, or failed
// cubin_vet check is refused before acquiring a GPU lease and leaves the active
// generation serving undisturbed.
func (s *Service) PushPTX(ctx context.Context, name string, src PTXSource, label string) (*PushResult, error) {
	return s.pushPTX(ctx, name, src, label, nil)
}

// PushPTXWithAdmission is like [Service.PushPTX], but runs admit (such as
// [SASSLintAdmission]) after host compilation and cubin_vet validation and
// before acquiring a GPU lease. Nil has the same behavior as [Service.PushPTX].
func (s *Service) PushPTXWithAdmission(ctx context.Context, name string, src PTXSource, label string, admit CandidateAdmission) (*PushResult, error) {
	return s.pushPTX(ctx, name, src, label, admit)
}

func (s *Service) pushPTX(ctx context.Context, name string, src PTXSource, label string, admit CandidateAdmission) (*PushResult, error) {
	if ctx == nil || s == nil || s.loader == nil {
		return nil, errors.New("push ptx: service and context are required")
	}
	result := &PushResult{Report: Report{
		Task:       name,
		Candidate:  label,
		Entry:      src.Entry,
		Outcome:    OutcomeOK,
		Recognized: true,
		Unmeasured: []string{"application end-to-end timing", "CUPTI kernel activity"},
	}}
	p, err := s.preparePTXCandidate(ctx, name, src)
	result.Report.Compile = &CompileReport{
		SourceSHA256: fmt.Sprintf("%x", sha256.Sum256([]byte(src.PTX))),
		SourceBytes:  len(src.PTX),
	}
	if p == nil {
		var compile *candidateCompileError
		if errors.As(err, &compile) {
			result.Report.Compile.Log = err.Error()
			result.Report.Compile.WallNanos = compile.wall
		}
		result.State, _ = s.Status(name)
		result.Selected = result.State
		var preparation *candidatePreparationError
		if errors.As(err, &preparation) {
			result.State = preparation.state
		}
		var vetErr *CubinVetError
		if errors.As(err, &vetErr) && vetErr.Receipt != nil {
			result.Report.CubinVet = cloneCubinVetReceipt(vetErr.Receipt)
		}
		result.State.Label = label
		if admit != nil && !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) && !errors.Is(err, ErrPoisoned) {
			err = fmt.Errorf("%w: %w", ErrAdmission, err)
		}
		return result, s.finishPush(result, err, false)
	}
	result.Report.CubinVet = cloneCubinVetReceipt(p.cubinVet)
	result.State = p.state
	result.State.Label = label
	result.Selected = p.state
	ptxDigest := fmt.Sprintf("%x", sha256.Sum256([]byte(p.compilation.PTX)))
	result.Report.Compile.PTXSHA256, result.Report.Compile.PTXBytes = ptxDigest, len(p.compilation.PTX)
	result.Report.Compile.WallNanos = p.compileWall
	if admit == nil {
		p.cubinSHA256 = compilationDigest(p.compilation)
	} else {
		image, err := p.compilation.CUBIN()
		if err == nil {
			p.cubinSHA256 = receipt.DigestBytes(image)
			p.receiptSHA256, err = admit(ctx, AdmissionCandidate{
				Baseline: p.state,
				Geometry: p.geometry,
				Entry:    p.compilation.Entry,
				PTX:      p.compilation.PTX,
				CUBIN:    image,
			})
			if err == nil && !receipt.ValidDigest(p.receiptSHA256) {
				err = errors.New("invalid admitted receipt identity")
			}
		}
		if err != nil {
			return result, s.finishPush(result, fmt.Errorf("%w: %w", ErrAdmission, err), false)
		}
	}
	checking, config, err := s.pushGPU(ctx, p, label, result)
	defer s.releasePushCheck(name, checking)
	if err != nil {
		return result, s.finishPush(result, err, false)
	}
	if config.Checker != nil {
		err = config.Checker(ctx, result.State)
		if err == nil {
			err = ctx.Err()
		}
		s.observeError(err)
		if err != nil && !config.KeepOnFailure && !serviceDeviceFault(err) {
			selected, rollbackErr := s.rollbackCheckedKernel(ctx, name, p.state.Version, label+": rollback", checking)
			if selected.Generation != 0 {
				result.Selected = selected
				result.RolledBack = true
			}
			err = errors.Join(err, rollbackErr)
		}
	}
	return result, s.finishPush(result, err, config.Checker != nil)
}

func (s *Service) preparePTXCandidate(ctx context.Context, name string, src PTXSource) (prepared *preparedCandidate, err error) {
	if ctx == nil {
		return nil, errors.New("prepare ptx candidate: nil context")
	}
	if s == nil || s.loader == nil {
		return nil, errors.New("prepare ptx candidate: nil service or loader")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s.requests.RLock()
	defer s.requests.RUnlock()
	s.mutations.RLock()
	if err := s.available(); err != nil {
		s.mutations.RUnlock()
		return nil, err
	}
	if err := s.mutationAvailable(name, nil); err != nil {
		s.mutations.RUnlock()
		return nil, err
	}
	s.mu.Lock()
	state, ok := s.states[name]
	settings := s.settings[name]
	if settings.geometry != nil {
		geometry := *settings.geometry
		settings.geometry = &geometry
	}
	s.mu.Unlock()
	if !ok {
		s.mutations.RUnlock()
		return nil, errors.New("prepare ptx candidate: kernel is not registered")
	}
	defer func() {
		if err != nil {
			err = &candidatePreparationError{state: state, cause: err}
		}
	}()
	s.table.mu.RLock()
	e := s.table.entries[name]
	var current *generation
	if e != nil {
		current = e.current.Load()
	}
	if s.table.closed || current == nil || current.retired || current.version != state.Version || e.revision != state.Generation {
		s.table.mu.RUnlock()
		s.mutations.RUnlock()
		return nil, errors.New("prepare ptx candidate: selected version is unavailable")
	}
	baseline := current.signature
	baseline.Params = append([]cuda.Param(nil), baseline.Params...)
	if src.Entry == "" {
		src.Entry = current.entry
	}
	s.table.mu.RUnlock()
	s.mutations.RUnlock()

	var compiler PTXCompiler
	if c, ok := s.loader.(PTXCompiler); ok {
		compiler = c
	}
	cand, err := CandidateFromPTX(ctx, src, compiler)
	if err != nil {
		return nil, err
	}
	if err := CheckABI(baseline, cand.Signature); err != nil {
		return nil, err
	}
	if err := admitLoad(cand.Compilation); err != nil {
		return nil, err
	}
	vetReceipt, err := s.vetCompilation(ctx, cand.Compilation)
	if err != nil {
		return nil, err
	}
	p := &preparedCandidate{
		name:        name,
		state:       state,
		source:      Source{Code: src.PTX, Entry: src.Entry, Contract: src.Contract},
		digest:      cand.Digest,
		signature:   cand.Signature,
		contract:    cand.Contract,
		compilation: cand.Compilation,
		compileWall: cand.CompileWall,
		cubinVet:    vetReceipt,
		geometry:    settings.geometry,
	}
	s.mutations.RLock()
	err = s.validateCandidate(p)
	s.mutations.RUnlock()
	if err != nil {
		return nil, err
	}
	return p, nil
}

// SASSLintFinding is one static SASS diagnostic reported by a linter such as
// nvidia/x/obs/cudaprof/sasslint (for example CALL.REL.NOINC slow-path calls,
// register spills, or >128-register occupancy cliffs).
type SASSLintFinding struct {
	Rule     string
	Severity string // "error", "warning", or "info"
	Kernel   string
	Message  string
}

// SASSLintFunc inspects a compiled CUBIN and entry name and returns any static
// SASS findings. Returning a non-nil error fails closed.
type SASSLintFunc func(ctx context.Context, entry string, cubin []byte) ([]SASSLintFinding, error)

// SASSLintError reports blocking static SASS findings that rejected a
// candidate before acquiring a GPU lease.
type SASSLintError struct {
	Entry    string
	Findings []SASSLintFinding
}

func (e *SASSLintError) Error() string {
	if e == nil || len(e.Findings) == 0 {
		return "sasslint rejected candidate"
	}
	parts := make([]string, 0, len(e.Findings))
	for _, f := range e.Findings {
		if f.Rule != "" {
			parts = append(parts, fmt.Sprintf("%s(%s): %s", f.Rule, f.Severity, f.Message))
		} else {
			parts = append(parts, fmt.Sprintf("%s: %s", f.Severity, f.Message))
		}
	}
	return fmt.Sprintf("sasslint rejected %q (%d blocking finding(s)): %s", e.Entry, len(e.Findings), strings.Join(parts, "; "))
}

// SASSLintAdmission adapts a static SASS linter (such as
// nvidia/x/obs/cudaprof/sasslint) into a [CandidateAdmission] hook.
//
// Any finding with Severity == "error" (or Severity == "warning" when
// failOnWarning is true) rejects the candidate with a [*SASSLintError] before
// a GPU lease is acquired. A nil linter, empty CUBIN, or linter error fails
// closed. On a clean pass it returns the SHA-256 receipt digest of cand.CUBIN.
func SASSLintAdmission(lint SASSLintFunc, failOnWarning bool) CandidateAdmission {
	return func(ctx context.Context, cand AdmissionCandidate) (string, error) {
		if lint == nil {
			return "", errors.New("sasslint admission: nil linter")
		}
		if len(cand.CUBIN) == 0 {
			return "", errors.New("sasslint admission: empty cubin")
		}
		findings, err := lint(ctx, cand.Entry, cand.CUBIN)
		if err != nil {
			return "", fmt.Errorf("sasslint admission: %w", err)
		}
		var blocking []SASSLintFinding
		for _, f := range findings {
			sev := strings.ToLower(strings.TrimSpace(f.Severity))
			if sev == "error" || (failOnWarning && (sev == "warn" || sev == "warning")) {
				blocking = append(blocking, f)
			}
		}
		if len(blocking) > 0 {
			return "", &SASSLintError{Entry: cand.Entry, Findings: blocking}
		}
		return receipt.DigestBytes(cand.CUBIN), nil
	}
}

// SASSDisassembler extracts ptxas informational logs and SASS disassembly text
// from a compiled CUBIN for [SASSLintTextAdmission].
type SASSDisassembler func(ctx context.Context, entry string, cubin []byte) (ptxasText, sassText string, err error)

// SASSLintTextAdmission wires [sasslint.LintText] directly as a
// [CandidateAdmission] gate. It runs disasm on the compiled CUBIN, lints the
// resulting ptxas/SASS output for arch, and rejects any kernel with blocking
// [sasslint.Finding]s (including CALL.REL.NOINC slowpaths and 129-register
// occupancy cliffs) or non-zero register spills before a GPU lease is acquired.
// It fails closed if no kernels are parsed or if entry does not match any
// parsed kernel report.
func SASSLintTextAdmission(arch string, disasm SASSDisassembler, failOnWarning bool, opts ...sasslint.Option) CandidateAdmission {
	return SASSLintAdmission(func(ctx context.Context, entry string, cubin []byte) ([]SASSLintFinding, error) {
		if disasm == nil {
			return nil, errors.New("nil disassembler")
		}
		ptxasText, sassText, err := disasm(ctx, entry, cubin)
		if err != nil {
			return nil, err
		}
		reports := sasslint.LintText(arch, ptxasText, sassText, opts...)
		if len(reports) == 0 {
			return nil, fmt.Errorf("no kernels parsed for entry %q", entry)
		}
		var out []SASSLintFinding
		matched := 0
		for _, rep := range reports {
			if entry != "" && rep.Kernel != entry {
				continue
			}
			matched++
			if rep.PTXAS != nil && rep.PTXAS.HasSpills() {
				out = append(out, SASSLintFinding{
					Rule:     "local_spill",
					Severity: string(sasslint.SeverityError),
					Kernel:   rep.Kernel,
					Message:  fmt.Sprintf("non-zero register spills (%d B stack, %d B spill stores, %d B spill loads)", rep.PTXAS.StackFrame, rep.PTXAS.SpillStores, rep.PTXAS.SpillLoads),
				})
			}
			for _, f := range rep.Findings {
				out = append(out, SASSLintFinding{
					Rule:     string(f.Rule),
					Severity: string(f.Severity),
					Kernel:   f.Kernel,
					Message:  f.Message,
				})
			}
		}
		if matched == 0 {
			return nil, fmt.Errorf("no sasslint report matched entry %q (parsed %d kernel(s))", entry, len(reports))
		}
		return out, nil
	}, failOnWarning)
}
