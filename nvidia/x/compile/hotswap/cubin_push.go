package hotswap

import (
	"bytes"
	"context"
	"crypto/sha256"
	"debug/elf"
	"errors"
	"fmt"
	"io"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	hostelf "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// Sentinel errors returned by [VetCubinForSwap] and [Service.PushCubin] before
// any GPU lease is acquired or cuModuleLoadData is invoked.
var (
	// ErrCubinArch reports a cubin whose ELF SM architecture or .note.nv.tkinfo
	// target cannot run on the requested device compute capability.
	ErrCubinArch = errors.New("cudahotswap: cubin architecture mismatch")

	// ErrCubinABI reports a cubin whose EIATTR_KPARAM_INFO parameter count,
	// ordinals, byte sizes, or parameter-buffer offsets disagree with the
	// serving kernel's ABI.
	ErrCubinABI = errors.New("cudahotswap: cubin parameter ABI mismatch")

	// ErrCubinResources reports a cubin whose register count, static shared
	// memory, or per-thread stack/spill frame exceeds the swap policy ceiling.
	ErrCubinResources = errors.New("cudahotswap: cubin resource ceiling exceeded")

	// ErrCubinCapmerc reports a cubin carrying .nv.capmerc.* sections when the
	// swap policy rejects them (for example, on binary-patched cubins).
	ErrCubinCapmerc = errors.New("cudahotswap: cubin contains disallowed .nv.capmerc sections")
)

// CubinLoader is an optional interface a custom [Loader] may implement to load
// a pre-compiled CUBIN directly without PTX or NVRTC recompilation.
type CubinLoader interface {
	LoadCubin(ctx context.Context, entry string, cubin []byte, sig cuda.Signature) (Kernel, error)
}

// CubinSwapPolicy bounds what [VetCubinForSwap] admits for a pre-compiled CUBIN
// when PTX source is absent. Zero fields skip their respective bound, except
// that ELF validity, EM_CUDA machine, SM > 0, and a 16-byte-aligned .text.<entry>
// section are always required.
type CubinSwapPolicy struct {
	// TargetMajor and TargetMinor specify the device compute capability
	// (for example 12, 1 for sm_121a). When non-zero, the cubin's ELF arch
	// and .note.nv.tkinfo target (when present) must run on this device.
	TargetMajor int
	TargetMinor int

	// RequireExactArch refuses baseline or family-compatible cubins (such as
	// sm_120 or sm_120f on CC 12.1) when an exact SM match is required.
	RequireExactArch bool

	// Baseline is the serving kernel's parameter signature. When non-nil,
	// the cubin's EIATTR_KPARAM_INFO parameter count, ordinals, byte sizes,
	// and parameter-buffer offsets must match Baseline's CUDA ABI layout.
	Baseline *cuda.Signature

	// ExpectedParams directly specifies the required parameter-buffer layout
	// (for callers comparing cubins without a PTX-derived Baseline).
	ExpectedParams []hostelf.Param

	// Resource ceilings (0 means no ceiling):
	MaxRegisters   int // max EIATTR_REGCOUNT (e.g. 128 on sm_121a)
	MaxSharedBytes int // max .nv.shared.<entry> static shared memory bytes
	MaxFrameBytes  int // max EIATTR_FRAME_SIZE per-thread stack/spill frame bytes

	// ForbidSpillFrame rejects any kernel with EIATTR_FRAME_SIZE > 0 even
	// when MaxFrameBytes is 0.
	ForbidSpillFrame bool

	// RejectCapmerc rejects cubins containing .nv.capmerc.* sections (required
	// when guarding binary-patched cubins against stale Mercury mirrors).
	RejectCapmerc bool

	// ExtraChecks runs an optional caller-supplied host gate (such as sasslint)
	// after ELF metadata validation and before cuModuleLoadData.
	ExtraChecks func(ctx context.Context, info *CubinSwapInfo, cubin []byte) error
}

// CubinSwapInfo summarizes the ELF metadata verified by [VetCubinForSwap]
// before cuModuleLoadData.
type CubinSwapInfo struct {
	Entry       string
	SHA256      string
	ELFArchSM   int
	Target      sass.Target
	HasTKInfo   bool
	Registers   int
	MaxReg      int
	FrameBytes  int
	SharedBytes int
	ParamBytes  int
	ParamBank   int
	Params      []hostelf.Param
	HasCapmerc  bool
}

// CubinCandidate describes a pre-compiled CUBIN image to hot-swap into a
// registered kernel slot with zero NVRTC/PTX recompilation.
type CubinCandidate struct {
	Entry    string
	CUBIN    []byte
	Policy   CubinSwapPolicy
	Contract Contract
}

// VetCubinForSwap validates a pre-compiled CUBIN image on the host against
// policy before any GPU lease is acquired or cuModuleLoadData is called.
//
// When PTX is absent, it verifies:
//  1. Little-endian EM_CUDA ELF container and valid SM architecture;
//  2. Compute capability compatibility against TargetMajor.TargetMinor (using
//     both ELF e_flags and .note.nv.tkinfo when present);
//  3. Presence of entry with a non-empty, 16-byte-aligned .text.<entry>;
//  4. Parameter-buffer ABI match (count, ordinals, offsets, sizes, and
//     EIATTR_CBANK_PARAM_SIZE coverage) against Policy.Baseline or
//     Policy.ExpectedParams;
//  5. Register count, static shared memory, and stack/spill frame ceilings;
//  6. Optional .nv.capmerc.* rejection and Policy.ExtraChecks (e.g. sasslint).
func VetCubinForSwap(ctx context.Context, cubin []byte, entry string, policy CubinSwapPolicy) (*CubinSwapInfo, error) {
	if ctx == nil {
		return nil, errors.New("vet cubin for swap: nil context")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if entry == "" {
		return nil, errors.New("vet cubin for swap: empty entry name")
	}
	if len(cubin) == 0 {
		return nil, errors.New("vet cubin for swap: empty cubin image")
	}

	r := bytes.NewReader(cubin)
	sm, err := hostelf.Arch(r)
	if err != nil {
		return nil, fmt.Errorf("vet cubin for swap: %w", err)
	}
	f, err := hostelf.OpenCubin(r)
	if err != nil {
		return nil, fmt.Errorf("vet cubin for swap: open elf: %w", err)
	}
	defer f.Close()
	if f.Machine != elf.EM_CUDA {
		return nil, fmt.Errorf("vet cubin for swap: ELF machine %v, want %v", f.Machine, elf.EM_CUDA)
	}

	info := &CubinSwapInfo{
		Entry:     entry,
		SHA256:    fmt.Sprintf("%x", sha256.Sum256(cubin)),
		ELFArchSM: sm,
		Target:    sass.Target{SM: sm},
	}

	// Read .note.nv.tkinfo target when present to recover the feature suffix
	// ("a" or "f") that e_flags alone does not encode.
	if target, terr := sass.ReadTarget(r); terr == nil {
		info.Target = target
		info.HasTKInfo = true
	} else if !errors.Is(terr, sass.ErrNoTargetOption) {
		return nil, fmt.Errorf("%w: %v", ErrCubinArch, terr)
	}

	if policy.TargetMajor != 0 || policy.TargetMinor != 0 {
		wantSM := policy.TargetMajor*10 + policy.TargetMinor
		if policy.RequireExactArch {
			if info.ELFArchSM != wantSM || info.Target.SM != wantSM {
				return nil, fmt.Errorf("%w: cubin target %s (e_flags sm_%d) does not exactly match sm_%d",
					ErrCubinArch, info.Target, info.ELFArchSM, wantSM)
			}
		} else {
			if !info.Target.RunsOn(policy.TargetMajor, policy.TargetMinor) {
				return nil, fmt.Errorf("%w: cubin target %s cannot run on compute capability %d.%d",
					ErrCubinArch, info.Target, policy.TargetMajor, policy.TargetMinor)
			}
			// Guard against an e_flags SM from a different major or higher minor
			// when .note.nv.tkinfo was absent.
			if !info.HasTKInfo {
				hdrTarget := sass.Target{SM: info.ELFArchSM}
				if !hdrTarget.RunsOn(policy.TargetMajor, policy.TargetMinor) {
					return nil, fmt.Errorf("%w: cubin e_flags sm_%d cannot run on compute capability %d.%d",
						ErrCubinArch, info.ELFArchSM, policy.TargetMajor, policy.TargetMinor)
				}
			}
		}
	}

	textName := ".text." + entry
	var textSec *elf.Section
	textMatches := 0
	for _, sec := range f.Sections {
		if sec.Name == textName {
			textMatches++
			textSec = sec
		}
		if sec.Type != elf.SHT_NULL && strings.HasPrefix(sec.Name, hostelf.CapmercPrefix) {
			info.HasCapmerc = true
		}
	}
	if textMatches == 0 {
		return nil, fmt.Errorf("vet cubin for swap: missing %s section", textName)
	}
	if textMatches > 1 {
		return nil, fmt.Errorf("vet cubin for swap: duplicate %s sections (%d found)", textName, textMatches)
	}
	if textSec.Type != elf.SHT_PROGBITS {
		return nil, fmt.Errorf("vet cubin for swap: %s has section type %v, want %v", textName, textSec.Type, elf.SHT_PROGBITS)
	}
	if textSec.Size == 0 || textSec.Size%16 != 0 {
		return nil, fmt.Errorf("vet cubin for swap: %s size %d is not a positive multiple of 16 bytes", textName, textSec.Size)
	}
	cubinSize := uint64(len(cubin))
	if textSec.Offset > cubinSize || textSec.Size > cubinSize-textSec.Offset {
		return nil, fmt.Errorf("vet cubin for swap: %s range [%#x, +%#x) exceeds cubin size %#x",
			textName, textSec.Offset, textSec.Size, cubinSize)
	}
	if policy.RejectCapmerc && info.HasCapmerc {
		return nil, fmt.Errorf("%w: entry %q", ErrCubinCapmerc, entry)
	}

	kernels, err := hostelf.Kernels(f)
	if err != nil {
		return nil, fmt.Errorf("vet cubin for swap: parse .nv.info: %w", err)
	}
	var found *hostelf.Kernel
	for i := range kernels {
		if kernels[i].Name == entry {
			found = &kernels[i]
			break
		}
	}
	if found == nil {
		return nil, fmt.Errorf("vet cubin for swap: kernel %q not found in ELF metadata", entry)
	}

	info.Registers = found.Registers
	info.MaxReg = found.MaxReg
	info.FrameBytes = found.FrameBytes
	info.SharedBytes = found.SharedBytes
	info.ParamBytes = found.ParamBytes
	info.ParamBank = found.ParamBank
	info.Params = append([]hostelf.Param(nil), found.Params...)

	if policy.Baseline != nil {
		expected, endBytes, err := expectedParamLayout(*policy.Baseline)
		if err != nil {
			return nil, fmt.Errorf("%w: %v", ErrCubinABI, err)
		}
		if err := checkCubinParams(entry, info.Params, info.ParamBytes, expected, endBytes); err != nil {
			return nil, err
		}
	}
	if policy.ExpectedParams != nil {
		endBytes := 0
		for _, p := range policy.ExpectedParams {
			if end := p.Offset + p.Size; end > endBytes {
				endBytes = end
			}
		}
		if err := checkCubinParams(entry, info.Params, info.ParamBytes, policy.ExpectedParams, endBytes); err != nil {
			return nil, err
		}
	}

	if policy.MaxRegisters > 0 {
		if info.Registers <= 0 {
			return nil, fmt.Errorf("%w: %s omits EIATTR_REGCOUNT (required when MaxRegisters=%d)",
				ErrCubinResources, entry, policy.MaxRegisters)
		}
		if info.Registers > policy.MaxRegisters {
			return nil, fmt.Errorf("%w: %s uses %d registers, max %d",
				ErrCubinResources, entry, info.Registers, policy.MaxRegisters)
		}
	}
	if policy.MaxSharedBytes > 0 && info.SharedBytes > policy.MaxSharedBytes {
		return nil, fmt.Errorf("%w: %s uses %d static shared bytes, max %d",
			ErrCubinResources, entry, info.SharedBytes, policy.MaxSharedBytes)
	}
	if policy.ForbidSpillFrame {
		if info.FrameBytes < 0 {
			return nil, fmt.Errorf("%w: %s omits EIATTR_FRAME_SIZE (required when ForbidSpillFrame is set)",
				ErrCubinResources, entry)
		}
		if info.FrameBytes > 0 {
			return nil, fmt.Errorf("%w: %s has %d-byte stack/spill frame (spills forbidden)",
				ErrCubinResources, entry, info.FrameBytes)
		}
	}
	if policy.MaxFrameBytes > 0 {
		if info.FrameBytes < 0 {
			return nil, fmt.Errorf("%w: %s omits EIATTR_FRAME_SIZE (required when MaxFrameBytes=%d)",
				ErrCubinResources, entry, policy.MaxFrameBytes)
		}
		if info.FrameBytes > policy.MaxFrameBytes {
			return nil, fmt.Errorf("%w: %s has %d-byte stack/spill frame, max %d",
				ErrCubinResources, entry, info.FrameBytes, policy.MaxFrameBytes)
		}
	}

	if policy.ExtraChecks != nil {
		if err := policy.ExtraChecks(ctx, info, cubin); err != nil {
			return nil, err
		}
	}
	return info, nil
}

// expectedParamLayout computes the standard CUDA constant-bank parameter layout
// (ordinals, aligned byte offsets, and sizes) for a PTX-derived signature.
func expectedParamLayout(sig cuda.Signature) ([]hostelf.Param, int, error) {
	out := make([]hostelf.Param, len(sig.Params))
	offset := 0
	for i, p := range sig.Params {
		if p.Size <= 0 {
			return nil, 0, fmt.Errorf("baseline %q param %d has invalid size %d", sig.KernelName, i, p.Size)
		}
		align := paramAlignment(p.Size)
		offset = (offset + align - 1) &^ (align - 1)
		out[i] = hostelf.Param{
			Ordinal: i,
			Offset:  offset,
			Size:    p.Size,
		}
		offset += p.Size
	}
	return out, offset, nil
}

func paramAlignment(size int) int {
	switch {
	case size >= 16:
		return 16
	case size >= 8:
		return 8
	case size >= 4:
		return 4
	case size >= 2:
		return 2
	default:
		return 1
	}
}

func checkCubinParams(entry string, got []hostelf.Param, gotParamBytes int, want []hostelf.Param, wantEndBytes int) error {
	if len(got) != len(want) {
		return fmt.Errorf("%w: %s has %d parameter(s), want %d", ErrCubinABI, entry, len(got), len(want))
	}
	for i, w := range want {
		g := got[i]
		if g.Ordinal != w.Ordinal {
			return fmt.Errorf("%w: %s param %d has ordinal %d, want %d", ErrCubinABI, entry, i, g.Ordinal, w.Ordinal)
		}
		if g.Size != w.Size {
			return fmt.Errorf("%w: %s param %d has size %d bytes, want %d", ErrCubinABI, entry, i, g.Size, w.Size)
		}
		if g.Offset != w.Offset {
			return fmt.Errorf("%w: %s param %d has offset %#x, want %#x", ErrCubinABI, entry, i, g.Offset, w.Offset)
		}
	}
	if wantEndBytes > 0 && gotParamBytes < wantEndBytes {
		if gotParamBytes == 0 {
			return fmt.Errorf("%w: %s omits EIATTR_CBANK_PARAM_SIZE (required %d bytes)",
				ErrCubinABI, entry, wantEndBytes)
		}
		return fmt.Errorf("%w: %s EIATTR_CBANK_PARAM_SIZE=%d is smaller than required %d bytes",
			ErrCubinABI, entry, gotParamBytes, wantEndBytes)
	}
	return nil
}

// PushCubin hot-swaps a pre-compiled CUBIN image into the registered kernel
// slot name with zero NVRTC or PTX recompilation.
//
// Before acquiring any GPU lease or calling cuModuleLoadData, PushCubin runs
// [VetCubinForSwap] against the serving generation's parameter ABI and cand's
// policy, followed by the service's cubin vet hook (cudavet). Under one
// request lease it then loads the cubin directly, runs the configured replay
// [Fixture] (if any), patches registered CUDA graphs, and publishes atomically.
// A configured application Checker runs after publication and rolls back to
// the exact prior generation on failure unless KeepOnFailure is set.
func (s *Service) PushCubin(ctx context.Context, name string, cand CubinCandidate, label string) (*PushResult, error) {
	if ctx == nil || s == nil || s.loader == nil {
		return nil, errors.New("push cubin: service and context are required")
	}
	result := &PushResult{
		Report: Report{
			Task:       name,
			Candidate:  label,
			Entry:      cand.Entry,
			Outcome:    OutcomeOK,
			Recognized: true,
			Unmeasured: []string{"application end-to-end timing", "CUPTI kernel activity"},
		},
	}
	cubinCopy := bytes.Clone(cand.CUBIN)
	cubinDigest := fmt.Sprintf("%x", sha256.Sum256(cubinCopy))
	result.Report.Compile = &CompileReport{
		SourceSHA256: cubinDigest,
		SourceBytes:  len(cubinCopy),
	}

	p, err := s.prepareCubinCandidate(ctx, name, cand, cubinCopy, cubinDigest)
	if p == nil {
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
		return result, s.finishPush(result, err, false)
	}
	result.Report.CubinVet = cloneCubinVetReceipt(p.cubinVet)
	result.Report.Compile.WallNanos = p.compileWall
	result.State = p.state
	result.State.Label = label
	result.Selected = p.state

	checking, config, err := s.pushCubinGPU(ctx, p, label, result)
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

func (s *Service) prepareCubinCandidate(ctx context.Context, name string, cand CubinCandidate, cubin []byte, digest string) (prepared *preparedCandidate, err error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if cand.Entry == "" || len(cubin) == 0 {
		return nil, errors.New("prepare cubin candidate: entry and cubin bytes are required")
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
		return nil, errors.New("prepare cubin candidate: kernel is not registered")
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
		return nil, errors.New("prepare cubin candidate: selected version is unavailable")
	}
	baseline := current.signature
	baseline.Params = append([]cuda.Param(nil), baseline.Params...)
	s.table.mu.RUnlock()
	s.mutations.RUnlock()

	policy := cand.Policy
	if policy.Baseline == nil {
		policy.Baseline = &baseline
	}

	start := time.Now()
	info, err := VetCubinForSwap(ctx, cubin, cand.Entry, policy)
	vetWall := time.Since(start).Nanoseconds()
	if err != nil {
		return nil, err
	}

	key := "cubin:" + info.SHA256
	c := NewCompilationWithCUBIN("", key, cand.Entry, cubin)
	vetReceipt, err := s.vetCompilation(ctx, c)
	if err != nil {
		return nil, err
	}

	sig := baseline
	sig.KernelName = cand.Entry
	contract := cand.Contract
	if contract.Kernel == "" {
		contract.Kernel = cand.Entry
	}

	p := &preparedCandidate{
		name:        name,
		state:       state,
		source:      Source{Entry: cand.Entry, Contract: contract},
		digest:      digest,
		signature:   sig,
		contract:    contract,
		compilation: c,
		compileWall: vetWall,
		cubinVet:    vetReceipt,
		cubinSHA256: receipt.DigestBytes(cubin),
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

func (s *Service) pushCubinGPU(ctx context.Context, p *preparedCandidate, label string, result *PushResult) (checking *pushCheck, config CheckConfig, err error) {
	s.requests.RLock()
	defer s.requests.RUnlock()
	s.mutations.Lock()
	defer s.mutations.Unlock()
	defer func() {
		if !result.Published {
			s.mu.Lock()
			result.Selected = s.states[p.name]
			s.mu.Unlock()
		}
	}()
	if err := s.validateCandidate(p); err != nil {
		return nil, config, err
	}
	if err := s.mutationAvailable(p.name, nil); err != nil {
		return nil, config, err
	}
	s.mu.Lock()
	settings := s.settings[p.name]
	if settings.check != nil {
		config = *settings.check
	}
	s.mu.Unlock()
	if config.Fixture == nil && config.Checker == nil {
		return nil, config, errors.New("push cubin: no replay or application check configured")
	}
	if err := s.pushFixtureAvailable(p, settings, config); err != nil {
		return nil, config, err
	}
	prior, _, err := s.table.pin(p.name)
	if err != nil {
		return nil, config, err
	}
	checking = &pushCheck{prior: prior}
	if config.Checker != nil && !config.KeepOnFailure {
		checking.rollback, err = s.table.reserveRollback(p.name, prior.gen)
		if err != nil {
			return checking, config, err
		}
	}
	s.mu.Lock()
	if s.checking == nil {
		s.checking = make(map[string]*pushCheck)
	}
	s.checking[p.name] = checking
	s.mu.Unlock()

	lease, err := s.acquire(ctx, p.name)
	cleanup := s.retainCleanup(lease)
	defer func() { err = errors.Join(err, cleanup.close(ctx)); s.observeError(err) }()
	if err != nil {
		return checking, config, err
	}
	if lease == nil {
		return checking, config, errors.New("push cubin: acquire returned no lease")
	}
	checking.custody, err = captureRollbackCustody(lease)
	if err != nil {
		return checking, config, err
	}
	if err := ctx.Err(); err != nil {
		return checking, config, err
	}

	k, err := s.loadCubin(ctx, p)
	if !nilKernel(k) {
		cleanup.adopt(k)
	}
	if err != nil {
		var owner io.Closer
		if errors.As(err, &owner) {
			cleanup.adopt(owner)
		}
		return checking, config, err
	}
	if nilKernel(k) || k.Raw() == 0 {
		return checking, config, errors.New("push cubin: missing loaded function")
	}

	if f := config.Fixture; f != nil {
		f.mu.Lock()
		storedPolicy := f.replay.policy
		if config.Policy != nil {
			f.replay.policy = replayPolicy(*config.Policy)
		}
		released := false
		replayCtx := context.WithValue(ctx, pushLeaseKey{}, pushLeaseCapability{s, p.name, cleanup})
		r, checkErr := f.replay.Check(replayCtx, replayArm{Kernel: k, Release: func() error { released = true; return nil }})
		f.replay.policy = storedPolicy
		if !released || checkErr != nil {
			f.parent = cleanup
			cleanup.drain = f.close
		}
		f.mu.Unlock()
		setPushReplay(&result.Report, r)
		if checkErr != nil {
			return checking, config, checkErr
		}
		if !r.Pass {
			return checking, config, errPushReplayMismatch
		}
	}
	if err := ctx.Err(); err != nil {
		return checking, config, err
	}
	if err := s.validateCandidate(p); err != nil {
		return checking, config, err
	}

	candidate := &generation{
		digest:      p.digest,
		entry:       p.compilation.Entry,
		cubinSHA256: p.cubinSHA256,
		signature:   p.signature,
		contract:    p.contract,
		function:    k.Raw(),
		owner:       k,
	}
	patch, err := s.graphs.prepare(p.name, candidate)
	if patch != nil {
		cleanup.owners = nil
		cleanup.adopt(patch)
	}
	if err != nil {
		return checking, config, err
	}
	stamp, err := s.table.publish(p.name, candidate, p.state.Version)
	if err != nil {
		return checking, config, err
	}
	patch.published()
	state := State{
		Name:           p.name,
		Kind:           "kernel",
		Generation:     stamp.revision,
		Version:        stamp.version,
		ConfigRevision: p.state.ConfigRevision,
		Label:          label,
		SourceDigest:   p.digest,
		CompilerKey:    p.compilation.Key,
		Entry:          candidate.entry,
		CUBINSHA256:    candidate.cubinSHA256,
	}
	s.mu.Lock()
	s.states[p.name] = state
	s.versionKeys[candidate] = p.compilation.Key
	s.mu.Unlock()
	result.State, result.Selected, result.Published = state, state, true
	return checking, config, nil
}

func (s *Service) loadCubin(ctx context.Context, p *preparedCandidate) (Kernel, error) {
	cubin, err := p.compilation.CUBIN()
	if err != nil {
		return nil, fmt.Errorf("load cubin: %w", err)
	}
	if cl, ok := s.loader.(CubinLoader); ok {
		return cl.LoadCubin(ctx, p.compilation.Entry, cubin, p.signature)
	}
	if nl, ok := s.loader.(*NVRTCLoader); ok && nl != nil {
		return nl.loadRawCubin(ctx, p.compilation.Entry, cubin, p.signature)
	}
	return s.loader.Load(ctx, p.compilation)
}

func (l *NVRTCLoader) loadRawCubin(ctx context.Context, entry string, cubin []byte, sig cuda.Signature) (Kernel, error) {
	if l == nil || l.dev == nil {
		return nil, errors.New("load cubin: nil loader device")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	module, err := cuda.LoadModule(l.dev, cubin)
	if module == nil {
		return nil, err
	}
	result := &nativeKernel{
		module:      module,
		dev:         l.dev,
		signature:   sig,
		entry:       entry,
		cubinSHA256: fmt.Sprintf("%x", sha256.Sum256(cubin)),
	}
	if err != nil {
		return result, err
	}
	result.function, err = module.Function(entry)
	if err != nil {
		return result, fmt.Errorf("bind cubin kernel %q: %w", entry, err)
	}
	return result, nil
}
