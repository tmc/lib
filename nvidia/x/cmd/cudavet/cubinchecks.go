package main

import (
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
)

// A cubinCheck is one check of a kernel in a cubin.
type cubinCheck struct {
	name string
	doc  string
	sass bool // needs the kernel's SASS
	run  func(u *kernelUnit)
}

// cubinChecks are the checks "cudavet cubin" runs, in order. The package
// checks run the ones marked kernelSide on every cubin a //cuda:cubin
// directive names.
var cubinChecks = []*cubinCheck{
	{name: "abi", doc: "launch parameters, budgets and block shape against .nv.info", run: checkABI},
	{name: "align", doc: "pointer byte offsets against the alignment the SASS needs", sass: true, run: checkAlign},
	{name: "target", doc: "the cubin's target against the -device compute capability", run: checkTarget},
	{name: "headroom", doc: "shared memory, registers and threads against the target's hardware limits", run: checkHeadroom},
	{name: "resources", doc: "registers the instructions name against EIATTR_REGCOUNT", sass: true, run: checkResources},
	{name: "asyncwait", doc: "a shared read that can run before the asynchronous copy it reads completes", sass: true, run: checkAsyncWait},
	{name: "smembounds", doc: "a shared memory access past the kernel's static and -dyn-smem shared memory", sass: true, run: checkSharedBounds},
	{name: "barrier", doc: "a CTA barrier some threads of the block reach and others skip, or one that waits for more threads than the block has", sass: true, run: checkBarriers},
	{name: "publish", doc: "a potential single-thread publication missing a CTA barrier before its fence", sass: true, run: checkPublish},
	{name: "proxywait", doc: "potentially unordered accesses to bulk copy sources and destinations", sass: true, run: checkProxyWait},
	{name: "features", doc: "unused target hardware features (TMA, tensor MMA, wide loads) in SASS", sass: true, run: checkFeatures},
	{name: "ldgstspred", doc: "unpredicated LDGSTS (cp.async) tail-slack reads in SASS", sass: true, run: checkLDGSTSPred},
	{name: "fp-atomic", doc: "non-associative floating-point atomics/reductions in SASS", sass: true, run: checkFPAtomic},
	{name: "streamk-grid-taint", doc: "grid-size or blockIdx.y taint into FP reductions or fixup atomics in SASS", sass: true, run: checkStreamKGridTaint},
	{name: "equiv", doc: "bounded SASS equivalence against the -base listing or cubin"},
}

// kernelSide lists the cubin checks that need no host launch facts, which
// the package checks run on cubins named by //cuda:cubin directives.
var kernelSide = []string{"headroom", "resources", "asyncwait", "smembounds", "barrier"}

func cubinCheckNames() []string {
	var names []string
	for _, c := range cubinChecks {
		names = append(names, c.name)
	}
	return names
}

// A kernelUnit is one kernel of a cubin under check.
type kernelUnit struct {
	file   string // base name of the cubin, for positions
	image  *cudasass.CubinImage
	k      elfinspect.Kernel
	sm     int             // from the ELF header
	target cudasass.Target // zero when the cubin does not record one
	opts   *cubinOptions
	first  bool // the first kernel checked, which reports file-level findings

	fn      *cudasass.Function // nil when the SASS is not at hand
	sassErr error              // why fn is nil

	kr       *CubinVetKernel
	reach    *cudacallgraph.KernelContext
	offsets  map[int]int64
	contract *cudasass.Contract
	cErr     error
	cDone    bool

	findings []Finding
}

func (u *kernelUnit) report(check, sev string, pc int64, format string, args ...any) *Finding {
	f := Finding{
		Posn:     u.file + ":" + u.k.Name,
		Check:    check,
		Severity: sev,
		Kernel:   u.k.Name,
		Message:  fmt.Sprintf(format, args...),
	}
	if u.reach != nil {
		f.Reachability = u.reach.Status
	}
	if pc >= 0 {
		f.PC = fmt.Sprintf("%#x", pc)
		f.Posn += "+" + f.PC
	}
	u.findings = append(u.findings, f)
	return &u.findings[len(u.findings)-1]
}

func (u *kernelUnit) errorf(check string, pc int64, format string, args ...any) {
	u.report(check, SeverityError, pc, format, args...)
}

func (u *kernelUnit) warnf(check string, pc int64, format string, args ...any) {
	u.report(check, SeverityWarning, pc, format, args...)
}

func (u *kernelUnit) unknownf(check string, pc int64, format string, args ...any) *Finding {
	return u.report(check, SeverityUnknown, pc, format, args...)
}

// getContract returns the kernel's effect contract, computed once.
func (u *kernelUnit) getContract() (*cudasass.Contract, error) {
	if !u.cDone {
		u.cDone = true
		u.contract, u.cErr = u.image.Contract(u.fn, u.k.Name)
	}
	return u.contract, u.cErr
}

// blockDim resolves the fixed 3D CTA dimensions with precedence:
// cubin EIATTR_REQNTID > explicit -block > reachability launch Block.
func (u *kernelUnit) blockDim() [3]int {
	if u.k.ReqNTID != [3]int{} {
		return u.k.ReqNTID
	}
	if u.opts != nil && u.opts.Spec.BlockDim != [3]int{} {
		return u.opts.Spec.BlockDim
	}
	if u.reach != nil && u.reach.Block[0].Known && u.reach.Block[1].Known && u.reach.Block[2].Known {
		return [3]int{int(u.reach.Block[0].Value), int(u.reach.Block[1].Value), int(u.reach.Block[2].Value)}
	}
	return [3]int{}
}

// dynSmemMin resolves the guaranteed lower bound on dynamic shared memory with
// precedence: explicit -dyn-smem > reachability DynSmemMin.
func (u *kernelUnit) dynSmemMin() (int64, bool) {
	if u.opts != nil && u.opts.DynSmem >= 0 {
		return u.opts.DynSmem, true
	}
	if u.reach != nil && u.reach.DynSmemMin.Known {
		return u.reach.DynSmemMin.Value, true
	}
	return -1, false
}

// dynSmemMax resolves the maximum requested dynamic shared memory with
// precedence: explicit -dyn-smem > reachability DynSmemMax.
func (u *kernelUnit) dynSmemMax() (int64, bool) {
	if u.opts != nil && u.opts.DynSmem >= 0 {
		return u.opts.DynSmem, true
	}
	if u.reach != nil && u.reach.DynSmemMax.Known {
		return u.reach.DynSmemMax.Value, true
	}
	return 0, false
}

// threads returns the block's thread count when the launch fixes it: the
// cubin's EIATTR_REQNTID, explicit -block, or agreed reachability Block.
// It is 0 otherwise.
func (u *kernelUnit) threads() int {
	d := u.blockDim()
	return d[0] * d[1] * d[2]
}

func checkABI(u *kernelUnit) {
	spec, k := u.opts.Spec, u.k
	if spec.BlockDim == [3]int{} && u.reach != nil && u.reach.Block[0].Known && u.reach.Block[1].Known && u.reach.Block[2].Known {
		spec.BlockDim = [3]int{int(u.reach.Block[0].Value), int(u.reach.Block[1].Value), int(u.reach.Block[2].Value)}
	}
	for _, msg := range CheckLaunchABI(spec, k) {
		u.errorf("abi", -1, "%s", msg)
	}
	if len(spec.ParamSizes) > 0 && len(k.Params) == 0 {
		u.errorf("abi", -1, "kernel %s: host passes %d params, cubin .nv.info has 0", k.Name, len(spec.ParamSizes))
	}
	if spec.BlockDim == [3]int{} {
		return
	}
	threads := int64(spec.BlockDim[0]) * int64(spec.BlockDim[1]) * int64(spec.BlockDim[2])
	if threads > 1024 {
		u.errorf("abi", -1, "kernel %s: host block %v (%d threads) exceeds 1024-thread CTA limit", k.Name, spec.BlockDim, threads)
	}
	if k.MaxNTID != [3]int{} {
		maxThreads := int64(k.MaxNTID[0]) * int64(k.MaxNTID[1]) * int64(k.MaxNTID[2])
		if threads > maxThreads {
			u.errorf("abi", -1, "kernel %s: host block %v (%d threads) exceeds cubin EIATTR_MAX_THREADS %v (%d threads)",
				k.Name, spec.BlockDim, threads, k.MaxNTID, maxThreads)
		}
	}
}

func checkAlign(u *kernelUnit) {
	if u.fn == nil {
		return
	}
	c, err := u.getContract()
	if err != nil {
		u.unknownf("align", -1, "%v", err)
		return
	}
	diags, err := populateAndCheckAlign(c, u.fn, u.k, u.kr, u.offsets, u.file)
	if err != nil {
		u.unknownf("align", -1, "%v", err)
		return
	}
	for _, d := range diags {
		u.errorf("align", -1, "%s", d)
	}
}

// parseDevice parses a -device compute capability, written 12.1, 121 or
// sm_121.
func parseDevice(s string) (major, minor int, err error) {
	s = strings.ToLower(strings.TrimSpace(s))
	if a, b, ok := strings.Cut(s, "."); ok {
		major, err1 := strconv.Atoi(a)
		minor, err2 := strconv.Atoi(b)
		if err1 != nil || err2 != nil || major <= 0 || minor < 0 || minor > 9 {
			return 0, 0, fmt.Errorf("invalid compute capability %q", s)
		}
		return major, minor, nil
	}
	s = strings.TrimPrefix(strings.TrimPrefix(s, "sm_"), "sm")
	n, err := strconv.Atoi(s)
	if err != nil || n < 10 {
		return 0, 0, fmt.Errorf("invalid compute capability %q", s)
	}
	return n / 10, n % 10, nil
}

// checkTarget reports, once per cubin, a target the -device cannot run.
func checkTarget(u *kernelUnit) {
	if u.opts.Device == "" || !u.first {
		return
	}
	major, minor, _ := parseDevice(u.opts.Device) // validated by the flag parser
	t := u.target
	if t.SM == 0 {
		t = cudasass.Target{SM: u.sm}
		if u.sm == 0 {
			u.findings = append(u.findings, Finding{Posn: u.file, Check: "target", Severity: SeverityUnknown, Message: "the cubin records no target"})
			return
		}
	}
	if !t.RunsOn(major, minor) {
		u.findings = append(u.findings, Finding{Posn: u.file, Check: "target", Severity: SeverityError,
			Message: fmt.Sprintf("%s code does not run on a compute capability %d.%d device", t, major, minor)})
	}
}

// reservedShared is the shared memory the system reserves at the start of
// each CTA's window from sm_80 on. It is part of .nv.shared.<kernel> but
// not of the opt-in budget.
const reservedShared = 1024

// device returns the hardware limits of the kernel's target.
func (u *kernelUnit) device() (cudasass.DeviceProperties, bool) {
	arch := u.target.String()
	if u.target.SM == 0 {
		arch = fmt.Sprintf("sm_%d", u.sm)
	}
	dev, err := cudasass.LookupDevice(arch)
	if err != nil {
		dev, err = cudasass.LookupDevice(fmt.Sprintf("sm_%d", u.target.SM))
	}
	return dev, err == nil
}

// checkHeadroom reports a launch the hardware refuses for every block
// shape the cubin allows, or for the one the launch fixes: static and
// dynamic shared memory over the target's opt-in limit, and registers per
// block over the register file. Each count it compares is a lower bound
// on the real demand, so a report is a launch that fails.
func checkHeadroom(u *kernelUnit) {
	dev, ok := u.device()
	if !ok {
		u.unknownf("headroom", -1, "no hardware limits for target sm_%d", u.sm)
		return
	}
	k := u.k
	static := int64(k.SharedBytes)
	if u.sm >= 80 {
		static = max(static-reservedShared, 0)
	}
	dyn, _ := u.dynSmemMax()
	dyn = max(dyn, 0)
	if limit := int64(dev.MaxSharedMemoryOptin); limit > 0 && static+dyn > limit {
		what := "static shared memory"
		if dyn > 0 {
			what = fmt.Sprintf("static plus %d bytes of dynamic shared memory", dyn)
		}
		u.errorf("headroom", -1, "kernel %s: %s needs at least %d bytes per block, over the %s limit of %d", k.Name, what, static+dyn, dev.Architecture, limit)
	}
	threads := int64(u.threads())
	if threads > 0 && k.Registers > 0 && dev.MaxRegistersPerSM > 0 {
		if need := int64(k.Registers) * threads; need > int64(dev.MaxRegistersPerSM) {
			u.errorf("headroom", -1, "kernel %s: %d registers per thread times %d threads is %d, over the %d registers of an %s SM",
				k.Name, k.Registers, threads, need, dev.MaxRegistersPerSM, dev.Architecture)
		}
	}
}

func checkResources(u *kernelUnit) {
	if u.fn == nil {
		return
	}
	c, err := u.getContract()
	if err != nil {
		u.unknownf("resources", -1, "%v", err)
		return
	}
	if c.Registers > 0 && c.MaxGPR >= c.Registers {
		u.errorf("resources", -1, "kernel %s: instructions name R%d but the cubin records %d registers per thread", u.k.Name, c.MaxGPR, c.Registers)
	}
}

func checkAsyncWait(u *kernelUnit) {
	if u.fn == nil {
		return
	}
	c, err := u.getContract()
	if err != nil {
		u.unknownf("asyncwait", -1, "%v", err)
		return
	}
	var mw *cudasass.MissingWaitError
	var uw *cudasass.UnprovedWaitError
	switch {
	case errors.As(c.Err, &mw):
		u.errorf("asyncwait", int64(mw.Use), "%s", mw.Error())
	case errors.As(c.Err, &uw):
		u.unknownf("asyncwait", int64(uw.Use), "%s", uw.Error())
	case c.Err != nil:
		u.unknownf("asyncwait", -1, "effects not extracted: %v", c.Err)
	}
}

// sharedWindow returns the guaranteed size and upper bound of the shared
// address window. The deferred placement of dynamic shared memory can only
// increase the upper bound; it cannot make extra bytes safe to access.
func (u *kernelUnit) sharedWindow() (minBytes, maxBytes int64, ok bool) {
	minBytes = int64(u.k.SharedBytes)
	if u.sm >= 90 && minBytes == 0 {
		minBytes = reservedShared
	}
	maxBytes = minBytes
	if u.sm < 90 {
		// The older targets' reserved prefix is not confirmed.
		maxBytes += reservedShared
	}
	dyn, knownDyn := u.dynSmemMin()
	if knownDyn && dyn == 0 {
		return minBytes, maxBytes, true
	}
	if !knownDyn {
		dev, ok := u.device()
		if !ok || dev.MaxSharedMemoryOptin <= 0 {
			return 0, 0, false
		}
		dyn = int64(dev.MaxSharedMemoryOptin)
	}
	// Dynamic shared memory starts after the static portion and may be
	// aligned up by at most 1 KiB.
	const align = 1024
	maxBytes = (maxBytes + align - 1) / align * align
	if dyn > math.MaxInt64-maxBytes {
		return 0, 0, false
	}
	if knownDyn {
		minBytes += dyn
	}
	return minBytes, maxBytes + dyn, true
}

// blockX returns blockDim.x when the launch fixes it, or 0, and a bound
// on it otherwise.
func (u *kernelUnit) blockX() (exact, bound int) {
	switch {
	case u.k.ReqNTID[0] > 0:
		return u.k.ReqNTID[0], u.k.ReqNTID[0]
	case u.opts != nil && u.opts.Spec.BlockDim[0] > 0:
		return u.opts.Spec.BlockDim[0], u.opts.Spec.BlockDim[0]
	case u.reach != nil && u.reach.Block[0].Known && u.reach.Block[0].Value > 0:
		bx := int(u.reach.Block[0].Value)
		return bx, bx
	case u.k.MaxNTID != [3]int{}:
		return 0, u.k.MaxNTID[0] * max(u.k.MaxNTID[1], 1) * max(u.k.MaxNTID[2], 1)
	}
	return 0, 0
}

func checkSharedBounds(u *kernelUnit) {
	minBytes, maxBytes, ok := u.sharedWindow()
	if !ok {
		u.unknownf("smembounds", -1, "no shared memory limit for target sm_%d", u.sm)
		return
	}
	exact, bound := u.blockX()
	acc, err := cudasass.CheckSharedBounds(u.fn, cudasass.SharedLimit{Bytes: minBytes, MaxBytes: maxBytes, BlockX: exact, MaxBlockX: bound})
	if err != nil {
		u.unknownf("smembounds", -1, "%v", err)
		return
	}
	var undecided []cudasass.SharedAccess
	for _, a := range acc {
		switch a.Verdict {
		case cudasass.SharedOutOfBounds:
			u.errorf("smembounds", int64(a.Address), "%s by threadIdx.x=%d touches %d bytes at shared offset %#x or above, past the %#x bytes the launch has",
				a.Opcode, a.Thread, a.Width, a.Offset, maxBytes)
		case cudasass.SharedUnknown:
			undecided = append(undecided, a)
		}
	}
	if len(undecided) > 0 {
		a := undecided[0]
		f := u.unknownf("smembounds", int64(a.Address), "%d of %d shared accesses not decided; the first, %s: %s", len(undecided), len(acc), a.Opcode, a.Reason)
		for _, a := range undecided {
			f.UndecidedShared = append(f.UndecidedShared, SharedAccessWitness{
				PC: fmt.Sprintf("%#x", a.Address), Opcode: a.Opcode, Bytes: a.Width, Reason: a.Reason,
			})
		}
	}
}

func checkBarriers(u *kernelUnit) {
	block := u.blockDim()
	m := u.k.MaxNTID
	issues, err := cudasass.CheckBarriers(u.fn, block, m[0]*m[1]*m[2])
	if err != nil {
		u.unknownf("barrier", -1, "%v", err)
		return
	}
	for _, is := range issues {
		if is.Proved {
			u.errorf("barrier", int64(is.Address), "%s %s", is.Opcode, is.Reason)
		} else {
			u.unknownf("barrier", int64(is.Address), "%s %s", is.Opcode, is.Reason)
		}
	}
}

func checkFeatures(u *kernelUnit) {
	if u.fn == nil {
		return
	}
	arch := u.target.String()
	if u.target.SM == 0 && u.sm > 0 {
		arch = fmt.Sprintf("sm_%d", u.sm)
	}
	if arch == "" {
		return
	}
	smem := u.k.SharedBytes
	if dyn, ok := u.dynSmemMax(); ok && dyn > 0 {
		smem += int(dyn)
	}
	rep := cudasass.AuditFeatures(arch, u.fn, cudasass.FeatureAuditOptions{
		SharedMemBytes: smem,
	})
	for _, entry := range rep.Unused {
		u.warnf("features", -1, "kernel %s on %s does not use %s (%s)",
			u.k.Name, rep.SM, entry.Feature.Name, entry.Evidence)
	}
}

func checkLDGSTSPred(u *kernelUnit) {
	if u.fn == nil {
		return
	}
	for _, f := range cudasass.AuditLDGSTSPredication(u.fn).Findings {
		u.errorf("ldgstspred", int64(f.PC), "%s: %s", f.Opcode, f.Detail)
	}
}

func checkDeterminismKind(u *kernelUnit, check string, want ...string) {
	if u.fn == nil {
		return
	}
	for _, f := range cudasass.AuditDeterminism(u.fn).Findings {
		for _, k := range want {
			if f.Kind == k {
				u.errorf(check, int64(f.PC), "%s: %s", f.Opcode, f.Detail)
				break
			}
		}
	}
}

func checkFPAtomic(u *kernelUnit) { checkDeterminismKind(u, "fp-atomic", "fp-atomic") }
func checkStreamKGridTaint(u *kernelUnit) {
	checkDeterminismKind(u, "streamk-grid-taint", "streamk-grid-taint", "grid-tainted-reduction")
}
