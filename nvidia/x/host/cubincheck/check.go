package cubincheck

import (
	"bytes"
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cuda"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

// Decode decodes one kernel of cubin natively, or else with
// nvdisasm. When the native decoder fails for another reason than a
// target it has no tables for, such as a word its tables do not cover,
// and nvdisasm succeeds, native is that failure.
func Decode(cubin []byte, name string) (fn *cudasass.Function, native, err error) {
	d, err := cudasass.DecodeCUBINFunction(cubin, name)
	if err != nil {
		nd, nerr := (cudasass.NvdisasmSource{}).DisassembleFunction(cubin, name)
		if nerr != nil {
			return nil, nil, fmt.Errorf("decode %s: %v; %v", name, err, nerr)
		}
		if !errors.Is(err, cuda.ErrUnsupported) {
			native = err
		}
		d = nd
	}
	if fn = d.Function(name); fn == nil || len(fn.Instructions) == 0 {
		return nil, nil, fmt.Errorf("disassembly has no function %s", name)
	}
	return fn, native, nil
}

// BlockBounds holds validated CTA block dimensions for shared-memory
// bounds analysis. Zero Y or Z bounds fail closed so isa/sass leaves
// threadIdx.y and threadIdx.z unknown.
type BlockBounds struct {
	BlockX, MaxBlockX int
	BlockY, MaxBlockY int
	BlockZ, MaxBlockZ int
}

// ValidateBlockBounds computes the fail-closed 3D CTA block bounds for k
// and launch shape block.
//
// Y and Z bounds are populated only when block is a valid 3D CTA shape
// (x, y, z > 0; x <= 1024; y <= 1024; z <= 64; x*y*z <= 1024), does not
// conflict with k.ReqNTID, and fits within k.MaxNTID when declared.
// When block is zero (static-only fallback), k.ReqNTID is used only if
// it satisfies the same validity and MaxNTID checks; otherwise Y and Z
// remain zero so isa/sass fails closed.
func ValidateBlockBounds(k elfinspect.Kernel, block [3]int) BlockBounds {
	exactX, boundX := blockX(k, block)
	bb := BlockBounds{BlockX: exactX, MaxBlockX: boundX}
	var d [3]int
	switch {
	case block != [3]int{}:
		if !validBlockDim(block) {
			return bb
		}
		if k.ReqNTID != [3]int{} && k.ReqNTID != block {
			return bb
		}
		if !fitsMaxNTID(block, k.MaxNTID) {
			return bb
		}
		d = block
	case k.ReqNTID != [3]int{}:
		if !validBlockDim(k.ReqNTID) || !fitsMaxNTID(k.ReqNTID, k.MaxNTID) {
			return bb
		}
		d = k.ReqNTID
	default:
		return bb
	}
	bb.BlockX, bb.MaxBlockX = d[0], d[0]
	bb.BlockY, bb.MaxBlockY = d[1], d[1]
	bb.BlockZ, bb.MaxBlockZ = d[2], d[2]
	return bb
}

// validBlockDim reports whether d is a valid 3D CUDA CTA shape without
// multiplying any untrusted dimensions.
func validBlockDim(d [3]int) bool {
	x, y, z := d[0], d[1], d[2]
	if x <= 0 || y <= 0 || z <= 0 {
		return false
	}
	if x > 1024 || y > 1024 || z > 64 {
		return false
	}
	if y > 1024/x {
		return false
	}
	return z <= 1024/(x*y)
}

// maxNTIDThreads returns the thread cap declared by EIATTR_MAX_THREADS,
// clamped to 1024 to avoid overflow, and false if undeclared or malformed.
func maxNTIDThreads(m [3]int) (int, bool) {
	if m == [3]int{} || m[0] <= 0 || m[1] < 0 || m[2] < 0 {
		return 0, false
	}
	mx := int64(m[0])
	my := int64(max(m[1], 1))
	mz := int64(max(m[2], 1))
	if mx >= 1024 || my >= 1024 || mz >= 1024 {
		return 1024, true
	}
	prod := mx * my * mz
	if prod > 1024 {
		return 1024, true
	}
	return int(prod), true
}

// fitsMaxNTID reports whether a valid block dim d fits within maxNTID
// when maxNTID is declared.
func fitsMaxNTID(d, maxNTID [3]int) bool {
	if maxNTID == [3]int{} {
		return true
	}
	capThreads, ok := maxNTIDThreads(maxNTID)
	if !ok {
		return false
	}
	return d[0]*d[1]*d[2] <= capThreads
}

// SharedLimit computes the shared address window for a launch. A negative
// dynamic size means the caller did not specify a size. In that case the
// device must supply an opt-in limit.
func SharedLimit(k elfinspect.Kernel, sm int, dynamic int64, dev cudasass.DeviceProperties, block [3]int) (cudasass.SharedLimit, bool) {
	lo, hi, ok := sharedWindow(k, sm, dynamic, dev)
	bb := ValidateBlockBounds(k, block)
	return cudasass.SharedLimit{
		Bytes:     lo,
		MaxBytes:  hi,
		BlockX:    bb.BlockX,
		MaxBlockX: bb.MaxBlockX,
		BlockY:    bb.BlockY,
		MaxBlockY: bb.MaxBlockY,
		BlockZ:    bb.BlockZ,
		MaxBlockZ: bb.MaxBlockZ,
	}, ok
}

const reservedShared = 1024

// sharedWindow returns the guaranteed size and upper bound of the shared
// address window. The deferred placement of dynamic shared memory can only
// increase the upper bound; it cannot make extra bytes safe to access.
func sharedWindow(k elfinspect.Kernel, sm int, dyn int64, dev cudasass.DeviceProperties) (minBytes, maxBytes int64, ok bool) {
	minBytes = int64(k.SharedBytes)
	if sm >= 90 && minBytes == 0 {
		minBytes = reservedShared
	}
	maxBytes = minBytes
	if sm < 90 {
		// The older targets' reserved prefix is not confirmed.
		maxBytes += reservedShared
	}

	knownDyn := dyn >= 0
	if dyn == 0 {
		return minBytes, maxBytes, true
	}
	if !knownDyn {
		if dev.MaxSharedMemoryOptin <= 0 {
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
func blockX(k elfinspect.Kernel, block [3]int) (exact, bound int) {
	switch {
	case k.ReqNTID[0] > 0:
		return k.ReqNTID[0], k.ReqNTID[0]
	case block[0] > 0:
		return block[0], block[0]
	case k.MaxNTID != [3]int{}:
		if maxThreads, ok := maxNTIDThreads(k.MaxNTID); ok {
			return 0, maxThreads
		}
	}
	return 0, 0
}

// A Binding describes the parameters a host passes to a CUBIN symbol.
type Binding struct {
	Symbol        string
	ParamSizes    []int
	DynamicShared bool
}

// Coverage counts kernel checks. Failed is a subset of Checked.
// Requested equals Checked plus Unavailable.
type Coverage struct {
	Requested, Checked, Unavailable, Failed int
}

// Check audits each binding against cubin on the given compute capability.
// The static-headroom check covers static shared memory and the registers
// required by a fixed block size, if the kernel declares one. It cannot
// establish that a caller's runtime block size fits.
// It returns an error for any failure or incomplete check. Even on error,
// the returned coverage reports which checks ran.
func Check(cubin []byte, major, minor int, bindings []Binding) (coverage map[string]Coverage, err error) {
	coverage = make(map[string]Coverage)
	for _, name := range []string{"target", "abi", "static-headroom", "decode", "resources", "asyncwait", "smembounds", "barrier"} {
		coverage[name] = Coverage{Requested: len(bindings), Unavailable: len(bindings)}
	}
	if len(bindings) == 0 {
		return coverage, errors.New("no kernel bindings")
	}
	target, err := cudasass.ReadTarget(bytes.NewReader(cubin))
	if err != nil {
		return coverage, err
	}
	if target.SM == 0 || major <= 0 || minor < 0 {
		return coverage, fmt.Errorf("unknown cubin target %s or compute capability %d.%d", target, major, minor)
	}
	tc := Coverage{Requested: len(bindings), Checked: len(bindings)}
	if !target.RunsOn(major, minor) {
		tc.Failed = len(bindings)
		coverage["target"] = tc
		return coverage, fmt.Errorf("cubin target %s does not run on compute capability %d.%d", target, major, minor)
	}
	coverage["target"] = tc
	ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return coverage, err
	}
	defer func() { err = errors.Join(err, ef.Close()) }()
	kernels, err := elfinspect.Kernels(ef)
	if err != nil {
		return coverage, err
	}
	byName := make(map[string]elfinspect.Kernel)
	for _, k := range kernels {
		byName[k.Name] = k
	}
	im, err := cudasass.OpenCubin(cubin)
	if err != nil {
		return coverage, err
	}
	dev, propErr := cudasass.LookupDevice(target.String())
	if propErr != nil {
		dev, propErr = cudasass.LookupDevice(fmt.Sprintf("sm_%d", target.SM))
	}
	var errs []error
	for _, b := range bindings {
		record := func(name string, available bool, e error) {
			c := coverage[name]
			if available {
				c.Checked++
				c.Unavailable--
				if e != nil {
					c.Failed++
				}
				coverage[name] = c
			}
			if e != nil {
				errs = append(errs, fmt.Errorf("kernel %s %s: %w", b.Symbol, name, e))
			}
		}
		k, ok := byName[b.Symbol]
		if !ok {
			record("abi", true, errors.New("symbol not found in cubin"))
			continue
		}
		record("abi", true, checkParams(k, b.ParamSizes))
		if propErr != nil || dev.MaxSharedMemoryOptin <= 0 || dev.MaxRegistersPerSM <= 0 {
			record("static-headroom", false, fmt.Errorf("no hardware limits for %s", target))
		} else {
			record("static-headroom", true, checkHeadroom(k, target.SM, dev))
		}
		fn, _, e := Decode(cubin, b.Symbol)
		record("decode", e == nil, e)
		if e != nil {
			continue
		}
		c, e := im.Contract(fn, b.Symbol)
		if e != nil {
			record("resources", false, e)
		} else {
			if c.Registers == 0 {
				record("resources", false, errors.New("missing EIATTR_REGCOUNT"))
			} else {
				if c.MaxGPR >= c.Registers {
					e = fmt.Errorf("SASS names R%d with EIATTR_REGCOUNT=%d", c.MaxGPR, c.Registers)
				}
				record("resources", true, e)
			}
			var mw *cudasass.MissingWaitError
			record("asyncwait", c.Err == nil || errors.As(c.Err, &mw), c.Err)
		}
		var dyn int64
		if b.DynamicShared {
			dyn = -1
		}
		limit, ok := SharedLimit(k, target.SM, dyn, dev, [3]int{})
		if !ok {
			record("smembounds", false, errors.New("no shared memory limit"))
		} else {
			accesses, e := cudasass.CheckSharedBounds(fn, limit)
			available, e := sharedFindings(accesses, e)
			record("smembounds", available, e)
		}
		issues, e := cudasass.CheckBarriers(fn, k.ReqNTID, k.MaxNTID[0]*k.MaxNTID[1]*k.MaxNTID[2])
		available := e == nil
		for _, issue := range issues {
			e = fmt.Errorf("%s at %#x: %s", issue.Opcode, issue.Address, issue.Reason)
			available = issue.Proved
			if available {
				break
			}
		}
		record("barrier", available, e)
	}
	return coverage, errors.Join(errs...)
}

// sharedFindings reports every unresolved access. A proved violation
// still counts as a failed check even when other accesses are undecided.
func sharedFindings(accesses []cudasass.SharedAccess, err error) (bool, error) {
	var findings []error
	if err != nil {
		findings = append(findings, err)
	}
	failed := false
	for _, a := range accesses {
		if a.Verdict == cudasass.SharedInBounds {
			continue
		}
		if a.Verdict == cudasass.SharedOutOfBounds {
			failed = true
		}
		findings = append(findings, errors.New(a.String()))
	}
	return failed || len(findings) == 0, errors.Join(findings...)
}

func checkParams(k elfinspect.Kernel, sizes []int) error {
	if len(sizes) != len(k.Params) {
		return fmt.Errorf("host passes %d params, cubin .nv.info has %d", len(sizes), len(k.Params))
	}
	for i, want := range sizes {
		p := k.Params[i]
		if p.Ordinal != i || p.Size != want {
			return fmt.Errorf("host param #%d size %dB != cubin EIATTR_KPARAM_INFO #%d size %dB (offset %#x)", i, want, p.Ordinal, p.Size, p.Offset)
		}
	}
	return nil
}

func checkHeadroom(k elfinspect.Kernel, sm int, dev cudasass.DeviceProperties) error {
	static := int64(k.SharedBytes)
	if sm >= 80 {
		static = max(static-reservedShared, 0)
	}
	if static > int64(dev.MaxSharedMemoryOptin) {
		return fmt.Errorf("static shared memory %d exceeds %s opt-in limit %d", static, dev.Architecture, dev.MaxSharedMemoryOptin)
	}
	threads := int64(k.ReqNTID[0]) * int64(k.ReqNTID[1]) * int64(k.ReqNTID[2])
	if need := int64(k.Registers) * threads; need > int64(dev.MaxRegistersPerSM) {
		return fmt.Errorf("%d regs * %d threads = %d exceeds %s SM register file %d", k.Registers, threads, need, dev.Architecture, dev.MaxRegistersPerSM)
	}
	return nil
}
