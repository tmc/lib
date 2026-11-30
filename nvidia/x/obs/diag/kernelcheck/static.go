package kernelcheck

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// StaticResult holds the ELF .nv.info metadata, 6-clause SASS contract facts,
// inferred argument descriptors, and launch diagnostics for one kernel.
type StaticResult struct {
	Kernel      string
	Target      string
	Facts       receipt.NVIDIAKernelFacts
	Args        []receipt.ArgSpec
	Diagnostics []string
}

// A Checker runs the static check. Its zero value runs nvdisasm from PATH with
// the default output budget; [CheckStatic] and [CheckStaticFiles] use it.
type Checker struct {
	// Disassembler runs nvdisasm when the cubin cannot be decoded natively,
	// as on a checkout without generated ISA tables.
	Disassembler sass.Disassembler

	// decode decodes one kernel natively; nil means
	// [sass.DecodeCUBINFunction]. Tests set it to reach the nvdisasm path.
	decode func(cubin []byte, name string) (*sass.Disassembly, error)

	// Compilations enables the PTX gate for compiler-owned artifacts. A
	// non-nil slice refuses any CUBIN that has no byte-identical compiler
	// output in the slice. Nil selects legacy ELF/SASS inspection.
	Compilations []*nvrtc.CompiledModule
}

// CheckStaticFiles runs [Checker.CheckStaticFiles] with the zero [Checker].
func CheckStaticFiles(cubinPath, sassPath, kernel string, launch receipt.LaunchContract) ([]byte, *StaticResult, error) {
	return Checker{}.CheckStaticFiles(cubinPath, sassPath, kernel, launch)
}

// CheckStatic runs [Checker.CheckStatic] with the zero [Checker].
func CheckStatic(cubin []byte, sassText string, kernel string, launch receipt.LaunchContract) (*StaticResult, error) {
	return Checker{}.CheckStatic(cubin, sassText, kernel, launch)
}

// CheckStaticFiles reads cubinPath (and an optional or sidecar .sass file) and
// runs [Checker.CheckStatic].
func (c Checker) CheckStaticFiles(cubinPath, sassPath, kernel string, launch receipt.LaunchContract) ([]byte, *StaticResult, error) {
	cubin, err := ReadCubin(cubinPath)
	if err != nil {
		return nil, nil, err
	}
	resolvedSASS := ResolveSASSSidecar(cubinPath, sassPath)
	var sassText string
	if resolvedSASS != "" {
		raw, err := os.ReadFile(resolvedSASS)
		if err != nil {
			return nil, nil, fmt.Errorf("read %s: %w", filepath.Base(resolvedSASS), err)
		}
		sassText = string(raw)
	}
	res, err := c.CheckStatic(cubin, sassText, kernel, launch)
	if err != nil {
		return nil, nil, err
	}
	return cubin, res, nil
}

// NoSASSReference is the SASSParity of a check that has no second
// listing to compare the kernel's SASS with: one given no .sass listing,
// or one whose cubin cannot be decoded natively.
const NoSASSReference = "no reference"

// CheckStatic verifies cubin's ELF .nv.info kernel entry, 16-byte instruction
// encodings, 6-clause SASS effect contract, EIATTR_REQNTID block shape, pointer
// alignment at launch.ParamOffset, planted 4-byte misalignment control, and
// bounded SASS equivalence of sassText with a native decode of the kernel.
// Without sassText or a native decode, Facts.SASSParity is [NoSASSReference].
//
// Only the checked kernel is disassembled: natively from its .text section,
// or else by nvdisasm restricted to its function symbol, so the cost does not
// grow with the other kernels in cubin. This SASS inspection establishes
// no PTX-source property. For compiler-owned source and native artifacts,
// use [Checker.CheckCompiled].
func (c Checker) CheckStatic(cubin []byte, sassText string, kernel string, launch receipt.LaunchContract) (*StaticResult, error) {
	if err := launch.Validate(); err != nil {
		return nil, fmt.Errorf("invalid launch contract: %w", err)
	}
	if launch.Grid.Mode == receipt.GridFixed {
		if err := checkGrid(launch.Grid.Dims); err != nil {
			return nil, fmt.Errorf("invalid launch contract: %w", err)
		}
	}
	ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return nil, fmt.Errorf("open cubin: %w", err)
	}
	defer ef.Close()

	kernels, err := elfinspect.Kernels(ef)
	if err != nil {
		return nil, fmt.Errorf("read .nv.info: %w", err)
	}
	if len(kernels) == 0 {
		return nil, errors.New("cubin contains no kernels")
	}

	var k elfinspect.Kernel
	found := false
	if kernel == "" {
		k = kernels[0]
		found = true
	} else {
		for _, cand := range kernels {
			if cand.Name == kernel {
				k = cand
				found = true
				break
			}
		}
	}
	if !found {
		return nil, fmt.Errorf("kernel %q not found in cubin", kernel)
	}

	if c.Compilations != nil {
		if err := c.checkCompiledPTX(cubin, k.Name); err != nil {
			return nil, err
		}
	}

	im, err := sass.OpenCubin(cubin)
	if err != nil {
		return nil, err
	}

	decode := c.decode
	if decode == nil {
		decode = sass.DecodeCUBINFunction
	}
	var dis *sass.Disassembly
	if sassText != "" {
		dis, err = sass.ParseString(sassText)
		if err != nil {
			return nil, fmt.Errorf("parse sass listing: %w", err)
		}
	} else {
		dis, err = decode(cubin, k.Name)
		if errors.Is(err, cuda.ErrUnsupported) {
			dis, err = sass.NvdisasmSource{Disassembler: c.Disassembler}.DisassembleFunction(cubin, k.Name)
		}
		if errors.Is(err, sass.ErrOutputLimit) {
			return nil, fmt.Errorf("disassemble %s: %w (raise the tool output budget)", k.Name, err)
		}
		if err != nil {
			return nil, fmt.Errorf("disassemble %s: %w (supply .sass sidecar, install nvdisasm, or run go generate -run gensasstables ./x/isa/sass)", k.Name, err)
		}
	}

	fn := dis.Function(k.Name)
	if fn == nil {
		return nil, fmt.Errorf("disassembly has no function %s", k.Name)
	}
	if err := verifyEncodings(ef.Section(".text."+k.Name), fn); err != nil {
		return nil, err
	}

	contract, err := im.Contract(fn, k.Name)
	if err != nil {
		return nil, err
	}
	accesses, err := sass.AlignedAccesses(fn, k)
	if err != nil && k.ParamBank != 0 {
		return nil, err
	}

	var reqAlign []int
	alignByOrd := make(map[int]int)
	ptrOrd := make(map[int]bool)
	if contract.Effects != nil {
		for _, pe := range contract.Effects.Params {
			req := pe.Required()
			reqAlign = append(reqAlign, req)
			if lp, ok := contract.Layout.Param(pe.Offset); ok {
				alignByOrd[lp.Ordinal] = req
				if pe.Read || pe.Write {
					ptrOrd[lp.Ordinal] = true
				}
			}
		}
	}

	args := make([]receipt.ArgSpec, len(k.Params))
	for i, p := range k.Params {
		kind := receipt.ArgScalar
		switch {
		case ptrOrd[p.Ordinal]:
			kind = receipt.ArgGlobalPtr
		case p.Size == 128:
			kind = receipt.ArgTensorMap
		case p.Size == 8 && p.Ordinal >= 4:
			// Trailing 8-byte pointers (such as Triton global/profile scratch).
			kind = receipt.ArgGlobalPtr
		}
		args[i] = receipt.ArgSpec{
			Name:       fmt.Sprintf("param_%d", p.Ordinal),
			Kind:       kind,
			SizeBytes:  p.Size,
			AlignBytes: alignByOrd[p.Ordinal],
		}
	}

	checkOffset0 := func(off int64) []string {
		var out []string
		for _, a := range accesses {
			if a.ParamOrdinal == 0 && !a.Guarded && off%int64(a.Width) != 0 {
				out = append(out, fmt.Sprintf("param 0 offset %dB is not %d-byte aligned: %s at %s+%#x",
					off, a.Width, a.Opcode, k.Name, a.Address))
				return out
			}
		}
		if contract.Effects != nil {
			for _, pe := range contract.Effects.Params {
				lp, ok := contract.Layout.Param(pe.Offset)
				if !ok || lp.Ordinal != 0 {
					continue
				}
				req := pe.Required()
				if req > 1 && off%int64(req) != 0 {
					msg := fmt.Sprintf("param 0 offset %dB is not %d-byte aligned", off, req)
					if pc, op, ok := firstParamFaultPC(fn, k, 0, req); ok {
						msg = fmt.Sprintf("%s: %s at %s+%#x", msg, op, k.Name, pc)
					}
					out = append(out, msg)
				}
			}
		}
		return out
	}

	var diags []string
	diags = append(diags, checkOffset0(int64(launch.ParamOffset))...)

	if k.ReqNTID != ([3]int{}) {
		wantBlock := [3]uint32{uint32(k.ReqNTID[0]), uint32(k.ReqNTID[1]), uint32(k.ReqNTID[2])}
		if launch.Block != wantBlock {
			diags = append(diags, fmt.Sprintf("launch block %v disagrees with EIATTR_REQNTID %v", launch.Block, k.ReqNTID))
		}
	}
	if k.MaxNTID != ([3]int{}) {
		launchThreads := uint64(launch.Block[0]) * uint64(launch.Block[1]) * uint64(launch.Block[2])
		maxThreads := uint64(k.MaxNTID[0]) * uint64(k.MaxNTID[1]) * uint64(k.MaxNTID[2])
		if maxThreads > 0 && launchThreads > maxThreads {
			diags = append(diags, fmt.Sprintf("launch block %v (%d threads) exceeds EIATTR_MAX_THREADS %v (%d threads)",
				launch.Block, launchThreads, k.MaxNTID, maxThreads))
		}
	}
	if len(launch.Args) > 0 {
		if len(launch.Args) != len(k.Params) {
			diags = append(diags, fmt.Sprintf("launch declares %d args, cubin has %d params", len(launch.Args), len(k.Params)))
		} else {
			for i, a := range launch.Args {
				if a.SizeBytes > 0 && a.SizeBytes != k.Params[i].Size {
					diags = append(diags, fmt.Sprintf("arg[%d] size %dB disagrees with cubin param %d size %dB",
						i, a.SizeBytes, k.Params[i].Ordinal, k.Params[i].Size))
				}
			}
		}
	}
	for _, cl := range sass.Clauses {
		if ok, why := contract.Derived(cl); !ok {
			diags = append(diags, fmt.Sprintf("incomplete clause %s: %s", cl, why))
		}
	}

	misaligned := checkOffset0(4)
	misalignedSummary := "not applicable (param 0 requires <= 4B alignment)"
	if len(misaligned) > 0 {
		misalignedSummary = "caught (" + misaligned[0] + ")"
	}

	// SASS parity compares the supplied listing with a native decode of the
	// same kernel. Without both there is nothing to compare it with: fn
	// against itself is equal whatever the cubin holds.
	parity := NoSASSReference
	if sassText != "" {
		if nativeDis, nErr := decode(cubin, k.Name); nErr == nil {
			if nf := nativeDis.Function(k.Name); nf != nil {
				parity = sass.CompareEquiv(fn, nf).Verdict.String()
			}
		}
	}

	targetStr := contract.Target.String()
	if targetStr == "" {
		if t, tErr := sass.ReadTarget(bytes.NewReader(cubin)); tErr == nil {
			targetStr = t.String()
		}
	}

	contractComplete := contract.Complete()
	launchOK := len(diags) == 0 && contractComplete

	return &StaticResult{
		Kernel: k.Name,
		Target: targetStr,
		Facts: receipt.NVIDIAKernelFacts{
			Registers:         k.Registers,
			ParamBytes:        k.ParamBytes,
			ParamCount:        len(k.Params),
			SharedBytes:       k.SharedBytes,
			ReqNTID:           k.ReqNTID,
			RequiredAlign:     reqAlign,
			EncodingsVerified: true,
			ContractComplete:  contractComplete,
			LaunchOK:          launchOK,
			SASSParity:        parity,
			MisalignedControl: misalignedSummary,
		},
		Args:        args,
		Diagnostics: diags,
	}, nil
}

func firstParamFaultPC(fn *sass.Function, k elfinspect.Kernel, ord, width int) (uint64, string, bool) {
	for _, in := range fn.Instructions {
		if !strings.Contains(in.Opcode, fmt.Sprintf(".%d", width*8)) {
			continue
		}
		diag, err := sass.DiagnoseFaultPC(fn, in.Address, k, nil)
		if err == nil && diag.ParamOrdinal == ord {
			return in.Address, in.Opcode, true
		}
	}
	return 0, "", false
}

func verifyEncodings(sec interface{ Data() ([]byte, error) }, fn *sass.Function) error {
	if sec == nil {
		return fmt.Errorf("missing .text.%s section", fn.Name)
	}
	code, err := sec.Data()
	if err != nil {
		return err
	}
	if len(code) == 0 || len(code)%16 != 0 {
		return fmt.Errorf(".text.%s size %d is not a positive multiple of 16 bytes", fn.Name, len(code))
	}
	if len(fn.Instructions)*16 != len(code) {
		return fmt.Errorf("SASS listing has %d instructions, .text.%s has %d", len(fn.Instructions), fn.Name, len(code)/16)
	}
	for i, in := range fn.Instructions {
		wantAddr := uint64(i) * 16
		if in.Address != wantAddr {
			return fmt.Errorf("%s[%d] address %#x, want %#x", fn.Name, i, in.Address, wantAddr)
		}
		if !in.Encoding.Present() {
			return fmt.Errorf("%s+%#x missing 16-byte encoding", fn.Name, in.Address)
		}
		b := in.Encoding.Bytes()
		if !bytes.Equal(code[wantAddr:wantAddr+16], b[:]) {
			return fmt.Errorf("%s+%#x encoding disagrees with .text.%s", fn.Name, in.Address, fn.Name)
		}
	}
	return nil
}
