package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/cuda"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
)

// thirdPartyHardwareVerdict reports whether live GPU execution of third-party
// cubin fixtures is enabled under CUDA_CUBINVET_NATIVE=1. Without that gate,
// known SM targets return [cuda.ErrHardwarePending] and unknown targets return
// [cuda.ErrUnsupported].
func thirdPartyHardwareVerdict(target string, getenv func(string) string) error {
	t, err := cudasass.ParseTarget(target)
	if err != nil || t.SM < 70 {
		return fmt.Errorf("third-party cubin execution on %s: %w", target, cuda.ErrUnsupported)
	}
	if getenv("CUDA_CUBINVET_NATIVE") != "1" {
		return fmt.Errorf("third-party cubin execution on %s: %w", target, cuda.ErrHardwarePending)
	}
	return nil
}

const cubinVetUsage = "usage: cudavet cubin [-json] [-checks LIST] [-arch ARCH] [-kernel NAME] [-sass FILE] [-params SIZES] [-offsets OFFSETS] [-param-bytes N] [-smem N] [-dyn-smem N] [-regs N] [-block X[,Y,Z]] [-device CC] [-base FILE] [-pdl] [-allow-data-only] [-active-from FILE] [-callgraph FILE] [-entry ROOT] [-active-only] <file.cubin|file.fatbin>"

// CubinVetReport is the JSON output of "cudavet cubin -json".
type CubinVetReport struct {
	File              string                      `json:"file"`
	SHA256            string                      `json:"cubin_sha256"`
	SM                int                         `json:"sm"`
	Target            string                      `json:"target,omitempty"`
	EncodingsVerified bool                        `json:"encodings_verified,omitempty"`
	OK                bool                        `json:"ok"`
	ReachSummary      *cudacallgraph.ReachSummary `json:"reach_summary,omitempty"`
	Kernels           []CubinVetKernel            `json:"kernels"`

	// Findings lists every finding of every check, errors and unknowns,
	// in kernel order.
	Findings []Finding `json:"findings"`
}

// CubinVetKernel summarizes launch-site checks for one kernel in a cubin.
// Diagnostics holds the messages of the kernel's error findings.
type CubinVetKernel struct {
	Name         string                       `json:"name"`
	Registers    int                          `json:"registers"`
	SharedBytes  int                          `json:"shared_bytes"`
	ParamBank    int                          `json:"param_bank"`
	ParamBytes   int                          `json:"param_bytes"`
	ReqNTID      [3]int                       `json:"req_ntid"`
	Params       []CubinVetParam              `json:"params"`
	Reachability *cudacallgraph.KernelContext `json:"reachability,omitempty"`
	OK           bool                         `json:"ok"`
	Diagnostics  []string                     `json:"diagnostics,omitempty"`
}

// CubinVetParam describes one parameter in .nv.info and its derived SASS alignment.
type CubinVetParam struct {
	Ordinal       int    `json:"ordinal"`
	Offset        int    `json:"offset"`
	Size          int    `json:"size"`
	RequiredAlign int    `json:"required_align,omitempty"`
	Access        string `json:"access,omitempty"`
	FaultPC       string `json:"fault_pc,omitempty"`
	FaultOpcode   string `json:"fault_opcode,omitempty"`
}

// cubinOptions are the flags of "cudavet cubin".
type cubinOptions struct {
	SASSPath      string // nvdisasm listing, or "" for a sidecar or native decoding
	Arch          string // target to select from a fatbin
	Offsets       string // -offsets
	Spec          HostLaunchSpec
	Checks        checkSet
	Device        string // compute capability the cubin must run on, or ""
	DynSmem       int64  // dynamic shared memory bytes, or -1 when unknown
	Base          string // listing or cubin to compare with, or ""
	Reach         *cudacallgraph.ReachIndex
	ActiveOnly    bool
	AllowDataOnly bool
}

func runCubinVet(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("cubin", flag.ContinueOnError)
	fs.SetOutput(stderr)
	asJSON := fs.Bool("json", false, "write JSON report to standard output")
	checksFlag := fs.String("checks", "", "comma-separated checks to run (default all): "+strings.Join(cubinCheckNames(), ","))
	archFlag := fs.String("arch", "", "select target architecture from a multi-arch .fatbin (e.g. sm_121a)")
	kernelName := fs.String("kernel", "", "check only the named kernel")
	sassFile := fs.String("sass", "", "nvdisasm listing for the cubin")
	paramsFlag := fs.String("params", "", "expected parameter byte sizes, comma-separated (e.g. 8,8,8,4)")
	offsetsFlag := fs.String("offsets", "", "pointer byte offsets into allocations, positional (4,0,0) or ordinal=bytes (0=4)")
	paramBytes := fs.Int("param-bytes", 0, "expected total parameter buffer bytes")
	smemLimit := fs.Int("smem", 0, "host shared-memory budget in bytes")
	dynSmem := fs.Int64("dyn-smem", -1, "dynamic shared memory bytes the launch passes (default unknown)")
	maxRegs := fs.Int("regs", 0, "host register limit per thread")
	blockFlag := fs.String("block", "", "expected block dimensions X or X,Y,Z")
	device := fs.String("device", "", "compute capability the cubin must run on (e.g. 12.1)")
	base := fs.String("base", "", "listing or cubin to check SASS equivalence against")
	pdlFlag := fs.Bool("pdl", false, "check that global loads are dominated by griddepcontrol.wait in SASS")
	allowDataOnly := fs.Bool("allow-data-only", false, "allow data-only cubins with no kernel entry points")
	var reachOpts cudacallgraph.ReachOptions
	cudacallgraph.RegisterReachFlags(fs, &reachOpts)
	fs.Usage = func() {
		fmt.Fprintln(stderr, cubinVetUsage)
		fs.PrintDefaults()
		fmt.Fprintln(stderr, "\nChecks:")
		for _, c := range cubinChecks {
			fmt.Fprintf(stderr, "  %-10s %s\n", c.name, c.doc)
		}
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(stderr, cubinVetUsage)
		return 2
	}
	if *paramBytes < 0 || *smemLimit < 0 || *maxRegs < 0 || *dynSmem < -1 {
		fmt.Fprintln(stderr, "cudavet cubin: negative budget flag")
		return 2
	}

	visited := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) {
		visited[f.Name] = true
	})
	for _, nonEmpty := range []string{"params", "offsets", "block", "sass", "arch", "kernel", "device", "base", "checks", "active-from", "callgraph"} {
		if visited[nonEmpty] && strings.TrimSpace(fs.Lookup(nonEmpty).Value.String()) == "" {
			fmt.Fprintf(stderr, "cudavet cubin: -%s cannot be empty\n", nonEmpty)
			return 2
		}
	}
	reachIdx, err := cudacallgraph.LoadReachIndex(reachOpts)
	if err != nil {
		fmt.Fprintf(stderr, "cudavet cubin: %v\n", err)
		return 2
	}

	opts := cubinOptions{
		SASSPath:      *sassFile,
		Arch:          *archFlag,
		Offsets:       *offsetsFlag,
		Device:        *device,
		DynSmem:       *dynSmem,
		Base:          *base,
		Reach:         reachIdx,
		ActiveOnly:    reachOpts.ActiveOnly,
		AllowDataOnly: *allowDataOnly,
	}
	if opts.Checks, err = parseChecks(*checksFlag, cubinCheckNames()); err != nil {
		fmt.Fprintf(stderr, "cudavet cubin: -checks: %v\n", err)
		return 2
	}
	if opts.Device != "" {
		if _, _, err := parseDevice(opts.Device); err != nil {
			fmt.Fprintf(stderr, "cudavet cubin: -device: %v\n", err)
			return 2
		}
	}
	spec := &opts.Spec
	spec.KernelName = *kernelName
	spec.ParamBytes = *paramBytes
	spec.SharedMemLimit = *smemLimit
	spec.MaxRegs = *maxRegs
	spec.PDL = *pdlFlag
	if *paramsFlag != "" {
		sizes, err := parsePositiveInts(*paramsFlag)
		if err != nil {
			fmt.Fprintf(stderr, "cudavet cubin: -params: %v\n", err)
			return 2
		}
		spec.ParamSizes = sizes
	}
	if *blockFlag != "" {
		dim, err := parseBlockDim(*blockFlag)
		if err != nil {
			fmt.Fprintf(stderr, "cudavet cubin: -block: %v\n", err)
			return 2
		}
		spec.BlockDim = dim
	}

	rep, err := vetCubinFile(fs.Arg(0), opts)
	if err != nil {
		fmt.Fprintf(stderr, "cudavet cubin: %v\n", err)
		return 2
	}

	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(rep); err != nil {
			fmt.Fprintf(stderr, "cudavet cubin: encode json: %v\n", err)
			return 2
		}
	} else {
		printCubinVetText(stdout, rep)
	}
	if !rep.OK {
		return 1
	}
	return 0
}

// vetCubinFile runs the selected checks on every kernel of the cubin at
// cubinPath, or on the one -kernel names.
func vetCubinFile(cubinPath string, opts cubinOptions) (*CubinVetReport, error) {
	base := filepath.Base(cubinPath)
	raw, err := readCubinBytes(cubinPath)
	if err != nil {
		return nil, err
	}
	data, err := selectCubinFromImage(raw, opts.Arch, base)
	if err != nil {
		return nil, err
	}
	sm, err := elfinspect.Arch(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", base, err)
	}
	ef, err := elfinspect.OpenCubin(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", base, err)
	}
	defer ef.Close()

	ks, err := elfinspect.Kernels(ef)
	if err != nil {
		return nil, fmt.Errorf("decode %s: %w", base, err)
	}
	if len(ks) == 0 {
		if !opts.AllowDataOnly {
			return nil, fmt.Errorf("%s has no kernels", base)
		}
		if opts.Spec.KernelName != "" {
			return nil, fmt.Errorf("kernel %q not found in %s", opts.Spec.KernelName, base)
		}
		sum := sha256.Sum256(data)
		rep := &CubinVetReport{
			File:     base,
			SHA256:   hex.EncodeToString(sum[:]),
			SM:       sm,
			OK:       true,
			Kernels:  []CubinVetKernel{},
			Findings: []Finding{},
		}
		if target, _ := cudasass.ReadTarget(bytes.NewReader(data)); target.SM != 0 {
			rep.Target = target.String()
		}
		return rep, nil
	}

	var selected []elfinspect.Kernel
	for _, k := range ks {
		if opts.Spec.KernelName == "" || k.Name == opts.Spec.KernelName {
			selected = append(selected, k)
		}
	}
	if len(selected) == 0 {
		return nil, fmt.Errorf("kernel %q not found in %s", opts.Spec.KernelName, base)
	}

	im, err := cudasass.OpenCubin(data)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", base, err)
	}

	// A listing given with -sass or found beside the cubin is used, and
	// checked against the code. Without one, a kernel is decoded only if a
	// selected check needs its SASS. -offsets and -sass need it: their
	// failure to decode is an error, where for the other checks it is an
	// unknown.
	var listing *cudasass.Disassembly
	listingPath := opts.SASSPath
	if listingPath == "" {
		if p := cubinListingPath(cubinPath); fileExists(p) {
			listingPath = p
		}
	}
	if listingPath != "" {
		text, err := os.ReadFile(listingPath)
		if err != nil {
			return nil, fmt.Errorf("read %s: %w", filepath.Base(listingPath), err)
		}
		if listing, err = cudasass.ParseString(string(text)); err != nil {
			return nil, fmt.Errorf("parse %s: %w", filepath.Base(listingPath), err)
		}
	}
	needSASS := opts.Offsets != "" && opts.Checks.has("align") || opts.Checks.has("equiv") && opts.Base != ""
	for _, c := range cubinChecks {
		needSASS = needSASS || c.sass && opts.Checks.has(c.name) && c.name != "align"
	}
	needSASS = needSASS || opts.Spec.PDL
	mustSASS := opts.Spec.PDL || opts.Offsets != "" || opts.SASSPath != ""

	sum := sha256.Sum256(data)
	rep := &CubinVetReport{
		File:     base,
		SHA256:   hex.EncodeToString(sum[:]),
		SM:       sm,
		OK:       true,
		Findings: []Finding{},
	}
	target, _ := cudasass.ReadTarget(bytes.NewReader(data))
	if target.SM != 0 {
		rep.Target = target.String()
	}
	if opts.Reach != nil {
		allSyms := make([]string, len(ks))
		for i, k := range ks {
			allSyms[i] = k.Name
		}
		opts.Reach.ObserveModule(rep.SHA256, allSyms)
		rep.ReachSummary = &cudacallgraph.ReachSummary{}
	}

	encVerified := true
	var after cudasass.Disassembly
	var checked []elfinspect.Kernel
	for _, k := range selected {
		var reachPtr *cudacallgraph.KernelContext
		if opts.Reach != nil {
			kc := opts.Reach.Lookup(rep.SHA256, k.Name)
			reachPtr = &kc
			switch kc.Status {
			case cudacallgraph.ReachActive:
				rep.ReachSummary.ActiveKernels++
			case cudacallgraph.ReachLinkedOnly:
				rep.ReachSummary.LinkedOnlyKernels++
			case cudacallgraph.ReachUnknown:
				rep.ReachSummary.UnknownKernels++
			}
			if opts.ActiveOnly && kc.Status == cudacallgraph.ReachLinkedOnly {
				continue
			}
		}
		checked = append(checked, k)
		kr := CubinVetKernel{
			Name:         k.Name,
			Registers:    k.Registers,
			SharedBytes:  k.SharedBytes,
			ParamBank:    k.ParamBank,
			ParamBytes:   k.ParamBytes,
			ReqNTID:      k.ReqNTID,
			Reachability: reachPtr,
			OK:           true,
		}
		for _, p := range k.Params {
			kr.Params = append(kr.Params, CubinVetParam{Ordinal: p.Ordinal, Offset: p.Offset, Size: p.Size})
		}
		u := &kernelUnit{file: base, image: im, k: k, sm: sm, target: target, opts: &opts, kr: &kr, reach: reachPtr, first: len(rep.Kernels) == 0}
		if opts.Offsets != "" {
			if u.offsets, err = parseLaunchOffsets(opts.Offsets, len(k.Params)); err != nil {
				return nil, fmt.Errorf("-offsets: %w", err)
			}
		}

		switch {
		case listing != nil:
			u.fn = listing.Function(k.Name)
			if u.fn == nil {
				return nil, fmt.Errorf("SASS listing has no function %s", k.Name)
			}
		case needSASS || mustSASS:
			var native error
			u.fn, native, u.sassErr = decodeKernel(data, k.Name)
			if native != nil && u.sassErr == nil {
				// A word the native decoder should know: say so, though
				// the checks run on nvdisasm's listing.
				u.unknownf("sass", -1, "native decode failed (%v); fell back to nvdisasm", native)
			}
			if u.sassErr != nil && mustSASS {
				return nil, fmt.Errorf("disassemble %s: %w (or supply -sass)", base, u.sassErr)
			}
		}
		if u.fn != nil {
			verified, err := verifySectionEncodings(ef.Section(".text."+k.Name), u.fn, sm)
			if err != nil {
				return nil, fmt.Errorf("SASS listing does not match %s: %w", base, err)
			}
			encVerified = encVerified && verified
			after.Functions = append(after.Functions, u.fn)
			if opts.Spec.PDL {
				for _, message := range checkSASSGridWait(u.fn, rep.Target, sm) {
					u.errorf("pdl", -1, "%s", message)
				}
			}
		} else {
			encVerified = false
		}

		var noSASS []string
		for _, c := range cubinChecks {
			if c.run == nil || !opts.Checks.has(c.name) {
				continue
			}
			if c.sass && u.fn == nil {
				if c.name != "align" || u.offsets != nil {
					noSASS = append(noSASS, c.name)
				}
				continue
			}
			c.run(u)
		}
		if len(noSASS) > 0 && u.sassErr != nil {
			u.unknownf("sass", -1, "%s not run: %v", strings.Join(noSASS, ", "), u.sassErr)
		}
		for _, f := range u.findings {
			if rep.ReachSummary != nil {
				switch f.Reachability {
				case cudacallgraph.ReachActive:
					rep.ReachSummary.ActiveFindings++
				case cudacallgraph.ReachLinkedOnly:
					rep.ReachSummary.LinkedOnlyFindings++
				case cudacallgraph.ReachUnknown:
					rep.ReachSummary.UnknownFindings++
				}
			}
			if f.Severity == SeverityError {
				if f.Kernel == "" {
					rep.OK = false
					continue
				}
				kr.Diagnostics = append(kr.Diagnostics, f.Message)
			}
		}
		if len(kr.Diagnostics) > 0 {
			kr.OK = false
			rep.OK = false
		}
		rep.Kernels = append(rep.Kernels, kr)
		rep.Findings = append(rep.Findings, u.findings...)
	}
	if len(checked) == 0 && opts.Device != "" && opts.Checks.has("target") {
		u := &kernelUnit{file: base, sm: sm, target: target, opts: &opts, first: true}
		checkTarget(u)
		for _, f := range u.findings {
			if f.Severity == SeverityError {
				rep.OK = false
			}
		}
		rep.Findings = append(rep.Findings, u.findings...)
	}
	rep.EncodingsVerified = encVerified && len(after.Functions) > 0

	if opts.Base != "" && opts.Checks.has("equiv") && len(checked) > 0 {
		after.Target = rep.Target
		fs, err := checkEquiv(base, opts.Base, &after, checked)
		if err != nil {
			return nil, err
		}
		for i := range fs {
			if opts.Reach != nil && fs[i].Kernel != "" {
				fs[i].Reachability = opts.Reach.Lookup(rep.SHA256, fs[i].Kernel).Status
				switch fs[i].Reachability {
				case cudacallgraph.ReachActive:
					rep.ReachSummary.ActiveFindings++
				case cudacallgraph.ReachLinkedOnly:
					rep.ReachSummary.LinkedOnlyFindings++
				case cudacallgraph.ReachUnknown:
					rep.ReachSummary.UnknownFindings++
				}
			}
			if fs[i].Severity == SeverityError {
				rep.OK = false
			}
		}
		rep.Findings = append(rep.Findings, fs...)
	}
	return rep, nil
}

// decodeKernel decodes one kernel of cubin natively, or else with
// nvdisasm. When the native decoder fails for another reason than a
// target it has no tables for, such as a word its tables do not cover,
// and nvdisasm succeeds, native is that failure.
func decodeKernel(cubin []byte, name string) (fn *cudasass.Function, native, err error) {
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
	if fn = d.Function(name); fn == nil {
		return nil, nil, fmt.Errorf("disassembly has no function %s", name)
	}
	return fn, native, nil
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// checkEquiv compares the kernels of after with those of the listing or
// cubin at basePath. A function proved different is an error; one the
// model cannot decide is an unknown.
func checkEquiv(file, basePath string, after *cudasass.Disassembly, kernels []elfinspect.Kernel) ([]Finding, error) {
	before, err := readDisassembly(basePath)
	if err != nil {
		return nil, fmt.Errorf("-base: %w", err)
	}
	want := make(map[string]bool)
	for _, k := range kernels {
		want[k.Name] = true
	}
	var fns []*cudasass.Function
	for _, fn := range before.Functions {
		if want[fn.Name] {
			fns = append(fns, fn)
		}
	}
	before.Functions = fns
	var out []Finding
	for _, r := range cudasass.CompareAll(before, after) {
		f := Finding{Posn: file + ":" + r.Function, Check: "equiv", Kernel: r.Function}
		switch r.Verdict {
		case cudasass.Equal:
			continue
		case cudasass.Different:
			f.Severity = SeverityError
			if r.After != 0 || r.Before != 0 {
				f.PC = fmt.Sprintf("%#x", r.After)
				f.Posn += "+" + f.PC
			}
		default:
			f.Severity = SeverityUnknown
		}
		f.Message = strings.TrimPrefix(r.String(), r.Function+": ")
		out = append(out, f)
	}
	return out, nil
}

// readDisassembly reads a listing, or decodes a cubin.
func readDisassembly(path string) (*cudasass.Disassembly, error) {
	raw, err := readCubinBytes(path)
	if err != nil {
		return nil, err
	}
	if !bytes.HasPrefix(raw, []byte("\x7fELF")) {
		d, err := cudasass.ParseString(string(raw))
		if err != nil {
			return nil, fmt.Errorf("parse %s: %w", filepath.Base(path), err)
		}
		return d, nil
	}
	if p := cubinListingPath(path); fileExists(p) {
		return readDisassembly(p)
	}
	d, err := cudasass.DecodeCUBIN(raw)
	if errors.Is(err, cuda.ErrUnsupported) {
		d, err = (cudasass.NvdisasmSource{}).DisassembleCUBIN(raw)
	}
	if err != nil {
		return nil, fmt.Errorf("disassemble %s: %w", filepath.Base(path), err)
	}
	return d, nil
}

func populateAndCheckAlign(contract *cudasass.Contract, fn *cudasass.Function, k elfinspect.Kernel, kr *CubinVetKernel, offsets map[int]int64, baseName string) ([]string, error) {
	acc, err := cudasass.AlignedAccesses(fn, k)
	if err != nil && k.ParamBank != 0 {
		return nil, err
	}

	paramIdx := make(map[int]int, len(kr.Params))
	for i, p := range kr.Params {
		paramIdx[p.Ordinal] = i
	}

	// Record unguarded AlignedAccess instructions and CFG-proven alignment guards.
	guardedWidth := make(map[int]int)
	for _, a := range acc {
		if a.Guarded {
			guardedWidth[a.ParamOrdinal] = max(guardedWidth[a.ParamOrdinal], a.Width)
			continue
		}
		if idx, ok := paramIdx[a.ParamOrdinal]; ok && a.Width > kr.Params[idx].RequiredAlign {
			kr.Params[idx].RequiredAlign = a.Width
			kr.Params[idx].FaultPC = fmt.Sprintf("%#x", a.Address)
			kr.Params[idx].FaultOpcode = a.Opcode
		}
	}

	// Overlay contract effects (covers index-shifted vector accesses such as
	// Triton and CuTeDSL SHF.L + IMAD.WIDE ..., 0x4 -> LDG.E.128 / STG.E.128),
	// unless AlignedAccesses already proved a branch guards that width.
	if contract.Effects != nil {
		for _, pe := range contract.Effects.Params {
			lp, ok := contract.Layout.Param(pe.Offset)
			if !ok {
				continue
			}
			idx, ok := paramIdx[lp.Ordinal]
			if !ok {
				continue
			}
			kr.Params[idx].Access = accessRW(pe.Read, pe.Write)
			req := pe.Required()
			if gw := guardedWidth[lp.Ordinal]; gw >= req && pe.MinAlign > 0 {
				req = pe.MinAlign
			}
			if req > kr.Params[idx].RequiredAlign {
				kr.Params[idx].RequiredAlign = req
			}
			if kr.Params[idx].FaultPC == "" && pe.Checked == 0 && guardedWidth[lp.Ordinal] < req && req > 1 {
				if pc, op, ok := firstParamAccessAtWidth(fn, k, lp.Ordinal, req); ok {
					kr.Params[idx].FaultPC = fmt.Sprintf("%#x", pc)
					kr.Params[idx].FaultOpcode = op
				}
			}
		}
	}

	var diags []string

	reported := make(map[int]bool)
	for _, a := range acc {
		if a.Guarded {
			continue
		}
		off, ok := offsets[a.ParamOrdinal]
		if !ok || off%int64(a.Width) == 0 {
			continue
		}
		diags = append(diags, fmt.Sprintf("param %d offset %dB is not %d-byte aligned: %s at %s+%#x in %s",
			a.ParamOrdinal, off, a.Width, a.Opcode, k.Name, a.Address, baseName))
		reported[a.ParamOrdinal] = true
	}
	for _, p := range kr.Params {
		if reported[p.Ordinal] || p.RequiredAlign <= 1 {
			continue
		}
		off, ok := offsets[p.Ordinal]
		if !ok || off%int64(p.RequiredAlign) == 0 {
			continue
		}
		if p.FaultPC != "" {
			diags = append(diags, fmt.Sprintf("param %d offset %dB is not %d-byte aligned: %s at %s+%s in %s",
				p.Ordinal, off, p.RequiredAlign, p.FaultOpcode, k.Name, p.FaultPC, baseName))
		} else {
			diags = append(diags, fmt.Sprintf("param %d offset %dB is not %d-byte aligned in %s (%s)",
				p.Ordinal, off, p.RequiredAlign, k.Name, baseName))
		}
		reported[p.Ordinal] = true
	}
	if ok, why := contract.Derived(cudasass.ClauseAlignment); !ok {
		for ord, off := range offsets {
			if off > 0 && !reported[ord] {
				diags = append(diags, fmt.Sprintf("kernel %s: cannot verify non-zero offset %dB on param %d: alignment clause not derived (%s)",
					k.Name, off, ord, why))
				break
			}
		}
	}
	return diags, nil
}

// firstParamAccessAtWidth locates the first global memory instruction in fn of
// width bytes whose backward address slice resolves to param ordinal ord.
func firstParamAccessAtWidth(fn *cudasass.Function, k elfinspect.Kernel, ord, width int) (uint64, string, bool) {
	for _, in := range fn.Instructions {
		w, ok := globalInstWidth(in.Opcode)
		if !ok || w != width {
			continue
		}
		diag, err := cudasass.DiagnoseFaultPC(fn, in.Address, k, nil)
		if err == nil && diag.ParamOrdinal == ord {
			return in.Address, in.Opcode, true
		}
	}
	return 0, "", false
}

func globalInstWidth(opcode string) (int, bool) {
	parts := strings.Split(opcode, ".")
	switch parts[0] {
	case "LDG", "LD", "STG", "ST", "ATOMG", "ATOM", "REDG", "RED", "LDGSTS":
	default:
		return 0, false
	}
	w := 4
	for _, m := range parts[1:] {
		switch m {
		case "U8", "S8":
			w = 1
		case "U16", "S16":
			w = 2
		case "64":
			w = 8
		case "128":
			w = 16
		}
	}
	return w, true
}

func accessRW(r, w bool) string {
	switch {
	case r && w:
		return "rw"
	case w:
		return "w"
	case r:
		return "r"
	}
	return ""
}

// verifySectionEncodings checks that fn's instructions partition sec at
// contiguous instruction boundaries and, if any instruction carries an encoding
// word, that every instruction carries one matching the 16 bytes in sec.
func verifySectionEncodings(sec sectionData, fn *cudasass.Function, sm int) (bool, error) {
	if sec == nil {
		return false, fmt.Errorf("no code section for %s", fn.Name)
	}
	code, err := sec.Data()
	if err != nil {
		return false, err
	}
	stride := uint64(16)
	if sm > 0 && sm < 70 {
		stride = 8
	}
	if len(code) == 0 || uint64(len(code))%stride != 0 {
		return false, fmt.Errorf(".text.%s size %d is not a non-zero multiple of %d bytes", fn.Name, len(code), stride)
	}
	wantInsts := uint64(len(code)) / stride
	if uint64(len(fn.Instructions)) != wantInsts {
		return false, fmt.Errorf("%s lists %d instructions, .text.%s has %d", fn.Name, len(fn.Instructions), fn.Name, wantInsts)
	}
	anyPresent, allPresent := false, true
	for i, in := range fn.Instructions {
		wantAddr := uint64(i) * stride
		if in.Address != wantAddr {
			return false, fmt.Errorf("%s instruction %d at %#x, want %#x", fn.Name, i, in.Address, wantAddr)
		}
		if stride == 16 && in.Encoding.Present() {
			anyPresent = true
			b := in.Encoding.Bytes()
			if !bytes.Equal(code[wantAddr:wantAddr+16], b[:]) {
				return false, fmt.Errorf("%s+%#x: listed %s disagrees with .text.%s", fn.Name, in.Address, in.Encoding, fn.Name)
			}
		} else {
			allPresent = false
		}
	}
	if anyPresent && !allPresent {
		return false, fmt.Errorf("%s mixes instructions with and without encoding words", fn.Name)
	}
	return stride == 16 && anyPresent && allPresent, nil
}

func readCubinBytes(path string) ([]byte, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if strings.HasSuffix(strings.ToLower(path), ".hex") {
		raw, err := hex.DecodeString(strings.Join(strings.Fields(string(data)), ""))
		if err != nil {
			return nil, fmt.Errorf("decode %s: %w", filepath.Base(path), err)
		}
		return raw, nil
	}
	if !bytes.HasPrefix(data, []byte("\x7fELF")) && !elfinspect.IsFatbin(data) {
		clean := strings.Join(strings.Fields(string(data)), "")
		if len(clean) >= 8 && len(clean)%2 == 0 {
			if raw, err := hex.DecodeString(clean); err == nil && (bytes.HasPrefix(raw, []byte("\x7fELF")) || elfinspect.IsFatbin(raw)) {
				return raw, nil
			}
		}
	}
	return data, nil
}

func selectCubinFromImage(data []byte, archFilter, baseName string) ([]byte, error) {
	var want cudasass.Target
	if archFilter != "" {
		norm := strings.ToLower(strings.TrimSpace(archFilter))
		if _, err := strconv.Atoi(norm); err == nil {
			norm = "sm_" + norm
		}
		var err error
		want, err = cudasass.ParseTarget(norm)
		if err != nil {
			return nil, fmt.Errorf("invalid -arch %q: %w", archFilter, err)
		}
	}
	if !elfinspect.IsFatbin(data) {
		if want.SM != 0 {
			got := cubinTargetLabel(data, 0, false)
			if !targetMatchesFilter(got, want) {
				return nil, fmt.Errorf("%s targets %s, not %s", baseName, got, want)
			}
		}
		return data, nil
	}
	entries, err := elfinspect.UnwrapCubins(data)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", baseName, err)
	}
	if len(entries) == 0 {
		return nil, fmt.Errorf("%s contains no cubin entries", baseName)
	}
	targets := make([]string, len(entries))
	for i, e := range entries {
		targets[i] = cubinTargetLabel(e.Data, e.Arch, e.ArchSpecific)
	}
	if want.SM == 0 {
		if len(entries) == 1 {
			return entries[0].Data, nil
		}
		return nil, fmt.Errorf("%s contains %d cubins (%s); select one with -arch", baseName, len(entries), strings.Join(targets, ", "))
	}
	var exact, bySM []int
	for i, lbl := range targets {
		if lbl == want.String() {
			exact = append(exact, i)
		}
		if t, err := cudasass.ParseTarget(lbl); err == nil && t.SM == want.SM {
			bySM = append(bySM, i)
		}
	}
	if len(exact) == 1 {
		return entries[exact[0]].Data, nil
	}
	if len(exact) > 1 {
		return nil, fmt.Errorf("multiple %s cubins in %s", want, baseName)
	}
	if want.Suffix == "" {
		if len(bySM) == 1 {
			return entries[bySM[0]].Data, nil
		}
		if len(bySM) > 1 {
			return nil, fmt.Errorf("ambiguous -arch %s in %s (%s); include target suffix", archFilter, baseName, strings.Join(targets, ", "))
		}
	}
	return nil, fmt.Errorf("no %s cubin in %s (have %s)", want, baseName, strings.Join(targets, ", "))
}

func cubinTargetLabel(cubin []byte, fallbackSM int, archSpecific bool) string {
	if t, err := cudasass.ReadTarget(bytes.NewReader(cubin)); err == nil && t.SM != 0 {
		return t.String()
	}
	if sm, err := elfinspect.Arch(bytes.NewReader(cubin)); err == nil && sm != 0 {
		fallbackSM = sm
	}
	if fallbackSM != 0 {
		if archSpecific {
			return fmt.Sprintf("sm_%da", fallbackSM)
		}
		return fmt.Sprintf("sm_%d", fallbackSM)
	}
	return "unknown"
}

func targetMatchesFilter(label string, want cudasass.Target) bool {
	if label == want.String() {
		return true
	}
	if want.Suffix == "" {
		if got, err := cudasass.ParseTarget(label); err == nil && got.SM == want.SM {
			return true
		}
	}
	return false
}

func cubinListingPath(path string) string {
	base := path
	if strings.HasSuffix(strings.ToLower(base), ".hex") {
		base = base[:len(base)-len(".hex")]
	}
	lower := strings.ToLower(base)
	switch {
	case strings.HasSuffix(lower, ".cubin"):
		base = base[:len(base)-len(".cubin")]
	case strings.HasSuffix(lower, ".fatbin"):
		base = base[:len(base)-len(".fatbin")]
	}
	return base + ".sass"
}

func parsePositiveInts(s string) ([]int, error) {
	parts := strings.Split(s, ",")
	out := make([]int, 0, len(parts))
	for _, part := range parts {
		n, err := strconv.Atoi(strings.TrimSpace(part))
		if err != nil || n <= 0 {
			return nil, fmt.Errorf("invalid positive integer %q", part)
		}
		out = append(out, n)
	}
	return out, nil
}

func parseBlockDim(s string) ([3]int, error) {
	parts := strings.Split(s, ",")
	switch len(parts) {
	case 1:
		x, err := strconv.Atoi(strings.TrimSpace(parts[0]))
		if err != nil || x <= 0 {
			return [3]int{}, fmt.Errorf("invalid block dimension %q", s)
		}
		return [3]int{x, 1, 1}, nil
	case 3:
		var dim [3]int
		for i := range 3 {
			v, err := strconv.Atoi(strings.TrimSpace(parts[i]))
			if err != nil || v <= 0 {
				return [3]int{}, fmt.Errorf("invalid block dimension %q", s)
			}
			dim[i] = v
		}
		return dim, nil
	default:
		return [3]int{}, fmt.Errorf("want X or X,Y,Z, got %q", s)
	}
}

// parseLaunchOffsets parses either positional non-negative byte offsets
// ("4,0,0") or ordinal=bytes pairs ("0=4,2=8"), rejecting negative offsets,
// duplicate ordinals, and ordinals >= numParams.
func parseLaunchOffsets(s string, numParams int) (map[int]int64, error) {
	parts := strings.Split(s, ",")
	if len(parts) == 0 {
		return nil, errors.New("empty offsets")
	}
	out := make(map[int]int64, len(parts))
	keyed := strings.Contains(parts[0], "=")
	for i, raw := range parts {
		tok := strings.TrimSpace(raw)
		if tok == "" {
			return nil, errors.New("empty offset entry")
		}
		if strings.Contains(tok, "=") != keyed {
			return nil, errors.New("cannot mix positional and ordinal=bytes offsets")
		}
		ord := i
		valStr := tok
		if keyed {
			kStr, vStr, _ := strings.Cut(tok, "=")
			k, err := strconv.Atoi(strings.TrimSpace(kStr))
			if err != nil || k < 0 {
				return nil, fmt.Errorf("invalid parameter ordinal %q", kStr)
			}
			if _, dup := out[k]; dup {
				return nil, fmt.Errorf("duplicate parameter ordinal %d", k)
			}
			ord = k
			valStr = strings.TrimSpace(vStr)
		}
		if ord >= numParams {
			return nil, fmt.Errorf("parameter ordinal %d out of range (kernel has %d params)", ord, numParams)
		}
		off, err := strconv.ParseInt(valStr, 0, 64)
		if err != nil || off < 0 {
			return nil, fmt.Errorf("invalid non-negative byte offset %q", valStr)
		}
		out[ord] = off
	}
	return out, nil
}

func printCubinVetText(w io.Writer, rep *CubinVetReport) {
	if rs := rep.ReachSummary; rs != nil {
		fmt.Fprintf(w, "Reachability: %d ACTIVE, %d LINKED-ONLY", rs.ActiveKernels, rs.LinkedOnlyKernels)
		if rs.UnknownKernels > 0 {
			fmt.Fprintf(w, ", %d UNKNOWN", rs.UnknownKernels)
		}
		fmt.Fprintf(w, " (findings: %d ACTIVE, %d LINKED-ONLY", rs.ActiveFindings, rs.LinkedOnlyFindings)
		if rs.UnknownFindings > 0 {
			fmt.Fprintf(w, ", %d UNKNOWN", rs.UnknownFindings)
		}
		fmt.Fprintln(w, ")")
	}
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "KERNEL\tTARGET\tREGS\tSMEM\tPARAMS\tREQNTID\tSTATUS\tDETAILS")
	target := rep.Target
	if target == "" && rep.SM != 0 {
		target = fmt.Sprintf("sm_%d", rep.SM)
	}
	for _, k := range rep.Kernels {
		status := "PASS"
		details := "clean"
		if !k.OK {
			status = "FAIL"
			details = strings.Join(k.Diagnostics, "; ")
		}
		if k.Reachability != nil && k.Reachability.Status != "" {
			status += " [" + strings.ToUpper(string(k.Reachability.Status)) + "]"
		}
		unknown := 0
		for _, f := range rep.Findings {
			if f.Kernel == k.Name && f.Severity == SeverityUnknown {
				unknown++
			}
		}
		if unknown > 0 {
			details += fmt.Sprintf(" (%d unknown)", unknown)
		}
		fmt.Fprintf(tw, "%s\t%s\t%d\t%d\t%dB (%d)\t%v\t%s\t%s\n",
			k.Name, target, k.Registers, k.SharedBytes, k.ParamBytes, len(k.Params), k.ReqNTID, status, details)
	}
	tw.Flush()
	if len(rep.Findings) > 0 {
		fmt.Fprintln(w)
	}
	for _, f := range rep.Findings {
		fmt.Fprintln(w, f)
	}
}

// checkSASSGridWait uses [cudasass.CFG.LoadsBeforeWait] to verify that every
// global memory load in fn is dominated by the architecture's grid-dependency
// wait instruction (e.g. ACQBULK on sm_90/sm_100a/sm_120a/sm_121a).
func checkSASSGridWait(fn *cudasass.Function, target string, sm int) []string {
	m, ok := mnemonicsForTarget(target, sm)
	if !ok {
		return []string{fmt.Sprintf("kernel %s: pdl check: no recorded mnemonic control for target %q (sm_%d)", fn.Name, target, sm)}
	}
	cfg, err := cudasass.NewCFG(fn)
	if err != nil {
		return []string{fmt.Sprintf("kernel %s: pdl check: build CFG: %v", fn.Name, err)}
	}
	loads, err := cfg.LoadsBeforeWait(m)
	if err != nil {
		return []string{fmt.Sprintf("kernel %s: pdl check: %v", fn.Name, err)}
	}
	if len(loads) > 0 {
		return []string{fmt.Sprintf("kernel %s: %d global load(s) can execute before %s (griddepcontrol.wait): %s at %s+%#x",
			fn.Name, len(loads), m.Wait, loads[0].Opcode, fn.Name, loads[0].Address)}
	}
	hasWait, hasTrigger := false, false
	for _, inst := range fn.Instructions {
		if cudasass.Matches(inst.Opcode, m.Wait) {
			hasWait = true
		}
		if cudasass.Matches(inst.Opcode, m.Trigger) {
			hasTrigger = true
		}
	}
	if !hasWait && !hasTrigger {
		return []string{fmt.Sprintf("kernel %s: launched with -pdl but SASS has no %s (griddepcontrol.wait)", fn.Name, m.Wait)}
	}
	return nil
}

func mnemonicsForTarget(target string, sm int) (cudasass.Mnemonics, bool) {
	candidates := []cudasass.Arch{
		cudasass.Arch(target),
		cudasass.Arch(fmt.Sprintf("sm_%d", sm)),
		cudasass.Arch(fmt.Sprintf("sm_%da", sm)),
	}
	for _, arch := range candidates {
		if arch == "" {
			continue
		}
		if m, err := cudasass.MnemonicsFor(arch); err == nil {
			return m, true
		}
	}
	return cudasass.Mnemonics{}, false
}
