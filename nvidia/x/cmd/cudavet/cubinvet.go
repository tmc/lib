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

const cubinVetUsage = "usage: cudavet cubin [-json] [-arch ARCH] [-kernel NAME] [-sass FILE] [-params SIZES] [-offsets OFFSETS] [-param-bytes N] [-smem N] [-regs N] [-block X[,Y,Z]] <file.cubin|file.fatbin>"

// CubinVetReport is the JSON output of "cudavet cubin -json".
type CubinVetReport struct {
	File              string           `json:"file"`
	SHA256            string           `json:"cubin_sha256"`
	SM                int              `json:"sm"`
	Target            string           `json:"target,omitempty"`
	EncodingsVerified bool             `json:"encodings_verified,omitempty"`
	OK                bool             `json:"ok"`
	Kernels           []CubinVetKernel `json:"kernels"`
}

// CubinVetKernel summarizes launch-site checks for one kernel in a cubin.
type CubinVetKernel struct {
	Name        string          `json:"name"`
	Registers   int             `json:"registers"`
	SharedBytes int             `json:"shared_bytes"`
	ParamBank   int             `json:"param_bank"`
	ParamBytes  int             `json:"param_bytes"`
	ReqNTID     [3]int          `json:"req_ntid"`
	Params      []CubinVetParam `json:"params"`
	OK          bool            `json:"ok"`
	Diagnostics []string        `json:"diagnostics,omitempty"`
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

func runCubinVet(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("cubin", flag.ContinueOnError)
	fs.SetOutput(stderr)
	asJSON := fs.Bool("json", false, "write JSON report to standard output")
	archFlag := fs.String("arch", "", "select target architecture from a multi-arch .fatbin (e.g. sm_121a)")
	kernelName := fs.String("kernel", "", "check only the named kernel")
	sassFile := fs.String("sass", "", "nvdisasm listing for the cubin")
	paramsFlag := fs.String("params", "", "expected parameter byte sizes, comma-separated (e.g. 8,8,8,4)")
	offsetsFlag := fs.String("offsets", "", "pointer byte offsets into allocations, positional (4,0,0) or ordinal=bytes (0=4)")
	paramBytes := fs.Int("param-bytes", 0, "expected total parameter buffer bytes")
	smemLimit := fs.Int("smem", 0, "host shared-memory budget in bytes")
	maxRegs := fs.Int("regs", 0, "host register limit per thread")
	blockFlag := fs.String("block", "", "expected block dimensions X or X,Y,Z")
	fs.Usage = func() {
		fmt.Fprintln(stderr, cubinVetUsage)
		fs.PrintDefaults()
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
	if *paramBytes < 0 || *smemLimit < 0 || *maxRegs < 0 {
		fmt.Fprintln(stderr, "cudavet cubin: negative budget flag")
		return 2
	}

	visited := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) {
		visited[f.Name] = true
	})
	for _, nonEmpty := range []string{"params", "offsets", "block", "sass", "arch", "kernel"} {
		if visited[nonEmpty] && strings.TrimSpace(fs.Lookup(nonEmpty).Value.String()) == "" {
			fmt.Fprintf(stderr, "cudavet cubin: -%s cannot be empty\n", nonEmpty)
			return 2
		}
	}

	var spec HostLaunchSpec
	spec.KernelName = *kernelName
	spec.ParamBytes = *paramBytes
	spec.SharedMemLimit = *smemLimit
	spec.MaxRegs = *maxRegs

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

	cubinPath := fs.Arg(0)
	rep, err := vetCubinFile(cubinPath, *sassFile, *archFlag, spec, *offsetsFlag)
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

func vetCubinFile(cubinPath, sassPath, archFilter string, spec HostLaunchSpec, offsetsSpec string) (*CubinVetReport, error) {
	raw, err := readCubinBytes(cubinPath)
	if err != nil {
		return nil, err
	}
	data, err := selectCubinFromImage(raw, archFilter, filepath.Base(cubinPath))
	if err != nil {
		return nil, err
	}
	sm, err := elfinspect.Arch(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", filepath.Base(cubinPath), err)
	}
	ef, err := elfinspect.OpenCubin(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", filepath.Base(cubinPath), err)
	}
	defer ef.Close()

	ks, err := elfinspect.Kernels(ef)
	if err != nil {
		return nil, fmt.Errorf("decode %s: %w", filepath.Base(cubinPath), err)
	}
	if len(ks) == 0 {
		return nil, fmt.Errorf("%s has no kernels", filepath.Base(cubinPath))
	}

	var selected []elfinspect.Kernel
	for _, k := range ks {
		if spec.KernelName == "" || k.Name == spec.KernelName {
			selected = append(selected, k)
		}
	}
	if len(selected) == 0 {
		return nil, fmt.Errorf("kernel %q not found in %s", spec.KernelName, filepath.Base(cubinPath))
	}

	im, err := cudasass.OpenCubin(data)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", filepath.Base(cubinPath), err)
	}

	var (
		dis         *cudasass.Disassembly
		encVerified bool
		sidecarPath = cubinListingPath(cubinPath)
		haveSidecar = false
		needDisasm  = offsetsSpec != "" || sassPath != ""
	)
	if sassPath == "" {
		if _, err := os.Stat(sidecarPath); err == nil {
			haveSidecar = true
		}
	}
	if sassPath != "" || haveSidecar {
		p := sassPath
		if p == "" {
			p = sidecarPath
		}
		text, err := os.ReadFile(p)
		if err != nil {
			return nil, fmt.Errorf("read %s: %w", filepath.Base(p), err)
		}
		dis, err = cudasass.ParseString(string(text))
		if err != nil {
			return nil, fmt.Errorf("parse %s: %w", filepath.Base(p), err)
		}
	} else if needDisasm {
		dis, err = cudasass.DecodeCUBIN(data)
		if errors.Is(err, cuda.ErrUnsupported) {
			dis, err = (cudasass.NvdisasmSource{}).DisassembleCUBIN(data)
		}
		if err != nil {
			return nil, fmt.Errorf("disassemble %s: %w (or supply -sass)", filepath.Base(cubinPath), err)
		}
	}

	sum := sha256.Sum256(data)
	rep := &CubinVetReport{
		File:   filepath.Base(cubinPath),
		SHA256: hex.EncodeToString(sum[:]),
		SM:     sm,
		OK:     true,
	}
	if t, err := cudasass.ReadTarget(bytes.NewReader(data)); err == nil && t.SM != 0 {
		rep.Target = t.String()
	}

	allEncVerified := dis != nil
	for _, k := range selected {
		kr := CubinVetKernel{
			Name:        k.Name,
			Registers:   k.Registers,
			SharedBytes: k.SharedBytes,
			ParamBank:   k.ParamBank,
			ParamBytes:  k.ParamBytes,
			ReqNTID:     k.ReqNTID,
			OK:          true,
		}
		for _, p := range k.Params {
			kr.Params = append(kr.Params, CubinVetParam{
				Ordinal: p.Ordinal,
				Offset:  p.Offset,
				Size:    p.Size,
			})
		}

		var offsets map[int]int64
		if offsetsSpec != "" {
			offsets, err = parseLaunchOffsets(offsetsSpec, len(k.Params))
			if err != nil {
				return nil, fmt.Errorf("-offsets: %w", err)
			}
		}

		kr.Diagnostics = append(kr.Diagnostics, CheckLaunchABI(spec, k)...)
		if len(spec.ParamSizes) > 0 && len(k.Params) == 0 {
			kr.Diagnostics = append(kr.Diagnostics, fmt.Sprintf("kernel %s: host passes %d params, cubin .nv.info has 0",
				k.Name, len(spec.ParamSizes)))
		}
		if spec.BlockDim != [3]int{} {
			threads := int64(spec.BlockDim[0]) * int64(spec.BlockDim[1]) * int64(spec.BlockDim[2])
			if threads > 1024 {
				kr.Diagnostics = append(kr.Diagnostics, fmt.Sprintf("kernel %s: host block %v (%d threads) exceeds 1024-thread CTA limit",
					k.Name, spec.BlockDim, threads))
			}
			if k.MaxNTID != [3]int{} {
				maxThreads := int64(k.MaxNTID[0]) * int64(k.MaxNTID[1]) * int64(k.MaxNTID[2])
				if threads > maxThreads {
					kr.Diagnostics = append(kr.Diagnostics, fmt.Sprintf("kernel %s: host block %v (%d threads) exceeds cubin EIATTR_MAX_THREADS %v (%d threads)",
						k.Name, spec.BlockDim, threads, k.MaxNTID, maxThreads))
				}
			}
		}

		if dis != nil {
			fn := dis.Function(k.Name)
			if fn == nil {
				return nil, fmt.Errorf("SASS listing has no function %s", k.Name)
			}
			verified, err := verifySectionEncodings(ef.Section(".text."+k.Name), fn, sm)
			if err != nil {
				return nil, fmt.Errorf("SASS listing does not match %s: %w", filepath.Base(cubinPath), err)
			}
			allEncVerified = allEncVerified && verified

			diags, err := populateAndCheckAlign(im, fn, k, &kr, offsets, filepath.Base(cubinPath))
			if err != nil {
				return nil, err
			}
			kr.Diagnostics = append(kr.Diagnostics, diags...)
		}

		if len(kr.Diagnostics) > 0 {
			kr.OK = false
			rep.OK = false
		}
		rep.Kernels = append(rep.Kernels, kr)
	}
	if dis != nil {
		encVerified = allEncVerified
	}
	rep.EncodingsVerified = encVerified
	return rep, nil
}

func populateAndCheckAlign(im *cudasass.CubinImage, fn *cudasass.Function, k elfinspect.Kernel, kr *CubinVetKernel, offsets map[int]int64, baseName string) ([]string, error) {
	acc, err := cudasass.AlignedAccesses(fn, k)
	if err != nil && k.ParamBank != 0 {
		return nil, err
	}
	contract, err := im.Contract(fn, k.Name)
	if err != nil {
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
	var mw *cudasass.MissingWaitError
	if errors.As(contract.Err, &mw) {
		diags = append(diags, mw.Error())
	}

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
		fmt.Fprintf(tw, "%s\t%s\t%d\t%d\t%dB (%d)\t%v\t%s\t%s\n",
			k.Name, target, k.Registers, k.SharedBytes, k.ParamBytes, len(k.Params), k.ReqNTID, status, details)
	}
	tw.Flush()
}
