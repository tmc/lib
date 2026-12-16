package inspectcmd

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
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/lineinfo"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
)

// ContractSchemaVersion is the JSON schema version written by "cudainspect contract".
const ContractSchemaVersion = 1

// ContractReport is the JSON output of "cudainspect contract".
type ContractReport struct {
	SchemaVersion     int                         `json:"schema_version"`
	CubinSHA256       string                      `json:"cubin_sha256"`
	SizeBytes         int64                       `json:"size_bytes"`
	Target            string                      `json:"target,omitempty"`
	EncodingsVerified bool                        `json:"encodings_verified,omitempty"`
	Complete          bool                        `json:"complete"`
	ReachSummary      *cudacallgraph.ReachSummary `json:"reach_summary,omitempty"`
	Kernels           []KernelContract            `json:"kernels"`
}

// ContractLaunch summarizes launch geometry propagated from a profile or call graph.
type ContractLaunch struct {
	Block      *[3]int `json:"block,omitempty"`
	DynSmemMin *int64  `json:"dyn_smem_min,omitempty"`
	DynSmemMax *int64  `json:"dyn_smem_max,omitempty"`
}

// KernelContract describes the derived SASS contract of one kernel in a cubin.
type KernelContract struct {
	Kernel       string                       `json:"kernel"`
	Target       string                       `json:"target,omitempty"`
	Registers    int                          `json:"registers"`
	SharedBytes  int                          `json:"shared_bytes"`
	LocalOps     int                          `json:"local_ops"`
	MaxGPR       int                          `json:"max_gpr"`
	ParamBank    int                          `json:"param_bank"`
	ParamBytes   int                          `json:"param_bytes"`
	Complete     bool                         `json:"complete"`
	Reachability *cudacallgraph.KernelContext `json:"reachability,omitempty"`
	Launch       *ContractLaunch              `json:"launch,omitempty"`
	Clauses      map[string]string            `json:"clauses"`
	Params       []ContractParam              `json:"params,omitempty"`
	Waits        []ContractWait               `json:"waits,omitempty"`
}

// ContractParam summarizes one parameter's global memory access and alignment contract.
type ContractParam struct {
	Ordinal       int    `json:"ordinal"`
	Offset        int    `json:"offset"`
	Size          int    `json:"size"`
	Access        string `json:"access"`
	RequiredAlign int    `json:"required_align"`
	Widest        int    `json:"widest"`
	Checked       int    `json:"checked,omitempty"`
	Extent        int64  `json:"extent"`
}

// ContractWait describes one non-local device wait loop in the kernel's CFG.
type ContractWait struct {
	Address uint64   `json:"address"`
	Class   string   `json:"class"`
	Reason  string   `json:"reason"`
	Loads   []uint64 `json:"loads,omitempty"`
	Timers  []uint64 `json:"timers,omitempty"`
	Causes  []uint64 `json:"causes,omitempty"`
}

func runContract(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("contract", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprintln(stderr, usage)
		fs.PrintDefaults()
	}
	archFlag := fs.String("arch", "", "select target architecture from a multi-arch .fatbin (e.g. sm_121a)")
	symbol := fs.String("symbol", "", "kernel symbol (default: all kernels in the cubin)")
	require := fs.String("require", "", "comma-separated required clauses (target,resources,alignment,access,async,waits or all)")
	sassFile := fs.String("sass", "", "nvdisasm output for the image")
	maxBytes := fs.Int64("max-bytes", 0, "image size bound (default and maximum 64 MiB)")
	var reachOpts cudacallgraph.ReachOptions
	cudacallgraph.RegisterReachFlags(fs, &reachOpts)
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return exitOK
		}
		return exitRefused
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(stderr, usage)
		return exitRefused
	}
	if *maxBytes < 0 || *maxBytes > lineinfo.DefaultMaxInputBytes {
		fmt.Fprintf(stderr, "cudainspect: invalid -max-bytes %d\n", *maxBytes)
		return exitRefused
	}
	reqClauses, err := parseRequiredClauses(*require)
	if err != nil {
		fmt.Fprintf(stderr, "cudainspect: %v\n", err)
		return exitRefused
	}
	reachIdx, err := cudacallgraph.LoadReachIndex(reachOpts)
	if err != nil {
		fmt.Fprintf(stderr, "cudainspect: %v\n", err)
		return exitRefused
	}

	limit := *maxBytes
	if limit == 0 {
		limit = lineinfo.DefaultMaxInputBytes
	}
	rep, missing, err := buildContractReport(fs.Arg(0), *sassFile, *archFlag, *symbol, limit, reqClauses, reachIdx, reachOpts.ActiveOnly)
	if err != nil {
		fmt.Fprintf(stderr, "cudainspect: %v\n", err)
		return exitRefused
	}

	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(rep); err != nil {
		fmt.Fprintf(stderr, "cudainspect: write contract: %v\n", err)
		return exitRefused
	}
	if len(missing) > 0 {
		fmt.Fprintf(stderr, "cudainspect: required clause unavailable: %s\n", strings.Join(missing, "; "))
		return exitRequired
	}
	return exitOK
}

func parseRequiredClauses(list string) ([]string, error) {
	if strings.TrimSpace(list) == "" {
		return nil, nil
	}
	valid := make(map[string]bool, len(sass.Clauses))
	all := make([]string, 0, len(sass.Clauses))
	for _, cl := range sass.Clauses {
		all = append(all, cl.String())
		valid[cl.String()] = true
	}
	var out []string
	for _, part := range strings.Split(list, ",") {
		name := strings.TrimSpace(part)
		if name == "" {
			return nil, errors.New("empty clause name in -require")
		}
		if name == "all" {
			return all, nil
		}
		if !valid[name] {
			return nil, fmt.Errorf("unknown clause %q (want %s or all)", name, strings.Join(all, ","))
		}
		if !slices.Contains(out, name) {
			out = append(out, name)
		}
	}
	return out, nil
}

func buildContractReport(cubinFile, sassFile, archFilter, symbol string, limit int64, reqClauses []string, reach *cudacallgraph.ReachIndex, activeOnly bool) (*ContractReport, []string, error) {
	raw, err := readCubinBounded(cubinFile, limit)
	if err != nil {
		return nil, nil, err
	}
	cubin, err := selectContractCubin(raw, archFilter, filepath.Base(cubinFile))
	if err != nil {
		return nil, nil, err
	}
	sm, _ := elfinspect.Arch(bytes.NewReader(cubin))
	ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return nil, nil, fmt.Errorf("open %s: %w", filepath.Base(cubinFile), err)
	}
	defer ef.Close()

	ks, err := elfinspect.Kernels(ef)
	if err != nil {
		return nil, nil, fmt.Errorf("decode %s: %w", filepath.Base(cubinFile), err)
	}
	if len(ks) == 0 {
		return nil, nil, fmt.Errorf("%s has no kernels", filepath.Base(cubinFile))
	}

	var selected []elfinspect.Kernel
	for _, k := range ks {
		if symbol == "" || k.Name == symbol {
			selected = append(selected, k)
		}
	}
	if len(selected) == 0 {
		return nil, nil, fmt.Errorf("symbol %q not found in %s", symbol, filepath.Base(cubinFile))
	}

	im, err := sass.OpenCubin(cubin)
	if err != nil {
		return nil, nil, err
	}

	dis, err := loadContractDisassembly(cubinFile, sassFile, cubin)
	if err != nil {
		return nil, nil, err
	}

	sum := sha256.Sum256(cubin)
	rep := &ContractReport{
		SchemaVersion: ContractSchemaVersion,
		CubinSHA256:   hex.EncodeToString(sum[:]),
		SizeBytes:     int64(len(cubin)),
		Complete:      true,
	}
	if t, err := sass.ReadTarget(bytes.NewReader(cubin)); err == nil && t.SM != 0 {
		rep.Target = t.String()
	}
	if reach != nil {
		allSyms := make([]string, len(ks))
		for i, k := range ks {
			allSyms[i] = k.Name
		}
		reach.ObserveModule(rep.CubinSHA256, allSyms)
		rep.ReachSummary = &cudacallgraph.ReachSummary{}
	}

	allVerified := true
	var missing []string
	for _, k := range selected {
		fn := dis.Function(k.Name)
		if fn == nil {
			return nil, nil, fmt.Errorf("SASS listing has no function %q", k.Name)
		}
		verified, err := verifyContractEncodings(ef.Section(".text."+k.Name), fn, sm)
		if err != nil {
			return nil, nil, fmt.Errorf("SASS listing does not match %s: %w", filepath.Base(cubinFile), err)
		}
		allVerified = allVerified && verified

		c, err := im.Contract(fn, k.Name)
		if err != nil {
			return nil, nil, err
		}

		kc := KernelContract{
			Kernel:      k.Name,
			Registers:   c.Registers,
			SharedBytes: c.SharedBytes,
			LocalOps:    c.LocalOps,
			MaxGPR:      c.MaxGPR,
			ParamBank:   c.Layout.Base,
			ParamBytes:  k.ParamBytes,
			Complete:    c.Complete(),
			Clauses:     make(map[string]string, len(sass.Clauses)),
		}
		if c.Target.SM != 0 {
			kc.Target = c.Target.String()
		}
		for _, cl := range sass.Clauses {
			_, why := c.Derived(cl)
			kc.Clauses[cl.String()] = why
		}

		gated := true
		if reach != nil {
			rctx := reach.Lookup(rep.CubinSHA256, k.Name)
			kc.Reachability = &rctx
			kc.Launch = contractLaunchFromContext(rctx)
			switch rctx.Status {
			case cudacallgraph.ReachActive:
				rep.ReachSummary.ActiveKernels++
				if !kc.Complete {
					rep.ReachSummary.ActiveFindings++
				}
			case cudacallgraph.ReachLinkedOnly:
				rep.ReachSummary.LinkedOnlyKernels++
				if !kc.Complete {
					rep.ReachSummary.LinkedOnlyFindings++
				}
			case cudacallgraph.ReachUnknown:
				rep.ReachSummary.UnknownKernels++
				if !kc.Complete {
					rep.ReachSummary.UnknownFindings++
				}
			}
			if activeOnly && rctx.Status == cudacallgraph.ReachLinkedOnly {
				gated = false
			}
		}
		if !gated {
			continue
		}

		for _, req := range reqClauses {
			if why := kc.Clauses[req]; why != "" {
				missing = append(missing, fmt.Sprintf("%s.%s (%s)", k.Name, req, why))
			}
		}
		if !kc.Complete {
			rep.Complete = false
		}
		if c.Effects != nil {
			for _, p := range c.Effects.Params {
				lp, _ := c.Layout.Param(p.Offset)
				kc.Params = append(kc.Params, ContractParam{
					Ordinal:       lp.Ordinal,
					Offset:        p.Offset,
					Size:          lp.Size,
					Access:        contractRW(p.Read, p.Write),
					RequiredAlign: p.Required(),
					Widest:        p.Align,
					Checked:       p.Checked,
					Extent:        p.Extent,
				})
			}
		}
		for _, w := range c.Waits {
			kc.Waits = append(kc.Waits, ContractWait{
				Address: w.Address,
				Class:   w.Class.String(),
				Reason:  w.Reason,
				Loads:   w.Loads,
				Timers:  w.Timers,
				Causes:  w.Causes,
			})
		}
		rep.Kernels = append(rep.Kernels, kc)
	}
	rep.EncodingsVerified = allVerified
	return rep, missing, nil
}

func contractLaunchFromContext(kc cudacallgraph.KernelContext) *ContractLaunch {
	var out ContractLaunch
	hasAny := false
	if kc.Block[0].Known && kc.Block[1].Known && kc.Block[2].Known {
		b := [3]int{int(kc.Block[0].Value), int(kc.Block[1].Value), int(kc.Block[2].Value)}
		out.Block = &b
		hasAny = true
	}
	if kc.DynSmemMin.Known {
		v := kc.DynSmemMin.Value
		out.DynSmemMin = &v
		hasAny = true
	}
	if kc.DynSmemMax.Known {
		v := kc.DynSmemMax.Value
		out.DynSmemMax = &v
		hasAny = true
	}
	if !hasAny {
		return nil
	}
	return &out
}

func loadContractDisassembly(cubinFile, sassFile string, cubin []byte) (*sass.Disassembly, error) {
	p := sassFile
	if p == "" {
		base := cubinFile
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
		sidecar := base + ".sass"
		if _, err := os.Stat(sidecar); err == nil {
			p = sidecar
		}
	}
	if p != "" {
		raw, err := readFile(p, lineinfo.MaxSASSBytes)
		if err != nil {
			return nil, err
		}
		dis, err := sass.ParseString(string(raw))
		if err != nil {
			return nil, fmt.Errorf("parse %s: %w", filepath.Base(p), err)
		}
		return dis, nil
	}
	dis, err := sass.DecodeCUBIN(cubin)
	if errors.Is(err, cuda.ErrUnsupported) {
		dis, err = (sass.NvdisasmSource{}).DisassembleCUBIN(cubin)
	}
	if err != nil {
		return nil, fmt.Errorf("disassemble %s: %w (or supply -sass)", filepath.Base(cubinFile), err)
	}
	return dis, nil
}

func readCubinBounded(name string, limit int64) ([]byte, error) {
	fileLimit := limit
	if strings.HasSuffix(strings.ToLower(name), ".hex") {
		fileLimit = min(limit*2+1024, lineinfo.DefaultMaxInputBytes*2+1024)
	}
	data, err := readFile(name, fileLimit)
	if err != nil {
		return nil, err
	}
	if strings.HasSuffix(strings.ToLower(name), ".hex") {
		raw, err := hex.DecodeString(strings.Join(strings.Fields(string(data)), ""))
		if err != nil {
			return nil, fmt.Errorf("decode %s: %w", filepath.Base(name), err)
		}
		if int64(len(raw)) > limit {
			return nil, fmt.Errorf("%w: %s is over %d bytes", lineinfo.ErrInputTooLarge, name, limit)
		}
		return raw, nil
	}
	if !bytes.HasPrefix(data, []byte("\x7fELF")) && !elfinspect.IsFatbin(data) {
		clean := strings.Join(strings.Fields(string(data)), "")
		if len(clean) >= 8 && len(clean)%2 == 0 {
			if raw, err := hex.DecodeString(clean); err == nil && (bytes.HasPrefix(raw, []byte("\x7fELF")) || elfinspect.IsFatbin(raw)) {
				if int64(len(raw)) > limit {
					return nil, fmt.Errorf("%w: %s is over %d bytes", lineinfo.ErrInputTooLarge, name, limit)
				}
				return raw, nil
			}
		}
	}
	return data, nil
}

func selectContractCubin(data []byte, archFilter, baseName string) ([]byte, error) {
	var want sass.Target
	if archFilter != "" {
		norm := strings.ToLower(strings.TrimSpace(archFilter))
		if _, err := strconv.Atoi(norm); err == nil {
			norm = "sm_" + norm
		}
		var err error
		want, err = sass.ParseTarget(norm)
		if err != nil {
			return nil, fmt.Errorf("invalid -arch %q: %w", archFilter, err)
		}
	}
	if !elfinspect.IsFatbin(data) {
		if want.SM != 0 {
			got := contractTargetLabel(data, 0, false)
			if !contractTargetMatches(got, want) {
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
		targets[i] = contractTargetLabel(e.Data, e.Arch, e.ArchSpecific)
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
		if t, err := sass.ParseTarget(lbl); err == nil && t.SM == want.SM {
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

func contractTargetLabel(cubin []byte, fallbackSM int, archSpecific bool) string {
	if t, err := sass.ReadTarget(bytes.NewReader(cubin)); err == nil && t.SM != 0 {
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

func contractTargetMatches(label string, want sass.Target) bool {
	if label == want.String() {
		return true
	}
	if want.Suffix == "" {
		if got, err := sass.ParseTarget(label); err == nil && got.SM == want.SM {
			return true
		}
	}
	return false
}

type sectionData interface{ Data() ([]byte, error) }

func verifyContractEncodings(sec sectionData, fn *sass.Function, sm int) (bool, error) {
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

func contractRW(r, w bool) string {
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
