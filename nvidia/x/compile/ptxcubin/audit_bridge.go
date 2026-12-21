package ptxcubin

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/cubincheck"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/host/shape"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// Origin labels identifying the compiler that produced a final CUBIN.
const (
	OriginNVRTC    = "nvrtc"
	OriginTileIRAS = "tileiras"
	OriginPTXCubin = "ptxcubin"
)

// Per-check outcome statuses recorded in [CheckOutcome] and [FinalCUBINReceipt].
const (
	OutcomePass        = "PASS"
	OutcomeFail        = "FAIL"
	OutcomeUnsupported = "UNSUPPORTED"
	OutcomeUnavailable = "UNAVAILABLE"
)

// Decoder backend labels recorded in [FinalCUBINReceipt.DecoderBackend].
const (
	BackendNativeSASS  = "native-sass"
	BackendUnavailable = "unavailable"
)

var (
	cubincheckNames = []string{
		"target",
		"abi",
		"static-headroom",
		"decode",
		"resources",
		"asyncwait",
		"smembounds",
		"barrier",
	}

	customSASSCheckNames = []string{
		"noncoherent-host-load",
		"ldgsts-predication",
		"determinism",
		"unused-ctaid-dim",
	}

	launchContractCheckNames = []string{
		"reqntid",
		"param-offsets",
	}
)

// DefaultFinalCUBINChecks returns the ordered default check inventory run by
// [AuditFinalCUBIN] when [FinalCUBINRequest.Checks] is empty.
func DefaultFinalCUBINChecks() []string {
	out := make([]string, 0, len(cubincheckNames)+len(customSASSCheckNames)+len(launchContractCheckNames))
	out = append(out, cubincheckNames...)
	out = append(out, customSASSCheckNames...)
	out = append(out, launchContractCheckNames...)
	return out
}

// EntryLaunchSpec binds one CUBIN entry symbol to its host launch contract.
type EntryLaunchSpec struct {
	Symbol         string    `json:"symbol"`
	Grid           [3]uint32 `json:"grid"`
	Block          [3]uint32 `json:"block"`
	DynSmemBytes   uint32    `json:"dyn_smem_bytes,omitempty"`
	ParamSizes     []uint32  `json:"param_sizes,omitempty"`
	ParamOffsets   []uint32  `json:"param_offsets,omitempty"`
	RequireReqNTID bool      `json:"require_reqntid,omitempty"`
	Origin         string    `json:"origin,omitempty"` // "nvrtc" | "tileiras" | "ptxcubin"
}

// FinalCUBINRequest configures [AuditFinalCUBIN].
type FinalCUBINRequest struct {
	Entries         []EntryLaunchSpec `json:"entries"`
	RequestedTarget string            `json:"requested_target"`
	CompilerTarget  string            `json:"compiler_target,omitempty"`
	ExpectedSHA256  string            `json:"expected_sha256,omitempty"`
	CompilerFlags   []string          `json:"compiler_flags,omitempty"`
	AllowDataOnly   bool              `json:"allow_data_only,omitempty"`
	Checks          []string          `json:"checks,omitempty"`
}

// CheckOutcome records the aggregate result of one requested check.
type CheckOutcome struct {
	Name        string `json:"name"`
	Status      string `json:"status"` // PASS, FAIL, UNSUPPORTED, UNAVAILABLE
	Requested   int    `json:"requested"`
	Checked     int    `json:"checked"`
	Failed      int    `json:"failed"`
	Unavailable int    `json:"unavailable"`
	Unsupported int    `json:"unsupported"`
	Detail      string `json:"detail,omitempty"`
}

// UnsupportedCheck records a check that cannot be established by final-CUBIN
// SASS auditing (such as opaque vendor cuBLASLt calls, Metal paths, or PTX-only
// analyses without PTX input). Unsupported checks are never promoted to PASS.
type UnsupportedCheck struct {
	Name   string `json:"name"`
	Scope  string `json:"scope,omitempty"`
	Reason string `json:"reason"`
}

// EntryAuditReceipt records the ELF and launch facts verified for one entry.
type EntryAuditReceipt struct {
	Symbol           string    `json:"symbol"`
	Origin           string    `json:"origin,omitempty"`
	Grid             [3]uint32 `json:"grid"`
	Block            [3]uint32 `json:"block"`
	DynSmemBytes     uint32    `json:"dyn_smem_bytes,omitempty"`
	ParamSizes       []uint32  `json:"param_sizes,omitempty"`
	ParamOffsets     []uint32  `json:"param_offsets,omitempty"`
	ELFParamSizes    []uint32  `json:"elf_param_sizes,omitempty"`
	ELFParamOffsets  []uint32  `json:"elf_param_offsets,omitempty"`
	ReqNTID          [3]uint32 `json:"reqntid"`
	RecommendedBlock [3]uint32 `json:"recommended_block"`
	Registers        int       `json:"registers"`
	StaticSmemBytes  int       `json:"static_smem_bytes"`
	Instructions     int       `json:"instructions"`
	Found            bool      `json:"found"`
}

// FinalCUBINReceipt is the JSON-marshalable audit receipt returned by
// [AuditFinalCUBIN].
type FinalCUBINReceipt struct {
	OK                bool                `json:"ok"`
	Verdict           string              `json:"verdict"` // PASS or FAIL
	CubinSHA256       string              `json:"cubin_sha256"`
	DigestVerified    bool                `json:"digest_verified"` // matched an independently supplied SHA-256
	CubinBytes        int                 `json:"cubin_bytes"`
	RequestedTarget   string              `json:"requested_target"`
	CompilerTarget    string              `json:"compiler_target"`
	BinaryTarget      string              `json:"binary_target"`
	CompilerFlags     []string            `json:"compiler_flags,omitempty"`
	ISATableDigest    string              `json:"isa_table_digest,omitempty"`
	DecoderBackend    string              `json:"decoder_backend"`
	RequestedChecks   []string            `json:"requested_checks"`
	RequestedCount    int                 `json:"requested_count"`
	CheckedCount      int                 `json:"checked_count"`
	FailedCount       int                 `json:"failed_count"`
	UnavailableCount  int                 `json:"unavailable_count"`
	UnsupportedCount  int                 `json:"unsupported_count"`
	Entries           []EntryAuditReceipt `json:"entries"`
	Outcomes          []CheckOutcome      `json:"outcomes"`
	UnsupportedChecks []UnsupportedCheck  `json:"unsupported_checks,omitempty"`
	Diagnostics       []string            `json:"diagnostics,omitempty"`
}

// AuditFinalCUBIN performs a fail-closed host-only audit of the exact immutable
// cubin bytes to be passed to cuda.LoadModule.
//
// It computes the SHA-256 digest and verifies it if ExpectedSHA256 is set.
// DigestVerified reports whether a supplied digest matched.
// The audit checks the ELF target, symbol table, ReqNTID/ConfigFor
// launch contract, host/cubincheck.Check coverage (requiring err == nil,
// len(Entries) > 0, requested == checked, failed == 0, unavailable == 0), and
// native isa/sass audits. Any missing ISA table, target/suffix mismatch,
// mutated bytes, missing symbol, ABI mismatch, ReqNTID mismatch, insufficient
// launch facts, or unsupported requested check fails closed with OK == false
// and a non-nil error.
func AuditFinalCUBIN(cubin []byte, req FinalCUBINRequest) (*FinalCUBINReceipt, error) {
	checks, dupErr := resolveRequestedChecks(req.Checks)
	receipt := &FinalCUBINReceipt{
		Verdict:         OutcomeFail,
		RequestedTarget: strings.TrimSpace(req.RequestedTarget),
		CompilerTarget:  strings.TrimSpace(req.CompilerTarget),
		CompilerFlags:   slices.Clone(req.CompilerFlags),
		DecoderBackend:  BackendUnavailable,
		RequestedChecks: checks,
	}
	if dupErr != nil {
		receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("<module>:0x0: checks: %s", dupErr))
		return receipt, dupErr
	}
	if len(cubin) == 0 {
		err := errors.New("ptxcubin: empty cubin")
		receipt.Diagnostics = append(receipt.Diagnostics, "<module>:0x0: cubin: empty cubin")
		return receipt, err
	}

	sum := sha256.Sum256(cubin)
	receipt.CubinSHA256 = fmt.Sprintf("%x", sum)
	receipt.CubinBytes = len(cubin)
	if want := strings.TrimSpace(req.ExpectedSHA256); req.ExpectedSHA256 != "" && !strings.EqualFold(receipt.CubinSHA256, want) {
		err := fmt.Errorf("ptxcubin: cubin sha256 mismatch: got %s, want %s", receipt.CubinSHA256, want)
		receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("<module>:0x0: digest: %s", err))
		return receipt, err
	}

	receipt.DigestVerified = req.ExpectedSHA256 != ""

	if len(req.Entries) == 0 {
		err := errors.New("ptxcubin: audit requires at least one entry launch spec")
		receipt.Diagnostics = append(receipt.Diagnostics, "<module>:0x0: launch: no entry launch specs")
		return receipt, err
	}

	seenSyms := make(map[string]bool, len(req.Entries))
	allTileIR := true
	for i, e := range req.Entries {
		sym := strings.TrimSpace(e.Symbol)
		if sym == "" {
			err := fmt.Errorf("ptxcubin: entry #%d has empty symbol", i)
			receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("<entry#%d>:0x0: launch: empty symbol", i))
			return receipt, err
		}
		if seenSyms[sym] {
			err := fmt.Errorf("ptxcubin: duplicate entry symbol %q", sym)
			receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("%s:0x0: launch: duplicate entry symbol", sym))
			return receipt, err
		}
		seenSyms[sym] = true
		if e.Grid[0] == 0 || e.Grid[1] == 0 || e.Grid[2] == 0 {
			err := fmt.Errorf("ptxcubin: entry %s has zero grid extent %v", sym, e.Grid)
			receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("%s:0x0: launch: zero grid extent %v", sym, e.Grid))
			return receipt, err
		}
		if !e.RequireReqNTID && (e.Block[0] == 0 || e.Block[1] == 0 || e.Block[2] == 0) {
			err := fmt.Errorf("ptxcubin: entry %s has zero block extent %v without RequireReqNTID", sym, e.Block)
			receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("%s:0x0: launch: zero block extent %v", sym, e.Block))
			return receipt, err
		}
		if len(e.ParamOffsets) > 0 && len(e.ParamOffsets) != len(e.ParamSizes) {
			err := fmt.Errorf("ptxcubin: entry %s has %d param offsets for %d param sizes", sym, len(e.ParamOffsets), len(e.ParamSizes))
			receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("%s:0x0: param-offsets: length mismatch (%d offsets vs %d sizes)", sym, len(e.ParamOffsets), len(e.ParamSizes)))
			return receipt, err
		}
		origin := strings.ToLower(strings.TrimSpace(e.Origin))
		switch origin {
		case "", OriginNVRTC, OriginPTXCubin:
			allTileIR = false
		case OriginTileIRAS:
		default:
			err := fmt.Errorf("ptxcubin: entry %s has unsupported origin %q", sym, e.Origin)
			receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("%s:0x0: launch: unsupported origin %q", sym, e.Origin))
			return receipt, err
		}
	}

	tool := ""
	if allTileIR {
		tool = TileIRAS
	}
	if receipt.RequestedTarget == "" {
		err := errors.New("ptxcubin: requested target is required")
		receipt.Diagnostics = append(receipt.Diagnostics, "<module>:0x0: target: requested target is required")
		return receipt, err
	}
	reqTarget, err := sass.ParseTarget(receipt.RequestedTarget)
	if err != nil {
		receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("<module>:0x0: target: %s", err))
		return receipt, fmt.Errorf("ptxcubin: %w", err)
	}
	if receipt.CompilerTarget == "" {
		ct, err := NormalizeTarget(receipt.RequestedTarget, tool)
		if err != nil {
			receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("<module>:0x0: target: %s", err))
			return receipt, err
		}
		receipt.CompilerTarget = ct
	}

	// Parse ELF metadata and target.
	ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("<module>:0x0: elf: %s", err))
		return receipt, fmt.Errorf("ptxcubin: open cubin: %w", err)
	}
	defer ef.Close()

	binTarget, targetErr := sass.ReadTarget(bytes.NewReader(cubin))
	if targetErr == nil {
		receipt.BinaryTarget = binTarget.String()
	} else if sm, archErr := elfinspect.Arch(bytes.NewReader(cubin)); archErr == nil {
		receipt.BinaryTarget = fmt.Sprintf("sm_%d", sm)
	}

	var errs []error
	if targetErr != nil {
		errs = append(errs, fmt.Errorf("ptxcubin: read cubin target: %w", targetErr))
		receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("<module>:0x0: target: %s", targetErr))
	} else if err := checkBridgeTargetMatch(reqTarget, binTarget, tool); err != nil {
		errs = append(errs, err)
		receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("<module>:0x0: target: %s", err))
	}

	kernels, err := elfinspect.Kernels(ef)
	if err != nil {
		errs = append(errs, fmt.Errorf("ptxcubin: inspect elf kernels: %w", err))
		receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("<module>:0x0: elf: %s", err))
	}
	byName := make(map[string]elfinspect.Kernel, len(kernels))
	for _, k := range kernels {
		byName[k.Name] = k
	}

	// Record entry facts and evaluate launch-contract checks (reqntid, param-offsets).
	nEntries := len(req.Entries)
	reqntidOutcome := CheckOutcome{Name: "reqntid", Requested: nEntries}
	paramOffOutcome := CheckOutcome{Name: "param-offsets", Requested: nEntries}
	var reqntidErrs, paramOffErrs []string

	receipt.Entries = make([]EntryAuditReceipt, nEntries)
	bindings := make([]cubincheck.Binding, nEntries)
	for i, e := range req.Entries {
		sym := strings.TrimSpace(e.Symbol)
		er := EntryAuditReceipt{
			Symbol:           sym,
			Origin:           strings.ToLower(strings.TrimSpace(e.Origin)),
			Grid:             e.Grid,
			Block:            e.Block,
			DynSmemBytes:     e.DynSmemBytes,
			ParamSizes:       slices.Clone(e.ParamSizes),
			ParamOffsets:     slices.Clone(e.ParamOffsets),
			RecommendedBlock: e.Block,
		}
		pSizes := make([]int, len(e.ParamSizes))
		for j, sz := range e.ParamSizes {
			pSizes[j] = int(sz)
		}
		bindings[i] = cubincheck.Binding{
			Symbol:        sym,
			ParamSizes:    pSizes,
			DynamicShared: e.DynSmemBytes > 0,
		}

		k, ok := byName[sym]
		if !ok {
			er.Found = false
			receipt.Entries[i] = er
			reqntidOutcome.Checked++
			reqntidOutcome.Failed++
			reqntidErrs = append(reqntidErrs, fmt.Sprintf("%s: symbol not found", sym))
			paramOffOutcome.Checked++
			paramOffOutcome.Failed++
			paramOffErrs = append(paramOffErrs, fmt.Sprintf("%s: symbol not found", sym))
			err := fmt.Errorf("ptxcubin: entry symbol %q not found in cubin", sym)
			errs = append(errs, err)
			receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("%s:0x0: symbol: not found in cubin", sym))
			continue
		}

		er.Found = true
		er.Registers = k.Registers
		er.StaticSmemBytes = k.SharedBytes
		if k.ReqNTID[0] > 0 && k.ReqNTID[1] > 0 && k.ReqNTID[2] > 0 {
			er.ReqNTID = [3]uint32{uint32(k.ReqNTID[0]), uint32(k.ReqNTID[1]), uint32(k.ReqNTID[2])}
			er.RecommendedBlock = er.ReqNTID
		}
		for _, p := range k.Params {
			er.ELFParamSizes = append(er.ELFParamSizes, uint32(p.Size))
			er.ELFParamOffsets = append(er.ELFParamOffsets, uint32(p.Offset))
		}
		receipt.Entries[i] = er

		// Check ReqNTID / cuda.ConfigFor launch contract.
		reqntidOutcome.Checked++
		if err := verifyEntryReqNTID(k, e); err != nil {
			reqntidOutcome.Failed++
			reqntidErrs = append(reqntidErrs, err.Error())
			errs = append(errs, err)
			receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("%s:0x0: reqntid: %s", sym, err))
		}

		// Check ParamOffsets when supplied.
		paramOffOutcome.Checked++
		if err := verifyEntryParamOffsets(k, e); err != nil {
			paramOffOutcome.Failed++
			paramOffErrs = append(paramOffErrs, err.Error())
			errs = append(errs, err)
			receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("%s:0x0: param-offsets: %s", sym, err))
		}
	}
	finalizeOutcome(&reqntidOutcome, strings.Join(reqntidErrs, "; "))
	finalizeOutcome(&paramOffOutcome, strings.Join(paramOffErrs, "; "))

	// Check native ISA table availability (never fall back silently to nvdisasm).
	tableTarget := receipt.BinaryTarget
	if tableTarget == "" {
		tableTarget = receipt.CompilerTarget
	}
	isaDigest, decoderBackend, isaErr := sass.ISATableDigest(tableTarget)
	receipt.ISATableDigest = isaDigest
	receipt.DecoderBackend = decoderBackend
	if isaErr != nil {
		errs = append(errs, fmt.Errorf("ptxcubin: native ISA table unavailable for %s: %w", tableTarget, isaErr))
		receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("<module>:0x0: isa-table: %s", isaErr))
	}

	// Run host/cubincheck.Check directly on the exact immutable bytes.
	cov, ccErr := cubincheck.Check(cubin, reqTarget.Major(), reqTarget.Minor(), bindings)
	if ccErr != nil {
		errs = append(errs, fmt.Errorf("ptxcubin: cubincheck: %w", ccErr))
		for _, line := range strings.Split(ccErr.Error(), "\n") {
			if line = strings.TrimSpace(line); line != "" {
				receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("<cubincheck>:0x0: cubincheck: %s", line))
			}
		}
	}

	// Run custom isa/sass checks when native ISA tables are available.
	customOutcomes := runCustomSASSChecks(cubin, req, receipt, isaErr, &errs)

	// Assemble outcomes in the exact requested check order, explicitly recording
	// any unsupported checks rather than skipping or promoting them.
	checkOutcomes := make(map[string]CheckOutcome, len(cubincheckNames)+len(customSASSCheckNames)+len(launchContractCheckNames))
	for _, name := range cubincheckNames {
		c := cov[name]
		o := CheckOutcome{
			Name:        name,
			Requested:   c.Requested,
			Checked:     c.Checked,
			Failed:      c.Failed,
			Unavailable: c.Unavailable,
		}
		if o.Requested == 0 {
			o.Requested = nEntries
			o.Unavailable = nEntries
		}
		// Enforce native ISA table availability for decode-dependent cubincheck rules.
		if isaErr != nil && isDecodeDependentCheck(name) && o.Unavailable == 0 {
			o.Checked = 0
			o.Unavailable = o.Requested
			o.Detail = isaErr.Error()
		}
		if o.Failed > 0 || o.Unavailable > 0 || o.Checked != o.Requested {
			if o.Detail == "" && ccErr != nil {
				o.Detail = ccErr.Error()
			}
			if ccErr == nil {
				errs = append(errs, fmt.Errorf("ptxcubin: cubincheck %s incomplete: requested=%d checked=%d failed=%d unavailable=%d",
					name, o.Requested, o.Checked, o.Failed, o.Unavailable))
			}
		}
		finalizeOutcome(&o, o.Detail)
		checkOutcomes[name] = o
	}
	for k, v := range customOutcomes {
		checkOutcomes[k] = v
	}
	checkOutcomes["reqntid"] = reqntidOutcome
	checkOutcomes["param-offsets"] = paramOffOutcome

	for _, name := range checks {
		if o, ok := checkOutcomes[name]; ok {
			receipt.Outcomes = append(receipt.Outcomes, o)
			continue
		}
		u := classifyUnsupportedCheck(name)
		receipt.UnsupportedChecks = append(receipt.UnsupportedChecks, u)
		o := CheckOutcome{
			Name:        name,
			Status:      OutcomeUnsupported,
			Requested:   nEntries,
			Unsupported: nEntries,
			Detail:      u.Reason,
		}
		receipt.Outcomes = append(receipt.Outcomes, o)
		errs = append(errs, fmt.Errorf("ptxcubin: unsupported check %q (%s): %s", u.Name, u.Scope, u.Reason))
		receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("<module>:0x0: unsupported-check: %s: %s", u.Name, u.Reason))
	}

	for _, o := range receipt.Outcomes {
		receipt.RequestedCount += o.Requested
		receipt.CheckedCount += o.Checked
		receipt.FailedCount += o.Failed
		receipt.UnavailableCount += o.Unavailable
		receipt.UnsupportedCount += o.Unsupported
	}

	receipt.OK = len(errs) == 0 &&
		nEntries > 0 &&
		receipt.RequestedCount > 0 &&
		receipt.RequestedCount == receipt.CheckedCount &&
		receipt.FailedCount == 0 &&
		receipt.UnavailableCount == 0 &&
		receipt.UnsupportedCount == 0 &&
		len(receipt.Diagnostics) == 0

	if receipt.OK {
		receipt.Verdict = OutcomePass
		return receipt, nil
	}
	receipt.Verdict = OutcomeFail
	if len(errs) == 0 {
		errs = append(errs, fmt.Errorf("ptxcubin: audit failed closed: requested=%d checked=%d failed=%d unavailable=%d unsupported=%d",
			receipt.RequestedCount, receipt.CheckedCount, receipt.FailedCount, receipt.UnavailableCount, receipt.UnsupportedCount))
	}
	return receipt, errors.Join(errs...)
}

func resolveRequestedChecks(in []string) ([]string, error) {
	if len(in) == 0 {
		return DefaultFinalCUBINChecks(), nil
	}
	seen := make(map[string]bool, len(in))
	out := make([]string, 0, len(in))
	for _, raw := range in {
		name := strings.ToLower(strings.TrimSpace(raw))
		if name == "" {
			return nil, errors.New("ptxcubin: empty check name in request")
		}
		if seen[name] {
			return nil, fmt.Errorf("ptxcubin: duplicate check name %q", name)
		}
		seen[name] = true
		out = append(out, name)
	}
	return out, nil
}

func checkBridgeTargetMatch(reqT, binT sass.Target, tool string) error {
	if reqT.SM != binT.SM {
		return fmt.Errorf("ptxcubin: wrong target: binary is %s, requested %s", binT, reqT)
	}
	if strings.EqualFold(strings.TrimSpace(tool), TileIRAS) {
		return nil
	}
	if reqT.Suffix != "" && reqT.Suffix != binT.Suffix {
		return fmt.Errorf("ptxcubin: wrong target suffix: binary is %s, requested %s", binT, reqT)
	}
	return nil
}

func verifyEntryReqNTID(k elfinspect.Kernel, e EntryLaunchSpec) error {
	hasReqNTID := k.ReqNTID[0] > 0 && k.ReqNTID[1] > 0 && k.ReqNTID[2] > 0
	if e.RequireReqNTID {
		if _, err := cuda.ConfigFor(k, shape.Grid3D{X: e.Grid[0], Y: e.Grid[1], Z: e.Grid[2]}); err != nil {
			return fmt.Errorf("ptxcubin: %w", err)
		}
	}
	if hasReqNTID && e.Block != ([3]uint32{}) {
		want := [3]uint32{uint32(k.ReqNTID[0]), uint32(k.ReqNTID[1]), uint32(k.ReqNTID[2])}
		if e.Block != want {
			return fmt.Errorf("ptxcubin: entry %s block %v disagrees with ELF ReqNTID %v", k.Name, e.Block, want)
		}
	}
	return nil
}

func verifyEntryParamOffsets(k elfinspect.Kernel, e EntryLaunchSpec) error {
	if len(e.ParamOffsets) == 0 {
		return nil
	}
	if len(e.ParamOffsets) != len(k.Params) {
		return fmt.Errorf("ptxcubin: entry %s host passes %d param offsets, cubin has %d", k.Name, len(e.ParamOffsets), len(k.Params))
	}
	for i, want := range e.ParamOffsets {
		p := k.Params[i]
		if uint32(p.Offset) != want {
			return fmt.Errorf("ptxcubin: entry %s param #%d offset %#x != cubin EIATTR_KPARAM_INFO offset %#x", k.Name, i, want, p.Offset)
		}
	}
	return nil
}

func isDecodeDependentCheck(name string) bool {
	switch name {
	case "decode", "resources", "asyncwait", "smembounds", "barrier":
		return true
	default:
		return false
	}
}

func runCustomSASSChecks(cubin []byte, req FinalCUBINRequest, receipt *FinalCUBINReceipt, isaErr error, errs *[]error) map[string]CheckOutcome {
	n := len(req.Entries)
	out := make(map[string]CheckOutcome, len(customSASSCheckNames))
	for _, name := range customSASSCheckNames {
		out[name] = CheckOutcome{Name: name, Requested: n, Unavailable: n}
	}
	if isaErr != nil {
		for _, name := range customSASSCheckNames {
			o := out[name]
			finalizeOutcome(&o, isaErr.Error())
			out[name] = o
		}
		return out
	}

	details := make(map[string][]string, len(customSASSCheckNames))
	mark := func(name string, available, failed bool, detail string) {
		o := out[name]
		if available {
			o.Checked++
			o.Unavailable--
			if failed {
				o.Failed++
			}
		}
		out[name] = o
		if detail != "" {
			details[name] = append(details[name], detail)
		}
	}

	for i, e := range req.Entries {
		sym := strings.TrimSpace(e.Symbol)
		if !receipt.Entries[i].Found {
			for _, name := range customSASSCheckNames {
				mark(name, false, false, fmt.Sprintf("%s: symbol not found", sym))
			}
			continue
		}
		dis, err := sass.DecodeCUBINFunction(cubin, sym)
		if err != nil {
			*errs = append(*errs, fmt.Errorf("ptxcubin: native decode %s: %w", sym, err))
			receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("%s:0x0: decode: %s", sym, err))
			for _, name := range customSASSCheckNames {
				mark(name, false, false, err.Error())
			}
			continue
		}
		fn := dis.Function(sym)
		if fn == nil || (len(fn.Instructions) == 0 && !req.AllowDataOnly) {
			err := fmt.Errorf("ptxcubin: native decode %s returned no instructions", sym)
			*errs = append(*errs, err)
			receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("%s:0x0: decode: no instructions", sym))
			for _, name := range customSASSCheckNames {
				mark(name, false, false, err.Error())
			}
			continue
		}
		receipt.Entries[i].Instructions = len(fn.Instructions)

		unknownCount := 0
		for _, inst := range fn.Instructions {
			op := strings.ToUpper(strings.TrimSpace(inst.Opcode))
			if op == "" || strings.HasPrefix(op, "UNKNOWN") {
				unknownCount++
				receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("%s:%#04x: decode: unknown opcode %q", sym, inst.Address, inst.Opcode))
			}
		}
		if unknownCount > 0 {
			err := fmt.Errorf("ptxcubin: entry %s has %d undecoded/unknown SASS instructions", sym, unknownCount)
			*errs = append(*errs, err)
			for _, name := range customSASSCheckNames {
				mark(name, false, false, err.Error())
			}
			continue
		}

		// 1. AuditNonCoherentHostLoad
		nc := sass.AuditNonCoherentHostLoad(fn)
		for _, f := range nc.Findings {
			receipt.Diagnostics = append(receipt.Diagnostics, f.String())
		}
		if !nc.Pass {
			*errs = append(*errs, fmt.Errorf("ptxcubin: %s: noncoherent-host-load: %d findings", sym, len(nc.Findings)))
		}
		mark("noncoherent-host-load", true, !nc.Pass, firstFindingDetail(len(nc.Findings), "noncoherent-host-load"))

		// 2. AuditLDGSTSPredication
		lp := sass.AuditLDGSTSPredication(fn)
		for _, f := range lp.Findings {
			receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("%s:%#04x: ldgstspred: %s: %s", fn.Name, f.PC, f.Opcode, f.Detail))
		}
		if !lp.Pass {
			*errs = append(*errs, fmt.Errorf("ptxcubin: %s: ldgsts-predication: %d findings", sym, len(lp.Findings)))
		}
		mark("ldgsts-predication", true, !lp.Pass, firstFindingDetail(len(lp.Findings), "ldgsts-predication"))

		// 3. AuditDeterminism
		det := sass.AuditDeterminism(fn)
		for _, f := range det.Findings {
			receipt.Diagnostics = append(receipt.Diagnostics, fmt.Sprintf("%s:%#04x: %s: %s: %s", fn.Name, f.PC, f.Kind, f.Opcode, f.Detail))
		}
		if !det.Pass {
			*errs = append(*errs, fmt.Errorf("ptxcubin: %s: determinism: %d findings", sym, len(det.Findings)))
		}
		mark("determinism", true, !det.Pass, firstFindingDetail(len(det.Findings), "determinism"))

		// 4. AuditUnusedCTAIDDim
		if e.Grid[1] > 1 || e.Grid[2] > 1 {
			uc := sass.AuditUnusedCTAIDDim(fn, e.Grid)
			for _, f := range uc.Findings {
				receipt.Diagnostics = append(receipt.Diagnostics, f.String())
			}
			if !uc.Pass {
				*errs = append(*errs, fmt.Errorf("ptxcubin: %s: unused-ctaid-dim: %d findings", sym, len(uc.Findings)))
			}
			mark("unused-ctaid-dim", true, !uc.Pass, firstFindingDetail(len(uc.Findings), "unused-ctaid-dim"))
		} else {
			mark("unused-ctaid-dim", true, false, "")
		}
	}

	for _, name := range customSASSCheckNames {
		o := out[name]
		finalizeOutcome(&o, strings.Join(details[name], "; "))
		out[name] = o
	}
	return out
}

func firstFindingDetail(n int, rule string) string {
	if n == 0 {
		return ""
	}
	return fmt.Sprintf("%s: %d findings", rule, n)
}

func finalizeOutcome(o *CheckOutcome, detail string) {
	if o.Detail == "" {
		o.Detail = detail
	}
	switch {
	case o.Unsupported > 0:
		o.Status = OutcomeUnsupported
	case o.Failed > 0:
		o.Status = OutcomeFail
	case o.Unavailable > 0 || o.Checked != o.Requested || o.Requested == 0:
		o.Status = OutcomeUnavailable
	default:
		o.Status = OutcomePass
	}
}

func classifyUnsupportedCheck(name string) UnsupportedCheck {
	switch {
	case strings.HasPrefix(name, "ptx"):
		return UnsupportedCheck{
			Name:   name,
			Scope:  "ptx",
			Reason: "PTX-only check requires PTX source; final CUBIN audit inspects compiled SASS only",
		}
	case strings.Contains(name, "cublas") || strings.HasPrefix(name, "vendor") || strings.HasPrefix(name, "opaque"):
		return UnsupportedCheck{
			Name:   name,
			Scope:  "cublaslt",
			Reason: "opaque vendor library call has no inspectable final CUBIN for host SASS audit",
		}
	case strings.HasPrefix(name, "metal") || strings.HasPrefix(name, "air"):
		return UnsupportedCheck{
			Name:   name,
			Scope:  "metal",
			Reason: "non-CUBIN Metal/AIR path cannot be qualified by CUDA SASS/CUBIN audit",
		}
	default:
		return UnsupportedCheck{
			Name:   name,
			Scope:  "cubin",
			Reason: "unsupported check name for final CUBIN audit",
		}
	}
}
