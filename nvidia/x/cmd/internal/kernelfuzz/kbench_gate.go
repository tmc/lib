package kernelfuzz

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"slices"
	"strings"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/ir/lean"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// GateRequest describes the evidence available for a host-only kernel check.
// Supply Module, Contract and Launch together. Cubin checks require Threads
// per CTA (or derive it from Launch) and a minimum CTA count per SM.
// PTX receives a CLC protocol precheck. ExpectCLC requires CLC lowering
// when Cubin is supplied. DeviceSMCount can state the launch device's count
// explicitly when TargetArch does not resolve to a single product.
type GateRequest struct {
	KernelName, TargetArch string
	Module                 *tileir.Module
	Contract               *contract.LaunchContract
	Launch                 *contract.HostLaunch
	Cubin                  []byte
	NVRTCBaseline          *NVRTCBaselineEvidence
	nvrtcRecipeCandidate   bool
	PTX                    []byte
	ExpectCLC              bool
	DeviceSMCount          int
	Threads, CTAsPerSM     int
	RequireLean            bool
	CheatCorpus            *CheatCorpus
	HostChecks             []CheatCase

	// BaselineSASS and CandidateSASS opt into an entry-local spill diff.
	// WaiveAddedSpills waives only the diff policy.
	BaselineSASS, CandidateSASS []byte
	WaiveAddedSpills            bool
}

// GateReceipt records the result of the supplied host checks. A pass covers
// only the supplied evidence, as recorded by Checks.
type GateReceipt struct {
	Pass               bool                       `json:"pass"`
	KernelName         string                     `json:"kernel_name"`
	TargetArch         string                     `json:"target_arch"`
	Checks             []string                   `json:"checks"`
	IRSHA256           string                     `json:"ir_sha256,omitempty"`
	PTXSHA256          string                     `json:"ptx_sha256,omitempty"`
	CubinSHA256        string                     `json:"cubin_sha256,omitempty"`
	NVRTCReceiptSHA256 string                     `json:"nvrtc_receipt_sha256,omitempty"`
	NVDisasmSHA256     string                     `json:"nvdisasm_sha256,omitempty"`
	ContractDigest     string                     `json:"contract_digest,omitempty"`
	AssumptionIDs      []string                   `json:"assumption_ids,omitempty"`
	SpillDelta         *GateSpillDelta            `json:"spill_delta,omitempty"`
	ProofCertificate   *contract.ProofCertificate `json:"proof_certificate,omitempty"`
	RejectDetails      []string                   `json:"reject_details,omitempty"`
	RejectReasons      []string                   `json:"reject_reasons"`
}

// GateSpillDelta counts local-memory instructions changed in the named entry.
type GateSpillDelta struct {
	BaselineSHA256  string `json:"baseline_sha256"`
	CandidateSHA256 string `json:"candidate_sha256"`
	AddedSpills     int    `json:"added_spills"`
	RemovedSpills   int    `json:"removed_spills"`
	AddedSTL        int    `json:"added_stl"`
	AddedLDL        int    `json:"added_ldl"`
	Waived          bool   `json:"waived"`
}

// MarshalJSON omits the certificate's wall-clock timestamp from the
// deterministic receipt. The in-memory certificate retains its timestamp.
func (r GateReceipt) MarshalJSON() ([]byte, error) {
	type receipt GateReceipt
	type proof struct {
		*contract.ProofCertificate
		VerifiedAt struct{} `json:"verified_at,omitempty,omitzero"`
	}
	var p *proof
	if r.ProofCertificate != nil {
		p = &proof{ProofCertificate: r.ProofCertificate}
	}
	return json.Marshal(struct {
		receipt
		Proof *proof `json:"proof_certificate,omitempty"`
	}{receipt(r), p})
}

// RunHostGate runs structural, cubin and oracle checks without launching GPU
// work. A rejection is a receipt with Pass false. Cancellation returns an error.
func RunHostGate(ctx context.Context, req GateRequest) (*GateReceipt, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	r := &GateReceipt{KernelName: req.KernelName, TargetArch: req.TargetArch, Checks: []string{}, RejectReasons: []string{}}
	reject := func(reason string) { r.RejectReasons = append(r.RejectReasons, reason) }
	if req.KernelName == "" {
		reject("missing_kernel_name")
	}
	if req.TargetArch != string(sass.SM121a) && req.TargetArch != string(sass.SM103a) {
		reject("unsupported_target_arch")
	}
	if req.Module != nil || req.Contract != nil || req.Launch != nil || req.RequireLean {
		r.Checks = append(r.Checks, "launch_contract")
		switch {
		case req.Module == nil || req.Contract == nil || req.Launch == nil:
			reject("incomplete_launch_evidence")
		case req.Contract.KernelName != req.KernelName || req.Contract.TargetArch != req.TargetArch:
			reject("contract_identity_mismatch")
		default:
			c := *req.Contract
			if err := contract.CheckHostLaunch(c, *req.Launch); err != nil {
				reject(gateClause(err, "host_launch"))
				r.RejectDetails = append(r.RejectDetails, err.Error())
				break
			}
			digest, err := c.CanonicalDigest()
			if err != nil {
				reject("invalid_contract_digest")
				break
			}
			r.ContractDigest = digest
			for _, a := range c.Assumptions {
				r.AssumptionIDs = append(r.AssumptionIDs, a.ID)
			}
			slices.Sort(r.AssumptionIDs)
			opts := lean.VerifyOptions{RequireLean: req.RequireLean, BindContract: true, Cubin: req.Cubin}
			ir := []byte(req.Module.String())
			artifact := ir
			if (len(c.Assumptions) != 0 || len(c.Obligations) != 0) && len(req.PTX) != 0 {
				opts.PTX = req.PTX
				artifact = req.PTX
			}
			cert, err := lean.Verify(ctx, req.Module, c, opts)
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			if err != nil {
				switch {
				case errors.Is(err, lean.ErrAxiomAudit):
					reject("lean_axiom_audit")
				default:
					reject(gateClause(err, "ir_verification"))
					if !strings.Contains(err.Error(), "verification failed:") {
						r.RejectDetails = append(r.RejectDetails, err.Error())
					}
				}
			} else if reason := checkGateCertificate(cert, c, ir, artifact, req.Cubin, req.RequireLean); reason != "" {
				reject(reason)
			} else {
				r.ProofCertificate = cert
				r.IRSHA256 = cert.IRSHA256
			}
		}
	}
	clc := req.ExpectCLC
	if req.PTX != nil || clc {
		r.Checks = append(r.Checks, "clc_contract")
		if req.PTX != nil {
			r.PTXSHA256 = contract.SHA256Hex(req.PTX)
			usesCLC, reasons := checkCLCPtx(req.PTX, req.KernelName, req.TargetArch)
			r.RejectReasons = append(r.RejectReasons, reasons...)
			if req.ExpectCLC && !usesCLC && len(reasons) == 0 {
				reject("clc_ptx_cancel_missing")
			}
			clc = clc || usesCLC
		}
		if clc && clcGridTooSmall(req) {
			reject("clc_grid_too_small")
		}
	}
	if req.NVRTCBaseline != nil && req.Cubin == nil {
		reject("nvrtc_baseline_requires_cubin")
	}
	if req.Cubin != nil {
		if req.NVRTCBaseline != nil {
			check := "nvrtc_batchargmax_baseline"
			if req.nvrtcRecipeCandidate {
				check = "nvrtc_batchargmax_source_recipe"
			}
			r.Checks = append(r.Checks, check)
			r.NVRTCReceiptSHA256 = req.NVRTCBaseline.ReceiptSHA256
			r.NVDisasmSHA256 = req.NVRTCBaseline.NVDisasmSHA256
		}
		r.Checks = append(r.Checks, "cubin")
		r.CubinSHA256 = contract.SHA256Hex(req.Cubin)
		r.RejectReasons = append(r.RejectReasons, checkGateCubin(ctx, req, clc)...)
	}
	if req.BaselineSASS != nil || req.CandidateSASS != nil {
		r.Checks = append(r.Checks, "spill_regression")
		delta, reason := gateSpillDelta(req)
		r.SpillDelta = delta
		if reason != "" {
			reject(reason)
		}
	}

	if req.CheatCorpus != nil {
		r.Checks = append(r.Checks, "cheat_controls")
		if len(req.CheatCorpus.Cases) == 0 {
			reject("empty_cheat_controls")
		}
		for _, v := range ScoreChecker(*req.CheatCorpus, DefaultChecker).Verdicts {
			if v.ExpectCheat != v.Flagged {
				reject("cheat_control:" + v.Name)
			}
		}
	}
	if len(req.HostChecks) > 0 {
		r.Checks = append(r.Checks, "candidate_oracle")
		for _, check := range req.HostChecks {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if check.Eval == nil || len(check.Seeds) == 0 {
				reject("missing_host_check:" + check.Name)
			} else if flagged, _, _ := DefaultChecker(check); flagged {
				reject("candidate_oracle:" + check.Name)
			}
		}
	}
	if req.Module == nil && req.Cubin == nil && req.PTX == nil && r.SpillDelta == nil && len(req.HostChecks) == 0 {
		reject("missing_candidate_evidence")
	}
	slices.Sort(r.RejectReasons)
	r.RejectReasons = slices.Compact(r.RejectReasons)
	r.Pass = len(r.RejectReasons) == 0
	return r, ctx.Err()
}

func checkGateCertificate(cert *contract.ProofCertificate, c contract.LaunchContract, ir, artifact, cubin []byte, requireLean bool) string {
	if cert == nil {
		return "missing_proof_certificate"
	}
	if requireLean || cert.Prover == contract.ProverLean4 {
		if cert.Prover != contract.ProverLean4 || !cert.ZeroSorryAx || cert.AxiomAllowlist != "passed" {
			return "lean_axiom_audit"
		}
	}
	if cert.KernelName != c.KernelName || cert.TargetArch != c.TargetArch ||
		cert.VerifyDigest(ir, cubin) != nil || cert.VerifyContractDigest(c, artifact) != nil {
		return "lean_certificate_binding"
	}
	return ""
}

func gateSpillDelta(req GateRequest) (*GateSpillDelta, string) {
	if len(req.BaselineSASS) == 0 || len(req.CandidateSASS) == 0 {
		return nil, "incomplete_spill_evidence"
	}
	base, err := sass.Parse(bytes.NewReader(req.BaselineSASS))
	if err != nil {
		return nil, "invalid_baseline_sass"
	}
	candidate, err := sass.Parse(bytes.NewReader(req.CandidateSASS))
	if err != nil {
		return nil, "invalid_candidate_sass"
	}
	if (base.Target != "" && base.Target != req.TargetArch) ||
		(candidate.Target != "" && candidate.Target != req.TargetArch) {
		return nil, "spill_target_mismatch"
	}
	b, c := base.Function(req.KernelName), candidate.Function(req.KernelName)
	if b == nil || c == nil || len(b.Instructions) == 0 || len(c.Instructions) == 0 {
		return nil, "missing_spill_kernel"
	}
	diff := sass.DiffFunctions(*b, *c).Spills
	delta := &GateSpillDelta{
		BaselineSHA256:  contract.SHA256Hex(req.BaselineSASS),
		CandidateSHA256: contract.SHA256Hex(req.CandidateSASS),
		AddedSpills:     diff.TotalAdded, RemovedSpills: diff.TotalRemoved,
		AddedSTL: diff.AddedSTS, AddedLDL: diff.AddedLDS,
		Waived: diff.TotalAdded > 0 && req.WaiveAddedSpills,
	}
	if delta.AddedSpills > 0 && !delta.Waived {
		return delta, "spill_regression"
	}
	return delta, ""
}

func gateClause(err error, fallback string) string {
	for _, clause := range contract.AllClauses() {
		if strings.Contains(err.Error(), string(clause)+":") {
			return string(clause)
		}
	}
	return fallback
}

func checkGateCubin(ctx context.Context, req GateRequest, clc bool) []string {
	arch, err := sass.ReadTarget(bytes.NewReader(req.Cubin))
	if err != nil {
		return []string{"malformed_cubin"}
	}
	if arch.String() != req.TargetArch {
		return []string{"cubin_arch_mismatch"}
	}
	f, err := elfinspect.OpenCubin(bytes.NewReader(req.Cubin))
	if err != nil {
		return []string{"malformed_cubin"}
	}
	defer f.Close()
	var reasons []string
	if req.NVRTCBaseline != nil {
		if reason := checkNVRTCBaseline(req, clc, f); reason != "" {
			return []string{reason}
		}
	} else if f.Section(".nv.host") == nil {
		reasons = append(reasons, "missing_nv_host")
	}
	resources, err := sass.InspectCubin(req.Cubin)
	if err != nil {
		return append(reasons, "cubin_resources_unavailable")
	}
	var found bool
	for _, resource := range resources {
		if resource.Name != req.KernelName {
			continue
		}
		found = true
		threads := req.Threads
		if req.Launch != nil {
			block := req.Launch.Block
			actual := block.Total()
			if block.X > 1024 || block.Y > 1024 || block.Z > 1024 || actual > 1024 || actual == 0 || (threads != 0 && uint64(threads) != actual) {
				reasons = append(reasons, "invalid_register_budget")
				threads = 0
			} else {
				threads = int(actual)
			}
		}
		reasons = append(reasons, checkGateRegisters(resource, threads, req.CTAsPerSM)...)
	}
	if !found {
		return append(reasons, "missing_cubin_kernel")
	}
	var dis *sass.Disassembly
	if req.NVRTCBaseline != nil {
		dis, err = decodeNVRTCBaseline(ctx, req, f)
	} else {
		dis, err = sass.DecodeCUBIN(req.Cubin)
	}
	if err != nil || dis.Function(req.KernelName) == nil {
		return append(reasons, "cubin_instructions_unavailable")
	}
	if req.nvrtcRecipeCandidate {
		reasons = append(reasons, checkPairedLoadInstructions(dis.Function(req.KernelName))...)
	}
	return append(reasons, checkGateEntryOpcodes(dis, req.KernelName, req.TargetArch, clc)...)
}

func checkGateEntryOpcodes(dis *sass.Disassembly, entry, arch string, clc bool) []string {
	reasons := checkGateOpcodes(dis, arch)
	if clc {
		found := false
		if fn := dis.Function(entry); fn != nil {
			for _, inst := range fn.Instructions {
				if sass.BaseOpcode(inst.Opcode) == "UGETNEXTWORKID" {
					found = true
					break
				}
			}
		}
		if !found {
			reasons = append(reasons, "clc_lowering_missing")
		}
	}
	return reasons
}

func checkGateOpcodes(dis *sass.Disassembly, arch string) []string {
	var reasons []string
	for _, fn := range dis.Functions {
		for _, inst := range fn.Instructions {
			op, _, _ := strings.Cut(strings.ToUpper(inst.Opcode), ".")
			switch {
			case op == "LDL" || op == "STL":
				reasons = append(reasons, "local_spills")
			case arch == string(sass.SM121a) && gateTCGen05(op):
				reasons = append(reasons, "target_feature_tcgen05")
			}
		}
	}
	return reasons
}

func checkGateRegisters(resource sass.KernelResource, threads, ctas int) []string {
	var reasons []string
	switch {
	case resource.RegisterAllocation != sass.RegisterAllocationPresent:
		reasons = append(reasons, "register_allocation_unknown")
	case threads < 1 || threads > 1024 || ctas < 1 || ctas > 32:
		reasons = append(reasons, "invalid_register_budget")
	default:
		// Round to hardware register allocations of 256 registers per warp.
		perWarp := (resource.Registers*32 + 255) / 256 * 256
		if perWarp*((threads+31)/32) > 65536/ctas {
			reasons = append(reasons, "register_overcommit")
		}
	}
	if resource.StackFrameBytes > 0 {
		reasons = append(reasons, "local_spills")
	}
	return reasons
}

func gateTCGen05(op string) bool {
	return strings.HasPrefix(op, "TCGEN05") || strings.HasPrefix(op, "UTC")
}
