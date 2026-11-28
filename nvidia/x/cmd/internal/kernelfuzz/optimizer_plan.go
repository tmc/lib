package kernelfuzz

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cmd/internal/windowattest"
	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
)

// OptimizerPlan is a host-audited proposal. CampaignArgs are operator-supplied
// cudaprof campaign arguments for the materialized candidate, retained as data.
type OptimizerPlan struct {
	Action                limiter.Action `json:"action"`
	SourceRecipe          string         `json:"source_recipe,omitempty"`
	BaselineSourceSHA256  string         `json:"baseline_source_sha256,omitempty"`
	CandidateSourceSHA256 string         `json:"candidate_source_sha256,omitempty"`
	MaxRegisters          int            `json:"max_registers"`
	BaselineCubinSHA256   string         `json:"baseline_cubin_sha256,omitempty"`
	BaselinePTXSHA256     string         `json:"baseline_ptx_sha256"`
	KernelReportSHA256    string         `json:"kernel_report_sha256"`
	SteeringSHA256        string         `json:"steering_sha256,omitempty"`
	StallMapSHA256        string         `json:"stall_map_sha256,omitempty"`
	HotLine               *stallmap.Line `json:"hot_line,omitempty"`
	CandidatePTX          string         `json:"candidate_ptx"`
	Candidate             HillClimbEntry `json:"candidate"`
	CompilerReceiptSHA256 string         `json:"compiler_receipt_sha256,omitempty"`
	CampaignArgs          []string       `json:"campaign_args,omitempty"`
}

// ProposeOptimizerCandidate instantiates an occupancy action as a register
// budget on the named PTX entry and runs the candidate's host gate. The
// baseline cubin binds stall-map source locations when the map is supplied.
// The caller supplies the cubin compiled from the baseline PTX.
func ProposeOptimizerCandidate(ctx context.Context, baseline GateRequest, report, stalls, baselineCubin []byte, maxRegisters int, campaignArgs []string) (*OptimizerPlan, error) {
	return proposeOptimizerCandidate(ctx, baseline, report, stalls, baselineCubin, nil, maxRegisters, campaignArgs)
}

// ProposeSteeredOptimizerCandidate selects an explicitly authorized budget
// for the hottest validated source site. It refuses absent or ambiguous
// evidence and never estimates a register budget from sample counts.
func ProposeSteeredOptimizerCandidate(ctx context.Context, baseline GateRequest, report, stalls, baselineCubin, steering []byte, campaignArgs []string) (*OptimizerPlan, error) {
	if len(steering) == 0 {
		return nil, fmt.Errorf("register steering evidence is empty")
	}
	return proposeOptimizerCandidate(ctx, baseline, report, stalls, baselineCubin, steering, 0, campaignArgs)
}

func proposeOptimizerCandidate(ctx context.Context, baseline GateRequest, report, stalls, baselineCubin, steering []byte, maxRegisters int, campaignArgs []string) (*OptimizerPlan, error) {
	if steering == nil && (maxRegisters < 1 || maxRegisters > 255) {
		return nil, fmt.Errorf("register budget must be in [1,255]")
	}
	if baseline.Cubin != nil || baseline.CandidateSASS != nil {
		return nil, fmt.Errorf("proposal requires PTX and must be qualified with newly compiled SASS or cubin")
	}
	base, err := EvaluateCandidate(ctx, baseline, nil)
	if err != nil {
		return nil, err
	}
	if base.Verdict != PendingGPU {
		return nil, fmt.Errorf("baseline host gate: %s", base.Reason)
	}
	var profile struct {
		Kernel  string           `json:"kernel_name"`
		Arch    string           `json:"arch"`
		Limiter *limiter.Verdict `json:"limiter"`
	}
	if err := json.Unmarshal(report, &profile); err != nil {
		return nil, fmt.Errorf("decode kernel report: %w", err)
	}
	if profile.Kernel != baseline.KernelName || profile.Arch != baseline.TargetArch || profile.Limiter == nil || profile.Limiter.Kernel != baseline.KernelName {
		return nil, fmt.Errorf("kernel report does not name the baseline entry and target")
	}
	if err := validateOptimizerVerdict(profile.Limiter); err != nil {
		return nil, err
	}
	p := &OptimizerPlan{
		MaxRegisters: maxRegisters, BaselinePTXSHA256: contract.SHA256Hex(baseline.PTX),
		KernelReportSHA256: contract.SHA256Hex(report), CampaignArgs: append([]string(nil), campaignArgs...),
	}
	for _, a := range profile.Limiter.Actions {
		if a.ID == "raise-occupancy" && a.Relieves == profile.Limiter.Limiter {
			p.Action = a
			break
		}
	}
	if p.Action.ID == "" {
		return nil, fmt.Errorf("kernel report does not recommend raise-occupancy")
	}
	if len(baselineCubin) > 0 {
		p.BaselineCubinSHA256 = contract.SHA256Hex(baselineCubin)
	}
	var m stallmap.Map
	if stalls != nil {
		if err := json.Unmarshal(stalls, &m); err != nil {
			return nil, fmt.Errorf("decode stall map: %w", err)
		}
		if len(baselineCubin) == 0 || m.Schema != stallmap.Schema || m.Kernel != baseline.KernelName ||
			(m.Arch != "" && m.Arch != baseline.TargetArch) || m.CubinSHA256 != contract.SHA256Hex(baselineCubin) || m.UnknownSamples != 0 {
			return nil, fmt.Errorf("stall map does not match retained baseline cubin")
		}
		p.StallMapSHA256 = contract.SHA256Hex(stalls)
		for _, line := range m.Lines {
			if line.Samples > 0 && (p.HotLine == nil || line.Samples > p.HotLine.Samples) {
				p.HotLine = &line
			}
		}
	}
	ast, err := ptxast.Parse(baseline.PTX)
	if err != nil {
		return nil, err
	}
	if ast.Target() != baseline.TargetArch {
		return nil, fmt.Errorf("baseline PTX target %q does not match %q", ast.Target(), baseline.TargetArch)
	}
	found := false
	for _, d := range ast.Decls {
		fn, ok := d.(*ptxast.Func)
		if !ok || !fn.Entry || fn.Name != baseline.KernelName || fn.Body == nil {
			continue
		}
		if found {
			return nil, fmt.Errorf("duplicate PTX entry %q", baseline.KernelName)
		}
		found = true
		if steering != nil {
			selected, err := selectSteeredRegisterBudget(p, &m, ast, fn, baselineCubin, steering)
			if err != nil {
				return nil, err
			}
			maxRegisters, p.MaxRegisters = selected, selected
			p.SteeringSHA256 = contract.SHA256Hex(steering)
		}
		var budget *ptxast.Directive
		for _, a := range fn.Attrs {
			if a.Name != ".maxnreg" {
				continue
			}
			if budget != nil {
				return nil, fmt.Errorf("duplicate .maxnreg on %q", fn.Name)
			}
			budget = a
		}
		if budget == nil {
			budget = &ptxast.Directive{Name: ".maxnreg"}
			fn.Attrs = append(fn.Attrs, budget)
		} else {
			current, err := strconv.Atoi(strings.TrimSpace(budget.Args))
			if err != nil || current <= maxRegisters {
				return nil, fmt.Errorf("proposed register budget must lower the existing .maxnreg")
			}
		}
		budget.Args = strconv.Itoa(maxRegisters)
	}
	if !found {
		return nil, fmt.Errorf("missing PTX entry %q", baseline.KernelName)
	}
	p.CandidatePTX, err = CheckPTXRoundTrip(ast)
	if err != nil {
		return nil, fmt.Errorf("audit proposed PTX: %w", err)
	}
	candidate := baseline
	candidate.PTX = []byte(p.CandidatePTX)
	p.Candidate, err = EvaluateCandidate(ctx, candidate, nil)
	if err != nil {
		return nil, err
	}
	p.Candidate.ParentID = base.CandidateID
	return p, nil
}

// Evaluate checks feedback for the proposed candidate and records its parent.
// A cubin result also requires the baseline cubin retained at proposal time.
func (p *OptimizerPlan) Evaluate(ctx context.Context, req GateRequest, bench, advice []byte, baseline, candidate [][]byte) (HillClimbEntry, error) {
	return p.evaluate(ctx, req, bench, advice, baseline, candidate, windowattest.Evidence{})
}

// EvaluateOptimizerPlanWithSiteWindow evaluates the exact original proposal
// bytes against the independently verified campaign. Missing proof leaves a
// host-passing proposal pending rather than allowing it to promote.
func EvaluateOptimizerPlanWithSiteWindow(ctx context.Context, data []byte, req GateRequest, bench, advice []byte, baseline, candidate [][]byte, proof windowattest.Evidence) (HillClimbEntry, error) {
	if b := proof.Binding(); b.Valid() && b.PlanSHA256 != contract.SHA256Hex(data) {
		return HillClimbEntry{}, fmt.Errorf("optimizer plan bytes differ from the independently verified plan")
	}
	var p *OptimizerPlan
	if err := json.Unmarshal(data, &p); err != nil {
		return HillClimbEntry{}, err
	}
	if p == nil {
		return HillClimbEntry{}, fmt.Errorf("optimizer plan must be a JSON object")
	}
	return p.evaluate(ctx, req, bench, advice, baseline, candidate, proof)
}

func (p *OptimizerPlan) evaluate(ctx context.Context, req GateRequest, bench, advice []byte, baseline, candidate [][]byte, proof windowattest.Evidence) (HillClimbEntry, error) {
	proposed := req
	proposed.Cubin, proposed.CandidateSASS = nil, nil
	identity := proposed
	if p.SourceRecipe != "" {
		identity.Cubin = req.Cubin
	}
	id, err := candidateID(identity)
	if err != nil {
		return HillClimbEntry{}, err
	}
	parent, err := candidateIDWithPTX(proposed, p.BaselinePTXSHA256)
	if err != nil {
		return HillClimbEntry{}, err
	}
	if p.Candidate.ParentID != parent {
		return HillClimbEntry{}, fmt.Errorf("optimizer proposal parent does not match the baseline identity")
	}
	if p.Candidate.CandidateID != id || p.Candidate.Stage1 == nil || p.Candidate.Verdict != PendingGPU ||
		!validOptimizerPlanAction(p) ||
		!isSHA256(p.BaselinePTXSHA256) || p.CandidatePTX == "" || contract.SHA256Hex([]byte(p.CandidatePTX)) != p.Candidate.Stage1.PTXSHA256 ||
		contract.SHA256Hex(req.PTX) != p.Candidate.Stage1.PTXSHA256 ||
		p.Candidate.Stage1.KernelName != req.KernelName || p.Candidate.Stage1.TargetArch != req.TargetArch {
		return HillClimbEntry{}, fmt.Errorf("evaluation request does not match optimizer proposal")
	}
	if p.CompilerReceiptSHA256 != "" &&
		(!isSHA256(p.CompilerReceiptSHA256) || !isSHA256(p.Candidate.Stage1.CubinSHA256) ||
			len(req.Cubin) == 0 || p.Candidate.Stage1.CubinSHA256 != contract.SHA256Hex(req.Cubin)) {
		return HillClimbEntry{}, fmt.Errorf("evaluation CUBIN differs from the compiler-bound proposal")
	}
	if p.SourceRecipe != "" {
		n := req.NVRTCBaseline
		if n == nil || n.ReceiptSHA256 != p.CompilerReceiptSHA256 ||
			n.NVDisasmSHA256 != p.Candidate.Stage1.NVDisasmSHA256 ||
			n.ReceiptSHA256 != p.Candidate.Stage1.NVRTCReceiptSHA256 {
			return HillClimbEntry{}, fmt.Errorf("paired-load evaluation requires the independently pinned candidate compiler receipt and disassembler")
		}
		witness, err := readNVRTCReceipt(n.ReceiptPath)
		if err != nil || contract.SHA256Hex(witness) != n.ReceiptSHA256 {
			return HillClimbEntry{}, fmt.Errorf("paired-load candidate compiler receipt differs from its pin")
		}
		if err := p.checkBatchArgmaxCompilerReceipt(req, req.PTX, req.Cubin, witness); err != nil {
			return HillClimbEntry{}, err
		}
		req.nvrtcRecipeCandidate = true
	}
	e, err := evaluateOptimizerCandidate(ctx, req, bench, advice, baseline, candidate, p, proof)
	if err != nil {
		return e, err
	}
	e.ParentID = parent
	if e.Verdict == Accepted {
		e.siteWindowDigest = e.siteAcceptanceDigest()
	}
	return e, nil
}
