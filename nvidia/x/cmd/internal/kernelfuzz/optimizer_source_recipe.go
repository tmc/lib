package kernelfuzz

import (
	"bytes"
	"context"
	"encoding/json/v2"
	"errors"
	"fmt"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/compile/batchargmax"
	cudaelf "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
)

// PairedLoadInputs supplies the independently reviewed source recipe and the
// originating compiler and profiler artifacts.
type PairedLoadInputs struct {
	Source, Policy, Report, StallMap []byte
	PTX, Cubin, CompilerReceipt      []byte
	CompilerReceiptPath              string
}

type pairedLoadPolicy struct {
	Recipe   string       `json:"recipe"`
	Site     steeringSite `json:"site"`
	Source   string       `json:"baseline_source_sha256"`
	PTX      string       `json:"baseline_ptx_sha256"`
	Cubin    string       `json:"baseline_cubin_sha256"`
	Report   string       `json:"kernel_report_sha256"`
	StallMap string       `json:"stall_map_sha256"`
	Compiler string       `json:"compiler_receipt_sha256"`
}

// ProposePairedLoadCandidate rederives the source recipe and validates the
// compiler receipt, executable ABI and full candidate host gate.
func ProposePairedLoadCandidate(ctx context.Context, base GateRequest, in PairedLoadInputs, args []string) (*OptimizerPlan, error) {
	var policy pairedLoadPolicy
	if err := json.Unmarshal(in.Policy, &policy, json.RejectUnknownMembers(true)); err != nil {
		return nil, fmt.Errorf("decode source recipe policy: %w", err)
	}
	sha := contract.SHA256Hex
	if policy.Recipe != batchargmax.PairedLoad || policy.Site.File != "llama_forward.cu" ||
		policy.Source != sha(in.Source) || policy.PTX != sha(base.PTX) || policy.Cubin != sha(base.Cubin) ||
		policy.Report != sha(in.Report) || policy.StallMap != sha(in.StallMap) || policy.Compiler != sha(in.CompilerReceipt) ||
		base.NVRTCBaseline == nil || len(in.PTX) == 0 || len(in.Cubin) == 0 {
		return nil, errors.New("source recipe policy does not bind the exact inputs")
	}
	candidateSource, err := batchargmax.RewritePairedLoad(in.Source)
	if err != nil {
		return nil, err
	}
	var profile struct {
		Kernel  string           `json:"kernel_name"`
		Arch    string           `json:"arch"`
		Limiter *limiter.Verdict `json:"limiter"`
		Trial   struct {
			Module string `json:"module_sha256"`
			Source string `json:"source"`
			Device string `json:"device_uuid"`
			Grid   [3]int `json:"grid"`
			Block  [3]int `json:"block"`
		} `json:"trial_evidence"`
	}
	if err := json.Unmarshal(in.Report, &profile); err != nil {
		return nil, fmt.Errorf("decode source recipe kernel report: %w", err)
	}
	if base.KernelName != "BatchArgmax" || profile.Kernel != base.KernelName || profile.Arch != base.TargetArch ||
		profile.Limiter == nil || profile.Limiter.Kernel != base.KernelName || profile.Limiter.Limiter != limiter.Latency ||
		profile.Trial.Module != policy.Cubin || profile.Trial.Source != "eager-single-pass-range-counter" ||
		profile.Trial.Grid != [3]int{1, 1, 1} || profile.Trial.Block != [3]int{256, 1, 1} {
		return nil, errors.New("source recipe requires the matched one-CTA latency report")
	}
	if err := validateOptimizerVerdict(profile.Limiter); err != nil {
		return nil, err
	}
	p := &OptimizerPlan{
		SourceRecipe: policy.Recipe, BaselineSourceSHA256: policy.Source, CandidateSourceSHA256: sha(candidateSource),
		BaselineCubinSHA256: policy.Cubin, BaselinePTXSHA256: policy.PTX, KernelReportSHA256: policy.Report,
		SteeringSHA256: sha(in.Policy), StallMapSHA256: policy.StallMap, CompilerReceiptSHA256: policy.Compiler,
		CampaignArgs: append([]string(nil), args...),
	}
	for _, action := range profile.Limiter.Actions {
		if action.ID == "more-memory-parallelism" && action.Relieves == limiter.Latency && action.Watch == "stall.long_scoreboard" {
			p.Action = action
			break
		}
	}
	if p.Action.ID == "" {
		return nil, errors.New("latency report lacks the paired-load action")
	}
	if err := checkPairedLoadHotspot(p, base, in.StallMap, in.Source, policy.Site); err != nil {
		return nil, err
	}
	gate, err := RunHostGate(ctx, base)
	if err != nil {
		return nil, err
	}
	if !gate.Pass {
		return nil, fmt.Errorf("source recipe baseline host gate: %v", gate.RejectReasons)
	}
	// The original stock compiler receipt also identifies the baseline source.
	stock, err := readNVRTCReceipt(base.NVRTCBaseline.ReceiptPath)
	if err != nil || sha(stock) != base.NVRTCBaseline.ReceiptSHA256 {
		return nil, errors.New("source recipe stock compiler receipt changed")
	}
	type compilerEnvironment struct {
		GPU    string `json:"gpu_uuid"`
		NVRTC  string `json:"nvrtc_version"`
		Driver int    `json:"cuda_driver_version"`
		Vocab  int    `json:"vocab"`
	}
	var baselineWitness struct {
		compilerEnvironment
		Artifacts []struct {
			Source string `json:"source_sha256"`
		} `json:"artifacts"`
	}
	if err := json.Unmarshal(stock, &baselineWitness); err != nil || len(baselineWitness.Artifacts) != 1 ||
		baselineWitness.Artifacts[0].Source != "sha256:"+policy.Source ||
		baselineWitness.GPU != profile.Trial.Device || baselineWitness.Vocab != 128256 {
		return nil, errors.New("source recipe input differs from the stock compilation source")
	}
	var candidateEnvironment compilerEnvironment
	if err := json.Unmarshal(in.CompilerReceipt, &candidateEnvironment); err != nil ||
		candidateEnvironment != baselineWitness.compilerEnvironment {
		return nil, errors.New("candidate compiler stack differs from the reviewed stock compiler stack")
	}
	if err := p.checkBatchArgmaxCompilerReceipt(base, in.PTX, in.Cubin, in.CompilerReceipt); err != nil {
		return nil, err
	}
	ast, err := ptxast.Parse(in.PTX)
	if err != nil {
		return nil, err
	}
	if _, err := CheckPTXRoundTrip(ast); err != nil {
		return nil, err
	}
	req := base
	req.PTX, req.Cubin = in.PTX, in.Cubin
	evidence := *base.NVRTCBaseline
	evidence.ReceiptPath, evidence.ReceiptSHA256 = in.CompilerReceiptPath, policy.Compiler
	req.NVRTCBaseline, req.nvrtcRecipeCandidate = &evidence, true
	candidate, err := EvaluateCandidate(ctx, req, nil)
	if err != nil {
		return nil, err
	}
	if candidate.Verdict != PendingGPU {
		return nil, fmt.Errorf("source recipe candidate host gate: %s", candidate.Reason)
	}
	req.Cubin = nil
	candidate.ParentID, err = candidateIDWithPTX(req, policy.PTX)
	if err != nil {
		return nil, err
	}
	p.Candidate, p.CandidatePTX = candidate, string(in.PTX)
	return p, nil
}

func checkPairedLoadHotspot(plan *OptimizerPlan, req GateRequest, raw, source []byte, site steeringSite) error {
	var stalls stallmap.Map
	if err := json.Unmarshal(raw, &stalls); err != nil {
		return fmt.Errorf("decode source recipe stall map: %w", err)
	}
	if stalls.Schema != stallmap.Schema || stalls.Kernel != req.KernelName || stalls.Arch != req.TargetArch ||
		stalls.CubinSHA256 != plan.BaselineCubinSHA256 || stalls.UnknownSamples != 0 || stalls.UnlocatedSamples != 0 || stalls.Launches != 2 {
		return errors.New("source recipe requires the exact two-launch baseline stall map")
	}
	f, err := cudaelf.OpenCubin(bytes.NewReader(req.Cubin))
	if err != nil {
		return err
	}
	defer f.Close()
	section := f.Section(".text." + req.KernelName)
	if section == nil {
		return errors.New("source recipe baseline has no entry text")
	}
	line, err := validateSteeringHotspot(&stalls, section.Size)
	if err != nil {
		return err
	}
	lines := bytes.Split(source, []byte("\n"))
	if filepath.Base(line.File) != site.File || line.Line != site.Line || site.Line < 1 ||
		site.Line > len(lines) || !bytes.Contains(lines[site.Line-1], []byte("if (row[i] > best ||")) ||
		line.Top != "long_scoreboard" || line.Stalls["long_scoreboard"] == 0 {
		return errors.New("source recipe does not match the reviewed load-use hotspot")
	}
	plan.HotLine = line
	return nil
}

// The SASS bounds are structural. They do not establish load overlap.
func checkPairedLoadInstructions(fn *sass.Function) []string {
	var reason []string
	loads := 0
	for _, inst := range fn.Instructions {
		switch sass.BaseOpcode(inst.Opcode) {
		case "LDG":
			loads++
		case "LDL", "STL":
			if len(reason) == 0 {
				reason = append(reason, "nvrtc_source_recipe_local_memory")
			}
		}
	}
	if loads < 2 {
		reason = append(reason, "nvrtc_source_recipe_missing_paired_loads")
	}
	return reason
}

func validOptimizerPlanAction(p *OptimizerPlan) bool {
	if p.SourceRecipe == "" {
		return p.Action.ID == "raise-occupancy" && knownLimiter(p.Action.Relieves)
	}
	return p.SourceRecipe == batchargmax.PairedLoad && p.MaxRegisters == 0 &&
		p.Action.ID == "more-memory-parallelism" && p.Action.Relieves == limiter.Latency &&
		p.Action.Watch == "stall.long_scoreboard" &&
		isSHA256(p.BaselineSourceSHA256) && isSHA256(p.CandidateSourceSHA256) &&
		p.BaselineSourceSHA256 != p.CandidateSourceSHA256 &&
		isSHA256(p.BaselineCubinSHA256) && isSHA256(p.CompilerReceiptSHA256) &&
		isSHA256(p.SteeringSHA256) && isSHA256(p.StallMapSHA256) &&
		p.HotLine != nil && filepath.Base(p.HotLine.File) == "llama_forward.cu" &&
		p.HotLine.Line > 0 && p.HotLine.Top == "long_scoreboard"
}
