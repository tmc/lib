package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cmd/internal/windowattest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

const optimizerPairedLoadRecipe = "batch-argmax-paired-load-v1"

// Read only the public receipt fields consumed by this command. The command
// also runs against plans produced by a separately built cudavet.
type optimizerCampaignPlan struct {
	SourceRecipe    string   `json:"source_recipe,omitempty"`
	BaselinePTX     string   `json:"baseline_ptx_sha256"`
	BaselineCubin   string   `json:"baseline_cubin_sha256"`
	CompilerReceipt string   `json:"compiler_receipt_sha256"`
	CandidatePTX    string   `json:"candidate_ptx"`
	CampaignArgs    []string `json:"campaign_args"`
	Candidate       struct {
		Verdict string `json:"verdict"`
		Stage1  struct {
			Pass       bool   `json:"pass"`
			PTX        string `json:"ptx_sha256"`
			Cubin      string `json:"cubin_sha256"`
			KernelName string `json:"kernel_name"`
			TargetArch string `json:"target_arch"`
		} `json:"stage1"`
	} `json:"candidate"`
}

type optimizerCampaign struct {
	planDigest string
	artifacts  map[string]string
	kernel     string
	checkLease func() error
	systemInfo *diag.SystemInfo
}

func campaignDigest(data []byte) string {
	h := sha256.Sum256(data)
	return hex.EncodeToString(h[:])
}

func (o *optimizerCampaign) checkArtifacts(actual map[string]string) error {
	for role, digest := range o.artifacts {
		if actual[role] != digest {
			return fmt.Errorf("optimizer campaign: %s differs from the planned artifact", role)
		}
	}
	return nil
}

const optimizerCampaignUsage = `usage: cudaprof optimizer-campaign -native -plan FILE

Run the campaign arguments from a host-audited cudavet evaluate propose plan.
Requires an inherited GPU lock, an NVTX shape gate, and at least six ABBA blocks.`

const campaignEvidenceUsage = `usage: cudaprof campaign-evidence -plan FILE -campaign FILE -reports FILE

Export ordered benchfmt JSON for cudavet evaluate -optimizer -plan FILE
-cudaprof-compare FILE. Supply the original plan, campaign.json, and the
ordered diagnostic capture and kernel report attachments in reports.json.
For planned promotion, supply -window-verifier, -window-verifier-sha256,
-window-receipt and -window-gpu from the independent site observer.`

func runOptimizerCampaign(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("optimizer-campaign", flag.ContinueOnError)
	fs.SetOutput(stderr)
	planPath := fs.String("plan", "", "cudavet optimizer plan JSON with campaign_args")
	native := fs.Bool("native", false, "execute the plan's commands under an existing gpu-lock hold")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if *planPath == "" || fs.NArg() != 0 {
		return errors.New("optimizer campaign: supply -plan")
	}
	if !*native {
		return errors.New("optimizer campaign: -native is required")
	}
	lease, err := lock.Ensure(context.Background(), lock.WithLabel("cudaprof-optimizer-campaign"))
	if err != nil {
		return fmt.Errorf("optimizer campaign: %w", err)
	}
	defer lease.Close()
	owner := lease.Owner()
	data, err := os.ReadFile(*planPath)
	if err != nil {
		return err
	}
	o, err := parseOptimizerCampaign(data, stdout)
	if err != nil {
		return err
	}
	o.optimizer.checkLease = func() error {
		if lock.Disabled(os.Getenv) {
			return nil
		}
		current, err := lock.Inherited(os.Getenv)
		if err == nil && current.String() != owner.String() {
			err = errors.New("GPU lock owner changed")
		}
		return err
	}
	if err := o.optimizer.checkLease(); err != nil {
		return err
	}
	o.optimizer.systemInfo, err = singleCaptureDevice()
	if err != nil {
		return fmt.Errorf("optimizer campaign device identity: %w", err)
	}
	return executeCampaign(o, stdout, stderr)
}

func parseOptimizerCampaign(data []byte, stdout io.Writer) (*campaignOptions, error) {
	var plan optimizerCampaignPlan
	if err := json.Unmarshal(data, &plan); err != nil {
		return nil, fmt.Errorf("optimizer campaign plan: %w", err)
	}
	stage := plan.Candidate.Stage1
	if plan.Candidate.Verdict != "pending_gpu" || !stage.Pass || stage.KernelName == "" || stage.TargetArch == "" ||
		stage.PTX != campaignDigest([]byte(plan.CandidatePTX)) || plan.CandidatePTX == "" || len(plan.CampaignArgs) == 0 {
		return nil, errors.New("optimizer campaign: need a pending host-audited plan with bound candidate PTX and campaign arguments")
	}
	if plan.SourceRecipe != "" && (plan.SourceRecipe != optimizerPairedLoadRecipe ||
		stage.KernelName != "BatchArgmax" || !trialDigest(plan.BaselineCubin) ||
		!trialDigest(stage.Cubin) || !trialDigest(plan.CompilerReceipt)) {
		return nil, errors.New("optimizer campaign: paired-load recipe requires a compiler-bound BatchArgmax CUBIN in both arms")
	}
	o, err := parseCampaignArgs(plan.CampaignArgs, stdout)
	if err != nil {
		return nil, err
	}
	if o == nil || o.shapeGate != "nvtx" || o.blocks < 6 || o.expect[0] != o.expect[1] {
		return nil, errors.New("optimizer campaign: need equal marker counts, an enabled shape gate and at least six blocks")
	}
	artifacts := map[string]string{"base_ptx": plan.BaselinePTX, "target_ptx": stage.PTX}
	if plan.CompilerReceipt != "" {
		if !trialDigest(plan.CompilerReceipt) || !trialDigest(stage.Cubin) || o.stamps["compiler_receipt"] == "" {
			return nil, errors.New("optimizer campaign: compiler-bound candidate requires the compiler receipt stamp and exact CUBIN")
		}
		artifacts["compiler_receipt"] = plan.CompilerReceipt
	}
	// Plans normally precede candidate assembly. A materialized candidate
	// cubin may be stamped explicitly, while both retained PTXs remain bound.
	bindCubin := o.stamps["base_cubin"] != "" || o.stamps["target_cubin"] != "" || stage.Cubin != ""
	var normalized [2][]string
	var artifactIndex [2]int
	for i, arm := range []string{"base", "target"} {
		role := arm + "_ptx"
		if bindCubin {
			role = arm + "_cubin"
		}
		path := o.stamps[role]
		if path == "" {
			return nil, fmt.Errorf("optimizer campaign: missing %s stamp", role)
		}
		normalized[i] = slices.Clone(o.commands[i])
		count := 0
		for j := 1; j < len(normalized[i]); j++ {
			if normalized[i][j] == path {
				normalized[i][j] = ""
				artifactIndex[i] = j
				count++
			}
		}
		if count != 1 {
			return nil, fmt.Errorf("optimizer campaign: %s must name an exact workload argument", role)
		}
		if _, err := os.Stat(path); err != nil {
			return nil, err
		}
	}
	if artifactIndex[0] != artifactIndex[1] || !slices.Equal(normalized[0], normalized[1]) || !slices.Equal(o.captureFlags(0), o.captureFlags(1)) {
		return nil, errors.New("optimizer campaign: arms must use the same command and capture flags, with only the artifact argument changed")
	}
	captureArgs := append(o.captureFlags(0), "-o", filepath.Join(o.dir, "preflight.pprof"), "--")
	capture, err := parseCaptureArgs(append(captureArgs, o.commands[0]...))
	if err != nil {
		return nil, err
	}
	if stage.KernelName == "BatchArgmax" && capture.ProcessGroup != "inherited" {
		return nil, errors.New("BatchArgmax optimizer campaign requires --process-group=inherited under the externally owned GPU lease")
	}
	if capture.Metrics != metricsOff || capture.PCSampling || capture.PMSampling {
		return nil, errors.New("optimizer campaign: timing captures require --metrics off and no PC or PM sampling")
	}

	if bindCubin {
		artifacts["base_cubin"] = plan.BaselineCubin
		if stage.Cubin != "" {
			artifacts["target_cubin"] = stage.Cubin
		}
	}
	for role, digest := range artifacts {
		if len(digest) != sha256.Size*2 {
			return nil, fmt.Errorf("optimizer campaign: missing %s digest in plan", role)
		}
	}
	if bindCubin && stage.Cubin == "" {
		role := "target_cubin"
		digest, err := campaignHash(o.stamps[role])
		if err != nil {
			return nil, err
		}
		artifacts[role] = digest
	}
	o.optimizer = &optimizerCampaign{planDigest: campaignDigest(data), artifacts: artifacts, kernel: stage.KernelName}
	if _, err := campaignArtifacts(o); err != nil {
		return nil, err
	}
	return o, nil
}

type optimizerHardware struct {
	name, uuid, driver, cuda string
}

func (o *optimizerCampaign) checkCapture(cap *cudaprof.Capture, records timeline.Records, arm int) (optimizerHardware, error) {
	h := optimizerHardware{}
	info := cap.SystemInfo
	if info == nil {
		return h, errors.New("optimizer campaign: capture has no device, driver and CUDA provenance")
	}
	h = optimizerHardware{info.GPUName, info.UUID, info.DriverVersion, info.CUDARuntimeVersion}
	if h.cuda == "" {
		h.cuda = info.CUDADriverVersion
	}
	if h.name == "" || h.uuid == "" || h.driver == "" || h.cuda == "" {
		return h, errors.New("optimizer campaign: incomplete capture hardware identity")
	}

	prefix := []string{"base_", "target_"}[arm]
	ptx, cubin := o.artifacts[prefix+"ptx"], o.artifacts[prefix+"cubin"]
	observed := false
	for _, activity := range records.Activities {
		if activity.Name != o.kernel || (activity.Subtype != "" && activity.Subtype != "kernel") {
			continue
		}
		if uint64(activity.Device) != uint64(info.GPUIndex) {
			return h, fmt.Errorf("optimizer campaign: unexpected device ordinal %d for %s", activity.Device, o.kernel)
		}
		var module *cudaprof.Module
		for i := range cap.Modules {
			if activity.Module != 0 && cap.Modules[i].DriverID == activity.Module {
				if module != nil {
					return h, fmt.Errorf("optimizer campaign: ambiguous module %d for %s", activity.Module, o.kernel)
				}
				module = &cap.Modules[i]
			}
		}
		if module == nil {
			return h, fmt.Errorf("optimizer campaign: no captured module for %s", o.kernel)
		}
		switch {
		case cubin != "" && module.ImageSHA256 == cubin:
		case cubin == "" && module.ImageSHA256 == ptx:
		default:
			return h, fmt.Errorf("optimizer campaign: module for %s differs from the %s artifact", o.kernel, strings.TrimSuffix(prefix, "_"))
		}
		observed = true
	}
	if !observed {
		return h, fmt.Errorf("optimizer campaign: no steady-window launches of %s", o.kernel)
	}
	return h, nil
}

// Each attachment is a claim by the external counter collector. Captures,
// reports and the original campaign bytes are checked before export.
type optimizerReportSet struct {
	CampaignSHA256 string                 `json:"campaign_sha256"`
	DeviceName     string                 `json:"device_name"`
	DriverVersion  string                 `json:"driver_version"`
	CUDAVersion    string                 `json:"cuda_version"`
	Trials         []optimizerTrialReport `json:"trials"`
}

type optimizerTrialReport struct {
	PCCapture         string `json:"pc_capture,omitempty"`
	PCCaptureSHA256   string `json:"pc_capture_sha256,omitempty"`
	DiagnosticCapture string `json:"diagnostic_capture"`
	CaptureSHA256     string `json:"capture_sha256"`
	Report            string `json:"report"`
	ReportSHA256      string `json:"report_sha256"`
}

func runCampaignEvidence(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("campaign-evidence", flag.ContinueOnError)
	fs.SetOutput(stderr)
	campaign := fs.String("campaign", "", "optimizer campaign.json")
	plan := fs.String("plan", "", "original optimizer plan JSON")
	reports := fs.String("reports", "", "ordered trial report attachment JSON")
	var window windowattest.Options
	window.Flags(fs)
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if *campaign == "" || *plan == "" || *reports == "" || fs.NArg() != 0 {
		return errors.New("campaign evidence: supply -campaign, -plan and -reports")
	}
	return exportCampaignEvidence(*campaign, *plan, *reports, stdout, (*campaignOptions).measureCapture, window)
}

func checkCampaignFile(path, digest string) error {
	actual, err := campaignHash(path)
	if err != nil {
		return err
	}
	if actual != digest {
		return fmt.Errorf("campaign evidence: %s digest changed", path)
	}
	return nil
}

func exportCampaignEvidence(campaignPath, planPath, reportPath string, stdout io.Writer, measure func(*campaignOptions, string, int) (campaignMeasurement, error), window windowattest.Options) error {
	var campaign campaignReport
	var plan optimizerCampaignPlan
	var reports optimizerReportSet
	digests := make(map[string]string)
	var planBytes, campaignBytes []byte
	for _, file := range []struct {
		path string
		out  any
	}{{campaignPath, &campaign}, {planPath, &plan}, {reportPath, &reports}} {
		b, err := os.ReadFile(file.path)
		if err != nil {
			return err
		}
		if err := json.Unmarshal(b, file.out); err != nil {
			return fmt.Errorf("%s: %w", file.path, err)
		}
		digests[file.path] = campaignDigest(b)
		if file.out == &plan {
			planBytes = b
		}
		if file.out == &campaign {
			campaignBytes = b
		}
	}
	if campaign.Version != 1 || campaign.OptimizerPlanSHA256 != digests[planPath] ||
		reports.CampaignSHA256 != digests[campaignPath] || campaign.Verdict == nil ||
		campaign.Verdict.Verdict != diag.Complete || campaign.Interval == nil ||
		campaign.Effect == nil || campaign.Effect.Status != diag.StatusMeasured ||
		campaign.Diagnostic || campaign.ShapeGate != "nvtx" || campaign.Stopped != "" ||
		campaign.Interval.Blocks != len(campaign.Blocks) || len(campaign.Blocks) < 6 {
		return errors.New("campaign evidence: need a complete measured optimizer campaign bound to its plan and report set")
	}
	var independent windowattest.Evidence
	if window.Requested() {
		var err error
		independent, err = windowattest.Verify(context.Background(), window, campaignBytes, planBytes)
		if err != nil {
			return err
		}
	}
	requiresPC := plan.SourceRecipe != ""
	o, err := parseOptimizerCampaign(planBytes, io.Discard)
	if err != nil {
		return err
	}
	artifacts, err := campaignArtifacts(o)
	if err != nil {
		return err
	}
	if !maps.Equal(artifacts, campaign.ArtifactSHA256) || o.blocks != len(campaign.Blocks) ||
		o.domain != campaign.Domain || o.marker.String() != campaign.Marker ||
		o.expect != campaign.ExpectedMarkers || o.skip != campaign.SkipIterations {
		return errors.New("campaign evidence: retained artifacts or campaign settings disagree with the plan")
	}
	if err := checkCampaignFile(o.expected, campaign.ExpectedSHA256); err != nil {
		return err
	}
	stage := plan.Candidate.Stage1
	if strings.TrimSpace(reports.DeviceName) == "" || strings.TrimSpace(reports.DriverVersion) == "" ||
		strings.TrimSpace(reports.CUDAVersion) == "" || len(reports.Trials) != len(campaign.Blocks)*4 {
		return errors.New("campaign evidence: need hardware identity and one report per profiled trial")
	}
	result := benchfmt.Run{Version: 1}
	usedReports := make(map[string]bool)
	usedCaptures := make(map[string]bool)
	usedDiagnostics := make(map[string]bool)
	usedRaw, usedSessions := make(map[string]bool), make(map[string]bool)
	var sharedPC optimizerPCConfiguration
	var hardware optimizerHardware
	for i, block := range campaign.Blocks {
		if block.Number != i+1 || len(block.Runs) != 8 || len(block.Excluded) != 0 || len(block.ShapeUnevaluable) != 0 || block.DeviceWindowEffectPct == nil {
			return fmt.Errorf("campaign evidence: block %d is incomplete", i+1)
		}
		for j, run := range block.Runs {
			position := j / 2
			armIndex := 0
			if position == 1 || position == 2 {
				armIndex = 1
			}
			profiled := j%2 == 1
			if position >= 2 {
				profiled = !profiled
			}
			if run.Profiled != profiled || run.Arm != qualifyArms[position] ||
				run.Outcome != diag.Passed || run.Failure != "" || run.OutputSHA256 != campaign.ExpectedSHA256 ||
				!slices.Equal(run.Command, o.commands[armIndex]) {
				return fmt.Errorf("campaign evidence: block %d run %d failed or is out of order", i+1, j+1)
			}
			if err := checkCampaignFile(run.Stdout, run.OutputSHA256); err != nil {
				return err
			}
			if !profiled {
				continue
			}
			trial := reports.Trials[len(result.Samples)]
			if run.WindowNanos <= 0 || run.CaptureSHA256 == "" || run.CaptureSHA256 != trial.CaptureSHA256 {
				return fmt.Errorf("campaign evidence: block %d run %d lacks a bound capture and device window", i+1, j+1)
			}
			if usedCaptures[trial.CaptureSHA256] {
				return fmt.Errorf("campaign evidence: block %d run %d repeats a retained capture", i+1, j+1)
			}
			usedCaptures[trial.CaptureSHA256] = true
			var m campaignMeasurement
			var timingCap *cudaprof.Capture
			if requiresPC {
				var digest string
				timingCap, digest, err = readAlignmentCapture(run.Capture, cudaprof.Limits{})
				if err != nil || digest != trial.CaptureSHA256 {
					return errors.Join(errors.New("campaign evidence: timing capture differs from original SHA-256"), err)
				}
				m, err = o.measureRetainedCapture(timingCap, armIndex)
			} else {
				if err := checkCampaignFile(run.Capture, trial.CaptureSHA256); err != nil {
					return err
				}
				m, err = measure(o, run.Capture, armIndex)
			}
			if err != nil {
				return fmt.Errorf("campaign evidence: decode trial capture: %w", err)
			}
			if len(result.Samples) == 0 {
				hardware = m.hardware
			}
			if m.hardware != hardware || hardware.name != reports.DeviceName ||
				hardware.driver != reports.DriverVersion || hardware.cuda != reports.CUDAVersion || hardware.uuid == "" {
				return errors.New("campaign evidence: retained capture hardware disagrees between trials or with the report set")
			}
			if m.WindowNanos != run.WindowNanos {
				return fmt.Errorf("campaign evidence: block %d run %d timing differs from retained capture", i+1, j+1)
			}
			if !requiresPC {
				if err := checkCampaignFile(run.Capture, trial.CaptureSHA256); err != nil {
					return err
				}
			}
			id, arm := "A", "base"
			if position == 1 || position == 2 {
				id, arm = "B", "target"
			}
			var report KernelProfileReport
			path := trial.Report
			if !filepath.IsAbs(path) {
				path = filepath.Join(filepath.Dir(reportPath), path)
			}
			if trial.Report == "" {
				return errors.New("campaign evidence: missing limiter report path")
			}
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			digest := campaignDigest(data)
			if digest != trial.ReportSHA256 || usedReports[digest] {
				return fmt.Errorf("campaign evidence: report %s has a changed or repeated digest", path)
			}
			usedReports[digest] = true
			if err := json.Unmarshal(data, &report); err != nil {
				return fmt.Errorf("%s: %w", path, err)
			}
			if report.DeviceName != reports.DeviceName || report.Arch != stage.TargetArch ||
				report.KernelName != stage.KernelName ||
				report.Limiter == nil || report.Limiter.Kernel != report.KernelName {
				return fmt.Errorf("campaign evidence: report %s has a mismatched device, target, kernel or limiter", path)
			}
			module := campaign.ArtifactSHA256[arm+"_cubin"]
			if module == "" {
				module = campaign.ArtifactSHA256[arm+"_ptx"]
			}
			if trial.DiagnosticCapture == "" {
				return errors.New("campaign evidence: missing diagnostic capture path")
			}
			diagnosticPath := trial.DiagnosticCapture
			if !filepath.IsAbs(diagnosticPath) {
				diagnosticPath = filepath.Join(filepath.Dir(reportPath), diagnosticPath)
			}
			diagnostic, diagnosticSHA, err := readAlignmentCapture(diagnosticPath, cudaprof.Limits{})
			if err != nil {
				return fmt.Errorf("campaign evidence: read diagnostic capture: %w", err)
			}
			if usedDiagnostics[diagnosticSHA] || diagnosticSHA == trial.CaptureSHA256 {
				return errors.New("campaign evidence: a diagnostic capture must be distinct for each timing trial")
			}
			usedDiagnostics[diagnosticSHA] = true
			recomputed, err := buildTrialLimiterReport(diagnostic, diagnosticSHA, stage.KernelName, stage.TargetArch, module)
			if err != nil {
				return fmt.Errorf("campaign evidence: verify diagnostic capture: %w", err)
			}
			if err := verifyOptimizerTrial(&report, recomputed, m, run, campaign.ArtifactSHA256[arm+"_binary"]); err != nil {
				return fmt.Errorf("campaign evidence: block %d run %d: %w", i+1, j+1, err)
			}
			provenance := map[string]string{
				"arm": id, "device_name": reports.DeviceName, "driver_version": reports.DriverVersion,
				"cuda_version": reports.CUDAVersion, "device_uuid": hardware.uuid, "capture_sha256": trial.CaptureSHA256,
				"limiter_report_sha256": digest, "campaign_sha256": reports.CampaignSHA256,
				"diagnostic_capture_sha256": diagnosticSHA,
				"optimizer_plan_sha256":     digests[planPath], "output_sha256": run.OutputSHA256,
				"report_set_sha256": digests[reportPath],
				"binary_sha256":     campaign.ArtifactSHA256[arm+"_binary"],
				"ptx_sha256":        campaign.ArtifactSHA256[arm+"_ptx"],
			}
			if requiresPC {
				pc, err := optimizerPCTrial(filepath.Dir(reportPath), trial, stage.KernelName, stage.TargetArch,
					campaign.ArtifactSHA256[arm+"_cubin"], m, run, recomputed.TrialEvidence)
				if err != nil {
					return fmt.Errorf("campaign evidence: block %d run %d PC capture: %w", i+1, j+1, err)
				}

				timingStatus := captureExportStatus(timingCap)
				diagnosticStatus := captureExportStatus(diagnostic)
				if timingStatus.PCSampling != nil || diagnosticStatus.PCSampling != nil {
					return errors.New("campaign evidence: latency timing and counter diagnostics cannot collect PC samples")
				}
				timingJournal, err := optimizerCUDAJournal(m.Records.Journals, timingStatus.TargetPID)
				if err != nil {
					return err
				}
				if err := checkOptimizerScopeSession(timingCap, timingJournal, timingStatus.Session); err != nil {
					return fmt.Errorf("campaign evidence: timing scope: %w", err)
				}
				d := recomputed.TrialEvidence
				if diagnosticStatus.TargetPID <= 0 || d.PID != uint64(diagnosticStatus.TargetPID) {
					return errors.New("campaign evidence: diagnostic evidence is not from the exact target process")
				}
				diagnosticJournal := timeline.Journal{Name: d.Journal, Process: d.PID, Generation: d.Generation}
				if err := checkOptimizerScopeSession(diagnostic, diagnosticJournal, d.Session); err != nil {
					return fmt.Errorf("campaign evidence: diagnostic scope: %w", err)
				}
				provenance["timing_session"] = timingStatus.Session
				provenance["diagnostic_session"] = recomputed.TrialEvidence.Session
				provenance["pc_grid"] = optimizerPCShape(recomputed.TrialEvidence.Grid)
				provenance["pc_block"] = optimizerPCShape(recomputed.TrialEvidence.Block)
				for _, id := range []struct{ sha, session string }{
					{trial.CaptureSHA256, timingStatus.Session},
					{diagnosticSHA, recomputed.TrialEvidence.Session},
					{trial.PCCaptureSHA256, pc.session},
				} {
					if usedRaw[id.sha] || usedSessions[id.session] || !validPCSession(id.session) {
						return errors.New("campaign evidence: PC, diagnostic and timing captures must have distinct raw digests and injector sessions")
					}
					usedRaw[id.sha], usedSessions[id.session] = true, true
				}
				config := optimizerPCConfiguration{
					period: pc.period, runtimeCUPTI: pc.runtimeCUPTI, hardwareBytes: pc.hardwareBytes, launches: pc.launches,
					grid: recomputed.TrialEvidence.Grid, block: recomputed.TrialEvidence.Block,
				}
				if len(result.Samples) == 0 {
					sharedPC = config
				}
				if config != sharedPC {
					return errors.New("campaign evidence: PC sampling period, buffer size, CUPTI version, launch count or geometry differ across trials")
				}
				if err := pc.addProvenance(provenance, trial.PCCaptureSHA256); err != nil {
					return err
				}
			}
			if b := independent.Binding(); b.Valid() {
				provenance["site_window_receipt_sha256"] = b.ReceiptSHA256
				provenance["site_window_verifier_sha256"] = b.VerifierSHA256
			}
			if cubin := campaign.ArtifactSHA256[arm+"_cubin"]; cubin != "" {
				provenance["cubin_sha256"] = cubin
			}
			ns := float64(m.WindowNanos)
			result.Samples = append(result.Samples, benchfmt.Sample{
				Name: "Benchmark" + stage.KernelName, ID: fmt.Sprintf("block-%03d-%s", block.Number, run.Arm),
				Source: "cudaprof campaign", Scope: "full", Operations: 1, Provenance: provenance,
				Measurements: []benchfmt.Measurement{{Unit: "gpu-ns/op", Kind: "device-elapsed", Basis: "total", Value: &ns}},
			})
		}
	}
	if independent.Binding().Valid() {
		if err := independent.CheckBench(result); err != nil {
			return err
		}
	}
	if err := benchfmt.Write(io.Discard, result); err != nil {
		return err
	}
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(result)
}

func verifyOptimizerTrial(report, recomputed *KernelProfileReport, timing campaignMeasurement, run campaignRun, binary string) error {
	got, err := json.Marshal(report)
	if err != nil {
		return err
	}
	want, err := json.Marshal(recomputed)
	if err != nil {
		return err
	}
	if !bytes.Equal(got, want) {
		return errors.New("limiter report differs from the report rebuilt from the diagnostic capture")
	}
	e := recomputed.TrialEvidence
	if e == nil || e.BinarySHA256 != binary || !slices.Equal(e.Command, run.Command) ||
		e.OutputDigest != run.OutputSHA256 || e.DeviceUUID != timing.hardware.uuid ||
		e.DriverVersion != timing.hardware.driver || e.CUDAVersion != timing.hardware.cuda {
		return errors.New("diagnostic capture differs from timing command, binary, output or hardware")
	}
	matched := false
	for _, activity := range timing.Records.Activities {
		if activity.Name != report.KernelName || (activity.Subtype != "" && activity.Subtype != "kernel") {
			continue
		}
		if activity.Grid != e.Grid || activity.Block != e.Block {
			return errors.New("diagnostic launch geometry differs from timing launches")
		}
		matched = true
	}
	if !matched {
		return errors.New("diagnostic kernel absent from timing launches")
	}
	return nil
}
