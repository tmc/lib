package kernelfuzz

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cmd/internal/windowattest"
	"github.com/tmc/lib/nvidia/x/compile/batchargmax"
	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

// OptimizerEvidence records the inputs and results of the limiter promotion
// check. Digests bind the consumed bytes, while provenance comes from the
// producer of the benchmark samples.
type OptimizerEvidence struct {
	SourceRecipe            string                  `json:"source_recipe,omitempty"`
	PCComparison            *pairedLoadPCComparison `json:"pc_comparison,omitempty"`
	BenchSHA256             string                  `json:"bench_sha256"`
	ArtifactKey             string                  `json:"artifact_key,omitempty"`
	BaselineArtifactSHA256  string                  `json:"baseline_artifact_sha256,omitempty"`
	CandidateArtifactSHA256 string                  `json:"candidate_artifact_sha256,omitempty"`
	BaselineReports         []string                `json:"baseline_reports,omitempty"`
	CandidateReports        []string                `json:"candidate_reports,omitempty"`
	Comparison              *limiter.Comparison     `json:"comparison,omitempty"`
	BaselineActions         []limiter.Action        `json:"baseline_actions,omitempty"`
	PlannedBaselinePTX      string                  `json:"planned_baseline_ptx_sha256,omitempty"`
	PlannedBaselineSHA256   string                  `json:"planned_baseline_sha256,omitempty"`
	PlannedBaselineLimiter  limiter.Limiter         `json:"planned_baseline_limiter,omitempty"`
	SiteWindow              *windowattest.Binding   `json:"site_window,omitempty"`
}

// EvaluateOptimizerCandidate adds a limiter promotion check to the ordinary
// host and ABBA gates. Reports are raw cudaprof kernel JSON documents, in
// per-arm trial order. A nil bench records a pending attempt.
func EvaluateOptimizerCandidate(ctx context.Context, req GateRequest, bench, advice []byte, baseline, candidate [][]byte) (HillClimbEntry, error) {
	return evaluateOptimizerCandidate(ctx, req, bench, advice, baseline, candidate, nil, windowattest.Evidence{})
}

func evaluateOptimizerCandidate(ctx context.Context, req GateRequest, bench, advice []byte, baseline, candidate [][]byte, plan *OptimizerPlan, proof windowattest.Evidence) (HillClimbEntry, error) {
	entry, err := EvaluateCandidate(ctx, req, nil)
	if err != nil || entry.Verdict != PendingGPU || bench == nil {
		return entry, err
	}
	run, err := benchfmt.Decode(bytes.NewReader(bench))
	if err != nil {
		return HillClimbEntry{}, err
	}
	if plan != nil {
		if !proof.Binding().Valid() {
			entry.Reason = "independent site window verification required for planned optimizer promotion"
			return entry, nil
		}
		if plan.SourceRecipe != "" && proof.Binding().PairedLoadEvidenceSHA256 == "" {
			return HillClimbEntry{}, fmt.Errorf("paired-load promotion requires independent PC evidence authentication")
		}
		if err := proof.CheckBench(run); err != nil {
			return HillClimbEntry{}, err
		}
	}
	stage2, err := importCudaprofReceipt(bench, advice, req.KernelName, plan != nil)
	if err != nil {
		return HillClimbEntry{}, err
	}
	entry = evaluateTiming(entry, stage2)
	if entry.Verdict != Accepted {
		return entry, nil
	}
	entry.Optimizer = &OptimizerEvidence{BenchSHA256: contract.SHA256Hex(bench)}
	if plan != nil {
		b := proof.Binding()
		entry.Optimizer.SiteWindow = &b
		entry.Optimizer.SourceRecipe = plan.SourceRecipe
		want := plan.BaselinePTXSHA256
		if entry.Stage1.CubinSHA256 != "" {
			want = plan.BaselineCubinSHA256
		}
		entry.Optimizer.PlannedBaselinePTX = plan.BaselinePTXSHA256
		entry.Optimizer.PlannedBaselineSHA256 = want
		entry.Optimizer.PlannedBaselineLimiter = plan.Action.Relieves
	}
	for _, report := range baseline {
		entry.Optimizer.BaselineReports = append(entry.Optimizer.BaselineReports, contract.SHA256Hex(report))
	}
	for _, report := range candidate {
		entry.Optimizer.CandidateReports = append(entry.Optimizer.CandidateReports, contract.SHA256Hex(report))
	}
	if err := compareOptimizerReports(entry.Optimizer, entry.Stage1, entry.Stage2, run, baseline, candidate); err != nil {
		entry.Verdict, entry.Reason = RejectedLimiter, err.Error()
	}
	return entry, nil
}

func compareOptimizerReports(e *OptimizerEvidence, stage1 *GateReceipt, stage2 *GPUReceipt, run benchfmt.Run, baseline, candidate [][]byte) error {
	var arms [2][]*limiter.Verdict
	seen := map[string]bool{}
	artifactKey, artifactDigest := checkedArtifact(stage1)
	if artifactKey == "" {
		return fmt.Errorf("optimizer promotion requires checked candidate cubin or PTX bytes")
	}
	e.ArtifactKey, e.CandidateArtifactSHA256 = artifactKey, artifactDigest
	for i, sample := range run.Samples {
		if _, claimsCubin := sample.Provenance["cubin_sha256"]; claimsCubin && artifactKey != "cubin_sha256" {
			return fmt.Errorf("trial %d claims executed cubin bytes but the host gate did not check a candidate cubin", i+1)
		}
		arm := 0
		reports, digests := baseline, e.BaselineReports
		if sample.Provenance["arm"] == "B" {
			arm = 1
			reports, digests = candidate, e.CandidateReports
			if sample.Provenance[artifactKey] != artifactDigest {
				return fmt.Errorf("trial %d lacks the checked candidate artifact digest (%s)", i+1, artifactKey)
			}
		} else {
			digest := sample.Provenance[artifactKey]
			if !isSHA256(digest) || (e.BaselineArtifactSHA256 != "" && e.BaselineArtifactSHA256 != digest) {
				return fmt.Errorf("trial %d lacks a consistent baseline artifact digest (%s)", i+1, artifactKey)
			}
			e.BaselineArtifactSHA256 = digest
		}
		if e.PlannedBaselinePTX != "" {
			want := e.PlannedBaselinePTX
			if arm == 1 {
				want = stage1.PTXSHA256
			}
			if sample.Provenance["ptx_sha256"] != want {
				return fmt.Errorf("trial %d does not match proposed PTX digest", i+1)
			}
			if arm == 0 && e.BaselineArtifactSHA256 != e.PlannedBaselineSHA256 {
				return fmt.Errorf("trial %d does not match proposed baseline artifact digest", i+1)
			}
		}
		j := len(arms[arm])
		if j >= len(reports) || digests[j] != sample.Provenance["limiter_report_sha256"] || seen[digests[j]] {
			return fmt.Errorf("trial %d lacks a distinct matching limiter report digest", i+1)
		}
		seen[digests[j]] = true

		var report struct {
			Validity   *advise.Validity `json:"validity"`
			KernelName string           `json:"kernel_name"`
			DeviceName string           `json:"device_name"`
			Arch       string           `json:"arch"`
			Limiter    *limiter.Verdict `json:"limiter"`
		}
		if err := json.Unmarshal(reports[j], &report); err != nil {
			return fmt.Errorf("trial %d limiter report: %w", i+1, err)
		}
		v := report.Limiter
		if report.DeviceName != stage2.DeviceName || report.Arch != stage1.TargetArch ||
			report.KernelName == "" || (arm == 1 && report.KernelName != stage1.KernelName) ||
			(j > 0 && report.KernelName != arms[arm][0].Kernel) ||
			v == nil || v.Kernel != report.KernelName {
			return fmt.Errorf("trial %d limiter report device, target, or kernel does not match", i+1)
		}
		if report.Validity == nil || report.Validity.CaptureError != "" ||
			report.Validity.LivenessControls.Passed <= 0 || report.Validity.LivenessControls.Failed != 0 ||
			len(report.Validity.UnfinalizedChildPIDs) != 0 ||
			report.Validity.Contention.Status != "uncontended" || report.Validity.Contention.HostCPUContended ||
			report.Validity.Contention.ForeignIntervals > 0 || len(report.Validity.Contention.ForeignPIDs) != 0 {
			return fmt.Errorf("trial %d limiter report has insufficient capture validity", i+1)
		}
		if err := validateOptimizerVerdict(v); err != nil {
			return fmt.Errorf("trial %d limiter report: %w", i+1, err)
		}
		arms[arm] = append(arms[arm], v)
	}
	if len(arms[0]) != len(baseline) || len(arms[1]) != len(candidate) ||
		len(arms[0]) < 2 || len(arms[1]) < 2 {
		return fmt.Errorf("need one limiter report per trial and at least two per arm")
	}
	baseMode := arms[0][0].Limiter
	if e.SourceRecipe == batchargmax.PairedLoad {
		for _, verdict := range arms[0] {
			if verdict.Limiter != limiter.Latency {
				return fmt.Errorf("paired-load baseline reports do not consistently diagnose latency")
			}
		}
		pc, err := comparePairedLoadPC(run)
		if err != nil {
			return err
		}
		e.PCComparison = pc
		e.BaselineActions = arms[0][0].Actions
		if !optimizerQualified(e, stage1) {
			return fmt.Errorf("paired-load PC evidence differs from the checked campaign")
		}
		return nil
	}
	for _, arm := range arms {
		for _, verdict := range arm {
			if !comparableLimiterSignal(baseMode, arms[0][0], verdict) {
				return fmt.Errorf("baseline limiter %q lacks comparable measurements in both arms", baseMode)
			}
		}
	}
	comparison, err := limiter.Compare(arms[0], arms[1])
	if err != nil {
		return err
	}
	e.Comparison = comparison
	e.BaselineActions = arms[0][0].Actions
	if !finite(e.Comparison.Speedup) {
		e.Comparison = nil
		return fmt.Errorf("limiter comparison overflowed")
	}
	if e.PlannedBaselineLimiter != "" && e.Comparison.Base != e.PlannedBaselineLimiter {
		return fmt.Errorf("feedback does not match proposed baseline limiter")
	}
	if !optimizerQualified(e, stage1) {
		return fmt.Errorf("limiter evidence must agree within both arms and show a faster kernel with a changed limiter and baseline score relief beyond noise")
	}
	return nil
}

func validateOptimizerVerdict(v *limiter.Verdict) error {
	if !knownLimiter(v.Limiter) || !finite(v.Confidence) || v.Confidence <= 0 || v.Confidence > 1 {
		return fmt.Errorf("unknown or unqualified limiter")
	}
	scores := map[limiter.Limiter]bool{}
	for _, s := range v.Scores {
		if !knownLimiter(s.Limiter) || scores[s.Limiter] || !finite(s.Score) || s.Score < 0 || s.Score > math.MaxFloat64/4 {
			return fmt.Errorf("invalid or duplicate limiter score %q", s.Limiter)
		}
		scores[s.Limiter] = true
	}
	if !scores[v.Limiter] {
		return fmt.Errorf("missing score for limiter %q", v.Limiter)
	}
	seen := map[string]bool{}
	for _, x := range v.Evidence {
		if x.Name == "" || seen[x.Name] || !finite(x.Value) || !finite(x.Fraction) || !finite(x.Ceiling) || math.Abs(x.Value) > math.MaxFloat64/4 || math.Abs(x.Fraction) > math.MaxFloat64/4 {
			return fmt.Errorf("invalid or duplicate evidence %q", x.Name)
		}
		if x.Name == "duration" && (x.Unit != "ns" || x.Value <= 0) {
			return fmt.Errorf("duration must be positive nanoseconds")
		}
		seen[x.Name] = true
	}
	if !seen["duration"] {
		return fmt.Errorf("missing duration evidence")
	}
	return nil
}

// Some latency-family scores are present even when their inputs are absent.
// Require evidence for the quantity, rather than treating missing signals as relief.
func comparableLimiterSignal(mode limiter.Limiter, base, other *limiter.Verdict) bool {
	var names []string
	switch mode {
	case limiter.MemoryBandwidth:
		names = []string{"dram_bandwidth"}
	case limiter.L2:
		names = []string{"l2_throughput"}
	case limiter.Issue:
		names = []string{"issue_active"}
	case limiter.TensorPipe:
		names = []string{"tensor_pipe"}
	case limiter.Barrier, limiter.Latency:
		hasSamples := func(v *limiter.Verdict) bool {
			return !slices.Contains(v.Unavailable, "stalls") && slices.ContainsFunc(v.Evidence, func(e limiter.Evidence) bool {
				return strings.HasPrefix(e.Name, "stall.") && e.Basis == limiter.BasisSampled && e.Value > 0
			})
		}
		return hasSamples(base) && hasSamples(other)
	case limiter.Occupancy:
		names = []string{"achieved_occupancy", "sm_active", "ctas_per_sm"}
	}

	found := false
	for _, name := range names {
		get := func(v *limiter.Verdict) *limiter.Evidence {
			for _, e := range v.Evidence {
				if e.Name == name {
					return &e
				}
			}
			return nil
		}
		a, b := get(base), get(other)
		if a == nil && b == nil {
			continue
		}
		if a == nil || b == nil || a.Basis == "" || a.Basis == limiter.BasisUnverified ||
			a.Basis != b.Basis || a.Unit != b.Unit || a.Ceiling != b.Ceiling || !slices.Equal(a.Metrics, b.Metrics) {
			return false
		}
		found = true
	}
	return found
}

func knownLimiter(l limiter.Limiter) bool {
	return slices.Contains([]limiter.Limiter{limiter.MemoryBandwidth, limiter.L2, limiter.Issue,
		limiter.TensorPipe, limiter.Latency, limiter.Occupancy, limiter.Barrier}, l)
}

func checkedArtifact(stage1 *GateReceipt) (key, digest string) {
	if stage1 == nil {
		return "", ""
	}
	switch {
	case stage1.CubinSHA256 != "":
		return "cubin_sha256", stage1.CubinSHA256
	case stage1.PTXSHA256 != "":
		return "ptx_sha256", stage1.PTXSHA256
	}
	return "", ""
}

func optimizerQualified(e *OptimizerEvidence, stage1 *GateReceipt) bool {
	key, digest := checkedArtifact(stage1)
	if e == nil || len(e.BaselineReports) < 2 ||
		len(e.BaselineReports) != len(e.CandidateReports) || !isSHA256(e.BenchSHA256) ||
		e.ArtifactKey != key || e.CandidateArtifactSHA256 != digest ||
		!isSHA256(e.BaselineArtifactSHA256) || !isSHA256(e.CandidateArtifactSHA256) {
		return false
	}
	baseLimiter := e.PlannedBaselineLimiter
	switch e.SourceRecipe {
	case "":
		if e.PCComparison != nil || !limiterMoved(e.Comparison) {
			return false
		}
		baseLimiter = e.Comparison.Base
	case batchargmax.PairedLoad:
		if e.Comparison != nil || e.SiteWindow == nil || !e.SiteWindow.Valid() ||
			e.SiteWindow.PairedLoadEvidenceSHA256 == "" || baseLimiter != limiter.Latency || !pairedLoadPCQualified(e.PCComparison) ||
			len(e.PCComparison.Baseline) != len(e.BaselineReports) || len(e.PCComparison.Target) != len(e.CandidateReports) {
			return false
		}
	default:
		return false
	}
	if e.planned() {
		if !isSHA256(e.PlannedBaselinePTX) || e.PlannedBaselineLimiter != baseLimiter || e.PlannedBaselineSHA256 != e.BaselineArtifactSHA256 {
			return false
		}
	}
	seen := map[string]bool{}
	for _, digest := range slices.Concat(e.BaselineReports, e.CandidateReports) {
		if !isSHA256(digest) || seen[digest] {
			return false
		}
		seen[digest] = true
	}
	return true
}

func (e *OptimizerEvidence) planned() bool {
	return e.PlannedBaselinePTX != "" || e.PlannedBaselineLimiter != "" || e.PlannedBaselineSHA256 != ""
}

func (entry HillClimbEntry) siteWindowQualified() bool {
	e := entry.Optimizer
	if e == nil {
		return entry.siteWindowDigest == ""
	}
	if e.planned() {
		return e.SiteWindow != nil && e.SiteWindow.Valid() &&
			entry.siteWindowDigest != "" && entry.siteWindowDigest == entry.siteAcceptanceDigest()
	}
	return e.SiteWindow == nil && entry.siteWindowDigest == ""
}

// siteAcceptanceDigest binds the in-process authority to the evaluated
// result. The caller and the ledger assign timestamp and attempt separately.
func (entry HillClimbEntry) siteAcceptanceDigest() string {
	entry.Attempt, entry.Timestamp = 0, nil
	data, err := json.Marshal(entry)
	if err != nil {
		return ""
	}
	return contract.SHA256Hex(data)
}

func isSHA256(s string) bool {
	b, err := hex.DecodeString(s)
	return err == nil && len(b) == 32 && s == strings.ToLower(s)
}

func limiterMoved(c *limiter.Comparison) bool {
	return c != nil && knownLimiter(c.Base) && knownLimiter(c.Candidate) &&
		c.BaseAgreement == 1 && c.CandidateAgreement == 1 &&
		c.LimiterChanged && c.Base != c.Candidate &&
		c.Duration.Name == "duration" && c.Duration.Base > 0 && c.Duration.Candidate > 0 &&
		c.BaseLimiter.Name == "score."+string(c.Base) &&
		improvedBeyondNoise(c.Duration) && improvedBeyondNoise(c.BaseLimiter)
}

func improvedBeyondNoise(c limiter.Change) bool {
	return finite(c.Base) && finite(c.Candidate) && finite(c.Delta) && finite(c.Noise) &&
		c.Base >= 0 && c.Candidate >= 0 && c.Noise >= 0 && c.Moved &&
		c.Delta == c.Candidate-c.Base && -c.Delta > c.Noise
}
