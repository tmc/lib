package expguard

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

// Repeatability verdicts.
const (
	VerdictProvenBound   = "PROVEN_BOUND"
	VerdictInsufficientN = "INSUFFICIENT_N"
	VerdictDiverged      = "DIVERGED"
	VerdictVoidEnv       = "VOID_ENV"
)

// BinomialBound holds the exact Clopper-Pearson one-sided upper failure-rate
// bound and statistical stopping verdict for k failures in n valid trials.
type BinomialBound struct {
	Runs        int     `json:"runs"`
	Failures    int     `json:"failures"`
	Confidence  float64 `json:"confidence"`
	MaxFailRate float64 `json:"max_fail_rate"`
	Rate        float64 `json:"rate"`
	UpperBound  float64 `json:"upper_bound"`
	RunsNeeded  int     `json:"runs_needed"`
	Verdict     string  `json:"verdict"`
	ExitCode    int     `json:"exit_code"`
}

// EvaluateRepeatability computes the exact Clopper-Pearson upper failure bound
// for failures divergences across runs valid trials at confidence (default 0.95)
// against maxFailRate (default 0.10).
//
// Small clean trial counts such as 0/3 yield UpperBound ≈ 0.6316 and return
// [VerdictInsufficientN] with [ExitBlocked] (4), never a pass.
func EvaluateRepeatability(failures, runs int, maxFailRate, confidence float64) BinomialBound {
	if maxFailRate <= 0 || maxFailRate >= 1 {
		maxFailRate = DefaultMaxFailRate
	}
	if confidence <= 0 || confidence >= 1 {
		confidence = DefaultConfidence
	}
	needed := MinCleanRuns(maxFailRate, confidence)
	if runs <= 0 || failures < 0 || failures > runs {
		return BinomialBound{
			Runs:        max(runs, 0),
			Failures:    max(failures, 0),
			Confidence:  confidence,
			MaxFailRate: maxFailRate,
			UpperBound:  1.0,
			RunsNeeded:  needed,
			Verdict:     VerdictInsufficientN,
			ExitCode:    ExitBlocked,
		}
	}

	upper := ClopperPearsonUpper(failures, runs, confidence)
	rate := float64(failures) / float64(runs)

	verdict := VerdictInsufficientN
	code := ExitBlocked
	switch {
	case failures > 0:
		verdict = VerdictDiverged
		code = ExitBlocked
	case upper <= maxFailRate:
		verdict = VerdictProvenBound
		code = ExitOK
	}

	return BinomialBound{
		Runs:        runs,
		Failures:    failures,
		Confidence:  confidence,
		MaxFailRate: maxFailRate,
		Rate:        rate,
		UpperBound:  upper,
		RunsNeeded:  needed,
		Verdict:     verdict,
		ExitCode:    code,
	}
}

// MinCleanRuns returns ceil(ln(1-confidence) / ln(1-maxFailRate)), the minimum
// number of 0-failure trials needed to prove failure rate <= maxFailRate at the
// requested confidence.
func MinCleanRuns(maxFailRate, confidence float64) int {
	if maxFailRate <= 0 || maxFailRate >= 1 {
		maxFailRate = DefaultMaxFailRate
	}
	if confidence <= 0 || confidence >= 1 {
		confidence = DefaultConfidence
	}
	alpha := 1.0 - confidence
	n := math.Ceil(math.Log(alpha) / math.Log1p(-maxFailRate))
	return max(int(n), 1)
}

// ClopperPearsonUpper computes the exact one-sided Clopper-Pearson upper
// confidence bound on the binomial failure probability p for k failures in n
// trials at confidence level (1 - alpha).
func ClopperPearsonUpper(failures, runs int, confidence float64) float64 {
	if runs <= 0 || failures >= runs {
		return 1.0
	}
	if failures < 0 {
		failures = 0
	}
	if confidence <= 0 || confidence >= 1 {
		confidence = DefaultConfidence
	}
	alpha := 1.0 - confidence
	if failures == 0 {
		return -math.Expm1(math.Log(alpha) / float64(runs))
	}
	// Invert P(X <= failures | runs, p) = alpha via bisection on (0, 1).
	// P(X <= k | n, p) is continuous and strictly decreasing in p for 0 <= k < n.
	lo, hi := 0.0, 1.0
	for range 80 {
		mid := 0.5 * (lo + hi)
		if binomialCDF(failures, runs, mid) > alpha {
			lo = mid
		} else {
			hi = mid
		}
	}
	return 0.5 * (lo + hi)
}

func binomialCDF(k, n int, p float64) float64 {
	if p <= 0 {
		return 1.0
	}
	if p >= 1 {
		if k >= n {
			return 1.0
		}
		return 0.0
	}
	lnP := math.Log(p)
	ln1mP := math.Log1p(-p)
	var sum float64
	for i := 0; i <= k; i++ {
		term := lnChoose(n, i) + float64(i)*lnP + float64(n-i)*ln1mP
		sum += math.Exp(term)
	}
	return min(sum, 1.0)
}

// FisherExactP computes the exact two-sided Fisher contingency-table p-value
// comparing kA failures in nA trials against kB failures in nB trials by
// summing all hypergeometric outcomes whose probability is <= P(X = kA).
func FisherExactP(kA, nA, kB, nB int) float64 {
	if nA <= 0 || nB <= 0 || kA < 0 || kA > nA || kB < 0 || kB > nB {
		return 1.0
	}
	totalK := kA + kB
	totalN := nA + nB
	if totalK == 0 || totalK == totalN {
		return 1.0
	}
	lnDenom := lnChoose(totalN, totalK)
	lnObs := lnChoose(nA, kA) + lnChoose(nB, kB) - lnDenom
	minX := max(0, totalK-nB)
	maxX := min(nA, totalK)

	// Allow 1e-12 log-space slack so exact symmetric mirror tables are never
	// dropped due to 1-ULP Lgamma rounding.
	threshold := lnObs + 1e-12
	var pSum float64
	for x := minX; x <= maxX; x++ {
		lnP := lnChoose(nA, x) + lnChoose(nB, totalK-x) - lnDenom
		if lnP <= threshold {
			pSum += math.Exp(lnP)
		}
	}
	return min(1.0, pSum)
}

// ArmFailureCounts holds (failures, runs) for two-arm Fisher comparison.
type ArmFailureCounts struct {
	Failures int `json:"failures"`
	Runs     int `json:"runs"`
}

// TrialExecution carries the output of one fresh-process repeatability trial.
type TrialExecution struct {
	OutputSHA256  string
	CapturePath   string
	Snapshot      *diff.Snapshot
	ParityReceipt *parity.Receipt
	RunSummary    *RunSummary
}

// TrialResult records the outcome of one trial in [RepeatabilityReport].
type TrialResult struct {
	Trial         int          `json:"trial"`
	Status        string       `json:"status"` // "clean", "diverged", "guard_killed", "void_env", "child_failed"
	OutputSHA256  string       `json:"output_sha256,omitempty"`
	Diverged      bool         `json:"diverged,omitempty"`
	GuardExitCode int          `json:"guard_exit_code"`
	ChildExitCode int          `json:"child_exit_code"`
	CapturePath   string       `json:"capture_path,omitempty"`
	HoldReasons   []HoldReason `json:"hold_reasons,omitempty"`
}

// RepeatabilityConfig configures fresh-process repeatability trials and
// automatic divergence diffing.
type RepeatabilityConfig struct {
	Runs            int
	MaxFailRate     float64
	Confidence      float64
	MinMemAvailGiB  float64
	DisableMemFloor bool

	Command         []string
	Env             []string
	Dir             string
	OutDir          string
	HashFile        string
	ReceiptFile     string
	CaptureFile     string
	CaptureDiff     bool
	StopOnFail      bool
	MaxRunDuration  time.Duration
	SessionDeadline time.Time

	CompareArm *ArmFailureCounts
	Admission  *AdmissionConfig
	Host       HostProvider
	GPU        GPUProvider
	Now        func() time.Time

	// ExecTrial optionally overrides child process execution in unit tests while
	// exercising the full hash-comparison, void-env, and automatic diff.Compare
	// pipeline.
	ExecTrial func(ctx context.Context, trial int, trialDir string) (TrialExecution, error)

	// DiffHook optionally observes or customizes clean-vs-diverged snapshot
	// comparison; when nil, diff.Compare(cleanSnap, nil, divergedSnap) is used.
	DiffHook func(cleanSnap, divergedSnap *diff.Snapshot) (*diff.Diff, error)
}

// RepeatabilityReport summarizes R fresh-process repeatability trials.
type RepeatabilityReport struct {
	Verdict               string        `json:"verdict"`
	ExitCode              int           `json:"exit_code"`
	BaselineSHA256        string        `json:"baseline_sha256,omitempty"`
	ValidRuns             int           `json:"valid_runs"`
	Failures              int           `json:"failures"`
	VoidRuns              int           `json:"void_runs"`
	Bound                 BinomialBound `json:"bound"`
	FisherP               *float64      `json:"fisher_p,omitempty"`
	FirstDivergedTrial    int           `json:"first_diverged_trial,omitempty"`
	DivergenceDiff        *diff.Diff    `json:"divergence_diff,omitempty"`
	DivergenceAgentReport string        `json:"divergence_agent_report,omitempty"`
	Trials                []TrialResult `json:"trials"`
}

// RunRepeatability spawns cfg.Runs fresh processes under [RunGuarded] (or
// cfg.ExecTrial), enforces the 12 GiB MemAvailable floor, hashes each trial's
// output against Trial 1, automatically invokes [diff.Compare] on the first
// clean-vs-diverged capture pair, and evaluates the exact Clopper-Pearson bound.
func RunRepeatability(ctx context.Context, cfg RepeatabilityConfig) (*RepeatabilityReport, error) {
	if cfg.Runs <= 0 {
		return nil, errors.New("expguard: runs must be >= 1")
	}
	if cfg.ExecTrial == nil && len(cfg.Command) == 0 {
		return nil, errors.New("expguard: command or ExecTrial is required")
	}

	floorGiB := cfg.MinMemAvailGiB
	if !cfg.DisableMemFloor && floorGiB <= 0 {
		floorGiB = DefaultRepeatFloorGiB
	}
	floorKiB := uint64(math.Round(floorGiB * kibPerGiB))

	if cfg.Admission != nil {
		adm := *cfg.Admission
		if adm.OutDir == "" {
			adm.OutDir = cfg.OutDir
		}
		if adm.Host == nil {
			adm.Host = cfg.Host
		}
		if adm.GPU == nil {
			adm.GPU = cfg.GPU
		}
		if _, err := CheckAdmission(ctx, adm); err != nil {
			return nil, err
		}
	}

	if strings.TrimSpace(cfg.OutDir) != "" {
		if err := os.MkdirAll(cfg.OutDir, 0o755); err != nil {
			return nil, fmt.Errorf("mkdir %s: %w", cfg.OutDir, err)
		}
	}

	rep := &RepeatabilityReport{}
	var (
		baselineHash string
		baselineSnap *diff.Snapshot
		seriesUUID   string
		killedFloor  bool
	)

	diffFn := cfg.DiffHook
	if diffFn == nil {
		diffFn = func(cleanSnap, divergedSnap *diff.Snapshot) (*diff.Diff, error) {
			return diff.Compare(cleanSnap, nil, divergedSnap), nil
		}
	}

	for trial := 1; trial <= cfg.Runs; trial++ {
		var trialDir string
		if strings.TrimSpace(cfg.OutDir) != "" {
			trialDir = filepath.Join(cfg.OutDir, fmt.Sprintf("run-%02d", trial))
		}

		execOut, err := executeRepeatTrial(ctx, cfg, trial, trialDir, floorGiB)
		if err != nil {
			return nil, err
		}

		tr := TrialResult{
			Trial:       trial,
			CapturePath: execOut.CapturePath,
		}
		rs := execOut.RunSummary
		if rs != nil {
			tr.GuardExitCode = rs.GuardExitCode
			tr.ChildExitCode = rs.ChildExitCode
			tr.HoldReasons = rs.HoldReasons
		}

		// Classify environment / floor / child failures before hash comparison so
		// guard kills are never counted as clean or silent divergence.
		if rs != nil && (rs.KilledByFloor || rs.GuardExitCode == ExitMemFloorKilled ||
			(!cfg.DisableMemFloor && floorKiB > 0 && rs.Memory.MinMemAvailStatus == diff.StatusMeasured && uint64(math.Round(rs.Memory.MinMemAvailGiB*kibPerGiB)) < floorKiB)) {
			tr.Status = "guard_killed"
			tr.GuardExitCode = ExitMemFloorKilled
			addHold(&tr.HoldReasons, HoldMemFloor)
			rep.VoidRuns++
			killedFloor = true
			rep.Trials = append(rep.Trials, tr)
			break
		}
		if rs != nil && (rs.TimedOut || rs.InteriorGaps > 0 || rs.ErrorCount > 0 || rs.ForeignAppCount > 0 || rs.SwPowerCapDeltaNS != 0) {
			tr.Status = "void_env"
			if tr.GuardExitCode == ExitOK {
				tr.GuardExitCode = ExitBlocked
			}
			rep.VoidRuns++
			rep.Trials = append(rep.Trials, tr)
			break
		}
		if rs != nil && strings.TrimSpace(rs.GPUUUID) != "" {
			u := strings.TrimSpace(rs.GPUUUID)
			if seriesUUID == "" {
				seriesUUID = u
			} else if u != seriesUUID {
				tr.Status = "void_env"
				tr.GuardExitCode = ExitBlocked
				addHold(&tr.HoldReasons, HoldGPUUUID)
				rep.VoidRuns++
				rep.Trials = append(rep.Trials, tr)
				break
			}
		}
		if rs != nil && rs.ChildExitCode != 0 {
			tr.Status = "child_failed"
			rep.VoidRuns++
			rep.Trials = append(rep.Trials, tr)
			break
		}

		hash := strings.TrimSpace(execOut.OutputSHA256)
		if hash == "" && execOut.ParityReceipt != nil {
			hash = strings.TrimSpace(execOut.ParityReceipt.CaptureSHA256)
		}
		if hash == "" {
			return nil, fmt.Errorf("expguard: trial %d produced empty output digest", trial)
		}
		tr.OutputSHA256 = hash

		snap := resolveTrialSnapshot(trial, execOut, floorGiB)

		rep.ValidRuns++
		if baselineHash == "" {
			baselineHash = hash
			rep.BaselineSHA256 = hash
			baselineSnap = snap
			if execOut.ParityReceipt != nil && !execOut.ParityReceipt.Passed {
				tr.Status = "diverged"
				tr.Diverged = true
				rep.Failures++
				rep.FirstDivergedTrial = trial
			} else {
				tr.Status = "clean"
			}
		} else if hash != baselineHash || (execOut.ParityReceipt != nil && !execOut.ParityReceipt.Passed) {
			tr.Status = "diverged"
			tr.Diverged = true
			rep.Failures++
			if rep.FirstDivergedTrial == 0 {
				rep.FirstDivergedTrial = trial
				markSnapshotDiverged(snap, hash, baselineHash)
				if baselineSnap != nil && snap != nil {
					d, dErr := diffFn(baselineSnap, snap)
					if dErr != nil {
						return nil, fmt.Errorf("diff clean vs diverged trial %d: %w", trial, dErr)
					}
					rep.DivergenceDiff = d
					rep.DivergenceAgentReport = parity.RenderAgent(d, parity.RenderOptions{})
				}
			}
		} else {
			tr.Status = "clean"
		}

		rep.Trials = append(rep.Trials, tr)
		if tr.Diverged && cfg.StopOnFail {
			break
		}
	}

	rep.Bound = EvaluateRepeatability(rep.Failures, rep.ValidRuns, cfg.MaxFailRate, cfg.Confidence)
	if cfg.CompareArm != nil && rep.ValidRuns > 0 {
		p := FisherExactP(rep.Failures, rep.ValidRuns, cfg.CompareArm.Failures, cfg.CompareArm.Runs)
		rep.FisherP = &p
	}

	if rep.VoidRuns > 0 {
		rep.Verdict = VerdictVoidEnv
		if killedFloor {
			rep.ExitCode = ExitMemFloorKilled
		} else {
			rep.ExitCode = ExitBlocked
		}
	} else {
		rep.Verdict = rep.Bound.Verdict
		rep.ExitCode = rep.Bound.ExitCode
	}

	if strings.TrimSpace(cfg.OutDir) != "" {
		if err := writeJSONFile(filepath.Join(cfg.OutDir, "repeatability.json"), rep); err != nil {
			return rep, err
		}
		if rep.DivergenceDiff != nil {
			if err := writeJSONFile(filepath.Join(cfg.OutDir, "divergence-diff.json"), rep.DivergenceDiff); err != nil {
				return rep, err
			}
			_ = os.WriteFile(filepath.Join(cfg.OutDir, "divergence-agent.txt"), []byte(rep.DivergenceAgentReport), 0o644)
		}
	}
	return rep, nil
}

func executeRepeatTrial(ctx context.Context, cfg RepeatabilityConfig, trial int, trialDir string, floorGiB float64) (TrialExecution, error) {
	if cfg.ExecTrial != nil {
		return cfg.ExecTrial(ctx, trial, trialDir)
	}
	env := os.Environ()
	if cfg.Env != nil {
		env = append([]string(nil), cfg.Env...)
	}
	if trialDir != "" {
		env = append(env, "EXPGUARD_TRIAL_DIR="+trialDir)
	}
	env = append(env, fmt.Sprintf("EXPGUARD_TRIAL=%d", trial))

	sum, err := RunGuarded(ctx, GuardConfig{
		Arm:             fmt.Sprintf("run-%02d", trial),
		Command:         cfg.Command,
		Env:             env,
		Dir:             cfg.Dir,
		OutDir:          trialDir,
		FloorGiB:        floorGiB,
		DisableMemFloor: cfg.DisableMemFloor,
		MaxDuration:     cfg.MaxRunDuration,
		SessionDeadline: cfg.SessionDeadline,
		Host:            cfg.Host,
		GPU:             cfg.GPU,
		Now:             cfg.Now,
	})
	if err != nil {
		return TrialExecution{}, err
	}
	out := TrialExecution{RunSummary: sum}
	if sum.KilledByFloor || sum.TimedOut || sum.ChildExitCode != 0 {
		return out, nil
	}

	resolvePath := func(p string) string {
		if p == "" {
			return ""
		}
		if !filepath.IsAbs(p) && trialDir != "" {
			cand := filepath.Join(trialDir, p)
			if _, statErr := os.Stat(cand); statErr == nil {
				return cand
			}
		}
		return p
	}

	if hp := resolvePath(cfg.HashFile); hp != "" {
		h, hErr := parity.SHA256File(hp)
		if hErr != nil {
			return out, fmt.Errorf("hash trial %d output %s: %w", trial, hp, hErr)
		}
		out.OutputSHA256 = h
	}
	if rp := resolvePath(cfg.ReceiptFile); rp != "" {
		b, rErr := os.ReadFile(rp)
		if rErr != nil {
			return out, fmt.Errorf("read trial %d receipt %s: %w", trial, rp, rErr)
		}
		var r parity.Receipt
		if uErr := unmarshalJSONStrict(b, &r); uErr != nil {
			return out, fmt.Errorf("parse trial %d receipt %s: %w", trial, rp, uErr)
		}
		out.ParityReceipt = &r
		if out.OutputSHA256 == "" {
			out.OutputSHA256 = r.CaptureSHA256
		}
	}
	if cp := resolvePath(cfg.CaptureFile); cp != "" {
		out.CapturePath = cp
	} else if cfg.CaptureDiff && trialDir != "" {
		cand := filepath.Join(trialDir, "capture.pprof")
		if _, statErr := os.Stat(cand); statErr == nil {
			out.CapturePath = cand
		}
	}
	if out.OutputSHA256 == "" && trialDir != "" {
		if h, hErr := parity.SHA256File(filepath.Join(trialDir, "run.log")); hErr == nil {
			out.OutputSHA256 = h
		}
	}
	return out, nil
}

func resolveTrialSnapshot(trial int, execOut TrialExecution, floorGiB float64) *diff.Snapshot {
	if execOut.Snapshot != nil {
		cp := *execOut.Snapshot
		return &cp
	}
	if execOut.CapturePath != "" {
		if f, err := os.Open(execOut.CapturePath); err == nil {
			capData, rErr := cudaprof.Read(f)
			_ = f.Close()
			if rErr == nil {
				capSHA, _ := parity.SHA256File(execOut.CapturePath)
				var floorPtr *float64
				if floorGiB > 0 {
					v := floorGiB
					floorPtr = &v
				}
				return parity.SnapshotFromCapture(capData, parity.SnapshotOptions{
					Label:         fmt.Sprintf("run-%02d", trial),
					CaptureSHA256: capSHA,
					MemFloorGiB:   floorPtr,
					ParityReceipt: execOut.ParityReceipt,
				})
			}
		}
	}
	snap := &diff.Snapshot{
		Label: fmt.Sprintf("run-%02d", trial),
	}
	if floorGiB > 0 {
		v := floorGiB
		snap.MemFloorGiB = &v
		snap.UnifiedMemory = true
	}
	if rs := execOut.RunSummary; rs != nil {
		w := rs.ProcessWallMS
		snap.ProcessWallMS = &w
		snap.Memory = rs.Memory
		snap.Telemetry = rs.Telemetry
	}
	allFin := true
	zero := 0.0
	snap.Parity = &diff.ParityInput{
		Status:       diff.StatusMeasured,
		Passed:       true,
		FirstDiffPos: -1,
		OutsideFrac:  &zero,
		AllFinite:    &allFin,
		Detail:       fmt.Sprintf("trial %d sha256=%s", trial, execOut.OutputSHA256),
	}
	return snap
}

func markSnapshotDiverged(snap *diff.Snapshot, gotHash, baseHash string) {
	if snap == nil {
		return
	}
	allFin := true
	one := 1.0
	snap.Parity = &diff.ParityInput{
		Status:       diff.StatusMeasured,
		Passed:       false,
		FirstDiffPos: 0,
		OutsideFrac:  &one,
		AllFinite:    &allFin,
		Detail:       fmt.Sprintf("output sha256=%s diverged from trial 1 (%s)", gotHash, baseHash),
	}
}

func unmarshalJSONStrict(data []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	return dec.Decode(dst)
}
