package receipt

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// ErrSkipCheck is returned by a [Runner] method when running in a partial
// verification mode (such as static-only host verification on a machine
// without a GPU) to record the check in [VerifyReport.Skipped].
var ErrSkipCheck = errors.New("check skipped by runner mode")

// StaticObservation holds the static artifact facts observed when re-running
// [CheckStaticContract] during [Verify].
type StaticObservation struct {
	Verdict Verdict
	Detail  string
	NVIDIA  *NVIDIAExtension
}

// A Runner re-executes the checks named in a [Receipt] against candidate and
// baseline kernel binaries on the local machine.
type Runner interface {
	RunStatic(ctx context.Context, r *Receipt, baseCubin, candCubin []byte) (*StaticObservation, error)
	RunCorrectness(ctx context.Context, r *Receipt, baseCubin, candCubin []byte) (*Correctness, error)
	RunTiming(ctx context.Context, r *Receipt, baseCubin, candCubin []byte) (*Timing, error)
}

// An AssumptionsRunner is a [Runner] that can also re-run the
// [CheckShapeAssumptions] probes. RunAssumptions runs device parity for each
// artifact at every probe in r.AssumptionsCheck.Probes and returns the
// probes each failed. [Verify] treats a receipt listing the check, with a
// runner that does not implement AssumptionsRunner, as a setup error.
type AssumptionsRunner interface {
	Runner
	RunAssumptions(ctx context.Context, r *Receipt, baseCubin, candCubin []byte) (*AssumptionsResults, error)
}

// A FieldResult records whether one receipt field or check agreed during [Verify].
type FieldResult struct {
	Field    string `json:"field"`
	Agree    bool   `json:"agree"`
	Recorded string `json:"recorded,omitempty"`
	Observed string `json:"observed,omitempty"`
	Detail   string `json:"detail,omitempty"`
}

// A ClaimStatus says what an agreeing [Verify] call established about one
// claim of a receipt: its timing, its correctness or its quality. A
// disagreeing report carries no status. [VerifyReport.Quality] is empty,
// not [ClaimNotClaimed], for a receipt with no quality section, so that
// reports on such receipts are unchanged.
type ClaimStatus string

const (
	// ClaimReproduced means the claim's check was re-run during this Verify
	// and reproduced the recorded verdict.
	ClaimReproduced ClaimStatus = "reproduced"
	// ClaimUnverified means the receipt makes the claim but this Verify did
	// not re-run its check, for example in static mode.
	ClaimUnverified ClaimStatus = "unverified"
	// ClaimNotClaimed means the receipt has no section for the claim.
	ClaimNotClaimed ClaimStatus = "not_claimed"
	// ClaimRecomputed means every recorded parity result was recomputed
	// from the bundle's stored outputs, with no GPU, and agreed exactly.
	// Nothing was re-run.
	ClaimRecomputed ClaimStatus = "recomputed"
	// ClaimRefuted means this Verify re-ran the oracles, the candidate and
	// every control through its own driver, and every refuted case failed
	// under every oracle while every control passed it (SLICE1 §7).
	ClaimRefuted ClaimStatus = "refuted"
)

// VerifyReport summarizes field-by-field verification of a [Receipt].
//
// StatusNote states a speedup ("faster in isolation (warm L2), not verified
// end to end") only when Agree is true, Timing is [ClaimReproduced], Quality
// is [ClaimReproduced] or the receipt has no quality section, and the
// receipt verdict is [Pass]. With timing reproduced and quality not, it is
// "quality unverified". A static verify of a PASS receipt reports
// "timing unverified (static)". See VERIFY.md.
type VerifyReport struct {
	Agree       bool        `json:"agree"`
	Mode        string      `json:"mode"`
	Verdict     Verdict     `json:"verdict"`
	StatusNote  string      `json:"status_note,omitempty"`
	Timing      ClaimStatus `json:"timing,omitempty"`
	Correctness ClaimStatus `json:"correctness,omitempty"`
	Quality     ClaimStatus `json:"quality,omitempty"`
	Assumptions []string    `json:"assumptions,omitempty"`
	// AssumptionsCheck is the status of the shape-assumptions claim: whether
	// this verify re-ran the probes.
	AssumptionsCheck ClaimStatus `json:"assumptions_check,omitempty"`
	// Info lists informational lines that do not affect agreement, such as
	// a stated assumption no probe needed.
	Info    []string `json:"info,omitempty"`
	Skipped []string `json:"skipped,omitempty"`
	// For a receipt with a parity section: its claim scope statement, the
	// derived claim assessment, one detection line per detection case,
	// the blobs a full recompute lacked, and the cases a re-run did not
	// cover.
	ClaimScope      string   `json:"claim_scope,omitempty"`
	ClaimAssessment string   `json:"claim_assessment,omitempty"`
	Detection       []string `json:"detection,omitempty"`
	Missing         []string `json:"missing,omitempty"`
	NotRerun        []string `json:"not_rerun,omitempty"`
	// EnvObserved is the verifier's observed env per subject on a re-run,
	// informational only.
	EnvObserved map[string]*EnvObserved `json:"env_observed,omitempty"`
	Fields      []FieldResult           `json:"fields"`
	// Verifier is the program that ran this Verify, for the report only:
	// nothing in the report depends on it or on the tool_sha256 a receipt
	// records, which Info compares with it.
	Verifier *ToolIdentity `json:"verifier,omitempty"`

	noteKey noteKey // what StatusNote says, without its numbers
}

func (vr *VerifyReport) add(field string, agree bool, recorded, observed, detail string) {
	vr.Fields = append(vr.Fields, FieldResult{
		Field:    field,
		Agree:    agree,
		Recorded: recorded,
		Observed: observed,
		Detail:   detail,
	})
	if !agree {
		vr.Agree = false
	}
}

// Verify checks r's binary digests, structural and statistical invariants,
// canonical gate digests, and re-executed checks via runner.
//
// Verify returns a non-nil error only for setup or runner execution errors
// (such as a nil receipt, nil runner, or missing GPU when device gates are
// requested). Tampered digests, schema/statistical inconsistencies, and
// check disagreements are recorded in [VerifyReport.Fields] with Agree=false
// and a nil error.
func Verify(ctx context.Context, r *Receipt, baseCubin, candCubin []byte, runner Runner) (*VerifyReport, error) {
	if r == nil {
		return nil, errors.New("verify receipt: nil receipt")
	}
	if runner == nil {
		return nil, errors.New("verify receipt: nil runner")
	}

	rep := &VerifyReport{
		Agree:       true,
		Mode:        "full",
		Verdict:     r.Verdict,
		Assumptions: r.Assumptions(),
		Verifier:    verifierIdentity(),
	}
	var corrRan, timRan, timSkipped, qualRan, asmRan bool
	var timInfo []string
	pv := newParityVerify(r, runner)
	defer func() {
		// Statuses describe what an agreeing verify established; after a
		// disagreement no claim was reproduced, so none is reported.
		if rep.Agree {
			rep.Timing = claimStatus(r.Timing != nil, timRan)
			rep.Correctness = claimStatus(r.Correctness != nil, corrRan)
			if r.Quality != nil {
				rep.Quality = claimStatus(true, qualRan)
			}
			if pv != nil {
				rep.Correctness = pv.status()
				rep.ClaimAssessment = pv.assessment(rep.Correctness)
			}
			rep.AssumptionsCheck = claimStatus(r.AssumptionsCheck != nil, asmRan)
			rep.Info = append(assumptionsInfo(r, asmRan), timingInfo(r)...)
			rep.Info = append(rep.Info, timInfo...)
			rep.Info = append(rep.Info, toolInfo(r, rep.Verifier)...)
		}
		rep.noteKey = statusNoteKey(r, rep, timSkipped)
		rep.StatusNote = rep.noteKey.render(r)
		if pv != nil && rep.Agree && r.Verdict != Pass {
			// A FAIL receipt never states a speedup; its note is the
			// parity status.
			rep.StatusNote = pv.note(rep.Correctness)
		}
	}()
	if pv != nil {
		if r.ClaimScope != nil {
			rep.ClaimScope = r.ClaimScope.Statement
		}
		rep.Detection = pv.detection()
		defer func() {
			slices.Sort(pv.missing)
			rep.Missing = pv.missing
		}()
	}

	// 1. Verify baseline and candidate binary digests before running any
	// check. A program candidate's digest is checked against its port or
	// the bundle instead.
	if r.Baseline.SHA256 != "" || baseCubin != nil {
		baseHash := DigestBytes(baseCubin)
		rep.add("baseline.sha256", baseHash == r.Baseline.SHA256, r.Baseline.SHA256, baseHash, "")
	}
	if r.Candidate.Kind == "" {
		candHash := DigestBytes(candCubin)
		rep.add("candidate.sha256", candHash == r.Candidate.SHA256, r.Candidate.SHA256, candHash, "")
	}
	if pv != nil {
		if err := pv.checkFiles(rep); err != nil {
			return nil, fmt.Errorf("verify receipt: %w", err)
		}
	}

	// 2. Validate structural, digest, and statistical self-consistency invariants.
	if err := r.Validate(); err != nil {
		rep.add("receipt.validate", false, string(r.Verdict), "INVALID", err.Error())
	} else {
		rep.add("receipt.validate", true, string(r.Verdict), "VALID", "")
	}

	// 3. Verify canonical gate definition digests for all standard gates.
	for i, chk := range r.Checks {
		if want, ok := ExpectedCheckDigest(r, chk.Name); ok {
			rep.add(
				fmt.Sprintf("checks[%d].definition_digest", i),
				chk.DefinitionDigest == want,
				chk.DefinitionDigest,
				want,
				chk.Name,
			)
		}
	}

	if r.Quality != nil {
		want := QualityEvalDigest(r.Quality.EvalSetSHA256, r.Quality.Scorer, r.Quality.Metric, r.Quality.K)
		rep.add("quality.eval_digest", r.Quality.EvalDigest == want, r.Quality.EvalDigest, want, "")
	}

	// 3b and the parity recompute read only bytes, so they run before the
	// early stop. A schema-invalid parity section is not graded.
	if pv != nil && rep.Agree {
		if err := pv.checkInputs(rep); err != nil {
			return nil, fmt.Errorf("verify receipt: %w", err)
		}
		if err := pv.recompute(rep); err != nil {
			return nil, fmt.Errorf("verify receipt: %w", err)
		}
	}

	// If binary hashes do not match the receipt's artifacts or schema validation
	// failed, stop before launching mismatched/tampered code on a device while
	// still returning the disagreement report (exit 1, not setup error).
	if !rep.Agree {
		return rep, nil
	}

	// 4. Re-execute every check named in r.Checks in order.
	for _, chk := range r.Checks {
		switch chk.Name {
		case CheckStaticContract:
			obs, err := runner.RunStatic(ctx, r, baseCubin, candCubin)
			if errors.Is(err, ErrSkipCheck) {
				rep.Mode = "static"
				rep.Skipped = append(rep.Skipped, chk.Name)
				continue
			}
			if err != nil {
				return nil, fmt.Errorf("run %s: %w", chk.Name, err)
			}
			if obs == nil {
				return nil, fmt.Errorf("run %s: nil observation", chk.Name)
			}
			rep.add("checks.static-contract.verdict", obs.Verdict == chk.Verdict, string(chk.Verdict), string(obs.Verdict), obs.Detail)
			if r.Extensions.NVIDIA != nil && obs.NVIDIA != nil {
				compareNVIDIAExtension(rep, r.Extensions.NVIDIA, obs.NVIDIA)
			} else if r.Extensions.NVIDIA != nil && obs.NVIDIA == nil {
				rep.add("extensions.nvidia", false, r.Extensions.NVIDIA.SMTarget, "absent", "runner returned no NVIDIA static facts")
			}

		case CheckDeviceParity:
			if pv != nil {
				ran, err := pv.rerun(ctx, rep, runner)
				if err != nil {
					return nil, fmt.Errorf("run %s: %w", chk.Name, err)
				}
				if !ran {
					rep.Mode = "static"
					rep.Skipped = append(rep.Skipped, chk.Name)
				}
				continue
			}
			obs, err := runner.RunCorrectness(ctx, r, baseCubin, candCubin)
			if errors.Is(err, ErrSkipCheck) {
				rep.Mode = "static"
				rep.Skipped = append(rep.Skipped, chk.Name)
				continue
			}
			if err != nil {
				return nil, fmt.Errorf("run %s: %w", chk.Name, err)
			}
			if obs == nil {
				return nil, fmt.Errorf("run %s: nil correctness observation", chk.Name)
			}
			corrRan = true
			rep.add("checks.device-parity.verdict", obs.Verdict == chk.Verdict, string(chk.Verdict), string(obs.Verdict), obs.Detail)
			if r.Correctness != nil {
				rep.add("correctness.verdict", obs.Verdict == r.Correctness.Verdict, string(r.Correctness.Verdict), string(obs.Verdict), "")
				rep.add("correctness.mismatches", obs.Mismatches == r.Correctness.Mismatches,
					fmt.Sprintf("%d", r.Correctness.Mismatches), fmt.Sprintf("%d", obs.Mismatches), "")
				if r.Correctness.Tolerance.Mode == ToleranceBitExact {
					rep.add("correctness.max_ulp", obs.MaxULP == r.Correctness.MaxULP,
						fmt.Sprintf("%d", r.Correctness.MaxULP), fmt.Sprintf("%d", obs.MaxULP), "")
					rep.add("correctness.max_abs_diff", obs.MaxAbsDiff == r.Correctness.MaxAbsDiff,
						fmt.Sprintf("%g", r.Correctness.MaxAbsDiff), fmt.Sprintf("%g", obs.MaxAbsDiff), "")
				}
			}

		case CheckShapeAssumptions:
			ar, ok := runner.(AssumptionsRunner)
			if !ok {
				return nil, fmt.Errorf("unsupported check %q: runner cannot re-run probes", chk.Name)
			}
			obs, err := ar.RunAssumptions(ctx, r, baseCubin, candCubin)
			if errors.Is(err, ErrSkipCheck) {
				rep.Mode = "static"
				rep.Skipped = append(rep.Skipped, chk.Name)
				continue
			}
			if err != nil {
				return nil, fmt.Errorf("run %s: %w", chk.Name, err)
			}
			if obs == nil {
				return nil, fmt.Errorf("run %s: nil probe results", chk.Name)
			}
			asmRan = true
			// The verdict is recomputed from the observed failing probes
			// under the recorded contracts; the runner's word is not taken.
			obsVerdict, detail := AssumptionsVerdict(r, *obs)
			rep.add("checks.shape-assumptions.verdict", obsVerdict == chk.Verdict, string(chk.Verdict), string(obsVerdict), detail)
			if a := r.AssumptionsCheck; a != nil {
				// For a bit_exact kernel, failing at a given n is deterministic,
				// so the failing sets must match exactly.
				rep.add("assumptions_check.results.baseline", slices.Equal(obs.Baseline.Failing, a.Results.Baseline.Failing),
					fmt.Sprint(a.Results.Baseline.Failing), fmt.Sprint(obs.Baseline.Failing), "")
				rep.add("assumptions_check.results.candidate", slices.Equal(obs.Candidate.Failing, a.Results.Candidate.Failing),
					fmt.Sprint(a.Results.Candidate.Failing), fmt.Sprint(obs.Candidate.Failing), "")
			}

		case CheckPairedTiming:
			obs, err := runner.RunTiming(ctx, r, baseCubin, candCubin)
			if errors.Is(err, ErrSkipCheck) {
				rep.Mode = "static"
				rep.Skipped = append(rep.Skipped, chk.Name)
				timSkipped = true
				continue
			}
			if err != nil {
				return nil, fmt.Errorf("run %s: %w", chk.Name, err)
			}
			if obs == nil {
				return nil, fmt.Errorf("run %s: nil timing observation", chk.Name)
			}
			timRan = true
			// Timing reproduces the verdict (whether the re-measured 95% CI lower
			// bound of every run clears r.Timing.Threshold), not identical raw
			// microsecond numbers.
			obsVerdict := Fail
			if r.Timing != nil && obsClears(obs, r.Timing.Threshold) {
				obsVerdict = Pass
			}
			rep.add("checks.paired-timing.verdict", obsVerdict == chk.Verdict, string(chk.Verdict), string(obsVerdict), "")
			if r.Timing != nil {
				recSummary := fmt.Sprintf("%s (ci95=[%.4f, %.4f], threshold=%.4f)",
					r.Timing.Verdict, r.Timing.CI95[0], r.Timing.CI95[1], r.Timing.Threshold)
				obsSummary := fmt.Sprintf("%s (ci95=[%.4f, %.4f], median=%.4f, base=%.2fus, cand=%.2fus)",
					obsVerdict, obs.CI95[0], obs.CI95[1], obs.MedianSpeedup, obs.BaselineMedianUs, obs.CandidateMedianUs)
				detail := ""
				if obs.DeviceName != "" {
					detail = fmt.Sprintf("device=%s driver=%s", obs.DeviceName, obs.DriverVersion)
				}
				rep.add("timing.verdict", obsVerdict == r.Timing.Verdict, recSummary, obsSummary, detail)
				// The re-timing must run in the recorded L2 mode, with the
				// evidence that mode requires, and with persistence reset.
				obsMode := obs.L2Mode()
				l2Detail := ""
				if err := obs.validateL2(); err != nil {
					l2Detail = err.Error()
				}
				rep.add("timing.l2", obsMode == r.Timing.L2Mode() && l2Detail == "",
					r.Timing.L2Mode(), obsMode, l2Detail)
				rep.add("timing.persistence_reset", obs.PersistenceReset,
					"", strconv.FormatBool(obs.PersistenceReset), "")
				// Timed candidate launches must have been parity-checked
				// during this re-timing, in every run, and all must have passed.
				ppOK, ppObs := obsPostParity(obs)
				rep.add("timing.post_parity", ppOK, "", ppObs, "")
				// A gate-version-3 claim is re-timed in independent runs.
				if r.Timing.GateVersion() == 3 {
					rep.add("timing.runs", len(obs.Runs) >= MinTimingRuns,
						strconv.Itoa(len(r.Timing.Runs)), strconv.Itoa(len(obs.Runs)), "")
					if d := drift(r.Timing, obs); d != "" {
						timInfo = append(timInfo, d)
					}
				}
			}

		case CheckPairedQuality:
			qr, ok := runner.(QualityRunner)
			if !ok {
				rep.Skipped = append(rep.Skipped, chk.Name)
				continue
			}
			obs, err := qr.RunQuality(ctx, r)
			if errors.Is(err, ErrSkipCheck) {
				rep.Skipped = append(rep.Skipped, chk.Name)
				continue
			}
			if err != nil {
				return nil, fmt.Errorf("run %s: %w", chk.Name, err)
			}
			if obs == nil {
				return nil, fmt.Errorf("run %s: nil quality observation", chk.Name)
			}
			qualRan = true
			// Like timing, quality reproduces the verdict (decided with the
			// receipt's min_n and max_drop), not identical scores.
			q := r.Quality
			o := *obs
			o.Metric, o.MinN, o.MaxDrop, o.MaxItemDrop, o.MinBaseMean = q.Metric, q.MinN, q.MaxDrop, q.MaxItemDrop, q.MinBaseMean
			o.Power.PlantedVerdict = DecideQuality(q.Metric, o.N, q.MinN, o.Power.PlantedCI95, q.MaxDrop)
			obsVerdict, _ := o.Decide()
			rep.add("checks.paired-quality.verdict", qualityCheckVerdict(obsVerdict) == chk.Verdict,
				string(chk.Verdict), string(qualityCheckVerdict(obsVerdict)), "")
			rep.add("quality.n", obs.N == q.N, fmt.Sprintf("%d", q.N), fmt.Sprintf("%d", obs.N), "")
			rep.add("quality.verdict", obsVerdict == q.Verdict,
				fmt.Sprintf("%s (mean_delta=%.4g, ci95=[%.4g, %.4g], max_drop=%g)", q.Verdict, q.MeanDelta, q.CI95[0], q.CI95[1], q.MaxDrop),
				fmt.Sprintf("%s (mean_delta=%.4g, ci95=[%.4g, %.4g])", obsVerdict, obs.MeanDelta, obs.CI95[0], obs.CI95[1]), "")

		default:
			return nil, fmt.Errorf("unsupported check %q: no runner registered", chk.Name)
		}
	}

	return rep, nil
}

// obsClears reports whether the CI95 lower bound of every observed run, or
// of the single run when there are no runs, is at least threshold. A NaN
// bound clears nothing; picking the worst run instead would skip a NaN.
func obsClears(obs *Timing, threshold float64) bool {
	if len(obs.Runs) == 0 {
		return obs.CI95[0] >= threshold
	}
	for _, r := range obs.Runs {
		if !(r.CI95[0] >= threshold) {
			return false
		}
	}
	return true
}

// obsPostParity reports whether every run of a re-timing parity-checked at
// least one timed candidate launch and all checked launches passed.
func obsPostParity(obs *Timing) (bool, string) {
	pps := []*PostParity{obs.PostParity}
	if len(obs.Runs) > 0 {
		pps = pps[:0]
		for _, r := range obs.Runs {
			pps = append(pps, r.PostParity)
		}
	}
	ok := true
	var parts []string
	for _, pp := range pps {
		if pp == nil {
			ok = false
			parts = append(parts, "absent")
			continue
		}
		ok = ok && pp.Checked >= 1 && pp.Passed == pp.Checked
		parts = append(parts, fmt.Sprintf("%d/%d passed", pp.Passed, pp.Checked))
	}
	return ok, strings.Join(parts, ", ")
}

// drift reports, for information, re-timed run medians outside the
// recorded range widened by the recorded spread on each side. The verifying
// machine may differ, so drift is not a disagreement: the claim reproduced
// is the verdict.
func drift(rec, obs *Timing) string {
	if rec.BetweenRun == nil || len(obs.Runs) == 0 {
		return ""
	}
	b, o := *rec.BetweenRun, SummarizeRuns(obs.Runs)
	lo, hi := b.MinMedian*(1-b.Spread), b.MaxMedian*(1+b.Spread)
	if o.MinMedian >= lo && o.MaxMedian <= hi {
		return ""
	}
	return fmt.Sprintf("drift: verify medians %.4f–%.4f outside recorded range %.4f–%.4f", o.MinMedian, o.MaxMedian, b.MinMedian, b.MaxMedian)
}

// timingInfo flags recorded runs whose results are bitwise identical under
// different seeds: they were not independent.
func timingInfo(r *Receipt) []string {
	if r.Timing == nil {
		return nil
	}
	runs := r.Timing.Runs
	for i := range runs {
		for j := range i {
			a, b := runs[i], runs[j]
			a.Seed, b.Seed = 0, 0
			if a.BaselineMedianUs == b.BaselineMedianUs && a.CandidateMedianUs == b.CandidateMedianUs &&
				a.MedianSpeedup == b.MedianSpeedup && a.CI95 == b.CI95 {
				return []string{fmt.Sprintf("runs identical: not independent (runs[%d] and runs[%d])", j, i)}
			}
		}
	}
	return nil
}

// assumptionsInfo returns the informational assumption lines for r: that
// the probes were listed but not re-run (static mode), and each stated
// assumption no failing probe needed; or, when the contracts state
// assumptions and r has no shape-assumptions section (gate version 2),
// that they were stated only.
func assumptionsInfo(r *Receipt, ran bool) []string {
	if r.AssumptionsCheck != nil {
		var info []string
		if !ran && slices.ContainsFunc(r.Checks, func(c Check) bool { return c.Name == CheckShapeAssumptions }) {
			info = append(info, "assumptions unverified (static)")
		}
		return append(info, r.UnrequiredAssumptions()...)
	}
	if len(r.Assumptions()) > 0 {
		return []string{"assumptions stated, not checked"}
	}
	return nil
}

func claimStatus(present, ran bool) ClaimStatus {
	switch {
	case !present:
		return ClaimNotClaimed
	case ran:
		return ClaimReproduced
	default:
		return ClaimUnverified
	}
}

// statusNote returns the qualification printed after an agreeing verify. Only
// a reproduced timing claim on a PASS receipt yields a speedup statement.
func statusNoteKey(r *Receipt, rep *VerifyReport, timSkipped bool) noteKey {
	switch {
	case !rep.Agree:
		return noteKey{}
	case r.Verdict != Pass:
		return noteKey{kind: "rejected"}
	case rep.Timing == ClaimReproduced:
		// A speedup bought with an unverified quality cost is not stated.
		if r.Quality != nil && rep.Quality != ClaimReproduced {
			return noteKey{kind: "quality_unverified"}
		}
		k := r.statusNoteKey()
		if k.kind == "faster" && r.Quality != nil && r.Quality.Metric.Proxy() {
			// A proxy-only quality cost is stated as one.
			k.proxy = string(r.Quality.Metric)
		}
		return k
	case timSkipped:
		return noteKey{kind: "unverified_static"}
	default:
		return noteKey{kind: "unverified"}
	}
}

func compareNVIDIAExtension(rep *VerifyReport, rec, obs *NVIDIAExtension) {
	rep.add("extensions.nvidia.sm_target", obs.SMTarget == rec.SMTarget, rec.SMTarget, obs.SMTarget, "")
	compareNVIDIAFacts(rep, "extensions.nvidia.baseline", rec.Baseline, obs.Baseline)
	compareNVIDIAFacts(rep, "extensions.nvidia.candidate", rec.Candidate, obs.Candidate)
}

func compareNVIDIAFacts(rep *VerifyReport, prefix string, rec, obs NVIDIAKernelFacts) {
	rep.add(prefix+".registers", obs.Registers == rec.Registers,
		fmt.Sprintf("%d", rec.Registers), fmt.Sprintf("%d", obs.Registers), "")
	rep.add(prefix+".param_bytes", obs.ParamBytes == rec.ParamBytes,
		fmt.Sprintf("%d", rec.ParamBytes), fmt.Sprintf("%d", obs.ParamBytes), "")
	rep.add(prefix+".param_count", obs.ParamCount == rec.ParamCount,
		fmt.Sprintf("%d", rec.ParamCount), fmt.Sprintf("%d", obs.ParamCount), "")
	rep.add(prefix+".shared_bytes", obs.SharedBytes == rec.SharedBytes,
		fmt.Sprintf("%d", rec.SharedBytes), fmt.Sprintf("%d", obs.SharedBytes), "")
	rep.add(prefix+".req_ntid", obs.ReqNTID == rec.ReqNTID,
		fmt.Sprintf("%v", rec.ReqNTID), fmt.Sprintf("%v", obs.ReqNTID), "")
	rep.add(prefix+".required_align", slices.Equal(obs.RequiredAlign, rec.RequiredAlign),
		fmt.Sprintf("%v", rec.RequiredAlign), fmt.Sprintf("%v", obs.RequiredAlign), "")
	rep.add(prefix+".encodings_verified", obs.EncodingsVerified == rec.EncodingsVerified,
		fmt.Sprintf("%v", rec.EncodingsVerified), fmt.Sprintf("%v", obs.EncodingsVerified), "")
	rep.add(prefix+".contract_complete", obs.ContractComplete == rec.ContractComplete,
		fmt.Sprintf("%v", rec.ContractComplete), fmt.Sprintf("%v", obs.ContractComplete), "")
	rep.add(prefix+".launch_ok", obs.LaunchOK == rec.LaunchOK,
		fmt.Sprintf("%v", rec.LaunchOK), fmt.Sprintf("%v", obs.LaunchOK), "")
	if rec.SASSParity != "" || obs.SASSParity != "" {
		rep.add(prefix+".sass_parity", obs.SASSParity == rec.SASSParity, rec.SASSParity, obs.SASSParity, "")
	}
	if rec.MisalignedControl != "" || obs.MisalignedControl != "" {
		rep.add(prefix+".misaligned_control", obs.MisalignedControl == rec.MisalignedControl,
			rec.MisalignedControl, obs.MisalignedControl, "")
	}
}
