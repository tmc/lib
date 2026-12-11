package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

const hillclimbUsage = "usage: cudaprof hillclimb -cohort sm_XX[a|f] -kernel name -launch contract.json -base cubin -candidate cubin -ledger cohort.jsonl [-evidence step.json]"

const hillclimbEvidenceVersion = "cudaprof-hillclimb-evidence/v1"

type hillclimbOptions struct {
	cohort, kernel, launch, base, candidate, evidence, ledger string
}

type hillclimbEvidence struct {
	Schema  string           `json:"schema"`
	Cohort  string           `json:"cohort"`
	Receipt json.RawMessage  `json:"receipt"`
	AB      []timing.Block   `json:"abba_wall_ns"`
	AA      []timing.Block   `json:"aa_wall_ns"`
	Base    hillclimbProfile `json:"base"`
	Target  hillclimbProfile `json:"candidate"`
}

type hillclimbProfile struct {
	CubinSHA256 string             `json:"cubin_sha256"`
	Verdicts    []*limiter.Verdict `json:"verdicts"`
	Stallmap    *stallmap.Map      `json:"stallmap"`
}

type hillclimbEntry struct {
	Schema          string          `json:"schema"`
	Cohort          string          `json:"cohort"`
	Kernel          string          `json:"kernel"`
	BaseSHA256      string          `json:"base_sha256,omitempty"`
	CandidateSHA256 string          `json:"candidate_sha256,omitempty"`
	Stage           int             `json:"stage"`
	Promoted        bool            `json:"promoted"`
	GPUSeconds      int             `json:"evaluator_gpu_seconds"`
	DeadEnd         string          `json:"dead_end,omitempty"`
	Details         string          `json:"details,omitempty"`
	EvidenceSHA256  string          `json:"evidence_sha256,omitempty"`
	ReceiptSHA256   string          `json:"receipt_sha256,omitempty"`
	Before          limiter.Limiter `json:"limiter_before,omitempty"`
	After           limiter.Limiter `json:"limiter_after,omitempty"`
	Speedup         float64         `json:"speedup,omitempty"`
	Timing          *timing.Verdict `json:"abba_wall,omitempty"`
	Relief          *limiter.Change `json:"limiter_relief,omitempty"`
	Action          *limiter.Action `json:"steering_action,omitempty"`
	Stall           *hillclimbStall `json:"stall_relief,omitempty"`
	Provenance      string          `json:"provenance"`
}

type hillclimbStall struct {
	Reason            string  `json:"reason"`
	HotPC             uint64  `json:"base_hot_pc"`
	BaselineFraction  float64 `json:"baseline_fraction"`
	CandidateFraction float64 `json:"candidate_fraction"`
}

type hillclimbStatic func(string, string, string, receipt.LaunchContract) ([]byte, *kernelcheck.StaticResult, error)

func runHillclimb(args []string, stdout, stderr io.Writer) error {
	var o hillclimbOptions
	fs := flag.NewFlagSet("hillclimb", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprintln(stderr, hillclimbUsage)
		fmt.Fprintln(stderr, "Evaluates retained evidence. No CUDA launches or activation.")
		fmt.Fprintln(stderr, "Evidence JSON keys: schema, cohort, receipt, abba_wall_ns, aa_wall_ns, base, candidate.")
		fmt.Fprintln(stderr, "Timing blocks have A1, B1, B2, A2 nanosecond fields. Profiles hold cubin_sha256, verdicts and stallmap.")
		fs.PrintDefaults()
	}
	fs.StringVar(&o.cohort, "cohort", "", "compute architecture for this ledger row")
	fs.StringVar(&o.kernel, "kernel", "", "kernel entry point in both cubins")
	fs.StringVar(&o.launch, "launch", "", "launch contract JSON")
	fs.StringVar(&o.base, "base", "", "baseline cubin")
	fs.StringVar(&o.candidate, "candidate", "", "candidate cubin")
	fs.StringVar(&o.ledger, "ledger", "", "JSONL file to append")
	fs.StringVar(&o.evidence, "evidence", "", hillclimbEvidenceVersion+" JSON for Stage 2")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	sm, err := cuda.ParseSM(o.cohort)
	if fs.NArg() != 0 || err != nil ||
		o.kernel == "" || o.launch == "" || o.base == "" || o.candidate == "" || o.ledger == "" {
		return errors.New(hillclimbUsage)
	}
	o.cohort = sm.Target()
	var launch receipt.LaunchContract
	if _, err := readHillclimbJSON(o.launch, &launch); err != nil {
		return fmt.Errorf("hillclimb launch contract: %w", err)
	}
	if err := launch.Validate(); err != nil {
		return fmt.Errorf("hillclimb launch contract: %w", err)
	}
	result := evaluateHillclimb(o, launch, checkHillclimbCubin, func() (hillclimbEvidence, []byte, error) {
		var e hillclimbEvidence
		if o.evidence == "" {
			return e, nil, errors.New("no Stage 2 evidence supplied")
		}
		body, err := readHillclimbJSON(o.evidence, &e)
		return e, body, err
	})
	if err := appendHillclimb(o, result); err != nil {
		return fmt.Errorf("hillclimb ledger: %w", err)
	}
	return json.NewEncoder(stdout).Encode(result)
}

// Decode the checked bytes, so opcode semantics do not depend on a sibling
// listing selected by the caller.
func checkHillclimbCubin(path, _, kernel string, launch receipt.LaunchContract) ([]byte, *kernelcheck.StaticResult, error) {
	cubin, err := kernelcheck.ReadCubin(path)
	if err != nil {
		return nil, nil, err
	}
	result, err := kernelcheck.CheckStatic(cubin, "", kernel, launch)
	return cubin, result, err
}

func readHillclimbJSON(path string, dst any) ([]byte, error) {
	const limit = 32 << 20
	b, err := traceReadBounded(path, limit)
	if err != nil {
		return nil, err
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return nil, err
	}
	if err := dec.Decode(new(json.RawMessage)); err != io.EOF {
		return nil, errors.New("expected one JSON document")
	}
	return b, nil
}

func evaluateHillclimb(o hillclimbOptions, launch receipt.LaunchContract, check hillclimbStatic, loadEvidence func() (hillclimbEvidence, []byte, error)) hillclimbEntry {
	result := hillclimbEntry{
		Schema: "cudaprof-hillclimb-step/v1", Cohort: o.cohort, Kernel: o.kernel, Stage: 1,
		Provenance: "host static check",
	}
	reject := func(reason, details string) hillclimbEntry {
		result.DeadEnd, result.Details = reason, details
		return result
	}
	checkImage := func(path string) (string, *kernelcheck.StaticResult, error) {
		b, r, err := check(path, "", o.kernel, launch)
		if err != nil {
			return "", nil, err
		}
		if r == nil || r.Kernel != o.kernel || r.Target != o.cohort {
			return "", nil, errors.New("kernel or static target does not match the cohort")
		}
		if !r.Facts.EncodingsVerified || !r.Facts.ContractComplete || !r.Facts.LaunchOK {
			return "", nil, fmt.Errorf("static contract rejected: %s", strings.Join(r.Diagnostics, "; "))
		}
		return receipt.DigestBytes(b), r, nil
	}
	candidate, candStatic, err := checkImage(o.candidate)
	if err != nil {
		return reject("candidate_static_rejected", err.Error())
	}
	result.CandidateSHA256 = candidate
	base, baseStatic, err := checkImage(o.base)
	if err != nil {
		return reject("baseline_static_rejected", err.Error())
	}
	result.BaseSHA256 = base
	if !reflect.DeepEqual(baseStatic.Args, candStatic.Args) {
		return reject("abi_mismatch", "baseline and candidate have different parameter descriptors")
	}
	if base == candidate {
		return reject("identical_cubin", "baseline and candidate bytes are identical")
	}

	result.Stage = 2
	result.Provenance = "imported timing and profile evidence; device measurements were not rerun"
	e, raw, err := loadEvidence()
	if err != nil {
		return reject("stage2_evidence_unavailable", err.Error())
	}
	result.EvidenceSHA256 = receipt.DigestBytes(raw)
	if e.Schema != hillclimbEvidenceVersion || e.Cohort != o.cohort {
		return reject("evidence_identity_mismatch", "evidence schema or cohort differs")
	}
	r, err := receipt.Parse(e.Receipt)
	if err != nil {
		return reject("invalid_kernel_receipt", err.Error())
	}
	canonical, err := r.MarshalIndent()
	if err != nil {
		return reject("invalid_kernel_receipt", err.Error())
	}
	if r.Baseline.SHA256 != base || r.Candidate.SHA256 != candidate ||
		r.Baseline.Kernel != o.kernel || r.Candidate.Kernel != o.kernel ||
		!reflect.DeepEqual(r.Baseline.Launch, launch) || !reflect.DeepEqual(r.Candidate.Launch, launch) {
		return reject("receipt_identity_mismatch", "receipt does not bind both checked artifacts and their launch contract")
	}
	result.ReceiptSHA256 = receipt.DigestBytes(canonical)
	if r.Verdict != receipt.Pass || r.Correctness == nil || r.Correctness.Mismatches != 0 || r.Timing == nil ||
		r.Timing.MedianSpeedup <= 1 || r.Timing.CI95[0] <= 1 || r.Timing.CandidateMedianUs >= r.Timing.BaselineMedianUs ||
		r.Timing.OrderRandomization != receipt.OrderInterleavedPCG64 {
		return reject("receipt_not_improved", "receipt requires passing parity and an improvement above 1× at the lower confidence bound under the standard interleaved protocol")
	}

	for _, gate := range []struct{ name, digest string }{
		{receipt.CheckStaticContract, receipt.StaticContractGateDigest()},
		{receipt.CheckDeviceParity, receipt.DeviceParityGateDigest(*r.Correctness)},
		{receipt.CheckPairedTiming, receipt.PairedTimingGateDigest(*r.Timing)},
	} {
		if !slices.ContainsFunc(r.Checks, func(check receipt.Check) bool {
			return check.Name == gate.name && check.DefinitionDigest == gate.digest && check.Verdict == receipt.Pass
		}) {
			return reject("receipt_gate_mismatch", "receipt lacks the standard "+gate.name+" evidence")
		}
	}

	v, err := hillclimbWallVerdict(e.AB, e.AA)
	if err != nil {
		return reject("invalid_abba", err.Error())
	}
	result.Timing = &v
	result.Speedup = v.MedianA / v.MedianB
	if v.Outcome != timing.Faster || v.MedianB >= v.MedianA || v.Wins != len(e.AB) {
		return reject("wall_time_not_improved", "wall time did not improve in every ABBA block beyond the A/A floor and sign gate")
	}
	for i, b := range e.AB {
		if b.B1 >= b.A1 || b.B2 >= b.A2 {
			return reject("wall_time_not_improved", fmt.Sprintf("wall time did not improve in both pairs of block %d", i+1))
		}
	}

	for i, profile := range []hillclimbProfile{e.Base, e.Target} {
		want := [2]string{base, candidate}[i]
		if err := checkHillclimbProfile(profile, o.kernel, o.cohort, want); err != nil {
			return reject("invalid_profile", err.Error())
		}
	}
	if e.Base.Stallmap.Device != e.Target.Stallmap.Device || e.Base.Stallmap.Device != r.Timing.DeviceName {
		return reject("profile_device_mismatch", "stall maps and receipt must identify the same device name")
	}
	comp, err := limiter.Compare(e.Base.Verdicts, e.Target.Verdicts)
	if err != nil {
		return reject("invalid_limiter", err.Error())
	}
	result.Before, result.After = comp.Base, comp.Candidate
	result.Relief = &comp.BaseLimiter
	if !comp.LimiterChanged || comp.BaseAgreement != 1 || comp.CandidateAgreement != 1 ||
		!comp.BaseLimiter.Moved || comp.BaseLimiter.Delta >= 0 {
		return reject("limiter_not_relieved", "repeated verdicts must agree on a bottleneck shift and show baseline limiter relief beyond repeat noise")
	}
	j := slices.IndexFunc(comp.Changes, func(change limiter.Change) bool {
		return change.Name == "score."+string(comp.Candidate)
	})
	if j < 0 {
		return reject("replacement_limiter_unmeasured", "the candidate bottleneck needs a comparable score in both arms")
	}
	if comp.Changes[j].Candidate > comp.BaseLimiter.Base {
		return reject("replacement_limiter_regression", "candidate limiter score exceeds the baseline bottleneck score")
	}
	for _, action := range e.Base.Verdicts[0].Actions {
		if action.ID != "" && action.Relieves == comp.Base {
			result.Action = &action
			break
		}
	}
	if result.Action == nil {
		return reject("no_steering_action", "baseline verdict does not identify a ranked action for the bottleneck")
	}
	stall := compareHillclimbStallmaps(e.Base.Stallmap, e.Target.Stallmap)
	result.Stall = &stall
	if stall.Reason == "" || stall.CandidateFraction >= stall.BaselineFraction {
		return reject("stall_not_relieved", "baseline hotspot stall share did not decrease")
	}
	result.Promoted = true
	return result
}

func hillclimbWallVerdict(ab, aa []timing.Block) (timing.Verdict, error) {
	const minBlocks, maxBlocks = 6, 100
	if len(ab) < minBlocks || len(aa) < minBlocks || len(ab) > maxBlocks || len(aa) > maxBlocks {
		return timing.Verdict{}, fmt.Errorf("need %d–%d blocks each for A/B and A/A", minBlocks, maxBlocks)
	}
	for _, block := range slices.Concat(ab, aa) {
		for _, n := range []float64{block.A1, block.B1, block.B2, block.A2} {
			if !(n >= 1 && n <= math.MaxInt64) {
				return timing.Verdict{}, errors.New("wall sample is outside the positive nanosecond range")
			}
		}
	}
	return timing.Judge(ab, aa, 0.05)
}

func checkHillclimbProfile(p hillclimbProfile, kernel, cohort, digest string) error {
	m := p.Stallmap
	if p.CubinSHA256 != digest || m == nil || m.Schema != stallmap.Schema ||
		"sha256:"+m.CubinSHA256 != digest || m.Kernel != kernel || m.Arch != cohort || m.Device == "" {
		return errors.New("profile and stall map must bind the checked cubin, kernel, device and cohort")
	}
	if len(p.Verdicts) < 2 || len(p.Verdicts) > 100 || m.TotalSamples == 0 || m.UnknownSamples != 0 || len(m.PCs) == 0 {
		return errors.New("need repeated limiter verdicts and sampled, located PCs")
	}
	for _, v := range p.Verdicts {
		if v == nil || v.Kernel != kernel || !(v.Confidence > 0 && v.Confidence <= 1) || !knownHillclimbLimiter(v.Limiter) {
			return errors.New("limiter verdict has unknown limiter, kernel or confidence")
		}
		seen := make(map[limiter.Limiter]bool)
		for _, s := range v.Scores {
			if !knownHillclimbLimiter(s.Limiter) || !(s.Score >= 0 && s.Score <= 1) || seen[s.Limiter] {
				return errors.New("invalid or duplicate limiter score")
			}
			seen[s.Limiter] = true
		}
		if !seen[v.Limiter] {
			return errors.New("limiter verdict lacks a score for its bottleneck")
		}
	}
	seen := make(map[uint64]bool, len(m.PCs))
	left := m.TotalSamples
	for _, pc := range m.PCs {
		if seen[pc.Offset] || pc.Samples > left || (pc.Samples != 0 && pc.Opcode == "") {
			return errors.New("invalid stall map PC identity or total")
		}
		seen[pc.Offset] = true
		left -= pc.Samples
		unassigned := pc.Samples
		for reason, n := range pc.Stalls {
			name, known := limiter.ReasonName(reason)
			if !known || name != reason || n > unassigned {
				return errors.New("invalid PC stall reason count")
			}
			unassigned -= n
		}
		if unassigned != 0 {
			return errors.New("PC stall breakdown omits samples")
		}
	}
	if left != 0 {
		return errors.New("stall map total omits PCs")
	}
	return nil
}

func knownHillclimbLimiter(l limiter.Limiter) bool {
	switch l {
	case limiter.MemoryBandwidth, limiter.L2, limiter.Issue, limiter.TensorPipe, limiter.Latency, limiter.Occupancy, limiter.Barrier:
		return true
	}
	return false
}

func compareHillclimbStallmaps(base, candidate *stallmap.Map) hillclimbStall {
	var result hillclimbStall
	var maxCount uint64
	for _, pc := range base.PCs {
		for reason, count := range pc.Stalls {
			if reason == "selected" || count == 0 {
				continue
			}
			if count > maxCount || (count == maxCount && (pc.Offset < result.HotPC ||
				(pc.Offset == result.HotPC && reason < result.Reason))) {
				result.HotPC, result.Reason, maxCount = pc.Offset, reason, count
			}
		}
	}
	if result.Reason == "" {
		return result
	}
	fraction := func(m *stallmap.Map) float64 {
		var count uint64
		for _, pc := range m.PCs {
			count += pc.Stalls[result.Reason]
		}
		return float64(count) / float64(m.TotalSamples)
	}
	result.BaselineFraction = fraction(base)
	result.CandidateFraction = fraction(candidate)
	return result
}

func appendHillclimb(o hillclimbOptions, result hillclimbEntry) error {
	ledger, err := filepath.Abs(o.ledger)
	if err != nil {
		return err
	}
	before, err := os.Stat(ledger)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if before != nil && !before.Mode().IsRegular() {
		return errors.New("ledger must be a regular file")
	}
	for _, input := range []string{o.base, o.candidate, o.launch, o.evidence} {
		if input == "" {
			continue
		}
		abs, err := filepath.Abs(input)
		if err != nil {
			return err
		}
		info, _ := os.Stat(input)
		if ledger == abs || (before != nil && info != nil && os.SameFile(before, info)) {
			return errors.New("ledger aliases an input")
		}
	}
	line, err := json.Marshal(result)
	if err != nil {
		return err
	}
	line = append(line, '\n')
	f, err := os.OpenFile(ledger, os.O_RDWR|os.O_CREATE|os.O_APPEND, 0600)
	if err != nil {
		return err
	}
	info, err := f.Stat()
	if err != nil {
		f.Close()
		return err
	}
	if info.Size() > 0 {
		var tail [1]byte
		if _, err := f.ReadAt(tail[:], info.Size()-1); err != nil {
			f.Close()
			return err
		}
		if tail[0] != '\n' {
			f.Close()
			return errors.New("ledger has an incomplete final line")
		}
	}
	if _, err := f.Write(line); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
