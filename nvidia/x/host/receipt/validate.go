package receipt

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"
	"time"
)

var hostPathMarkers = []string{
	"/Users/",
	"/home/",
	"/Volumes/",
	`C:\Users\`,
	"/var/folders/",
}

func containsHostPath(s string) (string, bool) {
	for _, m := range hostPathMarkers {
		if strings.Contains(s, m) {
			return m, true
		}
	}
	return "", false
}

func isFinitePositive(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0) && x > 0
}

func isFiniteNonNegative(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0) && x >= 0
}

func isPowerOfTwo(n int) bool {
	return n > 0 && (n&(n-1)) == 0
}

// Validate checks that g is a well-formed [GridRule].
func (g GridRule) Validate() error {
	switch g.Mode {
	case GridCeilDiv1D:
		if g.ElemsPerProgram <= 0 {
			return fmt.Errorf("ceil_div_1d grid requires elems_per_program > 0, got %d", g.ElemsPerProgram)
		}
		if g.Dims != ([3]uint32{}) {
			return fmt.Errorf("ceil_div_1d grid must not set fixed dims %v", g.Dims)
		}
		if g.TileM != 0 || g.TileN != 0 {
			return fmt.Errorf("ceil_div_1d grid must not set tile_m/tile_n (%d, %d)", g.TileM, g.TileN)
		}
	case GridFixed:
		if g.Dims[0] == 0 || g.Dims[1] == 0 || g.Dims[2] == 0 {
			return fmt.Errorf("fixed grid requires positive dims, got %v", g.Dims)
		}
		if g.ElemsPerProgram != 0 || g.TileM != 0 || g.TileN != 0 {
			return errors.New("fixed grid must not set elems_per_program or tile_m/tile_n")
		}
	case GridTile2D:
		if g.TileM <= 0 || g.TileN <= 0 {
			return fmt.Errorf("tile_2d grid requires positive tile_m and tile_n, got (%d, %d)", g.TileM, g.TileN)
		}
		if g.ElemsPerProgram != 0 || g.Dims != ([3]uint32{}) {
			return errors.New("tile_2d grid must not set elems_per_program or fixed dims")
		}
	default:
		return fmt.Errorf("unknown grid mode %q", g.Mode)
	}
	return nil
}

// Validate checks that lc has positive launch dimensions, valid grid rules,
// non-negative parameter offset, and valid argument descriptors.
func (lc LaunchContract) Validate() error {
	if err := lc.Grid.Validate(); err != nil {
		return fmt.Errorf("grid: %w", err)
	}
	if lc.Block[0] == 0 || lc.Block[1] == 0 || lc.Block[2] == 0 {
		return fmt.Errorf("block dimensions must be positive, got %v", lc.Block)
	}
	if lc.Cluster != nil {
		if lc.Cluster[0] == 0 || lc.Cluster[1] == 0 || lc.Cluster[2] == 0 {
			return fmt.Errorf("cluster dimensions must be positive, got %v", *lc.Cluster)
		}
	}
	if lc.ParamOffset < 0 {
		return fmt.Errorf("param_offset %d must be non-negative", lc.ParamOffset)
	}
	for i, a := range lc.Args {
		switch a.Kind {
		case ArgGlobalPtr, ArgScalar, ArgTensorMap:
		default:
			return fmt.Errorf("args[%d]: unknown kind %q", i, a.Kind)
		}
		if a.SizeBytes < 0 {
			return fmt.Errorf("args[%d]: negative size_bytes %d", i, a.SizeBytes)
		}
		if a.AlignBytes < 0 || (a.AlignBytes > 0 && !isPowerOfTwo(a.AlignBytes)) {
			return fmt.Errorf("args[%d]: align_bytes %d must be 0 or a power of two", i, a.AlignBytes)
		}
		if m, bad := containsHostPath(a.Name); bad {
			return fmt.Errorf("args[%d].name contains host path %q", i, m)
		}
	}
	for i, a := range lc.Assumes {
		if a.Param != "n" {
			return fmt.Errorf("assumes[%d]: unknown param %q", i, a.Param)
		}
		if a.MultipleOf <= 0 {
			return fmt.Errorf("assumes[%d]: multiple_of=%d must be positive", i, a.MultipleOf)
		}
	}
	return nil
}

func (ka KernelArtifact) validate(role string) error {
	if !ValidDigest(ka.SHA256) {
		return fmt.Errorf("%s.sha256: invalid sha256 digest %q", role, ka.SHA256)
	}
	if ka.SourceHint != "" {
		if strings.ContainsAny(ka.SourceHint, `/\`) || ka.SourceHint == "." || ka.SourceHint == ".." || strings.Contains(ka.SourceHint, "..") {
			return fmt.Errorf("%s.source_hint %q must be a plain basename without path separators", role, ka.SourceHint)
		}
	}
	if ka.Kind != "" {
		// A program subject is run through the driver; nothing checks a
		// kernel symbol or launch contract for it.
		if ka.Kernel != "" || !reflect.ValueOf(ka.Launch).IsZero() {
			return fmt.Errorf("%s: kind %q with kernel or launch", role, ka.Kind)
		}
		return ka.validateRun(role, ka.SHA256)
	}
	if err := ka.RunFields.validateRun(role, ka.SHA256); err != nil {
		return err
	}
	if strings.TrimSpace(ka.Kernel) == "" || strings.ContainsAny(ka.Kernel, " \t\r\n") {
		return fmt.Errorf("%s.kernel %q must be a non-empty symbol name", role, ka.Kernel)
	}
	if err := ka.Launch.Validate(); err != nil {
		return fmt.Errorf("%s.launch: %w", role, err)
	}
	return nil
}

// boundFormats are the format names a [BoundPrecision] may use: the dtype
// vocabulary, plus tf32.
var boundFormats = []string{
	"f64", "f32", "f16", "bf16", "f8e4m3", "f8e5m2", "f6e3m2", "f6e2m3", "f4e2m1",
	"i64", "i32", "i16", "i8", "u64", "u32", "u16", "u8", "bool", "tf32",
}

func (b *BoundRef) validate() error {
	if !ValidDigest(b.RefSHA256) {
		return fmt.Errorf("bound.ref_sha256 %q is not a valid digest", b.RefSHA256)
	}
	if !ValidDigest(b.ErrSHA256) {
		return fmt.Errorf("bound.err_sha256 %q is not a valid digest", b.ErrSHA256)
	}
	if strings.TrimSpace(b.Source) == "" {
		return errors.New("bound.source is empty")
	}
	if strings.TrimSpace(b.Algorithm) == "" {
		return errors.New("bound.algorithm is empty")
	}
	p := b.Precision
	for _, f := range []string{p.Input, p.Operand, p.Compute, p.Accumulate, p.Output} {
		if !slices.Contains(boundFormats, f) {
			return fmt.Errorf("bound.precision format %q is not a dtype", f)
		}
	}
	if !isFinitePositive(p.MathUnits) {
		return fmt.Errorf("bound.precision.math_units=%v must be finite and positive", p.MathUnits)
	}
	if b.Certified <= 0 {
		return fmt.Errorf("bound.certified=%d must be positive", b.Certified)
	}
	if b.Uncertified < 0 {
		return fmt.Errorf("bound.uncertified=%d must not be negative", b.Uncertified)
	}
	if !(isFinitePositive(b.MaxLooseness) && b.MaxLooseness <= 1) {
		return fmt.Errorf("bound.max_looseness=%v must be in (0, 1]", b.MaxLooseness)
	}
	if !(isFiniteNonNegative(b.Looseness) && b.Looseness <= b.MaxLooseness) {
		return fmt.Errorf("bound.looseness=%v must be in [0, max_looseness]", b.Looseness)
	}
	return nil
}

func (tol Tolerance) validate() error {
	if tol.Mode != ToleranceBound && tol.Bound != nil {
		return fmt.Errorf("%s tolerance cannot set bound", tol.Mode)
	}
	switch tol.Mode {
	case ToleranceBitExact:
		if tol.MaxULP != nil && *tol.MaxULP != 0 {
			return fmt.Errorf("bit_exact tolerance cannot set max_ulp=%d", *tol.MaxULP)
		}
		if tol.ATol != nil || tol.RTol != nil {
			return errors.New("bit_exact tolerance cannot set atol or rtol")
		}
	case ToleranceULP:
		if tol.MaxULP == nil {
			return errors.New("ulp tolerance requires max_ulp")
		}
		if tol.ATol != nil || tol.RTol != nil {
			return errors.New("ulp tolerance cannot set atol or rtol")
		}
	case ToleranceAbsRel:
		if tol.ATol == nil || tol.RTol == nil {
			return errors.New("abs_rel tolerance requires both atol and rtol")
		}
		if !isFiniteNonNegative(*tol.ATol) || !isFiniteNonNegative(*tol.RTol) {
			return fmt.Errorf("abs_rel tolerance requires finite non-negative atol/rtol, got (%v, %v)", *tol.ATol, *tol.RTol)
		}
		if tol.MaxULP != nil {
			return errors.New("abs_rel tolerance cannot set max_ulp")
		}
	case ToleranceBound:
		if tol.MaxULP != nil || tol.ATol != nil || tol.RTol != nil {
			return errors.New("bound tolerance cannot set max_ulp, atol or rtol")
		}
		if tol.Bound == nil {
			return errors.New("bound tolerance requires bound")
		}
		if err := tol.Bound.validate(); err != nil {
			return err
		}
	default:
		return fmt.Errorf("unknown tolerance mode %q", tol.Mode)
	}
	return nil
}

func (c *Correctness) validate() error {
	if strings.TrimSpace(c.Workload) == "" {
		return errors.New("correctness.workload is empty")
	}
	if strings.TrimSpace(c.Reference) == "" {
		return errors.New("correctness.reference is empty")
	}
	if strings.TrimSpace(c.Input.Generator) == "" {
		return errors.New("correctness.input.generator is empty")
	}
	if c.Input.N <= 0 {
		return fmt.Errorf("correctness.input.n=%d must be positive", c.Input.N)
	}
	if strings.TrimSpace(c.Input.DType) == "" {
		return errors.New("correctness.input.dtype is empty")
	}
	for i, d := range c.Input.Dims {
		if d <= 0 {
			return fmt.Errorf("correctness.input.dims[%d]=%d must be positive", i, d)
		}
	}
	if err := c.Tolerance.validate(); err != nil {
		return fmt.Errorf("correctness.tolerance: %w", err)
	}
	if !isFiniteNonNegative(c.MaxAbsDiff) {
		return fmt.Errorf("correctness.max_abs_diff=%v must be finite and non-negative", c.MaxAbsDiff)
	}
	if c.Mismatches < 0 || c.Mismatches > c.Input.N {
		return fmt.Errorf("correctness.mismatches=%d out of range [0, %d]", c.Mismatches, c.Input.N)
	}
	if b := c.Tolerance.Bound; b != nil {
		if b.Certified+b.Uncertified != c.Input.N {
			return fmt.Errorf("correctness.tolerance.bound: certified %d + uncertified %d != input.n %d", b.Certified, b.Uncertified, c.Input.N)
		}
		if c.Mismatches > b.Certified {
			return fmt.Errorf("correctness.mismatches=%d exceeds bound.certified=%d", c.Mismatches, b.Certified)
		}
	}
	if !c.Verdict.Valid() {
		return fmt.Errorf("correctness.verdict: invalid verdict %q", c.Verdict)
	}
	if m, bad := containsHostPath(c.Detail); bad {
		return fmt.Errorf("correctness.detail contains host path %q", m)
	}

	var wantPass bool
	switch c.Tolerance.Mode {
	case ToleranceBitExact:
		wantPass = c.Mismatches == 0 && c.MaxULP == 0 && c.MaxAbsDiff == 0
	case ToleranceULP:
		wantPass = c.Mismatches == 0 && c.MaxULP <= *c.Tolerance.MaxULP
	case ToleranceAbsRel, ToleranceBound:
		wantPass = c.Mismatches == 0
	}
	wantVerdict := Fail
	if wantPass {
		wantVerdict = Pass
	}
	if c.Verdict != wantVerdict {
		return fmt.Errorf("correctness.verdict=%s contradicts observed metrics (mismatches=%d, max_ulp=%d, max_abs_diff=%v)",
			c.Verdict, c.Mismatches, c.MaxULP, c.MaxAbsDiff)
	}
	return nil
}

func (t *Timing) validate() error {
	if t.N <= 0 {
		return fmt.Errorf("timing.n=%d must be positive", t.N)
	}
	if t.Warmup < 0 {
		return fmt.Errorf("timing.warmup=%d must be non-negative", t.Warmup)
	}
	if t.Rounds < 10 {
		return fmt.Errorf("timing.rounds=%d, want >= 10", t.Rounds)
	}
	if strings.TrimSpace(t.OrderRandomization) == "" {
		return errors.New("timing.order_randomization is empty")
	}
	if t.BootstrapResamples < 100 {
		return fmt.Errorf("timing.bootstrap_resamples=%d, want >= 100", t.BootstrapResamples)
	}
	if !isFinitePositive(t.BaselineMedianUs) {
		return fmt.Errorf("timing.baseline_median_us=%v must be finite and positive", t.BaselineMedianUs)
	}
	if !isFinitePositive(t.CandidateMedianUs) {
		return fmt.Errorf("timing.candidate_median_us=%v must be finite and positive", t.CandidateMedianUs)
	}
	if !isFinitePositive(t.MedianSpeedup) {
		return fmt.Errorf("timing.median_speedup=%v must be finite and positive", t.MedianSpeedup)
	}
	if !isFinitePositive(t.CI95[0]) || !isFinitePositive(t.CI95[1]) {
		return fmt.Errorf("timing.ci95=%v must have finite positive bounds", t.CI95)
	}
	if t.CI95[0] > t.MedianSpeedup || t.MedianSpeedup > t.CI95[1] {
		return fmt.Errorf("timing.ci95=[%v, %v] does not bracket median_speedup=%v",
			t.CI95[0], t.CI95[1], t.MedianSpeedup)
	}
	if !isFinitePositive(t.Threshold) {
		return fmt.Errorf("timing.threshold=%v must be finite and positive", t.Threshold)
	}
	if strings.TrimSpace(t.DeviceName) == "" {
		return errors.New("timing.device_name is empty")
	}
	if strings.TrimSpace(t.DriverVersion) == "" {
		return errors.New("timing.driver_version is empty")
	}
	if m, bad := containsHostPath(t.DeviceName); bad {
		return fmt.Errorf("timing.device_name contains host path %q", m)
	}
	if m, bad := containsHostPath(t.DriverVersion); bad {
		return fmt.Errorf("timing.driver_version contains host path %q", m)
	}
	if m, bad := containsHostPath(t.Detail); bad {
		return fmt.Errorf("timing.detail contains host path %q", m)
	}
	if err := t.validateL2(); err != nil {
		return err
	}
	if !t.PersistenceReset {
		return errors.New("timing.persistence_reset is not set")
	}
	if err := t.PostParity.validate(t.Rounds); err != nil {
		return err
	}
	if err := t.validateRuns(); err != nil {
		return err
	}
	if !t.Verdict.Valid() {
		return fmt.Errorf("timing.verdict: invalid verdict %q", t.Verdict)
	}
	wantVerdict := Fail
	if t.CI95[0] >= t.Threshold {
		wantVerdict = Pass
	}
	if t.Verdict != wantVerdict {
		return fmt.Errorf("timing.verdict=%s contradicts ci95[0]=%v vs threshold=%v",
			t.Verdict, t.CI95[0], t.Threshold)
	}
	return nil
}

// validateRuns checks a gate-version-3 section: at least [MinTimingRuns]
// runs, each consistent by the version-2 rules, with the seeds [RunSeeds]
// derives; top-level numbers equal to the worst run's; and a between_run
// summary recomputed from the runs. A version-2 section has no between_run.
func (t *Timing) validateRuns() error {
	if t.GateVersion() < 3 {
		if t.BetweenRun != nil {
			return errors.New("timing.between_run without runs")
		}
		return nil
	}
	if len(t.Runs) < MinTimingRuns {
		return fmt.Errorf("timing.runs has %d runs, want >= %d", len(t.Runs), MinTimingRuns)
	}
	seeds := RunSeeds(t.Seed, len(t.Runs))
	for i, r := range t.Runs {
		for j := range i {
			if t.Runs[j].Seed == r.Seed {
				return fmt.Errorf("timing.runs[%d] and runs[%d] have equal seeds", j, i)
			}
		}
		if r.Seed != seeds[i] {
			return fmt.Errorf("timing.runs[%d].seed=%d, want draw %d of the timing seed (%d)", i, r.Seed, i, seeds[i])
		}
		if !isFinitePositive(r.BaselineMedianUs) || !isFinitePositive(r.CandidateMedianUs) || !isFinitePositive(r.MedianSpeedup) {
			return fmt.Errorf("timing.runs[%d] medians must be finite and positive", i)
		}
		if !isFinitePositive(r.CI95[0]) || !isFinitePositive(r.CI95[1]) {
			return fmt.Errorf("timing.runs[%d].ci95=%v must have finite positive bounds", i, r.CI95)
		}
		if r.CI95[0] > r.MedianSpeedup || r.MedianSpeedup > r.CI95[1] {
			return fmt.Errorf("timing.runs[%d].ci95=[%v, %v] does not bracket median_speedup=%v", i, r.CI95[0], r.CI95[1], r.MedianSpeedup)
		}
		if err := r.PostParity.validate(t.Rounds); err != nil {
			return fmt.Errorf("timing.runs[%d]: %w", i, err)
		}
	}
	w := t.Runs[WorstRun(t.Runs)]
	if t.BaselineMedianUs != w.BaselineMedianUs || t.CandidateMedianUs != w.CandidateMedianUs ||
		t.MedianSpeedup != w.MedianSpeedup || t.CI95 != w.CI95 || *t.PostParity != *w.PostParity {
		return errors.New("timing top-level medians, ci95 and post_parity are not the worst run's")
	}
	if t.BetweenRun == nil {
		return errors.New("timing.between_run is missing")
	}
	if want := SummarizeRuns(t.Runs); *t.BetweenRun != want {
		return fmt.Errorf("timing.between_run=%+v, want %+v", *t.BetweenRun, want)
	}
	return nil
}

// validateL2 checks the L2 mode and its evidence. A flushed section must
// record the device's L2 size, a scrub of at least twice that size, and the
// persistence reset; a warm section must record no scrub.
func (t *Timing) validateL2() error {
	if t.L2Bytes < 0 {
		return fmt.Errorf("timing.l2_bytes=%d must be non-negative", t.L2Bytes)
	}
	switch t.L2Mode() {
	case L2Warm:
		if t.L2ScrubBytes != 0 {
			return fmt.Errorf("timing.l2=%s with l2_scrub_bytes=%d, want 0", L2Warm, t.L2ScrubBytes)
		}
	case L2Flushed:
		if t.L2Bytes == 0 {
			return fmt.Errorf("timing.l2=%s without l2_bytes", L2Flushed)
		}
		if t.L2ScrubBytes < 2*t.L2Bytes {
			return fmt.Errorf("timing.l2=%s with l2_scrub_bytes=%d, want >= 2*l2_bytes=%d",
				L2Flushed, t.L2ScrubBytes, 2*t.L2Bytes)
		}
		if !t.PersistenceReset {
			return fmt.Errorf("timing.l2=%s without persistence_reset", L2Flushed)
		}
	default:
		return fmt.Errorf("timing.l2=%q, want %q or %q", t.L2, L2Warm, L2Flushed)
	}
	return nil
}

// validate checks that at least one and at most rounds timed candidate
// launches were parity-checked, and that all of them passed.
func (p *PostParity) validate(rounds int) error {
	switch {
	case p == nil:
		return errors.New("timing.post_parity is missing")
	case p.Checked < 1 || p.Checked > rounds:
		return fmt.Errorf("timing.post_parity.checked=%d, want 1..rounds=%d", p.Checked, rounds)
	case p.Passed != p.Checked:
		return fmt.Errorf("timing.post_parity: %d of %d checked launches passed", p.Passed, p.Checked)
	}
	return nil
}

// validate checks a against r: the method is [ProbeParityV1], n0 is the
// correctness n, the probes are exactly [ProbeSet](n0), each failing list is
// a subsequence of the probes, and the verdict is the one
// [AssumptionsVerdict] computes from the recorded results.
func (a *AssumptionsCheck) validate(r *Receipt) error {
	if a.Method != ProbeParityV1 {
		return fmt.Errorf("assumptions_check.method=%q, want %q", a.Method, ProbeParityV1)
	}
	if r.Correctness == nil {
		return errors.New("assumptions_check section present without correctness section")
	}
	if a.N0 != r.Correctness.Input.N {
		return fmt.Errorf("assumptions_check.n0=%d, want correctness.input.n=%d", a.N0, r.Correctness.Input.N)
	}
	if a.N0 <= 0 || a.N0 == math.MaxInt64 {
		return fmt.Errorf("assumptions_check.n0=%d out of range", a.N0)
	}
	if want := ProbeSet(a.N0); !slices.Equal(a.Probes, want) {
		return fmt.Errorf("assumptions_check.probes=%v, want %v for n0=%d", a.Probes, want, a.N0)
	}
	for _, s := range []struct {
		role    string
		failing []int64
	}{
		{"baseline", a.Results.Baseline.Failing},
		{"candidate", a.Results.Candidate.Failing},
	} {
		if !isSubsequence(s.failing, a.Probes) {
			return fmt.Errorf("assumptions_check.results.%s.failing=%v is not a subsequence of the probes", s.role, s.failing)
		}
	}
	if !a.Verdict.Valid() {
		return fmt.Errorf("assumptions_check.verdict: invalid verdict %q", a.Verdict)
	}
	if m, bad := containsHostPath(a.Detail); bad {
		return fmt.Errorf("assumptions_check.detail contains host path %q", m)
	}
	if want, detail := AssumptionsVerdict(r, a.Results); a.Verdict != want {
		if detail == "" {
			detail = "every failing probe violates a stated assumption"
		}
		return fmt.Errorf("assumptions_check.verdict=%s contradicts recorded results (%s)", a.Verdict, detail)
	}
	return nil
}

// isSubsequence reports whether sub appears in seq in order, each element
// matching a distinct later element of seq.
func isSubsequence(sub, seq []int64) bool {
	i := 0
	for _, v := range seq {
		if i < len(sub) && sub[i] == v {
			i++
		}
	}
	return i == len(sub)
}

func (e2e *EndToEnd) validate() error {
	if strings.TrimSpace(e2e.Workload) == "" {
		return errors.New("end_to_end.workload is empty")
	}
	if !isFiniteNonNegative(e2e.BaselineGoodput) || !isFiniteNonNegative(e2e.CandidateGoodput) {
		return errors.New("end_to_end goodput values must be finite and non-negative")
	}
	if !e2e.Verdict.Valid() {
		return fmt.Errorf("end_to_end.verdict: invalid verdict %q", e2e.Verdict)
	}
	if m, bad := containsHostPath(e2e.Detail); bad {
		return fmt.Errorf("end_to_end.detail contains host path %q", m)
	}
	return nil
}

func (kf NVIDIAKernelFacts) validate(role string) error {
	if kf.Registers < 0 || kf.ParamBytes < 0 || kf.ParamCount < 0 || kf.SharedBytes < 0 {
		return fmt.Errorf("extensions.nvidia.%s: negative resource count", role)
	}
	for i, d := range kf.ReqNTID {
		if d < 0 {
			return fmt.Errorf("extensions.nvidia.%s.req_ntid[%d]=%d must be non-negative", role, i, d)
		}
	}
	for i, a := range kf.RequiredAlign {
		if a < 0 || (a > 0 && !isPowerOfTwo(a)) {
			return fmt.Errorf("extensions.nvidia.%s.required_align[%d]=%d must be 0 or a power of two", role, i, a)
		}
	}
	if m, bad := containsHostPath(kf.MisalignedControl); bad {
		return fmt.Errorf("extensions.nvidia.%s.misaligned_control contains host path %q", role, m)
	}
	for i, td := range kf.TMADescriptors {
		if td.ParamOrdinal < 0 || td.Rank <= 0 || td.ElemBytes < 0 {
			return fmt.Errorf("extensions.nvidia.%s.tma_descriptors[%d]: invalid descriptor metadata", role, i)
		}
		for j, b := range td.BoxDims {
			if b <= 0 {
				return fmt.Errorf("extensions.nvidia.%s.tma_descriptors[%d].box_dims[%d]=%d must be positive", role, i, j, b)
			}
		}
	}
	return nil
}

func (nv *NVIDIAExtension) validate(overall Verdict) error {
	if strings.TrimSpace(nv.SMTarget) == "" {
		return errors.New("extensions.nvidia.sm_target is empty")
	}
	if m, bad := containsHostPath(nv.CUDADriverVersion); bad {
		return fmt.Errorf("extensions.nvidia.cuda_driver_version contains host path %q", m)
	}
	if m, bad := containsHostPath(nv.ToolkitVersion); bad {
		return fmt.Errorf("extensions.nvidia.toolkit_version contains host path %q", m)
	}
	if err := nv.Baseline.validate("baseline"); err != nil {
		return err
	}
	if err := nv.Candidate.validate("candidate"); err != nil {
		return err
	}
	if overall == Pass {
		if !nv.Baseline.LaunchOK || !nv.Baseline.EncodingsVerified || !nv.Baseline.ContractComplete {
			return errors.New("extensions.nvidia.baseline has incomplete or failing static contract in PASS receipt")
		}
		if !nv.Candidate.LaunchOK || !nv.Candidate.EncodingsVerified || !nv.Candidate.ContractComplete {
			return errors.New("extensions.nvidia.candidate has incomplete or failing static contract in PASS receipt")
		}
	}
	return nil
}

// Validate checks structural, digest, host-path hygiene, and statistical
// self-consistency rules across r.
func (r *Receipt) Validate() error {
	if r == nil {
		return errors.New("nil receipt")
	}
	if r.Format != FormatVersion {
		return fmt.Errorf("format=%q, want %q", r.Format, FormatVersion)
	}
	ts, err := time.Parse(time.RFC3339Nano, r.CreatedAt)
	if err != nil {
		return fmt.Errorf("created_at %q is not RFC3339: %w", r.CreatedAt, err)
	}
	if _, off := ts.Zone(); off != 0 {
		return fmt.Errorf("created_at %q must use UTC offset (Z)", r.CreatedAt)
	}
	if !r.Verdict.Valid() {
		return fmt.Errorf("verdict: invalid verdict %q", r.Verdict)
	}
	if !r.Scope.Valid() {
		return fmt.Errorf("scope: invalid scope %q", r.Scope)
	}
	hasBaseline := !reflect.ValueOf(r.Baseline).IsZero()
	if hasBaseline {
		if err := r.Baseline.validate("baseline"); err != nil {
			return err
		}
		if r.Baseline.Kind != "" {
			return fmt.Errorf("baseline: kind %q, want a cubin", r.Baseline.Kind)
		}
	} else if r.Timing != nil || r.EndToEnd != nil {
		return errors.New("timing or end_to_end without a baseline")
	}
	if err := r.Candidate.validate("candidate"); err != nil {
		return err
	}
	if r.Candidate.isRun() && r.Timing != nil {
		return errors.New("timing is forbidden for a run-only candidate")
	}
	if err := r.validateParitySections(); err != nil {
		return err
	}
	if len(r.Checks) == 0 {
		return errors.New("checks must not be empty")
	}

	seenChecks := make(map[string]Verdict, len(r.Checks))
	allChecksPass := true
	for i, c := range r.Checks {
		if strings.TrimSpace(c.Name) == "" {
			return fmt.Errorf("checks[%d].name is empty", i)
		}
		if _, dup := seenChecks[c.Name]; dup {
			return fmt.Errorf("duplicate check %q", c.Name)
		}
		if !ValidDigest(c.DefinitionDigest) {
			return fmt.Errorf("checks[%d] (%s): invalid definition_digest %q", i, c.Name, c.DefinitionDigest)
		}
		if strings.TrimSpace(c.Tool) == "" || strings.ContainsAny(c.Tool, `/\`) {
			return fmt.Errorf("checks[%d] (%s): tool %q must be a non-empty basename without path separators", i, c.Name, c.Tool)
		}
		if !ValidDigest(c.ToolSHA256) {
			return fmt.Errorf("checks[%d] (%s): invalid tool_sha256 %q", i, c.Name, c.ToolSHA256)
		}
		if !c.Verdict.Valid() {
			return fmt.Errorf("checks[%d] (%s): invalid verdict %q", i, c.Name, c.Verdict)
		}
		if m, bad := containsHostPath(c.Detail); bad {
			return fmt.Errorf("checks[%d].detail contains host path %q", i, m)
		}
		seenChecks[c.Name] = c.Verdict
		if c.Verdict != Pass {
			allChecksPass = false
		}
	}

	if _, ok := seenChecks[CheckStaticContract]; ok && (!hasBaseline || r.Candidate.Kind != "") {
		return fmt.Errorf("check %q needs a baseline and a candidate cubin", CheckStaticContract)
	}

	switch {
	case r.Correctness != nil && r.Parity != nil:
		return errors.New("correctness and parity sections are exclusive")
	case r.Correctness != nil:
		if err := r.Correctness.validate(); err != nil {
			return err
		}
		v, ok := seenChecks[CheckDeviceParity]
		if !ok {
			return fmt.Errorf("correctness section present without %q check", CheckDeviceParity)
		}
		if v != r.Correctness.Verdict {
			return fmt.Errorf("check %q verdict=%s disagrees with correctness.verdict=%s",
				CheckDeviceParity, v, r.Correctness.Verdict)
		}
	case r.Parity != nil:
		v, ok := seenChecks[CheckDeviceParity]
		if !ok {
			return fmt.Errorf("parity section present without %q check", CheckDeviceParity)
		}
		if want := parityCheckVerdict(r.Parity.Verdict); v != want {
			return fmt.Errorf("check %q verdict=%s disagrees with parity.verdict=%s (want %s)",
				CheckDeviceParity, v, r.Parity.Verdict, want)
		}
	default:
		if _, ok := seenChecks[CheckDeviceParity]; ok {
			return fmt.Errorf("check %q present without correctness or parity section", CheckDeviceParity)
		}
	}

	if r.Timing != nil {
		if err := r.Timing.validate(); err != nil {
			return err
		}
		v, ok := seenChecks[CheckPairedTiming]
		if !ok {
			return fmt.Errorf("timing section present without %q check", CheckPairedTiming)
		}
		if v != r.Timing.Verdict {
			return fmt.Errorf("check %q verdict=%s disagrees with timing.verdict=%s",
				CheckPairedTiming, v, r.Timing.Verdict)
		}
	} else if _, ok := seenChecks[CheckPairedTiming]; ok {
		return fmt.Errorf("check %q present without timing section", CheckPairedTiming)
	}

	if r.Quality != nil {
		if err := r.Quality.validate(); err != nil {
			return err
		}
		v, ok := seenChecks[CheckPairedQuality]
		if !ok {
			return fmt.Errorf("quality section present without %q check", CheckPairedQuality)
		}
		if want := qualityCheckVerdict(r.Quality.Verdict); v != want {
			return fmt.Errorf("check %q verdict=%s disagrees with quality.verdict=%s (want %s)",
				CheckPairedQuality, v, r.Quality.Verdict, want)
		}
	} else if _, ok := seenChecks[CheckPairedQuality]; ok {
		return fmt.Errorf("check %q present without quality section", CheckPairedQuality)
	}

	if r.AssumptionsCheck != nil {
		if err := r.AssumptionsCheck.validate(r); err != nil {
			return err
		}
		v, ok := seenChecks[CheckShapeAssumptions]
		if !ok {
			return fmt.Errorf("assumptions_check section present without %q check", CheckShapeAssumptions)
		}
		if v != r.AssumptionsCheck.Verdict {
			return fmt.Errorf("check %q verdict=%s disagrees with assumptions_check.verdict=%s",
				CheckShapeAssumptions, v, r.AssumptionsCheck.Verdict)
		}
	} else if _, ok := seenChecks[CheckShapeAssumptions]; ok {
		return fmt.Errorf("check %q present without assumptions_check section", CheckShapeAssumptions)
	} else if r.Timing != nil && r.Timing.GateVersion() == 3 {
		// From gate version 3 the producer no longer decides its
		// assumptions: the probes do.
		return errors.New("gate-version-3 timing section without assumptions_check")
	}

	switch r.Scope {
	case ScopeIsolatedKernel:
		if r.EndToEnd != nil {
			return errors.New("scope is isolated_kernel, but end_to_end is populated")
		}
	case ScopeEndToEnd:
		if r.EndToEnd == nil {
			return errors.New("scope is end_to_end, but end_to_end is nil")
		}
	}
	if r.EndToEnd != nil {
		if err := r.EndToEnd.validate(); err != nil {
			return err
		}
	}

	if err := r.validateAssumptions(); err != nil {
		return err
	}

	if r.Extensions.NVIDIA != nil {
		if err := r.Extensions.NVIDIA.validate(r.Verdict); err != nil {
			return err
		}
	}

	// Enforce exact biconditional between top-level Verdict and gate/evidence verdicts.
	hasCompletePass := allChecksPass &&
		((r.Correctness != nil && r.Correctness.Verdict == Pass) || (r.Parity != nil && r.Parity.Verdict == ParityPass)) &&
		r.Timing != nil && r.Timing.Verdict == Pass && r.Timing.CI95[0] >= r.Timing.Threshold &&
		(r.AssumptionsCheck == nil || r.AssumptionsCheck.Verdict == Pass) &&
		(r.Scope != ScopeEndToEnd || (r.EndToEnd != nil && r.EndToEnd.Verdict == Pass)) &&
		(r.Quality == nil || r.Quality.Verdict == QualityPass)

	if r.Verdict == Pass && !hasCompletePass {
		return errors.New("verdict is PASS, but required checks, correctness, paired-timing, or quality evidence did not all pass")
	}
	if r.Verdict == Fail && hasCompletePass {
		return errors.New("verdict is FAIL, but all checks, correctness, paired-timing, and quality evidence passed")
	}
	return nil
}

// parityCheckVerdict returns the [CheckDeviceParity] check verdict that
// records parity verdict v: PASS only for [ParityPass]. WITHHELD goes in
// the check's detail.
func parityCheckVerdict(v ParityVerdict) Verdict {
	if v == ParityPass {
		return Pass
	}
	return Fail
}

// validateParitySections checks the slice-1 sections: they appear only
// with a parity section, which is then checked against SLICE1 §9, and every
// string in them is free of host paths and every integer within 2^53.
func (r *Receipt) validateParitySections() error {
	ev := r.evidence()
	if ev == nil {
		if r.Controls != nil || r.ClaimScope != nil || r.Claim != nil || r.Inputs != nil || r.Oracles != nil || r.OracleAgreement != "" {
			return errors.New("controls, claim_scope, claim, inputs, oracles and oracle_agreement need a parity section")
		}
		if r.Candidate.Kind != "" {
			return fmt.Errorf("candidate: kind %q needs a parity section", r.Candidate.Kind)
		}
		return nil
	}
	for _, sec := range []struct {
		name string
		v    any
	}{
		{"candidate", r.Candidate}, {"controls", r.Controls}, {"claim_scope", r.ClaimScope}, {"claim", r.Claim},
		{"inputs", r.Inputs}, {"oracles", r.Oracles}, {"parity", r.Parity},
	} {
		if err := scanSection(sec.name, sec.v); err != nil {
			return err
		}
	}
	for _, c := range r.Controls {
		if err := c.Subject.validate("controls." + c.ID); err != nil {
			return err
		}
	}
	return ev.validate(r.ClaimScope, r.Claim)
}

// qualityCheckVerdict returns the [CheckPairedQuality] check verdict that
// records quality verdict v: PASS only for [QualityPass].
func qualityCheckVerdict(v QualityVerdict) Verdict {
	if v == QualityPass {
		return Pass
	}
	return Fail
}

// validateAssumptions checks that every tested n satisfies every shape
// assumption of both launch contracts.
func (r *Receipt) validateAssumptions() error {
	check := func(field string, n int64) error {
		for _, ka := range []KernelArtifact{r.Baseline, r.Candidate} {
			for _, a := range ka.Launch.Assumes {
				if n%a.MultipleOf != 0 {
					return fmt.Errorf("launch assumption %s not satisfied by %s=%d", a, field, n)
				}
			}
		}
		return nil
	}
	if r.Correctness != nil {
		if err := check("correctness.input.n", r.Correctness.Input.N); err != nil {
			return err
		}
	}
	if r.Timing != nil {
		if err := check("timing.n", r.Timing.N); err != nil {
			return err
		}
	}
	return nil
}
