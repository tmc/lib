package kernelagent

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
)

// GraphKernel binds an owner-retained CUDA function to the module's content
// digest and an ABI digest covering ordered parameters, their widths and
// meanings, and the fixed launch and buffer contract.
type GraphKernel struct {
	Function driver.Function
	Module   string
	ABI      [32]byte
}

// GraphTrial is an owner's bounded trial for one resident kernel family.
// Profile is incumbent-only diagnostic evidence. Measure runs the named
// module on private buffers without touching the serving graph. Its receipt's
// executable_identity and workload_key must name the observed module and
// frozen workload. All work callbacks must honor cancellation. Quiesce must drain launches, revalidate the incumbent and
// exclude serving and graph mutation until its release callback runs.
// Verify runs only the held-out sequence on the updated graph, waits for all
// its launches even if canceled, and records the module actually executed.
// Quarantine disables serving if the incumbent cannot be restored. The
// owner keeps both function modules alive until the graph no longer needs
// them.
type GraphTrial struct {
	Family, Workload string
	Profile          limiter.Input
	Rounds           int
	MinGain          float64
	Timeout          time.Duration
	Reference        *logprob.Record
	Gate             logprob.Gate
	Measure          func(ctx context.Context, module string) (timing.Receipt, error)
	Quiesce          func(ctx context.Context, incumbentModule string) (release func(), err error)
	Verify           func(context.Context) (*logprob.Record, error)
	Quarantine       func(error)
}

// GraphDecision keeps the evidence obtained before a veto or rollback. A
// nil error and Retained indicate that the candidate remains installed.
// RolledBack is set only after a successful restore.
type GraphDecision struct {
	Diagnostic           *limiter.Verdict
	Timings              []timing.Receipt
	Incumbent, Candidate time.Duration
	Logprob              logprob.Result
	Retained, RolledBack bool
}

// TuneGraphNode tries one owner-supplied candidate on one resident graph
// node. It keeps the incumbent's grid, block and arguments. Profiling may
// explain a candidate choice. Only dormant timing and the live canary can
// qualify its installation. The caller supplies trusted adapters and a
// reference acquired independently of the candidate.
func TuneGraphNode(ctx context.Context, exec *graph.Exec, node *graph.Node, incumbent, candidate GraphKernel, trial GraphTrial) (out GraphDecision, retErr error) {
	if exec == nil || node == nil || incumbent.Function == 0 || candidate.Function == 0 || incumbent.Function == candidate.Function {
		return GraphDecision{}, fmt.Errorf("kernelagent: invalid resident graph binding")
	}
	lease, err := ensureNativeLease(ctx, "kernelagent-graph-tuning")
	if err != nil {
		return GraphDecision{}, errors.Join(timing.ErrHardwareLockRequired, err)
	}
	defer func() { retErr = errors.Join(retErr, lease.Close()) }()
	return runGraphTrial(ctx, incumbent, candidate, trial, nativeLease, func(k GraphKernel) error {
		return exec.HotSwapNode(node, k.Function, driver.Dim3{})
	})
}

func runGraphTrial(ctx context.Context, incumbent, candidate GraphKernel, t GraphTrial, lease func() bool, swap func(GraphKernel) error) (out GraphDecision, err error) {
	if incumbent.ABI == ([32]byte{}) || incumbent.ABI != candidate.ABI ||
		!moduleDigest(incumbent.Module) || !moduleDigest(candidate.Module) || incumbent.Module == candidate.Module {
		return out, fmt.Errorf("kernelagent: incompatible or unidentified graph kernel")
	}
	if len(t.Family) == 0 || len(t.Workload) == 0 || t.Profile.Kernel != t.Family ||
		t.Rounds < 2 || t.Rounds > 64 || t.Rounds%2 != 0 || t.Timeout <= 0 ||
		!finite(t.MinGain) || t.MinGain <= 0 || t.MinGain >= 1 ||
		t.Measure == nil || t.Quiesce == nil || t.Verify == nil || t.Quarantine == nil {
		return out, fmt.Errorf("kernelagent: incomplete graph trial")
	}
	if err := validGraphRecord(t.Reference); err != nil {
		return out, fmt.Errorf("kernelagent: reference: %w", err)
	}
	if t.Gate.N != len(t.Reference.Pos) || !finite(t.Gate.Threshold) || t.Gate.Threshold < 0 ||
		t.Gate.AllowedOver < 0 || t.Gate.AllowedOver >= t.Gate.N {
		return out, fmt.Errorf("kernelagent: invalid graph logprob gate")
	}
	out.Diagnostic, err = limiter.Diagnose(t.Profile)
	if err != nil {
		return out, err
	}
	ctx, cancel := context.WithTimeout(ctx, t.Timeout)
	defer cancel()
	if !lease() {
		return out, timing.ErrHardwareLockRequired
	}
	modules := []string{incumbent.Module, candidate.Module}
	arms := make([]timing.Arm, 0, len(modules))
	for _, module := range modules {
		arms = append(arms, timing.Arm{Name: module, Run: func(ctx context.Context) (timing.Receipt, error) {
			if !lease() {
				return timing.Receipt{}, timing.ErrHardwareLockRequired
			}
			r, err := t.Measure(ctx, module)
			if err != nil {
				return r, err
			}
			if !r.Complete || r.Err != nil || r.TimingKind != timing.TimingCUDAEvent ||
				r.Provenance["executable_identity"] != module || r.Provenance["workload_key"] != t.Workload {
				return r, fmt.Errorf("kernelagent: invalid dormant timing receipt")
			}
			return r, nil
		}})
	}
	out.Timings, err = timing.Interleave(ctx, arms, t.Rounds)
	if err != nil {
		return out, err
	}
	samples := make(map[string][]time.Duration, len(arms))
	for _, r := range out.Timings {
		d, err := r.DurationFor(timing.TimingCUDAEvent)
		if err != nil || d <= 0 {
			return out, timing.ErrTimingUnavailable
		}
		samples[r.Name] = append(samples[r.Name], d)
	}
	for _, module := range modules {
		slices.Sort(samples[module])
	}
	out.Incumbent = time.Duration(timing.Median(samples[incumbent.Module]))
	out.Candidate = time.Duration(timing.Median(samples[candidate.Module]))
	if float64(out.Candidate) > float64(out.Incumbent)*(1-t.MinGain) {
		return out, fmt.Errorf("kernelagent: dormant candidate did not meet minimum gain")
	}
	if err := ctx.Err(); err != nil {
		return out, err
	}
	release, err := t.Quiesce(ctx, incumbent.Module)
	if err != nil {
		return out, fmt.Errorf("kernelagent: quiesce graph: %w", err)
	}
	if release == nil {
		return out, fmt.Errorf("kernelagent: quiesce returned no graph release")
	}
	defer release()
	if err := ctx.Err(); err != nil {
		return out, err
	}
	if !lease() {
		return out, timing.ErrHardwareLockRequired
	}
	if err := swap(candidate); err != nil {
		return out, fmt.Errorf("kernelagent: activate graph candidate: %w", err)
	}
	defer func() {
		if out.Retained {
			return
		}
		// The canary has drained. Restore even after caller cancellation.
		var restoreErr error
		if lease() {
			restoreErr = swap(incumbent)
		} else {
			restoreErr = timing.ErrHardwareLockRequired
		}
		if restoreErr != nil {
			restoreErr = fmt.Errorf("kernelagent: restore graph incumbent: %w", restoreErr)
			t.Quarantine(restoreErr)
			err = errors.Join(err, restoreErr)
			return
		}
		out.RolledBack = true
	}()

	record, err := t.Verify(ctx)
	if err != nil {
		return out, fmt.Errorf("kernelagent: score graph canary: %w", err)
	}
	out.Logprob, err = checkGraphCanary(t, candidate, record)
	if err != nil {
		return out, err
	}
	if !out.Logprob.Pass {
		return out, fmt.Errorf("kernelagent: graph canary failed logprob gate")
	}
	if err := ctx.Err(); err != nil {
		return out, err
	}
	if !lease() {
		return out, timing.ErrHardwareLockRequired
	}
	out.Retained = true
	return out, nil
}

func moduleDigest(s string) bool {
	digest, ok := strings.CutPrefix(s, "sha256:")
	if !ok || len(digest) != 64 || strings.ToLower(digest) != digest {
		return false
	}
	_, err := hex.DecodeString(digest)
	return err == nil
}

func finite(x float64) bool {
	return !math.IsInf(x, 0) && !math.IsNaN(x)
}

func validGraphRecord(r *logprob.Record) error {
	if r == nil || r.Mode != "raw" || r.Model.ID == "" || r.Model.Weights == nil ||
		r.Model.Weights.Algo == "" || !moduleDigest(r.Model.Weights.Root) || len(r.Pos) == 0 {
		return fmt.Errorf("missing raw logprob or weight provenance")
	}
	if err := r.Validate(); err != nil {
		return err
	}
	for _, p := range r.Pos {
		if !finite(p.LogProb) {
			return fmt.Errorf("nonfinite graph logprob at position %d", p.Pos)
		}
	}
	return nil
}

func checkGraphCanary(t GraphTrial, candidate GraphKernel, score *logprob.Record) (logprob.Result, error) {
	if err := validGraphRecord(score); err != nil {
		return logprob.Result{}, fmt.Errorf("kernelagent: canary: %w", err)
	}
	ref := t.Reference
	if ref.Model.ID != score.Model.ID || ref.Sequence.ID != score.Sequence.ID ||
		!slices.Equal(ref.Sequence.TokenIDs, score.Sequence.TokenIDs) {
		return logprob.Result{}, fmt.Errorf("kernelagent: canary model or sequence mismatch")
	}
	// Require that every reported observation of this node's family came
	// from the candidate module. Unrelated kernels may also run the canary.
	seen := false
	for _, kernels := range score.Kernels {
		for _, k := range kernels {
			if k.Name != t.Family {
				continue
			}
			if k.ModuleSHA256 != candidate.Module {
				return logprob.Result{}, fmt.Errorf("kernelagent: canary graph module mismatch")
			}
			seen = true
		}
	}
	if !seen {
		return logprob.Result{}, fmt.Errorf("kernelagent: canary did not observe graph module")
	}
	aligned, err := logprob.Align(ref, score)
	if err != nil {
		return logprob.Result{}, err
	}
	return t.Gate.Check(aligned)
}
