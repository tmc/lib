package cudaautotune

import (
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudaptx"
	"github.com/tmc/lib/nvidia/x/ptxasinfo"
)

// EvalState represents the evaluation status of a candidate kernel specialization.
type EvalState string

const (
	// StateMeasured indicates the candidate was compiled by ptxas and timed on a target device.
	StateMeasured EvalState = "measured"
	// StateRefused indicates the candidate was rejected by ptxas resource ceilings or SM limits.
	StateRefused EvalState = "refused"
	// StatePending indicates the candidate was scored by static spill-free occupancy heuristics without device execution.
	StatePending EvalState = "pending"
)

const (
	defaultThreadsPerCTA = 256
	// defaultMaxRegsPerSM is the register file of every SM from sm_50 on;
	// cudadevicetable does not record it.
	defaultMaxRegsPerSM = 65536
	warpSize            = 32
)

// Candidate describes one PTX register-budget, loop-unroll, and cp.async pipeline specialization.
type Candidate struct {
	Name              string
	MaxNReg           int
	UnrollFactor      int
	PipelineStages    int
	SharedBytes       int
	PTXASVerboseLog   string
	MeasuredLatencyNs int64
}

// CandidateReceipt records the static PTX specialization, ptxas resource footprint,
// theoretical SM occupancy, spill-penalized heuristic score, and optional hardware timing
// for a single [Candidate].
type CandidateReceipt struct {
	Candidate          Candidate
	SpecializedPTX     string
	RegistersPerThread int
	SpillStoreBytes    int
	SpillLoadBytes     int
	ActiveCTAsPerSM    int
	ActiveWarpsPerSM   int
	HeuristicScore     float64
	MeasuredLatencyNs  int64
	State              EvalState
	Err                error
}

// CampaignConfig configures a closed-loop PTX autotuning [Campaign].
//
// TargetArch is required. A zero MaxSharedPerSM, MaxSharedPerCTA or
// MaxWarpsPerSM is taken from the cudadevicetable profile of TargetArch,
// and [NewCampaign] fails if it has none. MaxSharedPerCTA is the
// opt-in limit on one CTA's shared memory, which is below the per-SM
// capacity: 227 KB of 228 KB on Hopper, 99 KB of 100 KB on GB10.
type CampaignConfig struct {
	EntryName       string
	BasePTX         string
	TargetArch      string
	ThreadsPerCTA   int
	MaxRegsPerSM    int
	MaxSharedPerSM  int
	MaxSharedPerCTA int
	MaxWarpsPerSM   int
	ColdCallees     []string
	Candidates      []Candidate
}

// Campaign evaluates candidate PTX register-budget, unroll, and pipeline stage
// specializations against SM resource limits, ptxas spill reports, and hardware timings.
type Campaign struct {
	cfg      CampaignConfig
	receipts []CandidateReceipt
}

// NewCampaign validates cfg, takes unset SM resource limits from the
// cudadevicetable profile of cfg.TargetArch, and returns a new [Campaign].
func NewCampaign(cfg CampaignConfig) (*Campaign, error) {
	cfg.EntryName = strings.TrimSpace(cfg.EntryName)
	if cfg.EntryName == "" {
		return nil, errors.New("cudaautotune: empty entry kernel name")
	}
	if strings.TrimSpace(cfg.BasePTX) == "" {
		return nil, errors.New("cudaautotune: empty base PTX module")
	}
	cfg.TargetArch = strings.TrimSpace(cfg.TargetArch)
	if cfg.TargetArch == "" {
		return nil, errors.New("cudaautotune: empty target architecture")
	}
	if cfg.ThreadsPerCTA == 0 {
		cfg.ThreadsPerCTA = defaultThreadsPerCTA
	}
	if cfg.ThreadsPerCTA < 0 || cfg.ThreadsPerCTA%warpSize != 0 || cfg.ThreadsPerCTA > 1024 {
		return nil, fmt.Errorf("cudaautotune: invalid ThreadsPerCTA %d (must be a positive multiple of %d up to 1024)", cfg.ThreadsPerCTA, warpSize)
	}
	if cfg.MaxRegsPerSM == 0 {
		cfg.MaxRegsPerSM = defaultMaxRegsPerSM
	}
	if cfg.MaxRegsPerSM < 0 {
		return nil, fmt.Errorf("cudaautotune: invalid MaxRegsPerSM %d", cfg.MaxRegsPerSM)
	}
	if cfg.MaxSharedPerSM == 0 || cfg.MaxSharedPerCTA == 0 || cfg.MaxWarpsPerSM == 0 {
		p, err := targetProfile(cfg.TargetArch)
		if err != nil {
			return nil, fmt.Errorf("cudaautotune: SM limits for %s: %w", cfg.TargetArch, err)
		}
		if cfg.MaxSharedPerSM == 0 {
			cfg.MaxSharedPerSM = int(p.SharedPerSM.Value)
		}
		if cfg.MaxSharedPerCTA == 0 {
			cfg.MaxSharedPerCTA = min(int(p.SharedPerBlockOptin.Value), cfg.MaxSharedPerSM)
		}
		if cfg.MaxWarpsPerSM == 0 {
			cfg.MaxWarpsPerSM = int(p.ThreadsPerSM.Value) / warpSize
		}
	}
	if cfg.MaxSharedPerSM <= 0 {
		return nil, fmt.Errorf("cudaautotune: invalid MaxSharedPerSM %d", cfg.MaxSharedPerSM)
	}
	if cfg.MaxSharedPerCTA <= 0 || cfg.MaxSharedPerCTA > cfg.MaxSharedPerSM {
		return nil, fmt.Errorf("cudaautotune: invalid MaxSharedPerCTA %d (per SM %d)", cfg.MaxSharedPerCTA, cfg.MaxSharedPerSM)
	}
	if cfg.MaxWarpsPerSM <= 0 {
		return nil, fmt.Errorf("cudaautotune: invalid MaxWarpsPerSM %d", cfg.MaxWarpsPerSM)
	}
	if len(cfg.Candidates) == 0 {
		return nil, errors.New("cudaautotune: campaign requires at least one candidate")
	}

	cands := make([]Candidate, len(cfg.Candidates))
	copy(cands, cfg.Candidates)
	cfg.Candidates = cands

	cold := make([]string, len(cfg.ColdCallees))
	copy(cold, cfg.ColdCallees)
	cfg.ColdCallees = cold

	return &Campaign{cfg: cfg}, nil
}

// EvaluateAll specializes BasePTX for every candidate in the campaign, parses optional
// ptxas verbose logs, checks SM resource limits, computes theoretical occupancy and
// spill-penalized heuristic scores, and classifies each receipt as [StateMeasured],
// [StateRefused], or [StatePending].
func (c *Campaign) EvaluateAll() ([]CandidateReceipt, error) {
	if c == nil {
		return nil, errors.New("cudaautotune: nil campaign")
	}
	receipts := make([]CandidateReceipt, 0, len(c.cfg.Candidates))
	for _, cand := range c.cfg.Candidates {
		rec, err := c.evaluateCandidate(cand)
		if err != nil {
			return nil, err
		}
		receipts = append(receipts, rec)
	}
	c.receipts = receipts
	out := make([]CandidateReceipt, len(receipts))
	copy(out, receipts)
	return out, nil
}

func (c *Campaign) evaluateCandidate(cand Candidate) (CandidateReceipt, error) {
	rec := CandidateReceipt{
		Candidate:         cand,
		MeasuredLatencyNs: cand.MeasuredLatencyNs,
	}

	if cand.MeasuredLatencyNs < 0 {
		return CandidateReceipt{}, fmt.Errorf("cudaautotune: candidate %q has negative measured latency %d", cand.Name, cand.MeasuredLatencyNs)
	}

	specPTX, _, err := cudaptx.SpecializeRegBudget(c.cfg.BasePTX, cudaptx.RegBudgetConfig{
		EntryMaxRegs:      map[string]int{c.cfg.EntryName: cand.MaxNReg},
		ColdNoInlineFuncs: c.cfg.ColdCallees,
		DynamicSetMaxNReg: true,
	})
	if err != nil {
		rec.State = StateRefused
		rec.Err = fmt.Errorf("cudaautotune: candidate %q regbudget specialization on %s: %w: %w",
			cand.Name, c.cfg.TargetArch, err, cudaerrors.ErrUnsupported)
		return rec, nil
	}
	rec.SpecializedPTX = specPTX

	regs := cand.MaxNReg
	sharedBytes := cand.SharedBytes
	var spillStores, spillLoads int
	var wgmmaSerialized int

	if strings.TrimSpace(cand.PTXASVerboseLog) != "" {
		rep, err := ptxasinfo.Parse(strings.NewReader(cand.PTXASVerboseLog))
		if err != nil {
			return CandidateReceipt{}, fmt.Errorf("cudaautotune: parse ptxas log for candidate %q: %w", cand.Name, err)
		}
		if len(rep.Errors) > 0 {
			rec.State = StateRefused
			rec.Err = fmt.Errorf("cudaautotune: ptxas error for candidate %q on %s (%s): %w",
				cand.Name, c.cfg.TargetArch, rep.Errors[0], cudaerrors.ErrUnsupported)
			return rec, nil
		}
		fn := lookupEntryFunction(rep, c.cfg.EntryName, c.cfg.TargetArch)
		if fn != nil {
			if fn.Registers > 0 {
				regs = fn.Registers
			}
			spillStores = fn.SpillStores
			spillLoads = fn.SpillLoads
			if fn.SharedMem > sharedBytes {
				sharedBytes = fn.SharedMem
			}
			wgmmaSerialized = len(fn.WGMMASerialized())
		}
	}

	rec.RegistersPerThread = regs
	rec.SpillStoreBytes = spillStores
	rec.SpillLoadBytes = spillLoads

	if sharedBytes < 0 {
		rec.State = StateRefused
		rec.Err = fmt.Errorf("cudaautotune: candidate %q negative shared memory %d on %s: %w",
			cand.Name, sharedBytes, c.cfg.TargetArch, cudaerrors.ErrUnsupported)
		return rec, nil
	}

	regsPerCTA := c.cfg.ThreadsPerCTA * regs
	if regs <= 0 || regsPerCTA > c.cfg.MaxRegsPerSM {
		rec.State = StateRefused
		rec.Err = fmt.Errorf("cudaautotune: candidate %q requires %d regs/CTA (%d threads * %d regs), exceeding SM limit %d on %s: %w",
			cand.Name, regsPerCTA, c.cfg.ThreadsPerCTA, regs, c.cfg.MaxRegsPerSM, c.cfg.TargetArch, cudaerrors.ErrUnsupported)
		return rec, nil
	}
	if sharedBytes > c.cfg.MaxSharedPerCTA {
		rec.State = StateRefused
		rec.Err = fmt.Errorf("cudaautotune: candidate %q requires %d shared bytes/CTA, exceeding per-CTA limit %d on %s: %w",
			cand.Name, sharedBytes, c.cfg.MaxSharedPerCTA, c.cfg.TargetArch, cudaerrors.ErrUnsupported)
		return rec, nil
	}

	warpsPerCTA := c.cfg.ThreadsPerCTA / warpSize
	maxCTAsByWarps := c.cfg.MaxWarpsPerSM / warpsPerCTA
	maxCTAsByRegs := c.cfg.MaxRegsPerSM / regsPerCTA

	activeCTAs := min(maxCTAsByWarps, maxCTAsByRegs)
	if sharedBytes > 0 {
		maxCTAsByShared := c.cfg.MaxSharedPerSM / sharedBytes
		activeCTAs = min(activeCTAs, maxCTAsByShared)
	}
	if activeCTAs <= 0 {
		rec.State = StateRefused
		rec.Err = fmt.Errorf("cudaautotune: candidate %q yields 0 active CTAs/SM on %s: %w",
			cand.Name, c.cfg.TargetArch, cudaerrors.ErrUnsupported)
		return rec, nil
	}

	activeWarps := activeCTAs * warpsPerCTA
	rec.ActiveCTAsPerSM = activeCTAs
	rec.ActiveWarpsPerSM = activeWarps
	rec.HeuristicScore = computeHeuristicScore(cand, activeWarps, c.cfg.MaxWarpsPerSM, spillStores, spillLoads, wgmmaSerialized)

	if cand.MeasuredLatencyNs > 0 {
		rec.State = StateMeasured
		rec.Err = nil
	} else {
		rec.State = StatePending
		rec.Err = fmt.Errorf("cudaautotune: candidate %q on %s: %w",
			cand.Name, c.cfg.TargetArch, cudaerrors.ErrHardwarePending)
	}
	return rec, nil
}

func lookupEntryFunction(rep *ptxasinfo.Report, entryName, targetArch string) *ptxasinfo.Function {
	if rep == nil {
		return nil
	}
	if fn := rep.Lookup(entryName, targetArch); fn != nil {
		return fn
	}
	fns := rep.Functions()
	for _, fn := range fns {
		if fn.Name == entryName {
			return fn
		}
	}
	for _, fn := range fns {
		if fn.Entry {
			return fn
		}
	}
	if len(fns) == 1 {
		return fns[0]
	}
	return nil
}

func computeHeuristicScore(cand Candidate, activeWarps, maxWarpsPerSM, spillStores, spillLoads, wgmmaSerialized int) float64 {
	occupancyRatio := float64(activeWarps) / float64(maxWarpsPerSM)
	score := 100.0 * occupancyRatio

	if cand.PipelineStages >= 2 {
		stages := min(cand.PipelineStages, 6)
		score += float64(stages-1) * 4.0
	}
	if cand.UnrollFactor >= 2 {
		unroll := min(cand.UnrollFactor, 16)
		score += math.Log2(float64(unroll)) * 2.5
	}

	spillBytes := spillStores + spillLoads
	if spillBytes > 0 {
		score -= 50.0 + float64(spillBytes)*2.5
	}
	if wgmmaSerialized > 0 {
		score -= float64(wgmmaSerialized) * 35.0
	}
	return score
}

// BestHeuristic evaluates all candidates (if not already evaluated) and returns the
// non-refused [CandidateReceipt] with the highest static spill-penalized heuristic score.
func (c *Campaign) BestHeuristic() (CandidateReceipt, error) {
	if c == nil {
		return CandidateReceipt{}, errors.New("cudaautotune: nil campaign")
	}
	receipts := c.receipts
	if len(receipts) == 0 {
		var err error
		receipts, err = c.EvaluateAll()
		if err != nil {
			return CandidateReceipt{}, err
		}
	}

	var (
		best  CandidateReceipt
		found bool
	)
	for _, r := range receipts {
		if r.State == StateRefused {
			continue
		}
		if !found || r.HeuristicScore > best.HeuristicScore {
			best = r
			found = true
		}
	}
	if !found {
		return CandidateReceipt{}, fmt.Errorf("cudaautotune: all %d candidates refused on %s: %w",
			len(receipts), c.cfg.TargetArch, cudaerrors.ErrUnsupported)
	}
	return best, nil
}

// BestMeasured evaluates all candidates (if not already evaluated) and returns the
// [StateMeasured] receipt with the lowest hardware execution latency.
// If no non-refused candidate has a hardware measurement, BestMeasured returns an error
// wrapping [cudaerrors.ErrHardwarePending].
func (c *Campaign) BestMeasured() (CandidateReceipt, error) {
	if c == nil {
		return CandidateReceipt{}, errors.New("cudaautotune: nil campaign")
	}
	receipts := c.receipts
	if len(receipts) == 0 {
		var err error
		receipts, err = c.EvaluateAll()
		if err != nil {
			return CandidateReceipt{}, err
		}
	}

	var (
		best       CandidateReceipt
		found      bool
		hasPending bool
	)
	for _, r := range receipts {
		switch r.State {
		case StateMeasured:
			if !found || r.MeasuredLatencyNs < best.MeasuredLatencyNs ||
				(r.MeasuredLatencyNs == best.MeasuredLatencyNs && r.HeuristicScore > best.HeuristicScore) {
				best = r
				found = true
			}
		case StatePending:
			hasPending = true
		}
	}
	if found {
		return best, nil
	}
	if hasPending {
		return CandidateReceipt{}, fmt.Errorf("cudaautotune: no hardware timing measurements on %s: %w",
			c.cfg.TargetArch, cudaerrors.ErrHardwarePending)
	}
	return CandidateReceipt{}, fmt.Errorf("cudaautotune: all %d candidates refused on %s: %w",
		len(receipts), c.cfg.TargetArch, cudaerrors.ErrUnsupported)
}

// targetProfile returns the cudadevicetable profile of target, or of its
// arch-specific form for a plain or family target such as "sm_90" or
// "sm_100f": the products of one target share per-SM limits.
func targetProfile(target string) (cudadevicetable.Profile, error) {
	p, err := cudadevicetable.LookupProfile(target)
	if err == nil {
		return p, nil
	}
	if plain := cudadevicetable.Normalize(target); plain != "" {
		if p, err2 := cudadevicetable.LookupProfile(plain + "a"); err2 == nil {
			return p, nil
		}
	}
	return cudadevicetable.Profile{}, err
}
