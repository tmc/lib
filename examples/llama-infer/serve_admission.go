package main

import (
	"encoding/json"
	"log"
	"math"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

const (
	// servePrefillRows is the default per-step row budget, including decode rows.
	servePrefillRows    = 512
	serveMixedRows      = 512
	serveMaxPrefillRows = 4096
	serveDecodeRows     = 64
)

// serveStepRowBudget returns the row budget of a step with decodeRows decode
// rows when prefill-only steps have budget prefillOnlyRows.
func serveStepRowBudget(decodeRows, prefillOnlyRows int) int {
	if decodeRows > 0 {
		return serveMixedRows
	}
	if prefillOnlyRows <= 0 {
		return servePrefillRows
	}
	return prefillOnlyRows
}

// serveAdmissionPolicy describes a user-supplied linear cost fit, not a
// measured model. With both limits set, the tighter limit applies.
type serveAdmissionPolicy struct {
	BurstCoalesceMS float64 `json:"burst_coalesce_ms"`
	StepBudgetMS    float64 `json:"step_budget_ms"`
	StepBudgetMult  float64 `json:"step_budget_mult"`
	DecodeBaseMS    float64 `json:"decode_base_ms"`
	DecodeRowMS     float64 `json:"decode_row_ms"`
	PromptRowMS     float64 `json:"prompt_row_ms"`
}

// promptRows caps mixed steps only. At least one row makes progress when
// the decode estimate already exhausts the budget; the reason exposes this
// unavoidable exception rather than promising a hard latency bound.
func (p serveAdmissionPolicy) promptRows(decodeRows, available int) (int, string) {
	if decodeRows == 0 || available <= 0 || p.StepBudgetMS == 0 && p.StepBudgetMult == 0 {
		return available, "capacity"
	}
	base := p.DecodeBaseMS + float64(decodeRows)*p.DecodeRowMS
	budget := math.Inf(1)
	if p.StepBudgetMS > 0 {
		budget = p.StepBudgetMS
	}
	if p.StepBudgetMult > 0 {
		budget = min(budget, p.StepBudgetMult*base)
	}
	rows := math.Floor((budget - base) / p.PromptRowMS)
	if rows < 1 {
		return min(1, available), "step_budget_progress"
	}
	if rows >= float64(available) {
		return available, "capacity"
	}
	return int(rows), "step_budget"
}

func writeServeAdmissionLog(v any) {
	b, err := json.Marshal(v)
	if err == nil {
		log.Printf("serve_admission %s", b)
	}
}

func admissionPolicyFromSnapshot(s *servesettings.Snapshot) serveAdmissionPolicy {
	p := s.Scheduler
	return serveAdmissionPolicy{p.BurstCoalesceMS, p.StepBudgetMS, p.StepBudgetMult, p.DecodeBaseMS, p.DecodeRowMS, p.PromptRowMS}
}

func serveSchedulerAdmission(d continuousbatch.AdmissionDecision) { writeServeAdmissionLog(d) }

func runtimeServeRowBudget(chunk, burst, decodeRows int) int {
	return serveStepRowBudget(decodeRows, max(chunk, burst))
}

// servePromptRowLimit is the actual backend admission calculation. Opening
// prefills use their own token budget; mixed steps retain the physical bound.
func servePromptRowLimit(snapshot *servesettings.Snapshot, decodeRows int) (int, string) {
	available := runtimeServeRowBudget(snapshot.Prefill.ChunkRows, snapshot.Prefill.BurstPrefillTokens, decodeRows) - decodeRows
	if decodeRows > 0 {
		available = min(snapshot.Prefill.PromptRowsPerStep, serveMixedRows-decodeRows)
	}
	return admissionPolicyFromSnapshot(snapshot).promptRows(decodeRows, available)
}
