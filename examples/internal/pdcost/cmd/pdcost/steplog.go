package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"strconv"

	"github.com/tmc/lib/examples/internal/pdcost"
)

// stepLogReport is the output of -mode fit-steplog.
type stepLogReport struct {
	SHA256 string `json:"steplog_sha256"`
	Steps  struct {
		Prefill     int `json:"prefill"`
		Decode      int `json:"decode"`
		Mixed       int `json:"mixed"`
		Capture     int `json:"capture"`
		Speculative int `json:"speculative"`
	} `json:"steps"`
	RestoreTerm   string                       `json:"restore_term"`
	Prefill       *pdcost.PrefillModel         `json:"prefill,omitempty"`
	PrefillError  string                       `json:"prefill_error,omitempty"`
	NoPairs       *pdcost.StepFit              `json:"prefill_without_pairs,omitempty"`
	PrefillSteps  map[string]pdcost.StepErrors `json:"prefill_held_out_steps,omitempty"`
	Decode        *pdcost.DecodeModel          `json:"decode,omitempty"`
	DecodeError   string                       `json:"decode_error,omitempty"`
	DecodeSteps   map[string]pdcost.StepErrors `json:"decode_held_out_steps,omitempty"`
	DecodeStepsMS map[string]float64           `json:"decode_step_ms,omitempty"`
}

// batchGroup names the batch-size group of n requests.
func batchGroup(n int) string {
	switch {
	case n == 1:
		return "1"
	case n <= 8:
		return "2-8"
	}
	return ">8"
}

// runStepLog fits the prefill and decode models to a serve step log and
// writes the report. A refused fit is reported, not returned as an error,
// unless both fits are refused.
func runStepLog(r io.Reader, window int, moe *pdcost.MoE, w io.Writer) error {
	h := sha256.New()
	log, err := pdcost.ReadStepLog(io.TeeReader(r, h))
	if err != nil {
		return err
	}
	var rep stepLogReport
	rep.SHA256 = fmt.Sprintf("%x", h.Sum(nil))
	rep.Steps.Prefill, rep.Steps.Decode = len(log.Prefill), len(log.Decode)
	rep.Steps.Mixed, rep.Steps.Capture, rep.Steps.Speculative = log.Mixed, log.Capture, log.Speculative

	p, err := pdcost.FitPrefill(log.Prefill, window, true)
	if err == nil {
		rep.RestoreTerm = "fitted"
	} else {
		rep.RestoreTerm = "refused: " + err.Error()
		p, err = pdcost.FitPrefill(log.Prefill, window, false)
	}
	if err != nil {
		rep.PrefillError = err.Error()
	} else {
		rep.Prefill = p
		rep.PrefillSteps = map[string]pdcost.StepErrors{}
		pred, obs := map[string][]float64{}, map[string][]float64{}
		for _, s := range log.Prefill {
			if s.Start >= p.Split {
				g := batchGroup(len(s.Parts))
				pred[g] = append(pred[g], p.StepMS(s, true))
				obs[g] = append(obs[g], s.MS)
			}
		}
		for g := range obs {
			rep.PrefillSteps[g] = pdcost.Errors(pred[g], obs[g])
		}
		// The ablation drops the pairs column: does A carry information?
		wins := pdcost.PrefillWindows(log.Prefill, window, false)
		for i := range wins {
			wins[i].Features = wins[i].Features[:2]
		}
		if f, _, err := pdcost.FitWindows([]string{"steps", "uncached"}, wins, pdcost.MinPrefillTrain, pdcost.MinPrefillHeld); err == nil {
			rep.NoPairs = &f
		}
	}

	d, err := pdcost.FitDecode(log.Decode, moe)
	if err != nil {
		rep.DecodeError = err.Error()
	} else {
		rep.Decode = d
		rep.DecodeSteps, rep.DecodeStepsMS = map[string]pdcost.StepErrors{}, map[string]float64{}
		pred, obs := map[string][]float64{}, map[string][]float64{}
		for _, s := range log.Decode {
			if s.Start >= d.Split {
				for _, g := range []string{batchGroup(s.Batch), "B=" + strconv.Itoa(s.Batch)} {
					pred[g] = append(pred[g], d.StepMS(s.Batch, true))
					obs[g] = append(obs[g], s.MS)
				}
			}
			rep.DecodeStepsMS["B="+strconv.Itoa(s.Batch)] = d.StepMS(s.Batch, false)
		}
		for g := range obs {
			rep.DecodeSteps[g] = pdcost.Errors(pred[g], obs[g])
		}
	}
	e := json.NewEncoder(w)
	e.SetIndent("", "  ")
	if err := e.Encode(rep); err != nil {
		return err
	}
	if rep.Prefill == nil && rep.Decode == nil {
		return fmt.Errorf("pdcost: prefill and decode fits refused")
	}
	return nil
}
