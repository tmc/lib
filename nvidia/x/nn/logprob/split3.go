// SPDX-License-Identifier: Apache-2.0

package logprob

import (
	"fmt"
	"math"
	"slices"
)

// A Split3Row is one token of a three-way split.
type Split3Row struct {
	Pos     int   `json:"pos"`
	Token   int32 `json:"token"`
	Ref     Bits  `json:"ref"`
	Prefill Bits  `json:"prefill"`
	Decode  Bits  `json:"decode"`
	// RefPrefill is prefill - ref: the engine's numerics against the
	// reference, with no cache in the way.
	RefPrefill float64 `json:"ref_prefill"`
	// PrefillDecode is decode - prefill: what the cache and the decode
	// path add on top of the engine's own prefill.
	PrefillDecode float64 `json:"prefill_decode"`
	// The k3 estimates of each comparison, with log r taken as the first
	// path's log-probability minus the second's. k3 is not additive:
	// K3RefDecode is not K3RefPrefill + K3PrefillDecode.
	K3RefPrefill    float64 `json:"k3_ref_prefill"`
	K3PrefillDecode float64 `json:"k3_prefill_decode"`
	K3RefDecode     float64 `json:"k3_ref_decode"`
}

// Split3Result is a three-way split of a recorded decode.
type Split3Result struct {
	Rows    []Split3Row `json:"rows"`
	Missing []int       `json:"missing,omitempty"`
	// Flagged lists the positions any of the three records flags
	// [FlagSupportMismatch].
	Flagged []int `json:"flagged,omitempty"`
	// Summaries of |RefPrefill|, |PrefillDecode| and each k3.
	RefPrefill      Summary `json:"ref_prefill"`
	PrefillDecode   Summary `json:"prefill_decode"`
	K3RefPrefill    Summary `json:"k3_ref_prefill"`
	K3PrefillDecode Summary `json:"k3_prefill_decode"`
	K3RefDecode     Summary `json:"k3_ref_decode"`
	// Classes counts tokens by which difference is over its threshold:
	// "agree", "prefill" (engine numerics), "cache" (decode or cache
	// state) and "both".
	Classes map[string]int `json:"classes"`
}

// Split3 compares a reference, a clean-cache teacher-forced prefill of
// the recorded tokens, and the recorded decode itself. A token is
// classified by whether |prefill - ref| exceeds prefillThreshold and
// whether |decode - prefill| exceeds decodeThreshold; each threshold
// should come from an A/A baseline of its own comparison.
func Split3(ref, prefill, decode *Record, prefillThreshold, decodeThreshold float64) (*Split3Result, error) {
	rp, err := Align(ref, prefill)
	if err != nil {
		return nil, fmt.Errorf("ref vs prefill: %w", err)
	}
	pd, err := Align(prefill, decode)
	if err != nil {
		return nil, fmt.Errorf("prefill vs decode: %w", err)
	}
	res := &Split3Result{Classes: map[string]int{}}
	res.Missing = append(res.Missing, rp.Missing...)
	res.Missing = append(res.Missing, pd.Missing...)
	res.Flagged = sortedInts(append(slices.Clone(rp.Flagged), pd.Flagged...))
	dec := make(map[int]Position, len(pd.Pairs))
	for _, p := range pd.Pairs {
		dec[p.Pos] = p.Got
	}
	var a, b, c, d, e []float64
	var pos []int
	for _, p := range rp.Pairs {
		dp, ok := dec[p.Pos]
		if !ok {
			continue // in rp.Pairs but not pd.Pairs: already in Missing
		}
		r, f, g := p.Ref.LogProb, p.Got.LogProb, dp.LogProb
		row := Split3Row{
			Pos: p.Pos, Token: p.Token,
			Ref: p.Ref.Bits, Prefill: p.Got.Bits, Decode: dp.Bits,
			RefPrefill:      p.Delta(),
			PrefillDecode:   Pair{Ref: p.Got, Got: dp}.Delta(),
			K3RefPrefill:    k3(r - f),
			K3PrefillDecode: k3(f - g),
			K3RefDecode:     k3(r - g),
		}
		res.Rows = append(res.Rows, row)
		pos = append(pos, p.Pos)
		a = append(a, math.Abs(row.RefPrefill))
		b = append(b, math.Abs(row.PrefillDecode))
		c = append(c, row.K3RefPrefill)
		d = append(d, row.K3PrefillDecode)
		e = append(e, row.K3RefDecode)
		overP := !(math.Abs(row.RefPrefill) <= prefillThreshold)
		overD := !(math.Abs(row.PrefillDecode) <= decodeThreshold)
		switch {
		case overP && overD:
			res.Classes["both"]++
		case overP:
			res.Classes["prefill"]++
		case overD:
			res.Classes["cache"]++
		default:
			res.Classes["agree"]++
		}
	}
	res.RefPrefill = Summarize(a, pos, prefillThreshold)
	res.PrefillDecode = Summarize(b, pos, decodeThreshold)
	res.K3RefPrefill = Summarize(c, pos, 0)
	res.K3PrefillDecode = Summarize(d, pos, 0)
	res.K3RefDecode = Summarize(e, pos, 0)
	return res, nil
}

func sortedInts(s []int) []int {
	slices.Sort(s)
	return slices.Compact(s)
}
