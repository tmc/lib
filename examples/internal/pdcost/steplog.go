package pdcost

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"sort"
)

// StepLog is a serve step log split into the steps each model fits.
// Mixed (prompt and decode rows in one step), graph-capture and
// speculative steps fit neither model; they are counted and excluded, and
// break the windows around them.
type StepLog struct {
	Prefill     []PrefillStep `json:"prefill"`
	Decode      []DecodeStep  `json:"decode"`
	Mixed       int           `json:"mixed"`
	Capture     int           `json:"capture"`
	Speculative int           `json:"speculative"`
}

// stepRecord is the subset of llama-infer's serve step record
// (-serve-step-log) the fits read.
type stepRecord struct {
	StepID     uint64   `json:"step_id"`
	Start      int64    `json:"wall_start_unix_ns"`
	End        int64    `json:"wall_end_unix_ns"`
	WallMS     *float64 `json:"wall_ms"`
	DecodeRows int      `json:"decode_rows"`
	PromptRows int      `json:"prompt_rows"`
	Parts      []struct {
		Rows     int  `json:"rows"`
		StartPos int  `json:"start_pos"`
		First    bool `json:"first_chunk"`
		Matched  *int `json:"prefix_matched_tokens"`
	} `json:"prompt_parts"`
	Graph       string          `json:"graph_or_eager"`
	Speculation json.RawMessage `json:"speculation"`
}

// ReadStepLog reads a llama-infer serve step log (JSON Lines). Step time
// is the record's wall_ms. The engine has no host-memory KV tier, so every
// part's Restored is zero. A prompt step whose parts do not account for
// its prompt rows, or a first chunk without a recorded prefix match, is an
// error.
func ReadStepLog(r io.Reader) (StepLog, error) {
	var log StepLog
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 1<<20), 64<<20)
	for line := 1; sc.Scan(); line++ {
		b := bytes.TrimSpace(sc.Bytes())
		if len(b) == 0 {
			continue
		}
		var rec stepRecord
		if err := json.Unmarshal(b, &rec); err != nil {
			return log, fmt.Errorf("pdcost: step log line %d: %w", line, err)
		}
		if rec.WallMS == nil || *rec.WallMS <= 0 || rec.End < rec.Start {
			return log, fmt.Errorf("pdcost: step log line %d: missing step time", line)
		}
		switch {
		case rec.Graph == "graph_capture":
			log.Capture++
		case len(rec.Speculation) > 0 && string(rec.Speculation) != "null":
			log.Speculative++
		case rec.PromptRows > 0 && rec.DecodeRows > 0:
			log.Mixed++
		case rec.PromptRows > 0:
			s := PrefillStep{ID: rec.StepID, Start: rec.Start, End: rec.End, MS: *rec.WallMS}
			rows := 0
			for _, p := range rec.Parts {
				part := PrefillPart{Uncached: p.Rows, Context: p.StartPos}
				if p.First {
					if p.Matched == nil {
						return log, fmt.Errorf("pdcost: step log line %d: first chunk without prefix_matched_tokens", line)
					}
					part.Cached = *p.Matched
				}
				rows += p.Rows
				s.Parts = append(s.Parts, part)
			}
			if rows != rec.PromptRows {
				return log, fmt.Errorf("pdcost: step log line %d: prompt parts hold %d of %d rows", line, rows, rec.PromptRows)
			}
			log.Prefill = append(log.Prefill, s)
		case rec.DecodeRows > 0:
			log.Decode = append(log.Decode, DecodeStep{ID: rec.StepID, Start: rec.Start, End: rec.End, MS: *rec.WallMS, Batch: rec.DecodeRows, Tokens: 1})
		}
	}
	if err := sc.Err(); err != nil {
		return log, fmt.Errorf("pdcost: read step log: %w", err)
	}
	sort.Slice(log.Prefill, func(i, j int) bool { return log.Prefill[i].ID < log.Prefill[j].ID })
	sort.Slice(log.Decode, func(i, j int) bool { return log.Decode[i].ID < log.Decode[j].ID })
	return log, nil
}
