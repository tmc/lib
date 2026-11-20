package agenttrace

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strconv"
)

// MooncakeBlockTokens is the block size of the Mooncake FAST'25 traces:
// each hash id stands for 512 prompt tokens.
const MooncakeBlockTokens = 512

// A MooncakeRequest is one line of a Mooncake FAST'25 trace
// (github.com/kvcache-ai/Mooncake, FAST25-release/traces): an arrival time
// in milliseconds, prompt and output lengths in tokens, and the remapped
// hash ids of the prompt's 512-token blocks, equal ids marking blocks
// whose KV cache could be shared.
type MooncakeRequest struct {
	Timestamp    int64    `json:"timestamp"`
	InputLength  int      `json:"input_length"`
	OutputLength int      `json:"output_length"`
	HashIDs      []uint64 `json:"hash_ids"`
}

// ReadMooncake reads the first n requests of a Mooncake trace, or all of
// them when n <= 0, and returns them as one task in arrival order. Each
// request is one agent: a wait from the first request's arrival to its
// own, then one generate of the request's blocks, cut to its input length,
// with its output length as max_tokens. The blocks expand with seed, as
// [Blocks] expands any trace's, so equal hash ids give equal tokens.
//
// A replay of the task sends every request at its recorded arrival,
// scaled by [Options.DelayScale], whatever the server's speed: the open
// loop the trace was recorded under, not the closed loop of task slots.
func ReadMooncake(r io.Reader, n int, seed uint64) (*Task, error) {
	t := &Task{ID: "mooncake", CacheSaltScope: "task", Block: &BlockSpec{Size: MooncakeBlockTokens, Seed: seed}}
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<20), 64<<20)
	var t0 int64
	for line := 1; sc.Scan() && (n <= 0 || len(t.Agents) < n); line++ {
		if len(sc.Bytes()) == 0 {
			continue
		}
		var q MooncakeRequest
		if err := json.Unmarshal(sc.Bytes(), &q); err != nil {
			return nil, fmt.Errorf("mooncake line %d: %w", line, err)
		}
		if err := q.check(); err != nil {
			return nil, fmt.Errorf("mooncake line %d: %w", line, err)
		}
		if len(t.Agents) == 0 {
			t0 = q.Timestamp
		}
		if q.Timestamp < t0 {
			return nil, fmt.Errorf("mooncake line %d: timestamp %d before the first request's %d", line, q.Timestamp, t0)
		}
		at := float64(q.Timestamp-t0) / 1000
		t.Agents = append(t.Agents, &Agent{
			ID:    "req-" + strconv.Itoa(line),
			Block: t.Block,
			Events: []Event{
				{Kind: KindWait, Seconds: at, Actor: "other"},
				{Kind: KindGenerate, MaxTokens: q.OutputLength, PromptRuns: hashRuns(q.HashIDs), PromptLen: q.InputLength, SourceT: at, HasSourceT: true},
			},
		})
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("mooncake: %w", err)
	}
	if len(t.Agents) == 0 {
		return nil, errors.New("mooncake: no requests")
	}
	return t, nil
}

func (q *MooncakeRequest) check() error {
	switch {
	case q.Timestamp < 0:
		return errors.New("negative timestamp")
	case q.OutputLength <= 0:
		return errors.New("output_length must be positive")
	case q.InputLength <= 0:
		return errors.New("input_length must be positive")
	case len(q.HashIDs) == 0:
		return errors.New("no hash_ids")
	case q.InputLength > len(q.HashIDs)*MooncakeBlockTokens:
		return fmt.Errorf("input_length %d is more than its %d blocks hold", q.InputLength, len(q.HashIDs))
	case q.InputLength <= (len(q.HashIDs)-1)*MooncakeBlockTokens:
		return fmt.Errorf("input_length %d leaves its last block of %d empty", q.InputLength, len(q.HashIDs))
	}
	return nil
}

// hashRuns returns ids as runs of consecutive ids.
func hashRuns(ids []uint64) []Run {
	var runs []Run
	for _, id := range ids {
		if k := len(runs) - 1; k >= 0 && runs[k].First+runs[k].Count == id {
			runs[k].Count++
			continue
		}
		runs = append(runs, Run{First: id, Count: 1})
	}
	return runs
}

// promptLen returns the number of tokens of e's prompt runs, expanded at
// size tokens per block, for [Blocks.Tokens]: -1 for all of them, or
// PromptLen scaled from the trace's block size, rounded up.
func (e *Event) promptLen(traceSize, size int) int {
	if e.PromptLen <= 0 {
		return -1
	}
	return (e.PromptLen*size + traceSize - 1) / traceSize
}
