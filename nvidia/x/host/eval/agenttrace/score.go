package agenttrace

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
)

// A Score is the steady-window score of a run, field for field the output
// of the reference score.py. Fields that score.py reports as null are nil.
type Score struct {
	Files                   int                        `json:"files"`
	WindowStartNs           int64                      `json:"window_start_ns"`
	WindowEndNs             int64                      `json:"window_end_ns"`
	WindowS                 float64                    `json:"window_s"`
	ReplayPreset            []string                   `json:"replay_preset"`
	ReplayDiffersFromPreset map[string]json.RawMessage `json:"replay_differs_from_preset"`
	ReplayContextModes      []string                   `json:"replay_context_modes"`
	CompletedModelRequests  int                        `json:"completed_model_requests"`
	CompletedTraces         int                        `json:"completed_traces"`
	FailedRequests          int                        `json:"failed_requests"`
	FailuresByClass         map[string]int             `json:"failures_by_class"`
	CancelledRequests       int                        `json:"cancelled_requests"`
	MigratedRequests        int                        `json:"migrated_requests"`
	WarmupRequests          int                        `json:"warmup_requests"`
	RequestsPerS            float64                    `json:"requests_per_s"`
	CompletionTokS          float64                    `json:"completion_tok_s"`
	NewPromptTokS           *float64                   `json:"new_prompt_tok_s"`
	CacheHit                *float64                   `json:"cache_hit"`
	MeanPromptTokens        *float64                   `json:"mean_prompt_tokens"`
	InflightMean            float64                    `json:"inflight_mean"`
	TTFTP50                 *float64                   `json:"ttft_p50"`
	TTFTP90                 *float64                   `json:"ttft_p90"`
	TTFTP95                 *float64                   `json:"ttft_p95"`
	TTFTP99                 *float64                   `json:"ttft_p99"`
	TTFTMean                *float64                   `json:"ttft_mean"`
	E2EMean                 *float64                   `json:"e2e_mean"`
	E2EP95                  *float64                   `json:"e2e_p95"`

	// CachedUnreported counts completed window requests whose
	// cached_prompt_tokens was null. score.py fails on such a run; here
	// CacheHit and NewPromptTokS are then nil.
	CachedUnreported int `json:"cached_unreported,omitempty"`
}

// cancelled are the error classes of requests cancelled when the client
// stops: truncations, not failures.
var cancelled = map[string]bool{"CancelledError": true, "_BenchmarkAdmissionStopped": true}

// A LifecycleEvent is one line of a client lifecycle file. Only the fields
// the scorer reads are decoded.
type LifecycleEvent struct {
	TsNs    int64           `json:"ts_ns"`
	Event   string          `json:"event"`
	Request *LifecycleID    `json:"request"`
	Attrs   json.RawMessage `json:"attrs"`
}

// A LifecycleID is the request identity of a lifecycle event.
type LifecycleID struct {
	ExperimentRequestID string `json:"experiment_request_id"`
}

type completeAttrs struct {
	PromptTokens       int64   `json:"prompt_tokens"`
	CachedPromptTokens *int64  `json:"cached_prompt_tokens"`
	CompletionTokens   int64   `json:"completion_tokens"`
	ReplayContextMode  *string `json:"replay_context_mode"`
	ClientTiming       *struct {
		RequestStartTsNs     *int64 `json:"request_start_ts_ns"`
		FirstParsedTokenTsNs *int64 `json:"first_parsed_token_ts_ns"`
	} `json:"client_timing"`
}

// ScoreDir scores the run in dir, whose lifecycle files are named
// trie-lifecycle-*.jsonl and replay settings replay-settings-*.json: the
// window opens skipS seconds after the first event of any file and lasts
// windowS seconds.
func ScoreDir(dir string, skipS, windowS float64) (*Score, error) {
	files, err := filepath.Glob(filepath.Join(dir, "trie-lifecycle-*.jsonl"))
	if err != nil {
		return nil, err
	}
	sort.Strings(files)
	var logs [][]LifecycleEvent
	for _, name := range files {
		evs, err := readLifecycle(name)
		if err != nil {
			return nil, err
		}
		logs = append(logs, evs)
	}
	settings, err := filepath.Glob(filepath.Join(dir, "replay-settings-*.json"))
	if err != nil {
		return nil, err
	}
	sort.Strings(settings)
	var replays []ReplaySettings
	for _, name := range settings {
		data, err := os.ReadFile(name)
		if err != nil {
			return nil, err
		}
		var r ReplaySettings
		if err := json.Unmarshal(data, &r); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		replays = append(replays, r)
	}
	s, err := ScoreLogs(logs, skipS, windowS)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", dir, err)
	}
	presets := map[string]bool{}
	for _, r := range replays {
		presets[r.Preset] = true
		for k, v := range r.DiffersFromPreset {
			s.ReplayDiffersFromPreset[k] = v
		}
	}
	s.ReplayPreset = sortedKeys(presets)
	return s, nil
}

// ReplaySettings is the part of a replay-settings file the scorer reads.
type ReplaySettings struct {
	Preset            string                     `json:"preset"`
	DiffersFromPreset map[string]json.RawMessage `json:"differs_from_preset"`
}

func readLifecycle(name string) ([]LifecycleEvent, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return ReadLifecycle(f)
}

// ReadLifecycle reads the events of one lifecycle file.
func ReadLifecycle(r io.Reader) ([]LifecycleEvent, error) {
	var evs []LifecycleEvent
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 64<<20)
	for sc.Scan() {
		if len(sc.Bytes()) == 0 {
			continue
		}
		var e LifecycleEvent
		if err := json.Unmarshal(sc.Bytes(), &e); err != nil {
			return nil, err
		}
		evs = append(evs, e)
	}
	return evs, sc.Err()
}

func sortedKeys(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// ScoreLogs scores the events of one run, one slice per lifecycle file in
// the order score.py globs them. Replay settings are left empty.
func ScoreLogs(logs [][]LifecycleEvent, skipS, windowS float64) (*Score, error) {
	first, have := int64(0), false
	for _, evs := range logs {
		if len(evs) > 0 && (!have || evs[0].TsNs < first) {
			first, have = evs[0].TsNs, true
		}
	}
	if !have {
		return nil, errors.New("no lifecycle events")
	}
	start := first + int64(skipS*1e9)
	end := start + int64(windowS*1e9)

	type rid struct {
		file int
		id   string
	}
	type admit struct {
		ts   int64
		warm bool
	}
	admits := map[rid]admit{}
	var order []rid // admission order, as Python dicts iterate
	ends := map[rid]int64{}
	completes := map[rid]completeAttrs{}
	failures := map[rid]*string{}
	migrated := map[rid]bool{}
	traces := 0
	for i, evs := range logs {
		for _, e := range evs {
			if e.Request == nil {
				return nil, fmt.Errorf("lifecycle event %s has no request", e.Event)
			}
			r := rid{i, e.Request.ExperimentRequestID}
			switch e.Event {
			case "CLIENT_ADMIT":
				var a struct {
					Warmup any `json:"warmup"`
				}
				if err := unmarshalAttrs(e.Attrs, &a); err != nil {
					return nil, err
				}
				if _, ok := admits[r]; !ok {
					order = append(order, r)
				}
				admits[r] = admit{e.TsNs, truthy(a.Warmup)}
			case "CLIENT_COMPLETE":
				var a completeAttrs
				if err := unmarshalAttrs(e.Attrs, &a); err != nil {
					return nil, err
				}
				completes[r], ends[r] = a, e.TsNs
			case "REQUEST_FAILED":
				var a struct {
					ErrorClass *string `json:"error_class"`
				}
				if err := unmarshalAttrs(e.Attrs, &a); err != nil {
					return nil, err
				}
				failures[r], ends[r] = a.ErrorClass, e.TsNs
			case "TRACE_COMPLETE":
				if start <= e.TsNs && e.TsNs < end {
					traces++
				}
			case "CLIENT_MIGRATE":
				migrated[r] = true
			}
		}
	}

	var busy int64
	var window []rid
	warmups := 0
	for _, r := range order {
		a := admits[r]
		stop := end
		if t, ok := ends[r]; ok {
			stop = min(t, end)
		}
		busy += max(0, stop-max(a.ts, start))
		if start <= a.ts && a.ts < end && !a.warm {
			window = append(window, r)
		}
		if a.warm {
			warmups++
		}
	}
	s := &Score{
		Files:                   len(logs),
		WindowStartNs:           start,
		WindowEndNs:             end,
		WindowS:                 float64(end-start) / 1e9,
		ReplayPreset:            []string{},
		ReplayDiffersFromPreset: map[string]json.RawMessage{},
		FailuresByClass:         map[string]int{},
		WarmupRequests:          warmups,
	}
	var done []completeAttrs
	modes := map[string]bool{}
	for _, r := range window {
		if f, ok := failures[r]; ok && f != nil && !cancelled[*f] {
			s.FailuresByClass[*f]++
			s.FailedRequests++
		}
		if f, ok := failures[r]; ok && f != nil && cancelled[*f] {
			s.CancelledRequests++
		}
		if migrated[r] {
			s.MigratedRequests++
		}
		c, ok := completes[r]
		if !ok {
			continue
		}
		done = append(done, c)
		mode := "recorded"
		if c.ReplayContextMode != nil {
			mode = *c.ReplayContextMode
		}
		modes[mode] = true
	}
	s.ReplayContextModes = sortedKeys(modes)
	s.CompletedModelRequests = len(done)
	s.CompletedTraces = traces
	span := s.WindowS
	var prompt, cached, completion int64
	for _, a := range done {
		prompt += a.PromptTokens
		completion += a.CompletionTokens
		if a.CachedPromptTokens == nil {
			s.CachedUnreported++
		} else {
			cached += *a.CachedPromptTokens
		}
	}
	s.RequestsPerS = float64(len(done)) / span
	s.CompletionTokS = float64(completion) / span
	if s.CachedUnreported == 0 {
		s.NewPromptTokS = ptr(float64(prompt-cached) / span)
		if prompt != 0 {
			s.CacheHit = ptr(float64(cached) / float64(prompt))
		}
	}
	if len(done) > 0 {
		s.MeanPromptTokens = ptr(float64(prompt) / float64(len(done)))
	}
	s.InflightMean = float64(busy) / float64(end-start)
	var ttft, e2e []*float64
	for _, r := range window {
		c, ok := completes[r]
		if !ok {
			continue
		}
		var st, ft *int64
		if c.ClientTiming != nil {
			st, ft = c.ClientTiming.RequestStartTsNs, c.ClientTiming.FirstParsedTokenTsNs
		}
		if st != nil && *st != 0 && ft != nil && *ft != 0 {
			ttft = append(ttft, ptr(float64(*ft-*st)/1e9))
		} else {
			ttft = append(ttft, nil)
		}
		if st != nil && *st != 0 {
			e2e = append(e2e, ptr(float64(ends[r]-*st)/1e9))
		} else {
			e2e = append(e2e, nil)
		}
	}
	s.TTFTP50, s.TTFTP90, s.TTFTP95, s.TTFTP99 = pct(ttft, 50), pct(ttft, 90), pct(ttft, 95), pct(ttft, 99)
	s.TTFTMean, s.E2EMean, s.E2EP95 = mean(ttft), mean(e2e), pct(e2e, 95)
	return s, nil
}

func unmarshalAttrs(raw json.RawMessage, v any) error {
	if len(raw) == 0 || string(raw) == "null" {
		return nil
	}
	return json.Unmarshal(raw, v)
}

// truthy reports whether a JSON value is true in Python's bool().
func truthy(v any) bool {
	switch v := v.(type) {
	case nil:
		return false
	case bool:
		return v
	case float64:
		return v != 0
	case string:
		return v != ""
	case []any:
		return len(v) > 0
	case map[string]any:
		return len(v) > 0
	}
	return true
}

func ptr[T any](v T) *T { return &v }

// pct is score.py's _pct: the element at index min(n-1, int(p/100*n)) of
// the sorted non-null values.
func pct(xs []*float64, p int) *float64 {
	var v []float64
	for _, x := range xs {
		if x != nil {
			v = append(v, *x)
		}
	}
	if len(v) == 0 {
		return nil
	}
	sort.Float64s(v)
	return ptr(v[min(len(v)-1, int(float64(p)/100*float64(len(v))))])
}

// mean is score.py's _mean. It sums as CPython 3.12 and later's sum()
// does, with Neumaier compensation, so that results agree to the bit.
func mean(xs []*float64) *float64 {
	var sum, c float64
	n := 0
	for _, x := range xs {
		if x == nil {
			continue
		}
		t := sum + *x
		if math.Abs(sum) >= math.Abs(*x) {
			c += (sum - t) + *x
		} else {
			c += (*x - t) + sum
		}
		sum = t
		n++
	}
	if n == 0 {
		return nil
	}
	if c != 0 && !math.IsInf(c, 0) && !math.IsNaN(c) {
		sum += c
	}
	return ptr(sum / float64(n))
}
