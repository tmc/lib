package servebenchcmd

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/host/eval/agenttrace"
)

// traceCmd replays an agent trace (or a synthetic one) against a server
// and reports the measured prefix-cache hit rate beside the ideal ceiling.
func traceCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("trace", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ls := agenttrace.DefaultLongSession()
	fs.IntVar(&ls.MedianTokens, "session-median-tokens", ls.MedianTokens, "long-session: median prompt length over requests, in tokens at the trace's block size")
	fs.IntVar(&ls.Turns, "session-turns", ls.Turns, "long-session: turns per conversation from its opening transcript on")
	fs.DurationVar(&ls.TTL, "session-ttl", ls.TTL, "long-session: the idle time a long gap between turns exceeds")
	fs.Float64Var(&ls.LongGaps, "session-long-gaps", ls.LongGaps, "long-session: fraction of gaps between turns longer than -session-ttl")
	fs.Float64Var(&ls.ColdStarts, "session-cold-starts", ls.ColdStarts, "long-session: fraction of conversations that open with their whole opening transcript")
	var (
		url         = fs.String("url", "", "server base `URL`, without /v1 (required)")
		model       = fs.String("model", "", "model name sent in requests (required)")
		tracePath   = fs.String("trace", "", "trace `file`, one task per line")
		synth       = fs.String("synth", "", "replay a synthetic `shape` instead: decode-heavy, dynamic, prefill-heavy or long-session")
		mooncake    = fs.String("mooncake", "", "replay a Mooncake FAST'25 `trace` instead, at its recorded arrivals: toolagent (downloaded into -mooncake-dir) or a trace file; -tasks takes its first n requests")
		mooncakeDir = fs.String("mooncake-dir", defaultMooncakeDir(), "`dir` the -mooncake trace is downloaded into")
		sloTTFT     = fs.Duration("slo-ttft", 0, "with -slo-itl, the time to first token a request must meet to attain the SLO")
		sloITL      = fs.Duration("slo-itl", 0, "with -slo-ttft, the mean inter-token latency a request must meet to attain the SLO")
		tasksN      = fs.Int("tasks", 0, "use the first `n` tasks of the trace (0: all; -synth: 8, or 32 for long-session)")
		seed        = fs.Uint64("seed", 1, "seed of the warm-start draws and of -synth")
		vocab       = fs.String("vocab", "", "tokenizer.json `file` whose single-token words form the token pool (required for token prompts)")
		conc        = fs.Int("concurrency", 4, "concurrent task slots")
		duration    = fs.Duration("duration", 0, "stop admitting tasks after this long and cancel requests in flight; 0 replays each task once")
		warm        = fs.Bool("warm-start", false, "begin each slot's first task at a random cut through its recorded span")
		delayScale  = fs.Float64("delay-scale", 1, "multiply every recorded wait by this; negative drops waits")
		maxTool     = fs.Float64("max-tool-delay", 120, "clip tool waits to this many seconds (0: no clip)")
		maxUser     = fs.Float64("max-user-delay", 120, "clip user waits to this many seconds (0: no clip)")
		perBlock    = fs.Int("tokens-per-block", 0, "expand each block to this many tokens (0: the trace's block size)")
		maxPrompt   = fs.Int("max-prompt-tokens", 0, "skip generates with longer prompts (0: no limit)")
		maxOutput   = fs.Int("max-output-tokens", 0, "cap each request's output (0: no cap)")
		prefixBlock = fs.Int("prefix-block", 16, "block size of the ideal-cache registry, in tokens")
		out         = fs.String("out", "", "`dir` for trie-lifecycle-0.jsonl and summary.json (required)")
		skip        = fs.Float64("skip-s", 0, "score window start, seconds after the first event")
		window      = fs.Float64("window-s", 0, "score window length in seconds (0: to the end of the run)")
		timeout     = fs.Duration("request-timeout", 10*time.Minute, "per-request timeout")
		mapTokens   = fs.Bool("map-tokens", true, "map recorded token ids (not block expansions) into the pool modulo its size")
		promptCheck = fs.Int("prompt-offset", 1, "tokens the server adds to each prompt (the BOS token), for the round-trip check")
	)
	if err := fs.Parse(args); err != nil {
		return err
	}
	sources := 0
	for _, s := range []string{*tracePath, *synth, *mooncake} {
		if s != "" {
			sources++
		}
	}
	if *url == "" || *model == "" || *out == "" || sources != 1 {
		return errors.New("usage: servebench trace -url URL -model NAME -out DIR (-trace FILE | -synth SHAPE | -mooncake TRACE) [flags]")
	}
	if (*sloTTFT > 0) != (*sloITL > 0) {
		return errors.New("-slo-ttft and -slo-itl go together")
	}
	var sessionFlags []string
	fs.Visit(func(f *flag.Flag) {
		if strings.HasPrefix(f.Name, "session-") {
			sessionFlags = append(sessionFlags, "-"+f.Name)
		}
	})
	var long *agenttrace.LongSessionConfig
	if *synth == agenttrace.LongSession.String() {
		long = &ls
	} else if len(sessionFlags) > 0 {
		return fmt.Errorf("%s apply only to -synth long-session", strings.Join(sessionFlags, ", "))
	}
	var tasks []*agenttrace.Task
	var err error
	if *mooncake != "" {
		tasks, err = loadMooncake(*mooncake, *mooncakeDir, *tasksN, *seed)
		*tracePath = *mooncake
	} else {
		tasks, err = loadTraceTasks(*tracePath, *synth, *tasksN, *seed, long)
	}
	if err != nil {
		return err
	}
	var pool []int
	var words map[int]string
	if *vocab != "" {
		if pool, words, err = wordPool(*vocab); err != nil {
			return err
		}
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	lf, err := os.Create(filepath.Join(*out, "trie-lifecycle-0.jsonl"))
	if err != nil {
		return err
	}
	defer lf.Close()
	lc := agenttrace.NewLifecycleWriter(lf, filepath.Base(*out), *conc)

	// Agents of many tasks are in flight at once: keep their connections
	// alive rather than exhaust ephemeral ports.
	tr := http.DefaultTransport.(*http.Transport).Clone()
	tr.MaxIdleConns, tr.MaxIdleConnsPerHost = 1024, 1024
	client := &http.Client{Transport: tr}
	base := strings.TrimSuffix(*url, "/")
	s := &traceSender{client: client, base: base, model: *model, words: words, timeout: *timeout, offset: *promptCheck}
	opt := agenttrace.Options{
		Concurrency:     *conc,
		Duration:        *duration,
		WarmStart:       *warm,
		Seed:            *seed,
		DelayScale:      *delayScale,
		MaxToolDelay:    *maxTool,
		MaxUserDelay:    *maxUser,
		TokensPerBlock:  *perBlock,
		Pool:            pool,
		MapTokens:       *mapTokens && pool != nil,
		MaxPromptTokens: *maxPrompt,
		MaxOutputTokens: *maxOutput,
		PrefixBlock:     *prefixBlock,
		Lifecycle:       lc,
	}
	before, errBefore := scrapeMetrics(client, base)
	start := time.Now()
	res, err := agenttrace.Replay(context.Background(), tasks, s, opt)
	if err != nil {
		return err
	}
	wall := time.Since(start)
	after, errAfter := scrapeMetrics(client, base)
	if err := lf.Sync(); err != nil {
		return err
	}
	if err := writeTraceRequests(filepath.Join(*out, "requests.jsonl"), res.Records); err != nil {
		return err
	}

	sum := traceSummary{
		Trace: *tracePath, Synth: *synth, Seed: *seed, LongSession: longSessionJSON(long),
		Tasks: len(tasks), Concurrency: *conc, Admitted: res.Admitted,
		FailedTasks: res.Failed, Skipped: res.Skipped, WallS: wall.Seconds(),
		TokensPerBlock: *perBlock, PoolSize: len(pool), PrefixBlock: *prefixBlock,
		Server:       prefixCache(before, after, errBefore, errAfter),
		PromptChecks: s.checks, PromptMismatches: s.mismatches, EmptyVisible: s.emptyVisible,
	}
	for _, r := range res.Records {
		sum.Requests++
		if r.Err != nil {
			sum.FailedRequests++
		}
		if r.Warmup {
			sum.Warmups++
		}
	}
	sum.LongestStallMs, sum.SLO = latencySLO(res.Records, *sloTTFT, *sloITL)
	all, noWarm := res.Ideal(true), res.Ideal(false)
	sum.IdealAll = reuseJSON(all)
	sum.IdealNoWarmup = reuseJSON(noWarm)
	if sum.Server != nil && sum.Server.Available && sum.Server.Queries > 0 {
		sum.LostReuse = finite(agenttrace.LostReuse(sum.Server.HitRate, all.Rate()))
	}
	static, err := agenttrace.Ceiling(tasks, *prefixBlock, ceilingPrompter(*perBlock, pool, opt.MapTokens, *maxPrompt))
	if err == nil {
		sum.CeilingRecorded = reuseJSON(static.Total)
	} else {
		sum.CeilingError = err.Error()
	}
	w := *window
	if w == 0 {
		w = wall.Seconds() + 1
	}
	if sc, err := agenttrace.ScoreDir(*out, *skip, w); err == nil {
		sum.Score = sc
	} else {
		sum.ScoreError = err.Error()
	}
	b, err := json.MarshalIndent(&sum, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(*out, "summary.json"), append(b, '\n'), 0o644); err != nil {
		return err
	}
	fmt.Fprintln(stdout, sum.line())
	return nil
}

// traceSummary is summary.json.
type traceSummary struct {
	Trace            string            `json:"trace,omitempty"`
	Synth            string            `json:"synth,omitempty"`
	Seed             uint64            `json:"seed"`
	LongSession      *longSession      `json:"long_session,omitempty"`
	Tasks            int               `json:"tasks"`
	Concurrency      int               `json:"concurrency"`
	Admitted         int               `json:"admitted"`
	FailedTasks      int               `json:"failed_tasks"`
	Requests         int               `json:"requests"`
	FailedRequests   int               `json:"failed_requests"`
	EmptyVisible     int               `json:"empty_visible_output_requests"` // completed, no visible text
	Warmups          int               `json:"warmup_requests"`
	Skipped          int               `json:"skipped_generates"`
	WallS            float64           `json:"wall_s"`
	TokensPerBlock   int               `json:"tokens_per_block"`
	PoolSize         int               `json:"pool_size"`
	PrefixBlock      int               `json:"prefix_block"`
	PromptChecks     int               `json:"prompt_checks"`
	PromptMismatches int               `json:"prompt_mismatches"`
	Server           *PrefixCache      `json:"server_prefix_cache"`
	IdealAll         reuse             `json:"ideal_all"`
	IdealNoWarmup    reuse             `json:"ideal_no_warmup"`
	CeilingRecorded  reuse             `json:"ceiling_recorded_order"`
	CeilingError     string            `json:"ceiling_error,omitempty"`
	LostReuse        *float64          `json:"lost_reuse"`
	LongestStallMs   float64           `json:"longest_decode_stall_ms"` // longest wait between streamed tokens of a measured request
	SLO              *slo              `json:"slo,omitempty"`
	Score            *agenttrace.Score `json:"score,omitempty"`
	ScoreError       string            `json:"score_error,omitempty"`
}

// traceRequestSchema names the format of a requests.jsonl row.
const traceRequestSchema = "servebench.trace-request.v1"

// A traceRequest is one row of requests.jsonl: one request of a trace
// replay, warm-start requests included, keyed so that the rows of two
// replays of the same trace and seed pair one to one. The fields from Key
// to OutputSHA256 are the ones servepair reads; the rest identify the
// request and say why it failed.
type traceRequest struct {
	Key     string `json:"key"` // experiment_request_id in trie-lifecycle-0.jsonl
	Warmup  bool   `json:"warmup"`
	Outcome string `json:"outcome"` // ok, empty_visible_output, failed or cancelled

	PromptTokens       int  `json:"prompt_tokens"`        // tokens sent; 0 for chat prompts
	CachedPromptTokens *int `json:"cached_prompt_tokens"` // usage.prompt_tokens_details.cached_tokens; null if not reported
	IdealCachedTokens  int  `json:"ideal_cached_tokens"`  // what an ideal cache held at send time; 0 for chat prompts

	TTFTNs           int64  `json:"ttft_ns"`           // 0 if no first token
	E2ENs            int64  `json:"e2e_ns"`            // 0 if the request failed
	MaxITLNs         int64  `json:"max_itl_ns"`        // longest wait between streamed tokens; 0 if fewer than two
	CompletionTokens int    `json:"completion_tokens"` // 0 if the request failed
	OutputSHA256     string `json:"output_sha256"`     // "sha256:<hex>" of the generated text; "" if the request failed

	Schema             string `json:"schema"`
	Task               string `json:"task"`
	Agent              string `json:"agent"`
	Cycle              uint64 `json:"cycle"`
	Index              int    `json:"index"`                // position among the agent's generates
	ServerPromptTokens *int   `json:"server_prompt_tokens"` // usage.prompt_tokens; null if not reported
	Error              string `json:"error,omitempty"`
}

// traceRequestRow returns the row of r.
func traceRequestRow(r *agenttrace.Record) traceRequest {
	row := traceRequest{Key: r.ID, Warmup: r.Warmup, PromptTokens: r.PromptTokens,
		Schema: traceRequestSchema, Task: r.Task, Agent: r.Agent, Cycle: r.Cycle, Index: r.Index}
	if r.PromptTokens > 0 {
		row.IdealCachedTokens = r.Ideal
	}
	q := r.Response
	switch {
	case errors.Is(r.Err, context.Canceled) || errors.Is(r.Err, context.DeadlineExceeded):
		row.Outcome, row.Error = "cancelled", r.Err.Error()
		return row
	case r.Err != nil || q == nil:
		row.Outcome = "failed"
		if r.Err != nil {
			row.Error = r.Err.Error()
		}
		return row
	case q.FirstToken.IsZero():
		row.Outcome = outcomeEmptyVisible
	default:
		row.Outcome = "ok"
		row.TTFTNs = int64(q.FirstToken.Sub(q.Start))
	}
	if q.PromptTokens >= 0 {
		row.ServerPromptTokens = ptr(q.PromptTokens)
	}
	if q.CachedTokens != nil {
		row.CachedPromptTokens = ptr(*q.CachedTokens)
	}
	if !q.End.IsZero() {
		row.E2ENs = int64(q.End.Sub(q.Start))
	}
	row.MaxITLNs = int64(q.MaxTokenGap)
	row.CompletionTokens = q.CompletionTokens
	if q.OutputSHA256 != "" {
		row.OutputSHA256 = "sha256:" + q.OutputSHA256
	}
	return row
}

func ptr[T any](v T) *T { return &v }

// writeTraceRequests writes the rows of recs to name, ordered by task,
// cycle, agent and index, which identify a request (a warm-start request
// takes the index of the generate it stands in for, which is not sent).
func writeTraceRequests(name string, recs []agenttrace.Record) error {
	rows := make([]traceRequest, len(recs))
	for i := range recs {
		rows[i] = traceRequestRow(&recs[i])
	}
	slices.SortFunc(rows, func(a, b traceRequest) int {
		return cmp.Or(strings.Compare(a.Task, b.Task), cmp.Compare(a.Cycle, b.Cycle),
			strings.Compare(a.Agent, b.Agent), cmp.Compare(a.Index, b.Index))
	})
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	for i := range rows {
		if err := enc.Encode(&rows[i]); err != nil {
			return err
		}
	}
	return os.WriteFile(name, b.Bytes(), 0o644)
}

// longSession is the long-session parameters of a -synth long-session run.
type longSession struct {
	MedianTokens int     `json:"median_tokens"`
	Turns        int     `json:"turns"`
	TTLS         float64 `json:"ttl_s"`
	LongGaps     float64 `json:"long_gaps"`
	ColdStarts   float64 `json:"cold_starts"`
}

func longSessionJSON(c *agenttrace.LongSessionConfig) *longSession {
	if c == nil {
		return nil
	}
	return &longSession{MedianTokens: c.MedianTokens, Turns: c.Turns, TTLS: c.TTL.Seconds(), LongGaps: c.LongGaps, ColdStarts: c.ColdStarts}
}

type reuse struct {
	Requests int      `json:"requests"`
	Prompt   int64    `json:"prompt_tokens"`
	Cached   int64    `json:"cached_tokens"`
	Rate     *float64 `json:"rate"`
}

func reuseJSON(u agenttrace.Reuse) reuse {
	return reuse{Requests: u.Requests, Prompt: u.Prompt, Cached: u.Cached, Rate: finite(u.Rate())}
}

func finite(v float64) *float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return nil
	}
	return &v
}

func (s *traceSummary) line() string {
	f := func(p *float64) string {
		if p == nil {
			return "n/a"
		}
		return fmt.Sprintf("%.4f", *p)
	}
	h := "n/a"
	if s.Server != nil && s.Server.Available {
		h = fmt.Sprintf("%.4f", s.Server.HitRate)
	} else if s.Server != nil {
		h = "n/a (" + s.Server.Reason + ")"
	}
	line := fmt.Sprintf("c=%d tasks=%d requests=%d failed=%d empty_visible=%d warmups=%d skipped=%d h=%s h*=%s h*_recorded=%s lost=%s prompt_mismatches=%d/%d longest_stall_ms=%.1f",
		s.Concurrency, s.Admitted, s.Requests, s.FailedRequests, s.EmptyVisible, s.Warmups, s.Skipped, h, f(s.IdealAll.Rate), f(s.CeilingRecorded.Rate), f(s.LostReuse), s.PromptMismatches, s.PromptChecks, s.LongestStallMs)
	if s.SLO != nil {
		line += fmt.Sprintf(" slo=%d/%d", s.SLO.Attained, s.SLO.Requests)
	}
	return line
}

// loadTraceTasks reads the first n tasks of the trace at path, or
// generates n tasks of the synthetic shape synth, with long as the
// long-session parameters.
func loadTraceTasks(path, synth string, n int, seed uint64, long *agenttrace.LongSessionConfig) ([]*agenttrace.Task, error) {
	var r io.Reader
	if synth != "" {
		shape, err := agenttrace.ParseShape(synth)
		if err != nil {
			return nil, err
		}
		if n == 0 {
			n = 8
			if shape == agenttrace.LongSession {
				n = 32
			}
		}
		var b strings.Builder
		if err := agenttrace.Generate(&b, agenttrace.SynthConfig{Shape: shape, Tasks: n, Seed: seed, LongSession: long}); err != nil {
			return nil, err
		}
		r = strings.NewReader(b.String())
	} else {
		f, err := os.Open(path)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		r = f
	}
	tr := agenttrace.NewReader(r)
	var tasks []*agenttrace.Task
	for n == 0 || len(tasks) < n {
		t, err := tr.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		tasks = append(tasks, t)
	}
	if len(tasks) == 0 {
		return nil, errors.New("no tasks")
	}
	return tasks, nil
}

// ceilingPrompter returns the prompts the replay sends in cycle 0, leaving
// out those longer than maxPrompt when it is positive.
func ceilingPrompter(perBlock int, pool []int, mapTokens bool, maxPrompt int) agenttrace.Prompter {
	blocks := agenttrace.BlockPrompter(perBlock, pool)
	return func(t *agenttrace.Task, a *agenttrace.Agent, i int) ([]int, []int, error) {
		e := &a.Events[i]
		if e.PromptRuns == nil && e.PromptTokens == nil {
			return nil, nil, errors.New("ceiling of message prompts needs a tokenizer")
		}
		p, o, err := blocks(t, a, i)
		if err != nil {
			return nil, nil, err
		}
		if maxPrompt > 0 && len(p) > maxPrompt {
			return nil, nil, nil
		}
		if !mapTokens || e.PromptTokens == nil {
			return p, o, nil
		}
		m := func(ids []int) []int {
			out := make([]int, len(ids))
			for j, id := range ids {
				out[j] = pool[id%len(pool)]
			}
			return out
		}
		return m(p), m(o), nil
	}
}

// wordRE matches a byte-level BPE token that decodes to a space and a
// lowercase ASCII word: "Ġ" is the byte-level encoding of the space.
var wordRE = regexp.MustCompile(`^Ġ[a-z]+$`)

// wordPool returns the ids of the single-token words of tokenizer.json,
// sorted, and their text. A prompt of such ids written as text splits back
// into the same words under a GPT-2 style pre-tokenizer, so the server
// tokenizes it to the same ids.
func wordPool(path string) ([]int, map[int]string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	var tok struct {
		Model struct {
			Vocab map[string]int `json:"vocab"`
		} `json:"model"`
	}
	if err := json.Unmarshal(data, &tok); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	words := map[int]string{}
	var pool []int
	for s, id := range tok.Model.Vocab {
		if wordRE.MatchString(s) {
			words[id] = " " + strings.TrimPrefix(s, "Ġ")
			pool = append(pool, id)
		}
	}
	if len(pool) < 2 {
		return nil, nil, fmt.Errorf("%s: fewer than two single-token words", path)
	}
	sort.Ints(pool)
	return pool, words, nil
}

// traceSender sends replay requests to an OpenAI-compatible server: token
// prompts as text of pool words to /v1/completions, message prompts to
// /v1/chat/completions.
type traceSender struct {
	client  *http.Client
	base    string
	model   string
	words   map[int]string
	timeout time.Duration
	offset  int

	mu           sync.Mutex
	checks       int
	mismatches   int
	emptyVisible int // completions with no visible text; see outcomeEmptyVisible
}

func (s *traceSender) Send(ctx context.Context, q *agenttrace.Request) (*agenttrace.Response, error) {
	body := map[string]any{
		"model":          s.model,
		"max_tokens":     q.MaxTokens,
		"temperature":    0,
		"ignore_eos":     true,
		"stream":         true,
		"stream_options": map[string]bool{"include_usage": true},
	}
	path := "/v1/completions"
	if q.Tokens != nil {
		var b strings.Builder
		for _, id := range q.Tokens {
			w, ok := s.words[id]
			if !ok {
				return nil, fmt.Errorf("token %d is not a pool word", id)
			}
			b.WriteString(w)
		}
		body["prompt"] = b.String()
	} else {
		path = "/v1/chat/completions"
		msgs, err := flattenMessages(q.Messages)
		if err != nil {
			return nil, err
		}
		body["messages"] = msgs
	}
	data, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	if s.timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, s.timeout)
		defer cancel()
	}
	var r Request
	t0 := time.Now()
	do(ctx, s.client, s.base+path, data, &r)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r.Error != "" {
		return nil, errors.New(r.Error)
	}
	resp := &agenttrace.Response{
		PromptTokens:     r.UsagePrompt,
		CachedTokens:     r.UsageCached,
		CompletionTokens: r.OutputTokens,
		Start:            t0,
		End:              t0.Add(time.Duration(r.E2E * float64(time.Second))),
		OutputSHA256:     r.OutputSHA256,
	}
	for _, g := range r.ITL {
		resp.MaxTokenGap = max(resp.MaxTokenGap, time.Duration(g*float64(time.Second)))
	}
	if r.Outcome == outcomeEmptyVisible {
		s.mu.Lock()
		s.emptyVisible++
		s.mu.Unlock()
	} else {
		resp.FirstToken = t0.Add(time.Duration(r.TTFT * float64(time.Second)))
	}
	if q.Tokens != nil && r.UsagePrompt >= 0 {
		s.mu.Lock()
		s.checks++
		if r.UsagePrompt != len(q.Tokens)+s.offset {
			s.mismatches++
		}
		s.mu.Unlock()
	}
	return resp, nil
}

// flattenMessages turns recorded chat messages into role and string
// content: text parts are joined, other parts become a placeholder, and
// reasoning and tool calls are appended as text, so that the rendered
// prompt only ever grows by appending as the recorded context does.
func flattenMessages(raw []json.RawMessage) ([]map[string]string, error) {
	var out []map[string]string
	for _, m := range raw {
		var msg struct {
			Role      string          `json:"role"`
			Content   json.RawMessage `json:"content"`
			Reasoning string          `json:"reasoning_content"`
			ToolCalls json.RawMessage `json:"tool_calls"`
		}
		if err := json.Unmarshal(m, &msg); err != nil {
			return nil, err
		}
		var b strings.Builder
		if msg.Reasoning != "" {
			b.WriteString(msg.Reasoning)
			b.WriteString("\n")
		}
		var text string
		var parts []map[string]any
		switch {
		case len(msg.Content) == 0 || string(msg.Content) == "null":
		case json.Unmarshal(msg.Content, &text) == nil:
			b.WriteString(text)
		case json.Unmarshal(msg.Content, &parts) == nil:
			for _, p := range parts {
				if s, ok := p["text"].(string); ok {
					b.WriteString(s)
				} else {
					fmt.Fprintf(&b, "[%v]", p["type"])
				}
			}
		default:
			return nil, fmt.Errorf("message content is neither text nor parts")
		}
		if len(msg.ToolCalls) > 0 && string(msg.ToolCalls) != "null" {
			b.WriteString("\n")
			b.Write(msg.ToolCalls)
		}
		out = append(out, map[string]string{"role": msg.Role, "content": b.String()})
	}
	return out, nil
}

// An slo is the latency SLO attainment of a replay's measured requests
// (warm-start requests excluded): the fraction whose time to first token
// and mean inter-token latency both meet their bounds. A failed request
// does not attain it.
type slo struct {
	TTFTMs     float64 `json:"ttft_ms"`
	MeanITLMs  float64 `json:"mean_itl_ms"`
	Requests   int     `json:"requests"`
	Attained   int     `json:"attained"`
	Attainment float64 `json:"attainment"`
}

// latencySLO returns the longest decode stall of recs' measured requests,
// in milliseconds, and their attainment of the SLO ttft and itl, or nil
// when they are zero.
func latencySLO(recs []agenttrace.Record, ttft, itl time.Duration) (float64, *slo) {
	var stall time.Duration
	var s *slo
	if ttft > 0 {
		s = &slo{TTFTMs: ms(ttft), MeanITLMs: ms(itl)}
	}
	for i := range recs {
		r := &recs[i]
		if r.Warmup {
			continue
		}
		q := r.Response
		if q != nil {
			stall = max(stall, q.MaxTokenGap)
		}
		if s == nil {
			continue
		}
		s.Requests++
		if r.Err != nil || q == nil || q.FirstToken.IsZero() || q.End.IsZero() {
			continue
		}
		mean := time.Duration(0)
		if q.CompletionTokens > 1 {
			mean = q.End.Sub(q.FirstToken) / time.Duration(q.CompletionTokens-1)
		}
		if q.FirstToken.Sub(q.Start) <= ttft && mean <= itl {
			s.Attained++
		}
	}
	if s != nil && s.Requests > 0 {
		s.Attainment = float64(s.Attained) / float64(s.Requests)
	}
	return ms(stall), s
}

func ms(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }

// loadMooncake reads the first n requests of the Mooncake trace name (see
// mooncakeTrace), all of them if n is 0, as one task.
func loadMooncake(name, dir string, n int, seed uint64) ([]*agenttrace.Task, error) {
	path, err := mooncakeTrace(name, dir)
	if err != nil {
		return nil, err
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	t, err := agenttrace.ReadMooncake(f, n, seed)
	if err != nil {
		return nil, err
	}
	return []*agenttrace.Task{t}, nil
}

func defaultMooncakeDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return "mooncake-fast25"
	}
	return filepath.Join(home, "tmp", "mooncake-fast25")
}
