package servebenchcmd

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

// ladderSchema identifies the ladder record format.
const ladderSchema = "servebench-ladder/v1"

// A LadderRecord is the result of servebench ladder: the goodput search,
// with its definition, and the prompt set and point of every run.
type LadderRecord struct {
	Schema   string               `json:"schema"`
	Engine   string               `json:"engine"`
	URL      string               `json:"url"`
	Model    string               `json:"model"`
	Served   string               `json:"served_model"`
	Tool     string               `json:"tool"`
	Start    time.Time            `json:"start"`
	End      time.Time            `json:"end"`
	Workload Workload             `json:"workload"`
	Result   timing.GoodputResult `json:"result"`
	Runs     []LadderRun          `json:"runs"`
}

// A LadderRun is one measured run of the ladder, in the order sent.
type LadderRun struct {
	Rate      float64  `json:"rate"`
	Run       int      `json:"run"`
	Point     int      `json:"point"` // index of the prompt set
	PromptSet string   `json:"prompt_set_sha256"`
	Summary   *Summary `json:"summary,omitempty"`
	Invalid   string   `json:"invalid,omitempty"`
}

func ladderCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("ladder", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var (
		url       = fs.String("url", "", "server base `URL`, without /v1")
		api       = fs.String("api", "completions", "endpoint: completions or chat")
		engine    = fs.String("engine", "", "engine `name`, recorded")
		model     = fs.String("model", "", "model `id` (required)")
		served    = fs.String("served-model", "", "model name sent in requests (default -model)")
		seed      = fs.Uint64("seed", 1, "workload seed")
		repeat    = fs.Int("repeat", 0, "repeat `index`; each repeat draws its own prompts")
		n         = fs.Int("n", 512, "measured requests per run, part of the goodput definition")
		warmup    = fs.Int("warmup", 0, "unmeasured closed-loop requests before each run")
		plen      = fs.String("prompt-len", "uniform:200:400", "prompt length in words: N, uniform:LO:HI or normal:MEAN:SD")
		olen      = fs.String("output-len", "128", "output length in tokens (max_tokens), same forms")
		temp      = fs.Float64("temperature", 0, "sampling temperature")
		topP      = fs.Float64("top-p", 0, "nucleus sampling `p` in (0, 1]; 0 omits top_p")
		ignoreEOS = fs.Bool("ignore-eos", true, "ask the server to generate exactly max_tokens")
		lo        = fs.Float64("lo", 0, "lowest offered `rate`, requests per second (required)")
		hi        = fs.Float64("hi", 0, "highest offered `rate`, requests per second (required)")
		tol       = fs.Float64("tol", 0.05, "relative width of the final bracket")
		runs      = fs.Int("runs", 2, "runs per rate; a rate passes only if every run meets the SLO")
		step      = fs.Float64("step", 2, "ratio between scanned rates")
		sloTTFT   = fs.Duration("slo-ttft-p99", 0, "SLO on p99 time to first token (required)")
		sloITL    = fs.Duration("slo-itl-p99", 0, "SLO on p99 inter-token latency (required)")
		timeout   = fs.Duration("timeout", 10*time.Minute, "per-request timeout")
		out       = fs.String("o", "", "write the record to `file` (default stdout)")
	)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("ladder: unexpected arguments %q", fs.Args())
	}
	if *url == "" || *model == "" {
		return errors.New("ladder: -url and -model are required")
	}
	if *api != "chat" && *api != "completions" {
		return fmt.Errorf("ladder: bad -api %q", *api)
	}
	if *repeat < 0 || *warmup < 0 {
		return errors.New("ladder: -repeat and -warmup must be nonnegative")
	}
	if *topP < 0 || *topP > 1 {
		return fmt.Errorf("ladder: bad -top-p %v: want 0 (omitted) or (0, 1]", *topP)
	}
	pd, err := parseDist(*plen)
	if err != nil {
		return fmt.Errorf("ladder: -prompt-len: %w", err)
	}
	od, err := parseDist(*olen)
	if err != nil {
		return fmt.Errorf("ladder: -output-len: %w", err)
	}
	if *served == "" {
		*served = *model
	}
	l := timing.Ladder{
		Lo: *lo, Hi: *hi, Tol: *tol, Runs: *runs, Step: *step, Requests: *n,
		SLO: timing.SLO{TTFTP99: *sloTTFT, ITLP99: *sloITL},
	}
	w := &Workload{
		API: *api, Seed: *seed, Repeat: *repeat, N: *n, Warmup: *warmup, PromptLen: *plen, OutputLen: *olen,
		Temperature: *temp, TopP: *topP, IgnoreEOS: *ignoreEOS, Concurrency: []int{1}, Arrival: "poisson",
		SLOTTFT: sloTTFT.Seconds(),
	}
	base := strings.TrimSuffix(*url, "/")
	endpoint := base + "/v1/completions"
	if *api == "chat" {
		endpoint = base + "/v1/chat/completions"
	}
	client := &http.Client{Transport: &http.Transport{
		MaxIdleConns:        *n,
		MaxIdleConnsPerHost: *n,
		DisableCompression:  true,
	}}
	rec := &LadderRecord{
		Schema: ladderSchema, Engine: *engine, URL: base, Model: *model, Served: *served,
		Tool: toolVersion(), Start: time.Now().UTC(),
	}
	var sets []promptSet
	measure := func(rate float64, run int) (timing.GoodputOutcome, error) {
		k := len(sets)
		set := ladderSet(*seed, *repeat, k, *warmup, *n, pd, od)
		sets = append(sets, set)
		ctx := context.Background()
		if len(set.warm) > 0 {
			runPoint(ctx, client, endpoint, w, *served, set.warm, 1, 0, false, *seed, *repeat, k, *timeout)
		}
		p := runPoint(ctx, client, endpoint, w, *served, set.measured, 1, rate, true, *seed, *repeat, k, *timeout)
		rec.Runs = append(rec.Runs, LadderRun{
			Rate: rate, Run: run, Point: k, PromptSet: w.setHash(set.measured),
			Summary: p.Summary, Invalid: p.Invalid,
		})
		o := pointOutcome(p, w)
		fmt.Fprintf(stderr, "rate=%.3f run=%d %s\n", rate, run, outcomeLine(o, l.SLO, p))
		return o, nil
	}
	res, searchErr := l.Search(measure)
	rec.End = time.Now().UTC()
	rec.Result = res
	w.hash(sets)
	rec.Workload = *w

	if len(res.Trials) > 0 || searchErr == nil {
		if err := writeLadder(stdout, *out, rec); err != nil {
			return err
		}
	}
	if searchErr != nil {
		return fmt.Errorf("ladder: %w", searchErr)
	}
	return nil
}

// ladderSet draws the prompts of run k of a ladder. Each run has its own
// generator and its own range of leading numbers, so no run of the ladder
// repeats a prompt of another, and none repeats a prompt of servebench run.
func ladderSet(seed uint64, repeat, k, warmup, n int, plen, olen dist) promptSet {
	first := k * (n + warmup)
	return promptSet{
		measured: syntheticPrompts(setRand(seed, repeat, k, "ladder-measured"), first, n, plen, olen),
		warm:     syntheticPrompts(setRand(seed, repeat, k, "ladder-warmup"), first+n, warmup, plen, olen),
	}
}

// pointOutcome returns the goodput outcome of a measured point. A request
// that failed, stopped short of max_tokens under ignore_eos, or showed no
// text (outcomeEmptyVisible, which has no TTFT) is a failure, as it is not
// good in run's goodput. The p99s of an invalid point are not taken.
func pointOutcome(p *Point, w *Workload) timing.GoodputOutcome {
	o := timing.GoodputOutcome{Requests: len(p.Requests)}
	if s := p.Summary; s != nil {
		o.Failed = s.EmptyVisible
		o.TTFTP99 = timing.Millis(s.TTFT.P99 * 1e3)
		o.ITLP99 = timing.Millis(s.ITL.P99 * 1e3)
		return o
	}
	for _, r := range p.Requests {
		if r.Error != "" || r.Outcome == outcomeEmptyVisible || w.IgnoreEOS && r.OutputTokens < r.MaxTokens {
			o.Failed++
		}
	}
	if o.Failed == 0 {
		o.Failed = o.Requests // invalid for another reason, such as zero duration
	}
	return o
}

// outcomeLine describes o and its point p, with the number of TTFT
// samples behind the p99 (0 for an invalid point).
func outcomeLine(o timing.GoodputOutcome, slo timing.SLO, p *Point) string {
	met := "miss"
	if slo.Met(o) {
		met = "met"
	}
	n := 0
	if p.Summary != nil {
		n = p.Summary.TTFT.N
	}
	return fmt.Sprintf("requests=%d failed=%d ttft_n=%d ttft_p99_ms=%.1f itl_p99_ms=%.2f %s",
		o.Requests, o.Failed, n, float64(o.TTFTP99)/1e6, float64(o.ITLP99)/1e6, met)
}

// writeLadder writes rec as JSON to file, or to stdout if file is empty.
// With a file it prints a summary to stdout.
func writeLadder(stdout io.Writer, file string, rec *LadderRecord) error {
	data, err := json.MarshalIndent(rec, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if file == "" {
		_, err := stdout.Write(data)
		return err
	}
	if err := os.WriteFile(file, data, 0o666); err != nil {
		return err
	}
	r := rec.Result
	fmt.Fprintf(stdout, "goodput %.3f req/s at %v n=%d runs=%d", r.Goodput, r.SLO, r.Requests, r.Runs)
	if r.Saturated {
		fmt.Fprint(stdout, " saturated")
	}
	if r.NonMonotone {
		fmt.Fprint(stdout, " non-monotone")
	}
	fmt.Fprintln(stdout)
	for _, t := range r.Trials {
		verdict := "fail"
		if t.Passed() {
			verdict = "pass"
		}
		fmt.Fprintf(stdout, "rate=%.3f runs=%d %s\n", t.Rate, len(t.Runs), verdict)
	}
	return nil
}
