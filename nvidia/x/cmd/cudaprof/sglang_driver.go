package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

const sglangUsage = `usage: cudaprof sglang [-url URL] [-endpoint PATH] [-model NAME] [-concurrency N] [-requests N] [-warmup N] [-max-tokens N] [-seed N] [-prompt TEXT] [-profile-endpoints=true] [-annotate-graphs auto|on|off] [-run-id ID] [-harness-commit SHA] [-pod-uid UID] [-generation-id ID] [-finalize-path PATH] [-finalize-timeout D] [-out-dir DIR] [-pprof PATH] [-base-pprof PATH] [-timeout D] [-json]

Drive a warm SGLang server through a deterministic profiling window:

  1. Send warmup request(s) to the server.
  2. Call POST /start_profile (when -profile-endpoints is true).
  3. Run deterministic concurrent requests (e.g. -concurrency 1 or 16).
  4. Call POST /stop_profile (when -profile-endpoints is true).
  5. Trigger -finalize-path if configured.
  6. Write sglang-run.json to -out-dir and run overview/compare hooks if -pprof is set.
`

const (
	sglangSummarySchema     = 1
	defaultSGLangURL        = "http://127.0.0.1:30000"
	defaultSGLangPrompt     = "Explain CUDA warp scheduling in one paragraph."
	sglangMaxErrorBodyBytes = 512
	defaultSGLangTimeout    = 60 * time.Second
)

type sglangConfig struct {
	URL              string
	Endpoint         string
	Model            string
	Concurrency      int
	Requests         int
	Warmup           int
	MaxTokens        int
	Seed             int64
	Prompt           string
	ProfileEndpoints bool
	AnnotateGraphs   string
	RunIdentity      RunIdentity
	FinalizePath     string
	FinalizeTimeout  time.Duration
	OutDir           string
	PProfPath        string
	BasePProfPath    string
	Timeout          time.Duration
	AsJSON           bool
}

type sglangHooks struct {
	overview func(args []string, out io.Writer) error
	compare  func(args []string, out io.Writer) error
}

func defaultSGLangHooks() sglangHooks {
	return sglangHooks{
		overview: runOverview,
		compare:  runCompareCommand,
	}
}

type sglangLatencySummary struct {
	Count int   `json:"count"`
	Min   int64 `json:"min"`
	P50   int64 `json:"p50"`
	P90   int64 `json:"p90"`
	P99   int64 `json:"p99"`
	Max   int64 `json:"max"`
	Mean  int64 `json:"mean"`
}

type sglangRequestMetric struct {
	Index            int   `json:"index"`
	StatusCode       int   `json:"status_code"`
	LatencyNanos     int64 `json:"latency_ns"`
	TTFTNanos        int64 `json:"ttft_ns,omitempty"`
	PromptTokens     int   `json:"prompt_tokens,omitempty"`
	CompletionTokens int   `json:"completion_tokens,omitempty"`
}

type sglangRunSummary struct {
	Schema            int                   `json:"schema"`
	URL               string                `json:"url"`
	Endpoint          string                `json:"endpoint"`
	Concurrency       int                   `json:"concurrency"`
	Requests          int                   `json:"requests"`
	WarmupRequests    int                   `json:"warmup_requests"`
	MaxTokens         int                   `json:"max_tokens"`
	Seed              int64                 `json:"seed"`
	ProfileEndpoints  bool                   `json:"profile_endpoints"`
	AnnotateGraphs    *captureAnnotateGraphs `json:"annotate_graphs,omitempty"`
	RunIdentity       *RunIdentity           `json:"run_identity,omitempty"`
	ProfileStarted    bool                   `json:"profile_started"`
	ProfileStopped    bool                  `json:"profile_stopped"`
	FinalizePath      string                `json:"finalize_path,omitempty"`
	FinalizeTriggered bool                  `json:"finalize_triggered,omitempty"`
	FinalizeReceipt   *finalizeReceipt      `json:"finalize_receipt,omitempty"`
	WallTimeNanos     int64                 `json:"wall_time_ns"`
	PromptTokens      int                   `json:"prompt_tokens"`
	CompletionTokens  int                   `json:"completion_tokens"`
	ThroughputTPS     float64               `json:"throughput_tokens_per_sec"`
	RequestsPerSec    float64               `json:"requests_per_sec"`
	Latency           sglangLatencySummary  `json:"latency_ns"`
	TTFT              sglangLatencySummary  `json:"ttft_ns"`
	PerRequest        []sglangRequestMetric `json:"requests_detail"`
	PProfPath         string                `json:"pprof_path,omitempty"`
	BasePProfPath     string                `json:"base_pprof_path,omitempty"`
	OverviewPath      string                `json:"overview_path,omitempty"`
	ComparePath       string                `json:"compare_path,omitempty"`
	SGLangMetrics     *advise.SGLangMetrics `json:"sglang_metrics,omitempty"`
}

func runSGLangCommand(args []string, stdout io.Writer) error {
	return runSGLangCommandWithHooks(context.Background(), args, stdout, nil, defaultSGLangHooks())
}

func runSGLangCommandWithHooks(ctx context.Context, args []string, stdout io.Writer, client *http.Client, hooks sglangHooks) error {
	cfg, help, err := parseSGLangFlags(args)
	if err != nil {
		return err
	}
	if help {
		_, err = fmt.Fprint(stdout, sglangUsage)
		return err
	}
	summary, err := executeSGLangDriver(ctx, cfg, client, hooks)
	if err != nil {
		return err
	}
	if cfg.AsJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(summary)
	}
	_, err = fmt.Fprintf(stdout,
		"sglang: %d requests (c=%d) in %s | %.1f tok/s | p50=%s p90=%s p99=%s\n",
		summary.Requests,
		summary.Concurrency,
		time.Duration(summary.WallTimeNanos).Round(time.Microsecond),
		summary.ThroughputTPS,
		time.Duration(summary.Latency.P50).Round(time.Microsecond),
		time.Duration(summary.Latency.P90).Round(time.Microsecond),
		time.Duration(summary.Latency.P99).Round(time.Microsecond),
	)
	return err
}

func parseSGLangFlags(args []string) (sglangConfig, bool, error) {
	fs := flag.NewFlagSet("sglang", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var cfg sglangConfig
	fs.StringVar(&cfg.URL, "url", defaultSGLangURL, "SGLang server base URL")
	fs.StringVar(&cfg.Endpoint, "endpoint", "/generate", "generation endpoint (/generate or /v1/completions)")
	fs.StringVar(&cfg.Model, "model", "", "model name for /v1/completions")
	fs.IntVar(&cfg.Concurrency, "concurrency", 1, "concurrent worker count (e.g. 1 or 16)")
	fs.IntVar(&cfg.Requests, "requests", 0, "total measured requests (default: concurrency)")
	fs.IntVar(&cfg.Warmup, "warmup", 1, "warmup requests sent before /start_profile")
	fs.IntVar(&cfg.MaxTokens, "max-tokens", 64, "maximum generated tokens per request")
	fs.Int64Var(&cfg.Seed, "seed", 42, "deterministic sampling seed")
	fs.StringVar(&cfg.Prompt, "prompt", defaultSGLangPrompt, "prompt text")
	fs.BoolVar(&cfg.ProfileEndpoints, "profile-endpoints", true, "call /start_profile and /stop_profile")
	fs.StringVar(&cfg.AnnotateGraphs, "annotate-graphs", annotateGraphsAuto, "capture-only CUDA graph module NVTX annotation mode (auto, on, or off)")
	fs.StringVar(&cfg.RunIdentity.RunID, "run-id", "", "run identifier for joining captures, summaries, fleet, and OTLP (fallback: CUDAPROF_RUN_ID)")
	fs.StringVar(&cfg.RunIdentity.HarnessCommit, "harness-commit", "", "load-test harness commit SHA (fallback: CUDAPROF_HARNESS_COMMIT)")
	fs.StringVar(&cfg.RunIdentity.PodUID, "pod-uid", "", "Kubernetes Pod UID (fallback: CUDAPROF_POD_UID, POD_UID)")
	fs.StringVar(&cfg.RunIdentity.GenerationID, "generation-id", "", "in-Pod restart generation index (fallback: CUDAPROF_GENERATION_ID)")
	fs.StringVar(&cfg.FinalizePath, "finalize-path", "", "path to trigger cudaprof finalize after /stop_profile")
	fs.DurationVar(&cfg.FinalizeTimeout, "finalize-timeout", 0, "wait up to this duration for finalize .done receipt (0 = trigger file only)")
	fs.StringVar(&cfg.OutDir, "out-dir", "", "directory to write sglang-run.json and analysis outputs")
	fs.StringVar(&cfg.PProfPath, "pprof", "", "path to flushed .pprof capture for overview/compare hooks")
	fs.StringVar(&cfg.BasePProfPath, "base-pprof", "", "baseline .pprof capture path for compare hook")
	fs.DurationVar(&cfg.Timeout, "timeout", defaultSGLangTimeout, "per-request HTTP timeout")
	fs.BoolVar(&cfg.AsJSON, "json", false, "print run summary as JSON")

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return sglangConfig{}, true, nil
		}
		return sglangConfig{}, false, fmt.Errorf("sglang: %w", err)
	}
	if fs.NArg() != 0 {
		return sglangConfig{}, false, fmt.Errorf("sglang: unexpected arguments: %s", strings.Join(fs.Args(), " "))
	}
	if err := validateSGLangConfig(&cfg); err != nil {
		return sglangConfig{}, false, err
	}
	return cfg, false, nil
}

func validateSGLangConfig(cfg *sglangConfig) error {
	cfg.URL = strings.TrimRight(strings.TrimSpace(cfg.URL), "/")
	if cfg.URL == "" {
		return errors.New("sglang: -url is required")
	}
	u, err := url.Parse(cfg.URL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return fmt.Errorf("sglang: invalid -url %q", cfg.URL)
	}
	if !strings.HasPrefix(cfg.Endpoint, "/") {
		cfg.Endpoint = "/" + cfg.Endpoint
	}
	switch cfg.Endpoint {
	case "/generate", "/v1/completions":
	default:
		return fmt.Errorf("sglang: unsupported -endpoint %q (want /generate or /v1/completions)", cfg.Endpoint)
	}
	if cfg.Concurrency < 1 {
		return fmt.Errorf("sglang: -concurrency must be >= 1 (got %d)", cfg.Concurrency)
	}
	if cfg.Requests < 0 {
		return fmt.Errorf("sglang: -requests must be >= 0 (got %d)", cfg.Requests)
	}
	if cfg.Requests == 0 {
		cfg.Requests = cfg.Concurrency
	}
	if cfg.Warmup < 0 {
		return fmt.Errorf("sglang: -warmup must be >= 0 (got %d)", cfg.Warmup)
	}
	if cfg.MaxTokens < 1 {
		return fmt.Errorf("sglang: -max-tokens must be >= 1 (got %d)", cfg.MaxTokens)
	}
	if cfg.Timeout <= 0 {
		return fmt.Errorf("sglang: -timeout must be > 0 (got %s)", cfg.Timeout)
	}
	if cfg.FinalizeTimeout < 0 {
		return fmt.Errorf("sglang: -finalize-timeout must be >= 0 (got %s)", cfg.FinalizeTimeout)
	}
	if cfg.BasePProfPath != "" && cfg.PProfPath == "" {
		return errors.New("sglang: -base-pprof requires -pprof")
	}
	if cfg.AnnotateGraphs == "" {
		cfg.AnnotateGraphs = annotateGraphsAuto
	}
	mode, err := parseAnnotateGraphsMode(cfg.AnnotateGraphs)
	if err != nil {
		return fmt.Errorf("sglang: %w", err)
	}
	cfg.AnnotateGraphs = mode
	cfg.RunIdentity = resolveRunIdentity(cfg.RunIdentity, os.Getenv, deriveSGLangProfilerMode(*cfg, os.Getenv))
	return nil
}

func newSGLangHTTPClient(concurrency int, timeout time.Duration) *http.Client {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	if concurrency > transport.MaxIdleConnsPerHost {
		transport.MaxIdleConnsPerHost = concurrency
	}
	if concurrency > transport.MaxIdleConns {
		transport.MaxIdleConns = concurrency
	}
	return &http.Client{
		Transport: transport,
		Timeout:   timeout,
	}
}

func executeSGLangDriver(ctx context.Context, cfg sglangConfig, client *http.Client, hooks sglangHooks) (sglangRunSummary, error) {
	if client == nil {
		client = newSGLangHTTPClient(cfg.Concurrency, cfg.Timeout)
		defer client.CloseIdleConnections()
	}

	ag := captureAnnotateGraphs{
		Mode:   cfg.AnnotateGraphs,
		Active: cfg.AnnotateGraphs != annotateGraphsOff,
	}
	if ag.Mode == "" {
		ag.Mode = annotateGraphsAuto
		ag.Active = true
	}
	runID := resolveRunIdentity(cfg.RunIdentity, os.Getenv, deriveSGLangProfilerMode(cfg, os.Getenv))
	summary := sglangRunSummary{
		Schema:           sglangSummarySchema,
		URL:              cfg.URL,
		Endpoint:         cfg.Endpoint,
		Concurrency:      cfg.Concurrency,
		Requests:         cfg.Requests,
		WarmupRequests:   cfg.Warmup,
		MaxTokens:        cfg.MaxTokens,
		Seed:             cfg.Seed,
		ProfileEndpoints: cfg.ProfileEndpoints,
		AnnotateGraphs:   &ag,
		RunIdentity:      runID.orNil(),
		FinalizePath:     cfg.FinalizePath,
		PProfPath:        cfg.PProfPath,
		BasePProfPath:    cfg.BasePProfPath,
	}

	// 1. Warmup request(s) before opening the profiling window.
	for i := range cfg.Warmup {
		if _, err := sendSGLangGenerate(ctx, client, cfg, i); err != nil {
			return summary, fmt.Errorf("sglang: warmup request %d: %w", i, err)
		}
	}

	// 2. Start profiling window.
	if cfg.ProfileEndpoints {
		if err := postSGLangControl(ctx, client, cfg.URL+"/start_profile"); err != nil {
			return summary, fmt.Errorf("sglang: start_profile: %w", err)
		}
		summary.ProfileStarted = true
	}

	// 3. Scrape SGLang /metrics before and after the measured window (best-effort).
	metricsBefore, hasBefore := scrapeSGLangPrometheusMetrics(ctx, client, cfg.URL+"/metrics")

	// Measured deterministic concurrent requests.
	wallStart := time.Now()
	metrics, reqErr := runSGLangWorkload(ctx, client, cfg)
	summary.WallTimeNanos = time.Since(wallStart).Nanoseconds()
	summary.PerRequest = metrics

	if metricsAfter, hasAfter := scrapeSGLangPrometheusMetrics(ctx, client, cfg.URL+"/metrics"); hasAfter {
		if delta := diffSGLangPrometheusMetrics(metricsBefore, hasBefore, metricsAfter); !delta.Empty() {
			summary.SGLangMetrics = delta
		}
	}

	// 4. Stop profiling window (always attempt stop if start succeeded).
	var stopErr error
	if cfg.ProfileEndpoints && summary.ProfileStarted {
		if err := postSGLangControl(ctx, client, cfg.URL+"/stop_profile"); err != nil {
			stopErr = fmt.Errorf("sglang: stop_profile: %w", err)
		} else {
			summary.ProfileStopped = true
		}
	}
	if reqErr != nil || stopErr != nil {
		return summary, errors.Join(reqErr, stopErr)
	}

	// 5. Trigger finalize path if configured.
	if cfg.FinalizePath != "" {
		receipt, err := triggerSGLangFinalize(cfg.FinalizePath, cfg.FinalizeTimeout)
		if err != nil {
			return summary, fmt.Errorf("sglang: finalize: %w", err)
		}
		summary.FinalizeTriggered = true
		summary.FinalizeReceipt = receipt
	}

	// 6. Compute deterministic summary metrics.
	populateSGLangMetrics(&summary)

	// 7. Run overview/compare hooks when a flushed .pprof path is provided.
	if cfg.OutDir != "" {
		if err := os.MkdirAll(cfg.OutDir, 0755); err != nil {
			return summary, fmt.Errorf("sglang: create out-dir: %w", err)
		}
	}
	if cfg.PProfPath != "" {
		if err := runSGLangAnalysisHooks(cfg, hooks, &summary); err != nil {
			return summary, err
		}
	}

	// 8. Persist sglang-run.json if out-dir is configured.
	if cfg.OutDir != "" {
		outPath := filepath.Join(cfg.OutDir, "sglang-run.json")
		if err := writeSGLangJSONFile(outPath, summary); err != nil {
			return summary, fmt.Errorf("sglang: write %s: %w", outPath, err)
		}
	}

	return summary, nil
}

func runSGLangWorkload(ctx context.Context, client *http.Client, cfg sglangConfig) ([]sglangRequestMetric, error) {
	metrics := make([]sglangRequestMetric, cfg.Requests)
	errs := make([]error, cfg.Requests)

	jobs := make(chan int, cfg.Requests)
	for i := range cfg.Requests {
		jobs <- i
	}
	close(jobs)

	workers := min(cfg.Concurrency, cfg.Requests)
	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			for idx := range jobs {
				m, err := sendSGLangGenerate(ctx, client, cfg, idx)
				if err != nil {
					errs[idx] = fmt.Errorf("sglang: request %d: %w", idx, err)
					continue
				}
				metrics[idx] = m
			}
		}()
	}
	wg.Wait()

	for _, err := range errs {
		if err != nil {
			return metrics, err
		}
	}
	return metrics, nil
}

func postSGLangControl(ctx context.Context, client *http.Client, endpointURL string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpointURL, bytes.NewReader([]byte("{}")))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, sglangMaxErrorBodyBytes))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg := strings.TrimSpace(string(body))
		if msg != "" {
			return fmt.Errorf("POST %s: HTTP %d: %s", endpointURL, resp.StatusCode, msg)
		}
		return fmt.Errorf("POST %s: HTTP %d", endpointURL, resp.StatusCode)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	return nil
}

func buildSGLangRequestBody(cfg sglangConfig) ([]byte, error) {
	if cfg.Endpoint == "/v1/completions" {
		model := cfg.Model
		if model == "" {
			model = "default"
		}
		payload := struct {
			Model       string  `json:"model"`
			Prompt      string  `json:"prompt"`
			MaxTokens   int     `json:"max_tokens"`
			Temperature float64 `json:"temperature"`
			Seed        int64   `json:"seed"`
		}{
			Model:       model,
			Prompt:      cfg.Prompt,
			MaxTokens:   cfg.MaxTokens,
			Temperature: 0,
			Seed:        cfg.Seed,
		}
		return json.Marshal(payload)
	}

	payload := struct {
		Text           string `json:"text"`
		SamplingParams struct {
			Temperature  float64 `json:"temperature"`
			MaxNewTokens int     `json:"max_new_tokens"`
			SamplingSeed int64   `json:"sampling_seed"`
		} `json:"sampling_params"`
	}{
		Text: cfg.Prompt,
	}
	payload.SamplingParams.Temperature = 0
	payload.SamplingParams.MaxNewTokens = cfg.MaxTokens
	payload.SamplingParams.SamplingSeed = cfg.Seed
	return json.Marshal(payload)
}

type sglangGenerateResponse struct {
	MetaInfo *struct {
		PromptTokens     int     `json:"prompt_tokens"`
		CompletionTokens int     `json:"completion_tokens"`
		E2ELatency       float64 `json:"e2e_latency"`
		TTFT             float64 `json:"ttft"`
		TimeToFirstToken float64 `json:"time_to_first_token"`
	} `json:"meta_info"`
	Usage *struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
	} `json:"usage"`
}

func sendSGLangGenerate(ctx context.Context, client *http.Client, cfg sglangConfig, idx int) (sglangRequestMetric, error) {
	bodyBytes, err := buildSGLangRequestBody(cfg)
	if err != nil {
		return sglangRequestMetric{}, err
	}
	endpointURL := cfg.URL + cfg.Endpoint
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpointURL, bytes.NewReader(bodyBytes))
	if err != nil {
		return sglangRequestMetric{}, err
	}
	req.Header.Set("Content-Type", "application/json")

	start := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return sglangRequestMetric{}, err
	}
	headersElapsed := time.Since(start)
	defer resp.Body.Close()

	respBody, err := io.ReadAll(resp.Body)
	elapsed := time.Since(start)
	if err != nil {
		return sglangRequestMetric{}, fmt.Errorf("read response: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg := strings.TrimSpace(string(respBody))
		if len(msg) > sglangMaxErrorBodyBytes {
			msg = msg[:sglangMaxErrorBodyBytes]
		}
		if msg != "" {
			return sglangRequestMetric{}, fmt.Errorf("POST %s: HTTP %d: %s", endpointURL, resp.StatusCode, msg)
		}
		return sglangRequestMetric{}, fmt.Errorf("POST %s: HTTP %d", endpointURL, resp.StatusCode)
	}

	metric := sglangRequestMetric{
		Index:        idx,
		StatusCode:   resp.StatusCode,
		LatencyNanos: elapsed.Nanoseconds(),
		TTFTNanos:    headersElapsed.Nanoseconds(),
	}

	var parsed sglangGenerateResponse
	if len(respBody) > 0 && json.Unmarshal(respBody, &parsed) == nil {
		if parsed.MetaInfo != nil {
			metric.PromptTokens = parsed.MetaInfo.PromptTokens
			metric.CompletionTokens = parsed.MetaInfo.CompletionTokens
			if parsed.MetaInfo.TTFT > 0 {
				metric.TTFTNanos = int64(parsed.MetaInfo.TTFT * float64(time.Second))
			} else if parsed.MetaInfo.TimeToFirstToken > 0 {
				metric.TTFTNanos = int64(parsed.MetaInfo.TimeToFirstToken * float64(time.Second))
			}
		} else if parsed.Usage != nil {
			metric.PromptTokens = parsed.Usage.PromptTokens
			metric.CompletionTokens = parsed.Usage.CompletionTokens
		}
	}
	return metric, nil
}

func triggerSGLangFinalize(path string, timeout time.Duration) (*finalizeReceipt, error) {
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0755); err != nil {
			return nil, err
		}
	}
	if timeout > 0 {
		r, err := requestFinalize(path, timeout)
		if err != nil {
			return nil, err
		}
		return &r, nil
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		return nil, err
	}
	return nil, f.Close()
}

func runSGLangAnalysisHooks(cfg sglangConfig, hooks sglangHooks, summary *sglangRunSummary) error {
	if hooks.overview != nil {
		var out io.Writer = io.Discard
		var f *os.File
		if cfg.OutDir != "" {
			overviewPath := filepath.Join(cfg.OutDir, "overview.json")
			var err error
			f, err = os.Create(overviewPath)
			if err != nil {
				return fmt.Errorf("sglang: create overview output: %w", err)
			}
			out = f
			summary.OverviewPath = overviewPath
		}
		err := hooks.overview([]string{cfg.PProfPath}, out)
		if f != nil {
			err = errors.Join(err, f.Close())
		}
		if err != nil {
			return fmt.Errorf("sglang: overview: %w", err)
		}
	}
	if cfg.BasePProfPath != "" && hooks.compare != nil {
		var out io.Writer = io.Discard
		var f *os.File
		if cfg.OutDir != "" {
			comparePath := filepath.Join(cfg.OutDir, "compare.json")
			var err error
			f, err = os.Create(comparePath)
			if err != nil {
				return fmt.Errorf("sglang: create compare output: %w", err)
			}
			out = f
			summary.ComparePath = comparePath
		}
		err := hooks.compare([]string{"-json", cfg.BasePProfPath, cfg.PProfPath}, out)
		if f != nil {
			err = errors.Join(err, f.Close())
		}
		if err != nil {
			return fmt.Errorf("sglang: compare: %w", err)
		}
	}
	return nil
}

func populateSGLangMetrics(summary *sglangRunSummary) {
	latencies := make([]int64, 0, len(summary.PerRequest))
	ttfts := make([]int64, 0, len(summary.PerRequest))
	var promptTokens, completionTokens int
	for _, m := range summary.PerRequest {
		latencies = append(latencies, m.LatencyNanos)
		if m.TTFTNanos > 0 {
			ttfts = append(ttfts, m.TTFTNanos)
		}
		promptTokens += m.PromptTokens
		completionTokens += m.CompletionTokens
	}
	summary.PromptTokens = promptTokens
	summary.CompletionTokens = completionTokens
	summary.Latency = summarizeSGLangNanos(latencies)
	summary.TTFT = summarizeSGLangNanos(ttfts)

	if summary.WallTimeNanos > 0 {
		wallSec := float64(summary.WallTimeNanos) / float64(time.Second)
		summary.RequestsPerSec = float64(len(summary.PerRequest)) / wallSec
		if completionTokens > 0 {
			summary.ThroughputTPS = float64(completionTokens) / wallSec
		}
	}
}

func summarizeSGLangNanos(values []int64) sglangLatencySummary {
	n := len(values)
	if n == 0 {
		return sglangLatencySummary{}
	}
	sorted := slices.Clone(values)
	slices.Sort(sorted)
	var total int64
	for _, v := range sorted {
		total += v
	}
	return sglangLatencySummary{
		Count: n,
		Min:   sorted[0],
		P50:   sglangNearestRankPercentile(sorted, 50),
		P90:   sglangNearestRankPercentile(sorted, 90),
		P99:   sglangNearestRankPercentile(sorted, 99),
		Max:   sorted[n-1],
		Mean:  total / int64(n),
	}
}

func sglangNearestRankPercentile(sorted []int64, p int) int64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	idx := (p*n+99)/100 - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= n {
		idx = n - 1
	}
	return sorted[idx]
}

func writeSGLangJSONFile(path string, v any) error {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		return err
	}
	return os.WriteFile(path, buf.Bytes(), 0644)
}

// sglangPrometheusSnapshot holds raw parsed values from one SGLang /metrics scrape.
type sglangPrometheusSnapshot struct {
	specAcceptLength      float64
	hasSpecAcceptLength   bool
	specAcceptSum         float64
	specAcceptCount       float64
	hasSpecAcceptHist     bool
	specAcceptRate        float64
	hasSpecAcceptRate     bool
	cachedTokensTotal     float64
	hasCachedTokens       bool
	promptTokensTotal     float64
	hasPromptTokens       bool
	seqTokensTotal        float64
	hasSeqTokens          bool
	genTokensTotal        float64
	hasGenTokens          bool
}

func scrapeSGLangPrometheusMetrics(ctx context.Context, client *http.Client, metricsURL string) (sglangPrometheusSnapshot, bool) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, metricsURL, nil)
	if err != nil {
		return sglangPrometheusSnapshot{}, false
	}
	resp, err := client.Do(req)
	if err != nil {
		return sglangPrometheusSnapshot{}, false
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		_, _ = io.Copy(io.Discard, resp.Body)
		return sglangPrometheusSnapshot{}, false
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil || len(body) == 0 {
		return sglangPrometheusSnapshot{}, false
	}
	return parseSGLangPrometheusMetrics(string(body))
}

// parseSGLangPrometheusMetrics parses SGLang Prometheus text exposition lines
// for spec_accept_length, cached tokens, and prompt/seq/generation tokens.
func parseSGLangPrometheusMetrics(text string) (sglangPrometheusSnapshot, bool) {
	var snap sglangPrometheusSnapshot
	var any bool
	for _, rawLine := range strings.Split(text, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		name, val, ok := parsePrometheusSampleLine(line)
		if !ok {
			continue
		}
		norm := normalizeSGLangMetricName(name)
		switch norm {
		case "spec_accept_length":
			snap.specAcceptLength = val
			snap.hasSpecAcceptLength = true
			any = true
		case "spec_accept_length_sum":
			snap.specAcceptSum += val
			snap.hasSpecAcceptHist = true
			any = true
		case "spec_accept_length_count":
			snap.specAcceptCount += val
			snap.hasSpecAcceptHist = true
			any = true
		case "spec_accept_rate":
			snap.specAcceptRate = val
			snap.hasSpecAcceptRate = true
			any = true
		case "cached_tokens_total", "cached_tokens":
			snap.cachedTokensTotal += val
			snap.hasCachedTokens = true
			any = true
		case "prompt_tokens_total", "prompt_tokens":
			snap.promptTokensTotal += val
			snap.hasPromptTokens = true
			any = true
		case "seq_tokens_total", "num_used_tokens":
			snap.seqTokensTotal += val
			snap.hasSeqTokens = true
			any = true
		case "generation_tokens_total", "generation_tokens":
			snap.genTokensTotal += val
			snap.hasGenTokens = true
			any = true
		}
	}
	return snap, any
}

func normalizeSGLangMetricName(name string) string {
	low := strings.ToLower(name)
	low = strings.TrimPrefix(low, "sglang:")
	low = strings.TrimPrefix(low, "sglang_")
	return low
}

func parsePrometheusSampleLine(line string) (name string, val float64, ok bool) {
	// Format: metric_name{label="value",...} 123.45 [timestamp]
	// or:     metric_name 123.45 [timestamp]
	var rest string
	if idx := strings.IndexByte(line, '{'); idx >= 0 {
		name = strings.TrimSpace(line[:idx])
		end := strings.IndexByte(line[idx:], '}')
		if end < 0 {
			return "", 0, false
		}
		rest = strings.TrimSpace(line[idx+end+1:])
	} else {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return "", 0, false
		}
		name = fields[0]
		rest = fields[1]
	}
	if name == "" || rest == "" {
		return "", 0, false
	}
	valField := rest
	if sp := strings.IndexAny(rest, " \t"); sp >= 0 {
		valField = rest[:sp]
	}
	v, err := strconv.ParseFloat(valField, 64)
	if err != nil {
		return "", 0, false
	}
	return name, v, true
}

func diffSGLangPrometheusMetrics(before sglangPrometheusSnapshot, hasBefore bool, after sglangPrometheusSnapshot) *advise.SGLangMetrics {
	out := &advise.SGLangMetrics{}
	counterDelta := func(b, a float64, bOK bool) float64 {
		if !bOK {
			return a
		}
		if a >= b {
			return a - b
		}
		return a
	}
	if after.hasSpecAcceptHist {
		dSum := counterDelta(before.specAcceptSum, after.specAcceptSum, hasBefore && before.hasSpecAcceptHist)
		dCnt := counterDelta(before.specAcceptCount, after.specAcceptCount, hasBefore && before.hasSpecAcceptHist)
		if dCnt > 0 {
			v := dSum / dCnt
			out.SpecAcceptLength = &v
		}
	}
	if out.SpecAcceptLength == nil && after.hasSpecAcceptLength {
		v := after.specAcceptLength
		out.SpecAcceptLength = &v
	}
	if after.hasSpecAcceptRate {
		v := after.specAcceptRate
		out.SpecAcceptRate = &v
	}
	if after.hasCachedTokens {
		v := counterDelta(before.cachedTokensTotal, after.cachedTokensTotal, hasBefore && before.hasCachedTokens)
		out.CachedTokensDelta = &v
	}
	if after.hasPromptTokens {
		v := counterDelta(before.promptTokensTotal, after.promptTokensTotal, hasBefore && before.hasPromptTokens)
		out.PromptTokensDelta = &v
	}
	if after.hasSeqTokens {
		v := counterDelta(before.seqTokensTotal, after.seqTokensTotal, hasBefore && before.hasSeqTokens)
		out.SeqTokensDelta = &v
	}
	if after.hasGenTokens {
		v := counterDelta(before.genTokensTotal, after.genTokensTotal, hasBefore && before.hasGenTokens)
		out.GenTokensDelta = &v
	}
	return out
}
