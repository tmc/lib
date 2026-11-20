// Command inferbenchsglang runs one SGLang server process over a fixed
// workload and records it at the llmbench timing boundary.
//
// Usage:
//
//	inferbenchsglang -python PYTHON -model DIR -workload FILE -out DIR [flags] -- SGLANG_FLAGS...
//	inferbenchsglang -url URL -workload FILE -out DIR [flags]
//	inferbenchsglang -summarize DIR/process.json
//
// The first form starts SGLang (PYTHON -m sglang.launch_server, from an
// SGLang install outside this repository) on 127.0.0.1 in its own process
// group, with SGLANG_FLAGS passed through, waits until /health_generate
// answers, runs the workload, and stops the whole process group. The
// second form drives a server that is already running.
//
// The workload (a JSON [Workload]) gives every request as token IDs,
// which are sent to /generate as input_ids, so all engines of a
// comparison see the same input and no tokenizer is on the measured path.
// Requests are greedy with ignore_eos, streamed, and by default ask for
// the log-probability of each generated token (-top-logprobs N adds the
// top N candidates per position; -1 asks for none).
//
// Each request is timed at the llmbench boundary: emission times are
// measured from just before the request is sent, a token's emission is
// the arrival of the first stream event that contains it, TTFT is the
// first emission and TPOT is (last - first) / (tokens - 1). A request
// fails the run unless the server reports exactly the prompt tokens sent
// and streams exactly max_new_tokens tokens.
//
// The adapter writes DIR/llmbench-points.json, one llmbench.Point per
// load point: every request's prompt hash, input IDs, send time, token
// IDs, emission times and logprobs, for llmbench.ComparePoints. It also
// writes DIR/process.json, a [Record]: the SGLang version, the model's
// repository and revision, the pass-through flags, the workload's
// SHA-256, and per point the prompt-set hash, p50 and p99 TTFT and TPOT,
// and what SGLang reported beyond tokens (events per request, cached
// prompt tokens, finish reason, top logprobs).
//
// Neither file names a host, user, address, path or environment value.
// A flag that is a path (absolute, ~, or containing a separator, such as
// models/x), or has one as its --flag=value, is recorded as the SHA-256 of
// the path, "sha256:HEX". The server's own log,
// DIR/sglang.log, is not redacted and is not part of the record.
//
// Run one process per invocation. An A/A noise floor needs at least two
// fresh processes over the same workload.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/tmc/lib/examples/internal/inferbench"
	"github.com/tmc/lib/examples/internal/llmbench"
)

// A Record is the process.json the adapter writes for one process.
type Record struct {
	Arm            string       `json:"arm"`
	SGLangVersion  string       `json:"sglang_version"`
	Model          string       `json:"model"`    // repository, such as NousResearch/Meta-Llama-3-8B-Instruct
	Revision       string       `json:"revision"` // snapshot commit
	Flags          []string     `json:"flags"`    // passed through to SGLang
	Workload       string       `json:"workload"`
	WorkloadSHA256 string       `json:"workload_sha256"`
	TopLogprobs    int          `json:"top_logprobs"`
	ReadySeconds   float64      `json:"ready_s"` // start to /health_generate
	Points         []*PointInfo `json:"points"`
}

const recordName = "process.json"

func main() {
	var (
		python      = flag.String("python", "", "Python interpreter of the SGLang install")
		model       = flag.String("model", "", "model directory to serve, such as a Hugging Face snapshot")
		modelID     = flag.String("model-id", "", "model repository to record (default: from a Hugging Face cache path)")
		revision    = flag.String("revision", "", "model revision to record (default: from a Hugging Face cache path)")
		url         = flag.String("url", "", "drive a running server at `URL` instead of starting one")
		workload    = flag.String("workload", "", "workload JSON file")
		out         = flag.String("out", "", "output directory")
		port        = flag.Int("port", 30000, "port of the started server on 127.0.0.1")
		topLogprobs = flag.Int("top-logprobs", 0, "top candidates per position to record; -1 asks for no logprobs")
		ready       = flag.Duration("ready-timeout", 15*time.Minute, "how long to wait for the started server")
		summarize   = flag.String("summarize", "", "print the summary of an existing process.json and exit")
	)
	flag.Parse()

	if *summarize != "" {
		if err := summarizeFile(os.Stdout, *summarize); err != nil {
			fail(err)
		}
		return
	}
	if *workload == "" || *out == "" || (*url == "") == (*python == "" || *model == "") {
		fail(errors.New("usage: inferbenchsglang -python PYTHON -model DIR -workload FILE -out DIR -- SGLANG_FLAGS... | -url URL -workload FILE -out DIR"))
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	cfg := config{
		python: *python, model: *model, modelID: *modelID, revision: *revision,
		url: *url, workload: *workload, out: *out, port: *port,
		topLogprobs: *topLogprobs, ready: *ready, flags: flag.Args(),
	}
	rec, err := run(ctx, cfg)
	if err != nil {
		fail(err)
	}
	if err := writeSummary(os.Stdout, rec); err != nil {
		fail(err)
	}
}

type config struct {
	python, model, modelID, revision string
	url, workload, out               string
	port, topLogprobs                int
	ready                            time.Duration
	flags                            []string
}

func run(ctx context.Context, cfg config) (*Record, error) {
	wb, err := os.ReadFile(cfg.workload)
	if err != nil {
		return nil, err
	}
	w, err := ReadWorkload(bytes.NewReader(wb))
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(cfg.out, 0o755); err != nil {
		return nil, err
	}
	rec := &Record{
		Arm:            "sglang",
		Flags:          redact(cfg.flags),
		Workload:       w.Name,
		WorkloadSHA256: fmt.Sprintf("%x", sha256.Sum256(wb)),
		TopLogprobs:    cfg.topLogprobs,
	}
	rec.Model, rec.Revision = modelIdentity(cfg.model, cfg.modelID, cfg.revision)
	url := cfg.url
	if url == "" {
		args, err := launchArgs(cfg.model, cfg.port, cfg.flags)
		if err != nil {
			return nil, err
		}
		rec.SGLangVersion, err = sglangVersion(ctx, cfg.python)
		if err != nil {
			return nil, err
		}
		logf, err := os.Create(filepath.Join(cfg.out, "sglang.log"))
		if err != nil {
			return nil, err
		}
		defer logf.Close()
		start := time.Now()
		srv, err := StartServer(cfg.python, args, cfg.port, logf)
		if err != nil {
			return nil, err
		}
		defer func() {
			if err := srv.Stop(30 * time.Second); err != nil {
				fmt.Fprintln(os.Stderr, "inferbenchsglang:", err)
			}
		}()
		rctx, cancel := context.WithTimeout(ctx, cfg.ready)
		err = srv.WaitReady(rctx, 2*time.Second)
		cancel()
		if err != nil {
			return nil, fmt.Errorf("%w (log in %s)", err, logf.Name())
		}
		rec.ReadySeconds = time.Since(start).Seconds()
		url = srv.URL
	}
	c := &Client{URL: url, TopLogprobs: cfg.topLogprobs}
	var points []*llmbench.Point
	for _, wp := range w.Points {
		p, info, err := c.RunPoint(ctx, wp)
		if err != nil {
			return nil, err
		}
		points = append(points, p)
		rec.Points = append(rec.Points, info)
	}
	if err := writePoints(filepath.Join(cfg.out, llmbench.PointsFile), points); err != nil {
		return nil, err
	}
	if err := inferbench.WriteJSONAtomic(filepath.Join(cfg.out, recordName), rec); err != nil {
		return nil, err
	}
	return rec, nil
}

// sglangVersion returns the version of the SGLang install python imports.
func sglangVersion(ctx context.Context, python string) (string, error) {
	out, err := exec.CommandContext(ctx, python, "-c", "import sglang; print(sglang.__version__)").Output()
	if err != nil {
		return "", fmt.Errorf("sglang version: %w", err)
	}
	return strings.TrimSpace(string(out)), nil
}

// modelIdentity returns the repository and revision to record for model.
// Explicit values win; otherwise a Hugging Face cache path
// (.../models--ORG--NAME/snapshots/REV) supplies them. It never returns
// the path itself.
func modelIdentity(model, id, rev string) (string, string) {
	if id != "" && rev != "" {
		return id, rev
	}
	dir := filepath.Clean(model)
	snaps := filepath.Dir(dir)
	repo := filepath.Base(filepath.Dir(snaps))
	if filepath.Base(snaps) == "snapshots" && strings.HasPrefix(repo, "models--") {
		if id == "" {
			id = strings.Replace(strings.TrimPrefix(repo, "models--"), "--", "/", 1)
		}
		if rev == "" {
			rev = filepath.Base(dir)
		}
	}
	return id, rev
}

// redact returns flags with every path, alone or as the value of
// --flag=PATH, replaced by its SHA-256 as "sha256:HEX".
func redact(flags []string) []string {
	out := make([]string, len(flags))
	for i, f := range flags {
		name, val, ok := strings.Cut(f, "=")
		switch {
		case ok && strings.HasPrefix(name, "-") && !isPath(name):
			if isPath(val) {
				out[i] = name + "=" + hashString(val)
			} else {
				out[i] = f
			}
		case isPath(f):
			out[i] = hashString(f)
		default:
			out[i] = f
		}
	}
	return out
}

// isPath reports whether s may name a file: it is absolute, starts with
// ~, or contains a path separator anywhere, as in "models/x". A value
// such as a repository ID "org/name" counts too; hashing it loses
// nothing that a recorded version or revision does not keep.
func isPath(s string) bool {
	return filepath.IsAbs(s) || strings.HasPrefix(s, "~") || strings.ContainsRune(s, '/') || strings.ContainsRune(s, filepath.Separator)
}

func hashString(s string) string { return fmt.Sprintf("sha256:%x", sha256.Sum256([]byte(s))) }

func writePoints(name string, ps []*llmbench.Point) error {
	f, err := os.Create(name)
	if err != nil {
		return err
	}
	if err := llmbench.WritePoints(f, ps); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

func summarizeFile(w io.Writer, name string) error {
	b, err := os.ReadFile(name)
	if err != nil {
		return err
	}
	var rec Record
	if err := json.Unmarshal(b, &rec); err != nil {
		return fmt.Errorf("summarize %s: %w", name, err)
	}
	return writeSummary(w, &rec)
}

func writeSummary(w io.Writer, rec *Record) error {
	fmt.Fprintf(w, "sglang %s %s@%s %s\n", rec.SGLangVersion, rec.Model, rec.Revision, strings.Join(rec.Flags, " "))
	fmt.Fprintf(w, "%5s %4s %4s %10s %10s %10s %10s %10s\n", "c", "eff", "n", "ttft_p50", "ttft_p99", "tpot_p50", "tpot_p99", "out_tok/s")
	for _, p := range rec.Points {
		s := p.Summary
		fmt.Fprintf(w, "%5d %4d %4d %10.2f %10.2f %10.3f %10.3f %10.1f\n", p.Concurrency, p.Effective, len(p.Requests), s.TTFTP50, s.TTFTP99, s.TPOTP50, s.TPOTP99, s.OutputTokPerS)
	}
	return nil
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "inferbenchsglang:", err)
	os.Exit(1)
}
