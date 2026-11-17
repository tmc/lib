package runbookcmd

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

type runConfig struct {
	bundle  string
	results string
	label   string
	gpus    int // -1: unknown, read preflight/facts.json
	grace   time.Duration
	log     io.Writer
}

// A supervisor runs one bundle's steps into one results tree.
type supervisor struct {
	runConfig
	info    BundleInfo
	steps   []Step
	res     Results
	summary []Status
}

// runBundle runs every step and leaves a complete results tree. It returns
// an error only when it could not start or could not write the results;
// step failures, timeouts and interruptions are recorded instead.
func runBundle(ctx context.Context, c runConfig) error {
	var err error
	if c.bundle, err = filepath.Abs(c.bundle); err != nil {
		return err
	}
	if c.results, err = filepath.Abs(c.results); err != nil {
		return err
	}
	hash, err := verifyManifest(c.bundle)
	if err != nil {
		return fmt.Errorf("refusing to start: %w", err)
	}
	s := &supervisor{runConfig: c}
	if err := readJSON(filepath.Join(c.bundle, "bundle.json"), &s.info); err != nil {
		return err
	}
	if s.steps, err = loadSteps(c.bundle); err != nil {
		return err
	}
	if _, err := os.Stat(c.results); err == nil {
		return fmt.Errorf("results %s exists; use a new directory", c.results)
	}
	for _, d := range []string{"preflight", "steps"} {
		if err := os.MkdirAll(filepath.Join(c.results, d), 0o755); err != nil {
			return err
		}
	}
	s.res = Results{
		Commit:         s.info.Commit,
		ManifestSHA256: hash,
		Label:          c.label,
		Started:        time.Now().UTC().Format(time.RFC3339),
	}
	for _, st := range s.steps {
		s.res.Steps = append(s.res.Steps, st.Name)
		row := s.status(st.Name, notRun, "not reached")
		s.summary = append(s.summary, row)
		if err := os.MkdirAll(filepath.Join(c.results, "steps", st.Name), 0o755); err != nil {
			return err
		}
		if err := s.record(len(s.summary)-1, row); err != nil {
			return err
		}
	}
	if err := writeJSON(filepath.Join(c.results, "bundle.json"), s.res); err != nil {
		return err
	}

	blockAll, err := s.preflight()
	if err != nil {
		return err
	}
	blockGPU := ""
	for i, st := range s.steps {
		var row Status
		switch {
		case ctx.Err() != nil:
			row = s.status(st.Name, notRun, "interrupted")
		case blockAll != "":
			row = s.status(st.Name, notRun, blockAll)
		case st.GPUs > 0 && blockGPU != "":
			row = s.status(st.Name, notRun, blockGPU)
		case st.GPUs > 0 && s.gpus >= 0 && st.GPUs > s.gpus:
			row = s.status(st.Name, notRun, fmt.Sprintf("needs %d GPUs, preflight found %d", st.GPUs, s.gpus))
		default:
			if err := s.record(i, s.status(st.Name, notRun, "started")); err != nil {
				return err
			}
			row = s.runStep(ctx, &st, filepath.Join(c.results, "steps", st.Name), "")
		}
		if err := s.record(i, row); err != nil {
			return err
		}
		fmt.Fprintln(c.log, strings.TrimSpace(row.Status+" "+st.Name+" "+row.Reason))
		if row.Status == notRun {
			continue
		}
		if st.Preflight {
			if row.Status != pass {
				blockAll = fmt.Sprintf("preflight %s: %s", st.Name, row.Status)
			}
			if c.gpus < 0 {
				s.gpus = factsGPUs(filepath.Join(c.results, "preflight", "facts.json"))
			}
		}
		if st.GPUs > 0 && s.info.GPUCheck != nil && blockGPU == "" && ctx.Err() == nil {
			chk := *s.info.GPUCheck
			chk.Name = st.Name + " gpu check"
			if r := s.runStep(ctx, &chk, filepath.Join(c.results, "steps", st.Name), "gpu_after"); r.Status != pass {
				blockGPU = fmt.Sprintf("gpu check after %s: %s %s", st.Name, r.Status, r.Reason)
			}
		}
	}
	s.res.Finished = time.Now().UTC().Format(time.RFC3339)
	return writeJSON(filepath.Join(c.results, "bundle.json"), s.res)
}

func (s *supervisor) status(step, status, reason string) Status {
	return Status{Step: step, Status: status, Reason: reason, Commit: s.res.Commit, ManifestSHA256: s.res.ManifestSHA256}
}

// record writes row as step i's status.json and its summary.json row.
func (s *supervisor) record(i int, row Status) error {
	s.summary[i] = row
	if err := writeJSON(filepath.Join(s.results, "steps", row.Step, "status.json"), row); err != nil {
		return err
	}
	return writeJSON(filepath.Join(s.results, "summary.json"), s.summary)
}

// Preflight is preflight/runbook.json.
type Preflight struct {
	ManifestSHA256 string   `json:"manifest_sha256"`
	Platform       string   `json:"platform"`
	FreeBytes      int64    `json:"free_bytes"`
	MinFreeBytes   int64    `json:"min_free_bytes"`
	GPUs           int      `json:"gpus"` // -1: not known before the preflight steps
	WeightsFiles   int      `json:"weights_files"`
	WeightsBad     []string `json:"weights_bad,omitempty"`
	Verdict        string   `json:"verdict"`
	Reason         string   `json:"reason,omitempty"`
}

// preflight runs the supervisor's own checks and returns the reason every
// step must be NOT_RUN, if there is one.
func (s *supervisor) preflight() (string, error) {
	p := Preflight{
		ManifestSHA256: s.res.ManifestSHA256,
		Platform:       runtime.GOOS + "/" + runtime.GOARCH,
		MinFreeBytes:   s.info.MinFree,
		GPUs:           s.gpus,
		Verdict:        pass,
	}
	var reasons []string
	free, err := freeBytes(s.results)
	if err != nil {
		reasons = append(reasons, "free disk: "+err.Error())
	}
	p.FreeBytes = free
	if err == nil && free < s.info.MinFree {
		reasons = append(reasons, fmt.Sprintf("free disk %d bytes, want %d", free, s.info.MinFree))
	}
	if s.info.Weights {
		var w WeightsManifest
		if err := readJSON(filepath.Join(s.bundle, "weights.json"), &w); err != nil {
			return "", err
		}
		p.WeightsFiles = len(w.Files)
		if dir := os.Getenv("RUNBOOK_WEIGHTS"); dir == "" {
			reasons = append(reasons, "weights: RUNBOOK_WEIGHTS not set")
		} else if p.WeightsBad = verifyWeights(&w, dir); len(p.WeightsBad) > 0 {
			reasons = append(reasons, fmt.Sprintf("weights: %d of %d files do not match", len(p.WeightsBad), len(w.Files)))
		}
	}
	if len(reasons) > 0 {
		p.Verdict = fail
		p.Reason = "preflight: " + strings.Join(reasons, "; ")
	}
	return p.Reason, writeJSON(filepath.Join(s.results, "preflight", "runbook.json"), p)
}

// factsGPUs returns the number of GPUs in an nvl72doctor -save-facts file,
// or -1 if there is none.
func factsGPUs(file string) int {
	var f struct {
		GPUs []json.RawMessage `json:"gpus"`
	}
	if readJSON(file, &f) != nil {
		return -1
	}
	return len(f.GPUs)
}

// runStep runs st in dir. Output files are prefix.stdout.txt and
// prefix.stderr.txt, or stdout.txt and stderr.txt with no prefix.
func (s *supervisor) runStep(ctx context.Context, st *Step, dir, prefix string) Status {
	row := s.status(st.Name, notRun, "")
	start := time.Now()
	row.Started = start.UTC().Format(time.RFC3339)
	result := func(status, reason string) Status {
		row.Status, row.Reason = status, reason
		row.Seconds = time.Since(start).Seconds()
		return row
	}

	platform := runtime.GOOS + "-" + runtime.GOARCH
	vars := map[string]string{"BUNDLE": s.bundle, "RESULTS": s.results, "STEP_DIR": dir, "PLATFORM": platform}
	expand := func(v string) string {
		return os.Expand(v, func(k string) string {
			if v, ok := vars[k]; ok {
				return v
			}
			return os.Getenv(k)
		})
	}
	name := expand(st.Command)
	if strings.Contains(name, "/") && !filepath.IsAbs(name) {
		name = filepath.Join(s.bundle, name)
	}
	var args []string
	for _, a := range st.Args {
		args = append(args, expand(a))
	}
	out := "stdout.txt"
	errName := "stderr.txt"
	if prefix != "" {
		out, errName = prefix+".stdout.txt", prefix+".stderr.txt"
	}
	stdout, err := os.Create(filepath.Join(dir, out))
	if err != nil {
		return result(fail, "create stdout: "+err.Error())
	}
	defer stdout.Close()
	stderr, err := os.Create(filepath.Join(dir, errName))
	if err != nil {
		return result(fail, "create stderr: "+err.Error())
	}
	defer stderr.Close()

	cmd := exec.Command(name, args...)
	cmd.Dir = dir
	cmd.Stdout, cmd.Stderr = stdout, stderr
	cmd.Env = append(os.Environ(),
		"RUNBOOK_BUNDLE="+s.bundle, "RUNBOOK_RESULTS="+s.results,
		"RUNBOOK_STEP_DIR="+dir, "RUNBOOK_PLATFORM="+platform)
	setGroup(cmd)
	if err := cmd.Start(); err != nil {
		return result(fail, "start: "+err.Error())
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	limit := time.NewTimer(st.timeout())
	defer limit.Stop()
	var waitErr error
	stopped := ""
	select {
	case waitErr = <-done:
	case <-limit.C:
		stopped = timeout
	case <-ctx.Done():
		stopped = "interrupted"
	}
	if stopped != "" {
		killGroup(cmd, false)
		select {
		case waitErr = <-done:
		case <-time.After(s.grace):
			killGroup(cmd, true)
			waitErr = <-done
		}
	}
	killGroup(cmd, true) // anything the step left behind
	code := cmd.ProcessState.ExitCode()
	row.ExitCode = &code
	switch {
	case stopped == timeout:
		return result(timeout, fmt.Sprintf("exceeded %s limit", st.Timeout))
	case stopped != "":
		return result(fail, stopped)
	case waitErr != nil:
		return result(fail, waitErr.Error())
	}
	for _, o := range st.Outputs {
		if err := checkOutput(filepath.Join(dir, filepath.FromSlash(o.Path)), o.Schema); err != nil {
			return result(fail, fmt.Sprintf("output %s: %v", o.Path, err))
		}
	}
	return result(pass, "")
}

// checkOutput reports whether file exists and holds records of schema.
func checkOutput(file, schema string) error {
	data, err := os.ReadFile(file)
	if errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("missing")
	} else if err != nil {
		return err
	}
	switch schema {
	case "text":
		return nil
	case "json":
		if !json.Valid(data) {
			return fmt.Errorf("not json")
		}
	case "jsonl":
		sc := bufio.NewScanner(bytes.NewReader(data))
		sc.Buffer(nil, 64<<20)
		n := 0
		for sc.Scan() {
			if len(bytes.TrimSpace(sc.Bytes())) == 0 {
				continue
			}
			n++
			var rec map[string]json.RawMessage
			if err := json.Unmarshal(sc.Bytes(), &rec); err != nil {
				return fmt.Errorf("line %d: not a json object", n)
			}
		}
		if err := sc.Err(); err != nil {
			return err
		}
		if n == 0 {
			return fmt.Errorf("no records")
		}
	case "otlp-jsonl":
		return checkSpans(data)
	default:
		return fmt.Errorf("unknown schema %q", schema)
	}
	return nil
}

// checkSpans checks the span fields x/cudaotlp's WriteSpansJSONL writes,
// without importing it: that package's dependencies would make this
// binary load libc.
func checkSpans(data []byte) error {
	sc := bufio.NewScanner(bytes.NewReader(data))
	sc.Buffer(nil, 64<<20)
	n := 0
	for line := 1; sc.Scan(); line++ {
		if len(bytes.TrimSpace(sc.Bytes())) == 0 {
			continue
		}
		n++
		var s struct {
			TraceID string `json:"trace_id"`
			SpanID  string `json:"span_id"`
			Name    string `json:"name"`
			Start   uint64 `json:"start_ns"`
			End     uint64 `json:"end_ns"`
		}
		if err := json.Unmarshal(sc.Bytes(), &s); err != nil {
			return fmt.Errorf("line %d: not a span", line)
		}
		if s.TraceID == "" || s.SpanID == "" || s.Name == "" {
			return fmt.Errorf("line %d: span without trace_id, span_id or name", line)
		}
		if s.End < s.Start {
			return fmt.Errorf("line %d: span %s ends before it starts", line, s.Name)
		}
	}
	if err := sc.Err(); err != nil {
		return err
	}
	if n == 0 {
		return fmt.Errorf("no spans")
	}
	return nil
}
