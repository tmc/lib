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
	"os"
	"os/signal"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/redact"
)

const (
	defaultTracesEndpoint = "https://api.honeycomb.io/v1/traces"
	contentTypeProtobuf   = "application/x-protobuf"
)

type sendSummary struct {
	Endpoint       string   `json:"endpoint"`
	ServiceName    string   `json:"service_name"`
	Environment    string   `json:"environment,omitempty"`
	TraceIDs       []string `json:"trace_ids,omitempty"`
	Batches        int      `json:"batches"`
	Steps          int      `json:"steps"`
	SpansSent      int      `json:"spans_sent"`
	SpansAccepted  int      `json:"spans_accepted"`
	SpansRejected  int      `json:"spans_rejected"`
	BytesSent      int      `json:"bytes_sent"`
	StatusCode     int      `json:"status_code"`
	RejectionError string   `json:"rejection_error,omitempty"`

	// Redacted counts the values replaced before sending, by class.
	Redacted map[string]int `json:"redacted,omitempty"`
}

func resolveAPIKey(keyFile string) (string, error) {
	if k := strings.TrimSpace(os.Getenv("HONEYCOMB_API_KEY")); k != "" {
		return k, nil
	}
	path := strings.TrimSpace(keyFile)
	if path != "" {
		if strings.HasPrefix(path, "~/") {
			if home, err := os.UserHomeDir(); err == nil {
				path = filepath.Join(home, path[2:])
			}
		}
		b, err := os.ReadFile(path)
		if err != nil {
			return "", fmt.Errorf("otlpsend: read key file %s: %w", filepath.Base(path), err)
		}
		k := strings.TrimSpace(string(b))
		if k == "" {
			return "", fmt.Errorf("otlpsend: key file %s is empty", filepath.Base(path))
		}
		return k, nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", errors.New("otlpsend: HONEYCOMB_API_KEY is unset and home dir is unavailable")
	}
	candidates := []string{
		filepath.Join(home, ".config", "honeycomb", "tmc-lib-nvidia-ingest-key"),
		filepath.Join(home, ".config", "honeycomb", "ingest-key"),
		filepath.Join(home, ".honeykey-ingestion-key"),
	}
	for _, p := range candidates {
		if b, err := os.ReadFile(p); err == nil {
			if k := strings.TrimSpace(string(b)); k != "" {
				return k, nil
			}
		}
	}
	return "", errors.New("otlpsend: no Honeycomb ingest key found in HONEYCOMB_API_KEY or ~/.config/honeycomb")
}

func postOTLPBatch(
	ctx context.Context,
	client *http.Client,
	endpoint string,
	apiKey string,
	dataset string,
	payload []byte,
) (statusCode int, rejected int, rejectMsg string, err error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(payload))
	if err != nil {
		return 0, 0, "", fmt.Errorf("otlpsend: build request: %w", err)
	}
	req.Header.Set("Content-Type", contentTypeProtobuf)
	req.Header.Set("x-honeycomb-team", apiKey)
	if ds := strings.TrimSpace(dataset); ds != "" {
		req.Header.Set("x-honeycomb-dataset", ds)
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, 0, "", fmt.Errorf("otlpsend: http post: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return resp.StatusCode, 0, "", fmt.Errorf("otlpsend: read response: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg := strings.TrimSpace(string(body))
		if len(msg) > 256 {
			msg = msg[:256]
		}
		return resp.StatusCode, 0, msg, fmt.Errorf("otlpsend: unexpected HTTP status %d: %s", resp.StatusCode, msg)
	}
	rejected, rejectMsg, err = cudaotlp.DecodeExportResponse(body)
	if err != nil {
		return resp.StatusCode, 0, "", err
	}
	return resp.StatusCode, rejected, rejectMsg, nil
}

func run(ctx context.Context, args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("otlpsend", flag.ContinueOnError)
	fs.SetOutput(stderr)

	var (
		inPath    = fs.String("in", "", "input file path (default stdin)")
		format    = fs.String("format", "jsonl", "input format: jsonl or proto")
		endpoint  = fs.String("endpoint", "", "OTLP HTTP/protobuf traces endpoint")
		service   = fs.String("service", "lib-inference-compare", "OTel service.name resource attribute (Honeycomb dataset)")
		scope     = fs.String("scope", "github.com/tmc/lib/nvidia/x/cudaotlp", "OTel instrumentation scope name")
		envName   = fs.String("env", "lib-nvidia", "deployment.environment resource attribute")
		dataset   = fs.String("dataset", "", "optional x-honeycomb-dataset header")
		keyFile   = fs.String("key-file", "", "ingestion key file fallback when HONEYCOMB_API_KEY is unset")
		rebaseNow = fs.Bool("rebase-now", false, "shift span timestamps so the trace ends at current wall clock (with -stream, the shift is fixed by the first batch)")
		batchSize = fs.Int("batch-size", 1000, "maximum spans per OTLP HTTP POST batch")
		timeout   = fs.Duration("timeout", 30*time.Second, "per-batch HTTP timeout")
		streamIn  = fs.Bool("stream", false, "read jsonl line by line and post each batch as soon as it is full or -flush-interval passes, without waiting for EOF")
		follow    = fs.Bool("follow", false, "with -in, keep reading at EOF (reopen a FIFO, poll a regular file) until interrupted; implies -stream")
		interval  = fs.Duration("flush-interval", 500*time.Millisecond, "with -stream, post pending spans at least this often")
		noRedact  = fs.Bool("no-redact", false, "send spans as read, without replacing host names, addresses and other identifiers")
		redactKey = fs.String("redact-key", "", "file holding the key for redaction tokens, created if missing (default a new key per run)")
		denyFile  = fs.String("deny", "", "file of terms, one per line, that refuse a span that holds one")
	)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *inPath == "" && fs.NArg() == 1 {
		*inPath = fs.Arg(0)
	}
	if *follow {
		*streamIn = true
		if *inPath == "" || *inPath == "-" {
			return errors.New("otlpsend: -follow needs -in path (a file or FIFO)")
		}
	}
	if *streamIn && *interval <= 0 {
		return fmt.Errorf("otlpsend: -flush-interval %v must be positive", *interval)
	}

	targetEndpoint := strings.TrimSpace(*endpoint)
	if targetEndpoint == "" {
		targetEndpoint = strings.TrimSpace(os.Getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"))
	}
	if targetEndpoint == "" {
		targetEndpoint = defaultTracesEndpoint
	}

	apiKey, err := resolveAPIKey(*keyFile)
	if err != nil {
		return err
	}

	var red *redact.Redactor
	if !*noRedact {
		key, err := redact.LoadKey(*redactKey)
		if err != nil {
			return fmt.Errorf("otlpsend: %w", err)
		}
		var deny []string
		if *denyFile != "" {
			if deny, err = redact.ReadDenyFile(*denyFile); err != nil {
				return fmt.Errorf("otlpsend: %w", err)
			}
		}
		if apiKey != "" {
			deny = append(deny, apiKey)
		}
		red = redact.New(key, redact.HostValues(), deny)
	}

	r := stdin
	if *follow {
		fr, err := openFollow(ctx, *inPath)
		if err != nil {
			return err
		}
		defer fr.Close()
		r = fr
	} else if *inPath != "" && *inPath != "-" {
		f, err := os.Open(*inPath)
		if err != nil {
			return fmt.Errorf("otlpsend: open %s: %w", *inPath, err)
		}
		defer f.Close()
		r = f
	}

	summary := sendSummary{
		Endpoint:    targetEndpoint,
		ServiceName: *service,
		Environment: *envName,
	}
	resAttrs := map[string]any{}
	if *envName != "" {
		resAttrs["deployment.environment"] = *envName
	}
	s := &sender{
		client:   &http.Client{Timeout: *timeout},
		endpoint: targetEndpoint,
		apiKey:   apiKey,
		dataset:  *dataset,
		timeout:  *timeout,
		encOpts: &cudaotlp.EncodeOptions{
			ServiceName:   *service,
			ScopeName:     *scope,
			ResourceAttrs: resAttrs,
		},
		rebaseNow: *rebaseNow,
		red:       red,
		sum:       &summary,
	}

	switch strings.ToLower(strings.TrimSpace(*format)) {
	case "proto", "protobuf":
		if *streamIn {
			return errors.New("otlpsend: -stream needs -format jsonl")
		}
		payload, err := io.ReadAll(r)
		if err != nil {
			return fmt.Errorf("otlpsend: read protobuf input: %w", err)
		}
		if len(payload) == 0 {
			return errors.New("otlpsend: empty protobuf input")
		}
		// An encoded request cannot be rewritten in place, so it is
		// refused if any of its fields holds anything redaction
		// would replace.
		if red != nil {
			if hits := red.Scan(protoText(payload)); len(hits) > 0 {
				return fmt.Errorf("otlpsend: protobuf input holds %s; not sent (use -format jsonl to redact, or -no-redact)", classes(hits))
			}
		}
		pctx, cancel := context.WithTimeout(ctx, *timeout)
		code, rejected, rejectMsg, err := postOTLPBatch(pctx, s.client, targetEndpoint, apiKey, *dataset, payload)
		cancel()
		summary.Batches = 1
		summary.BytesSent = len(payload)
		summary.StatusCode = code
		summary.SpansRejected = rejected
		summary.RejectionError = rejectMsg
		if err != nil {
			return err
		}
	case "jsonl", "":
		if *streamIn {
			if err := streamSpans(ctx, r, s, *batchSize, *interval, stderr); err != nil {
				return err
			}
			break
		}
		spans, err := cudaotlp.ReadSpansJSONL(r)
		if err != nil {
			return fmt.Errorf("otlpsend: read jsonl: %w", err)
		}
		step := *batchSize
		if step <= 0 {
			step = len(spans)
		}
		for start := 0; start < len(spans); start += step {
			end := min(start+step, len(spans))
			if err := s.send(ctx, spans[start:end]); err != nil {
				return err
			}
		}
	default:
		return fmt.Errorf("otlpsend: unsupported -format %q (want jsonl or proto)", *format)
	}
	if red != nil {
		summary.Redacted = red.Replaced()
	}
	summary.SpansAccepted = max(0, summary.SpansSent-summary.SpansRejected)
	for tid := range s.traces {
		summary.TraceIDs = append(summary.TraceIDs, tid)
	}
	sort.Strings(summary.TraceIDs)

	enc := json.NewEncoder(stdout)
	if err := enc.Encode(summary); err != nil {
		return err
	}
	if summary.SpansRejected > 0 {
		return fmt.Errorf("otlpsend: %d spans rejected: %s", summary.SpansRejected, summary.RejectionError)
	}
	return nil
}

// A sender encodes span batches and posts them, accumulating the totals in sum.
type sender struct {
	client    *http.Client
	endpoint  string
	apiKey    string
	dataset   string
	timeout   time.Duration
	encOpts   *cudaotlp.EncodeOptions
	rebaseNow bool
	red       *redact.Redactor // nil sends spans as read
	rebased   bool
	delta     uint64
	sum       *sendSummary
	traces    map[string]struct{}
}

// send posts spans as one OTLP request. With rebaseNow, the first call fixes
// the time shift that later calls reuse, so a stream keeps its relative timing.
func (s *sender) send(ctx context.Context, spans []cudaotlp.Span) error {
	if len(spans) == 0 {
		return nil
	}
	if err := s.redact(spans); err != nil {
		return err
	}
	if s.rebaseNow && !s.rebased {
		s.rebased = true
		var maxEnd uint64
		for _, sp := range spans {
			maxEnd = max(maxEnd, sp.End)
		}
		if now := uint64(time.Now().UnixNano()); maxEnd > 0 && now > maxEnd {
			s.delta = now - maxEnd
		}
	}
	if s.delta != 0 {
		for i := range spans {
			spans[i].Start += s.delta
			spans[i].End += s.delta
			for j := range spans[i].Events {
				spans[i].Events[j].Time += s.delta
			}
		}
	}
	if s.traces == nil {
		s.traces = make(map[string]struct{})
	}
	for _, sp := range spans {
		if sp.TraceID != "" {
			s.traces[sp.TraceID] = struct{}{}
		}
		if k := sp.Attrs["span_kind"]; k == cudaotlp.SpanKindStep || k == cudaotlp.SpanKindPrefill {
			s.sum.Steps++
		}
	}
	payload, err := cudaotlp.MarshalTraces(spans, s.encOpts)
	if err != nil {
		return fmt.Errorf("otlpsend: marshal batch %d: %w", s.sum.Batches, err)
	}
	pctx, cancel := context.WithTimeout(ctx, s.timeout)
	code, rejected, rejectMsg, err := postOTLPBatch(pctx, s.client, s.endpoint, s.apiKey, s.dataset, payload)
	cancel()
	s.sum.Batches++
	s.sum.SpansSent += len(spans)
	s.sum.BytesSent += len(payload)
	s.sum.StatusCode = code
	s.sum.SpansRejected += rejected
	if rejectMsg != "" && s.sum.RejectionError == "" {
		s.sum.RejectionError = rejectMsg
	}
	return err
}

// redact replaces identifiers in spans with tokens, in place, and refuses
// the batch if a span still holds a secret, a deny term or a host value.
// Errors name spans by position, never by content.
func (s *sender) redact(spans []cudaotlp.Span) error {
	if s.red == nil {
		return nil
	}
	for i := range spans {
		n := s.sum.SpansSent + i
		data, err := json.Marshal(spans[i])
		if err != nil {
			return fmt.Errorf("otlpsend: redact span %d: %w", n, err)
		}
		out := s.red.Replace(data)
		if hits := s.red.Scan(out); len(hits) > 0 {
			return fmt.Errorf("otlpsend: span %d holds %s after redaction; not sent", n, classes(hits))
		}
		if bytes.Equal(out, data) {
			continue
		}
		dec := json.NewDecoder(bytes.NewReader(out))
		dec.UseNumber()
		var sp cudaotlp.Span
		if err := dec.Decode(&sp); err != nil {
			return fmt.Errorf("otlpsend: redact span %d: %w", n, err)
		}
		spans[i] = sp
	}
	return nil
}

// classes lists the classes of a scan's hits, sorted, without counts.
func classes(hits map[string]int) string {
	var cs []string
	for c := range hits {
		cs = append(cs, c)
	}
	sort.Strings(cs)
	return strings.Join(cs, ", ")
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	err := run(ctx, os.Args[1:], os.Stdin, os.Stdout, os.Stderr)
	stop()
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
