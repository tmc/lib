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
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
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
	SpansSent      int      `json:"spans_sent"`
	SpansAccepted  int      `json:"spans_accepted"`
	SpansRejected  int      `json:"spans_rejected"`
	BytesSent      int      `json:"bytes_sent"`
	StatusCode     int      `json:"status_code"`
	RejectionError string   `json:"rejection_error,omitempty"`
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

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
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
		rebaseNow = fs.Bool("rebase-now", false, "shift span timestamps so the trace ends at current wall clock")
		batchSize = fs.Int("batch-size", 1000, "maximum spans per OTLP HTTP POST batch")
		timeout   = fs.Duration("timeout", 30*time.Second, "per-batch HTTP timeout")
	)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *inPath == "" && fs.NArg() == 1 {
		*inPath = fs.Arg(0)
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

	r := stdin
	if *inPath != "" && *inPath != "-" {
		f, err := os.Open(*inPath)
		if err != nil {
			return fmt.Errorf("otlpsend: open %s: %w", *inPath, err)
		}
		defer f.Close()
		r = f
	}

	client := &http.Client{Timeout: *timeout}
	summary := sendSummary{
		Endpoint:    targetEndpoint,
		ServiceName: *service,
		Environment: *envName,
	}

	switch strings.ToLower(strings.TrimSpace(*format)) {
	case "proto", "protobuf":
		payload, err := io.ReadAll(r)
		if err != nil {
			return fmt.Errorf("otlpsend: read protobuf input: %w", err)
		}
		if len(payload) == 0 {
			return errors.New("otlpsend: empty protobuf input")
		}
		ctx, cancel := context.WithTimeout(context.Background(), *timeout)
		code, rejected, rejectMsg, err := postOTLPBatch(ctx, client, targetEndpoint, apiKey, *dataset, payload)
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
		spans, err := cudaotlp.ReadSpansJSONL(r)
		if err != nil {
			return fmt.Errorf("otlpsend: read jsonl: %w", err)
		}
		if len(spans) == 0 {
			return errors.New("otlpsend: input contains 0 spans")
		}
		if *rebaseNow {
			var maxEnd uint64
			for _, sp := range spans {
				if sp.End > maxEnd {
					maxEnd = sp.End
				}
			}
			nowNs := uint64(time.Now().UnixNano())
			if maxEnd > 0 && nowNs > maxEnd {
				delta := nowNs - maxEnd
				for i := range spans {
					spans[i].Start += delta
					spans[i].End += delta
					for j := range spans[i].Events {
						spans[i].Events[j].Time += delta
					}
				}
			}
		}
		traceSet := make(map[string]struct{})
		for _, sp := range spans {
			if sp.TraceID != "" {
				traceSet[sp.TraceID] = struct{}{}
			}
		}
		for tid := range traceSet {
			summary.TraceIDs = append(summary.TraceIDs, tid)
		}
		sort.Strings(summary.TraceIDs)

		resAttrs := map[string]any{}
		if *envName != "" {
			resAttrs["deployment.environment"] = *envName
		}
		encOpts := &cudaotlp.EncodeOptions{
			ServiceName:   *service,
			ScopeName:     *scope,
			ResourceAttrs: resAttrs,
		}
		step := *batchSize
		if step <= 0 {
			step = len(spans)
		}
		for start := 0; start < len(spans); start += step {
			end := min(start+step, len(spans))
			chunk := spans[start:end]
			payload, err := cudaotlp.MarshalTraces(chunk, encOpts)
			if err != nil {
				return fmt.Errorf("otlpsend: marshal batch [%d:%d]: %w", start, end, err)
			}
			ctx, cancel := context.WithTimeout(context.Background(), *timeout)
			code, rejected, rejectMsg, err := postOTLPBatch(ctx, client, targetEndpoint, apiKey, *dataset, payload)
			cancel()
			summary.Batches++
			summary.SpansSent += len(chunk)
			summary.BytesSent += len(payload)
			summary.StatusCode = code
			summary.SpansRejected += rejected
			if rejectMsg != "" && summary.RejectionError == "" {
				summary.RejectionError = rejectMsg
			}
			if err != nil {
				return err
			}
		}
		summary.SpansAccepted = max(0, summary.SpansSent-int(summary.SpansRejected))
	default:
		return fmt.Errorf("otlpsend: unsupported -format %q (want jsonl or proto)", *format)
	}

	enc := json.NewEncoder(stdout)
	if err := enc.Encode(summary); err != nil {
		return err
	}
	if summary.SpansRejected > 0 {
		return fmt.Errorf("otlpsend: %d spans rejected: %s", summary.SpansRejected, summary.RejectionError)
	}
	return nil
}

func main() {
	if err := run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
