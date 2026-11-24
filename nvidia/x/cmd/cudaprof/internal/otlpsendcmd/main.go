package otlpsendcmd

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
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

	"github.com/tmc/lib/nvidia/x/host/otlp"
	"github.com/tmc/lib/nvidia/x/host/sys"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

const (
	defaultTracesEndpoint = "https://api.honeycomb.io/v1/traces"
	contentTypeProtobuf   = "application/x-protobuf"
	defaultMaxSpans       = 2000
	defaultMaxBytes       = 2 * 1024 * 1024 // 2 MiB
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

type sendPlan struct {
	Mode                  string         `json:"mode"`
	Endpoint              string         `json:"endpoint,omitempty"`
	ServiceName           string         `json:"service_name"`
	Environment           string         `json:"environment,omitempty"`
	TraceIDs              []string       `json:"trace_ids,omitempty"`
	TotalSpans            int            `json:"total_spans"`
	SpansByKind           map[string]int `json:"spans_by_kind,omitempty"`
	EstimatedPayloadBytes int            `json:"estimated_payload_bytes"`
	WallStart             string         `json:"wall_start,omitempty"`
	WallEnd               string         `json:"wall_end,omitempty"`
	WallStartNanos        uint64         `json:"wall_start_ns,omitempty"`
	WallEndNanos          uint64         `json:"wall_end_ns,omitempty"`
	MaxSpans              int            `json:"max_spans"`
	MaxBytes              int            `json:"max_bytes"`
	WithinBudget          bool           `json:"within_budget"`
	BudgetError           string         `json:"budget_error,omitempty"`
}

func newRandomTraceID() (string, error) {
	var b [16]byte
	for range 4 {
		if _, err := rand.Read(b[:]); err != nil {
			return "", err
		}
		var zero [16]byte
		if b != zero {
			return hex.EncodeToString(b[:]), nil
		}
	}
	b[15] = 1
	return hex.EncodeToString(b[:]), nil
}

func rebaseSpansToNow(spans []cudaprof.Span) {
	if len(spans) == 0 {
		return
	}
	var maxEnd uint64
	for _, sp := range spans {
		maxEnd = max(maxEnd, sp.End)
	}
	now := uint64(time.Now().UnixNano())
	if maxEnd == 0 || now <= maxEnd {
		return
	}
	shiftSpans(spans, now-maxEnd)
}

func rebaseMonotonicSpansToNow(spans []cudaprof.Span) {
	if len(spans) == 0 {
		return
	}
	var maxEnd uint64
	for _, sp := range spans {
		maxEnd = max(maxEnd, sp.End)
	}
	if maxEnd == 0 || maxEnd >= uint64(minWallClockNanos) {
		return
	}
	now := uint64(time.Now().UnixNano())
	if now <= maxEnd {
		return
	}
	shiftSpans(spans, now-maxEnd)
}

func shiftSpans(spans []cudaprof.Span, delta uint64) {
	if delta == 0 {
		return
	}
	for i := range spans {
		spans[i].Start += delta
		spans[i].End += delta
		for j := range spans[i].Events {
			spans[i].Events[j].Time += delta
		}
	}
}

func remapSpanTraceIDs(spans []cudaprof.Span, traceSalt string, deterministic bool, mapping map[string]string) error {
	if deterministic || len(spans) == 0 {
		return nil
	}
	for i := range spans {
		orig := spans[i].TraceID
		mapped, ok := mapping[orig]
		if !ok {
			if traceSalt != "" {
				mapped = cudaprof.DeterministicTraceID("otlpsend", orig, traceSalt)
			} else {
				var err error
				mapped, err = newRandomTraceID()
				if err != nil {
					return fmt.Errorf("otlpsend: mint trace id: %w", err)
				}
			}
			mapping[orig] = mapped
		}
		spans[i].TraceID = mapped
	}
	return nil
}

func estimatePayloadBytes(spans []cudaprof.Span, encOpts *cudaprof.EncodeOptions, batchSize int) (int, error) {
	if len(spans) == 0 {
		return 0, nil
	}
	step := batchSize
	if step <= 0 {
		step = len(spans)
	}
	total := 0
	for start := 0; start < len(spans); start += step {
		end := min(start+step, len(spans))
		payload, err := cudaprof.MarshalTraces(spans[start:end], encOpts)
		if err != nil {
			return 0, err
		}
		total += len(payload)
	}
	return total, nil
}

func checkSendBudget(spanCount, payloadBytes, maxSpans, maxBytes int, force bool) error {
	if force {
		return nil
	}
	overSpans := maxSpans > 0 && spanCount > maxSpans
	overBytes := maxBytes > 0 && payloadBytes > maxBytes
	if !overSpans && !overBytes {
		return nil
	}
	return fmt.Errorf(
		"otlpsend: refusing to send %d spans (%d bytes): exceeds safety budget (max-spans=%d, max-bytes=%d); use -detail summary to reduce span count or pass -force to override",
		spanCount, payloadBytes, maxSpans, maxBytes,
	)
}

func buildSendPlan(mode, endpoint, service, envName string, spans []cudaprof.Span, payloadBytes, maxSpans, maxBytes int) sendPlan {
	p := sendPlan{
		Mode:                  mode,
		Endpoint:              endpoint,
		ServiceName:           service,
		Environment:           envName,
		TotalSpans:            len(spans),
		SpansByKind:           make(map[string]int),
		EstimatedPayloadBytes: payloadBytes,
		MaxSpans:              maxSpans,
		MaxBytes:              maxBytes,
		WithinBudget:          true,
	}
	traces := make(map[string]struct{})
	var minStart, maxEnd uint64
	haveBounds := false
	for _, sp := range spans {
		if sp.TraceID != "" {
			traces[sp.TraceID] = struct{}{}
		}
		kind := "unknown"
		if k, ok := sp.Attrs["span_kind"].(string); ok && k != "" {
			kind = k
		}
		p.SpansByKind[kind]++
		if !haveBounds {
			minStart, maxEnd = sp.Start, sp.End
			haveBounds = true
		} else {
			minStart = min(minStart, sp.Start)
			maxEnd = max(maxEnd, sp.End)
		}
	}
	for tid := range traces {
		p.TraceIDs = append(p.TraceIDs, tid)
	}
	sort.Strings(p.TraceIDs)
	if haveBounds {
		p.WallStartNanos = minStart
		p.WallEndNanos = maxEnd
		if minStart >= uint64(minWallClockNanos) {
			p.WallStart = time.Unix(0, int64(minStart)).UTC().Format(time.RFC3339Nano)
		}
		if maxEnd >= uint64(minWallClockNanos) {
			p.WallEnd = time.Unix(0, int64(maxEnd)).UTC().Format(time.RFC3339Nano)
		}
	}
	if err := checkSendBudget(len(spans), payloadBytes, maxSpans, maxBytes, false); err != nil {
		p.WithinBudget = false
		p.BudgetError = err.Error()
	}
	return p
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

// postOTLPBatch posts an encoded OTLP request with the Honeycomb
// headers.
func postOTLPBatch(
	ctx context.Context,
	client *http.Client,
	endpoint string,
	apiKey string,
	dataset string,
	payload []byte,
) (statusCode int, rejected int, rejectMsg string, err error) {
	h := http.Header{}
	h.Set("x-honeycomb-team", apiKey)
	if ds := strings.TrimSpace(dataset); ds != "" {
		h.Set("x-honeycomb-dataset", ds)
	}
	res, err := otlp.Post(ctx, client, endpoint, h, payload)
	if err != nil {
		err = fmt.Errorf("otlpsend: %w", err)
	}
	return res.Status, int(res.Rejected), res.Message, err
}

func run(ctx context.Context, args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("otlpsend", flag.ContinueOnError)
	fs.SetOutput(stderr)

	var (
		inPath             = fs.String("in", "", "input file path (default stdin)")
		format             = fs.String("format", "jsonl", "input format: jsonl or proto")
		endpoint           = fs.String("endpoint", "", "OTLP HTTP/protobuf traces endpoint")
		service            = fs.String("service", "lib-inference-compare", "OTel service.name resource attribute (Honeycomb dataset)")
		scope              = fs.String("scope", "github.com/tmc/lib/nvidia/x/cudaotlp", "OTel instrumentation scope name")
		envName            = fs.String("env", "lib-nvidia", "deployment.environment resource attribute")
		dataset            = fs.String("dataset", "", "optional x-honeycomb-dataset header")
		keyFile            = fs.String("key-file", "", "ingestion key file fallback when HONEYCOMB_API_KEY is unset")
		rebase             = fs.Bool("rebase", true, "rebase CLOCK_MONOTONIC timestamps (< year 2020) to wall clock by default")
		monotonic          = fs.Bool("monotonic", false, "keep raw CLOCK_MONOTONIC timestamps without wall-clock rebasing (same as -rebase=false)")
		rebaseNow          = fs.Bool("rebase-now", false, "shift span timestamps so the trace ends at current wall clock (with -stream, the shift is fixed by the first batch)")
		traceSalt          = fs.String("trace-salt", "", "salt for deterministic trace ID derivation (overrides fresh random trace ID per send)")
		deterministicTrace = fs.Bool("deterministic-trace-id", false, "keep deterministic/original trace IDs instead of minting a fresh random trace ID per send")
		planOnly           = fs.Bool("plan", false, "dry-run: print span counts by kind, estimated payload bytes, wall-clock bounds, and trace ID without sending")
		maxSpans           = fs.Int("max-spans", defaultMaxSpans, "maximum spans allowed to send without -force (0 disables)")
		maxBytes           = fs.Int("max-bytes", defaultMaxBytes, "maximum encoded OTLP payload bytes allowed to send without -force (0 disables)")
		forceSend          = fs.Bool("force", false, "bypass -max-spans and -max-bytes safety budget")
		batchSize          = fs.Int("batch-size", 1000, "maximum spans per OTLP HTTP POST batch")
		timeout            = fs.Duration("timeout", 30*time.Second, "per-batch HTTP timeout")
		streamIn           = fs.Bool("stream", false, "read jsonl line by line and post each batch as soon as it is full or -flush-interval passes, without waiting for EOF")
		follow             = fs.Bool("follow", false, "with -in, keep reading at EOF (reopen a FIFO, poll a regular file) until interrupted; implies -stream")
		interval           = fs.Duration("flush-interval", 500*time.Millisecond, "with -stream, post pending spans at least this often")
		noRedact           = fs.Bool("no-redact", false, "send spans as read, without replacing host names, addresses and other identifiers")
		redactKey          = fs.String("redact-key", "", "file holding the key for redaction tokens, created if missing (default a new key per run)")
		denyFile           = fs.String("deny", "", "file of terms, one per line, that refuse a span that holds one")
		stepsMode          = fs.Bool("steps", false, "analyze multi-rank decode steps from .pprof capture(s) and emit OTLP spans")
		detailMode         = fs.String("detail", "summary", "with -steps, span detail level: summary (high-level waterfall) or steps (per-step spans)")
		outlierTop         = fs.Int("outlier-top", 10, "with -steps -detail summary, maximum outlier.step.<N> spans to emit")
		loopRange          = fs.String("loop-range", "", "with -steps -detail summary, looped layer range START:END:PASSES (for example 5:15:3)")
		align              = fs.String("align", "collective", "with -steps, cross-rank alignment: collective or clock")
		rankPattern        = fs.String("rank-pattern", "", "with -steps on a multi-process capture, regexp extracting each rank name from its process command line")
		windowSpec         = fs.String("window", "", "with -steps, filter steps to `START:END` or named window and record it as the window span attribute")
		windowFile         = fs.String("window-file", "", "with -steps -window, file of supplied windows")
		autoWarmup         = fs.Bool("auto-warmup", false, "with -steps, automatically detect and exclude warm-up replays")
		journalBytes       = fs.Int64("journal-bytes", 0, "with -steps, maximum decompressed bytes per journal (0 uses default or recorded bounds; negative is unlimited)")
		maxRecords         = fs.Int64("max-records", 0, "with -steps, maximum journal records per journal (0 uses default or recorded bounds; negative is unlimited)")
		outPath            = fs.String("out", "", "with -steps, write generated spans as JSONL to `file` (skips HTTP POST when -endpoint is unset)")
	)
	if err := fs.Parse(args); err != nil {
		return err
	}
	doRebase := *rebase && !*monotonic

	if *stepsMode {
		if *streamIn || *follow {
			return errors.New("otlpsend: -steps cannot be combined with -stream or -follow")
		}
		var capPaths []string
		if *inPath != "" {
			capPaths = append(capPaths, *inPath)
		}
		capPaths = append(capPaths, fs.Args()...)
		spans, runIdentity, err := buildMultiRankStepSpans(capPaths, stepsModeOptions{
			detail:             *detailMode,
			outlierTop:         *outlierTop,
			loopRange:          *loopRange,
			align:              *align,
			rankPattern:        *rankPattern,
			windowSpec:         *windowSpec,
			windowFile:         *windowFile,
			autoWarmup:         *autoWarmup,
			journalBytes:       *journalBytes,
			maxRecords:         *maxRecords,
			outPath:            *outPath,
			traceSalt:          *traceSalt,
			deterministicTrace: *deterministicTrace,
			rebase:             doRebase,
			rebaseNow:          *rebaseNow,
		})
		if err != nil {
			return err
		}
		resAttrs := map[string]any{}
		if *envName != "" {
			resAttrs["deployment.environment"] = *envName
		}
		applyRunIdentityResourceAttrs(resAttrs, runIdentity)
		encOpts := &cudaprof.EncodeOptions{
			ServiceName:   *service,
			ScopeName:     *scope,
			ResourceAttrs: resAttrs,
		}
		targetEndpoint := strings.TrimSpace(*endpoint)
		if targetEndpoint == "" {
			targetEndpoint = strings.TrimSpace(os.Getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"))
		}
		if *planOnly {
			estBytes, err := estimatePayloadBytes(spans, encOpts, *batchSize)
			if err != nil {
				return fmt.Errorf("otlpsend: estimate payload bytes: %w", err)
			}
			plan := buildSendPlan(strings.ToLower(strings.TrimSpace(*detailMode)), targetEndpoint, *service, *envName, spans, estBytes, *maxSpans, *maxBytes)
			return json.NewEncoder(stdout).Encode(plan)
		}
		if *outPath != "" {
			if err := writeSpansJSONLFile(*outPath, spans); err != nil {
				return err
			}
			if targetEndpoint == "" {
				summary := sendSummary{
					Endpoint:      *outPath,
					ServiceName:   *service,
					Environment:   *envName,
					SpansSent:     len(spans),
					SpansAccepted: len(spans),
				}
				traces := make(map[string]struct{})
				for _, sp := range spans {
					if sp.TraceID != "" {
						traces[sp.TraceID] = struct{}{}
					}
					if k := sp.Attrs["span_kind"]; k == cudaprof.SpanKindStep || k == cudaprof.SpanKindPrefill {
						summary.Steps++
					}
				}
				for tid := range traces {
					summary.TraceIDs = append(summary.TraceIDs, tid)
				}
				sort.Strings(summary.TraceIDs)
				return json.NewEncoder(stdout).Encode(summary)
			}
		}

		estBytes, err := estimatePayloadBytes(spans, encOpts, *batchSize)
		if err != nil {
			return fmt.Errorf("otlpsend: estimate payload bytes: %w", err)
		}
		if err := checkSendBudget(len(spans), estBytes, *maxSpans, *maxBytes, *forceSend); err != nil {
			return err
		}

		if targetEndpoint == "" {
			targetEndpoint = defaultTracesEndpoint
		}
		apiKey, err := resolveAPIKey(*keyFile)
		if err != nil {
			return err
		}
		var red *sys.Redactor
		if !*noRedact {
			key, err := sys.LoadKey(*redactKey)
			if err != nil {
				return fmt.Errorf("otlpsend: %w", err)
			}
			var deny []string
			if *denyFile != "" {
				if deny, err = sys.ReadDenyFile(*denyFile); err != nil {
					return fmt.Errorf("otlpsend: %w", err)
				}
			}
			if apiKey != "" {
				deny = append(deny, apiKey)
			}
			red = sys.NewRedactor(key, sys.HostValues(), deny)
		}
		summary := sendSummary{
			Endpoint:    targetEndpoint,
			ServiceName: *service,
			Environment: *envName,
		}
		s := &sender{
			client:   &http.Client{Timeout: *timeout},
			endpoint: targetEndpoint,
			apiKey:   apiKey,
			dataset:  *dataset,
			timeout:  *timeout,
			encOpts:  encOpts,
			// Rebasing and trace ID minting already ran above in buildMultiRankStepSpans.
			red: red,
			sum: &summary,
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
		if red != nil {
			summary.Redacted = red.Replaced()
		}
		summary.SpansAccepted = max(0, summary.SpansSent-summary.SpansRejected)
		for tid := range s.traces {
			summary.TraceIDs = append(summary.TraceIDs, tid)
		}
		sort.Strings(summary.TraceIDs)
		if err := json.NewEncoder(stdout).Encode(summary); err != nil {
			return err
		}
		if summary.SpansRejected > 0 {
			return fmt.Errorf("otlpsend: %d spans rejected: %s", summary.SpansRejected, summary.RejectionError)
		}
		return nil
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
	if *planOnly && *streamIn {
		return errors.New("otlpsend: -plan cannot be combined with -stream or -follow")
	}

	targetEndpoint := strings.TrimSpace(*endpoint)
	if targetEndpoint == "" {
		targetEndpoint = strings.TrimSpace(os.Getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"))
	}
	if targetEndpoint == "" {
		targetEndpoint = defaultTracesEndpoint
	}

	var apiKey string
	if !*planOnly {
		var err error
		apiKey, err = resolveAPIKey(*keyFile)
		if err != nil {
			return err
		}
	}

	var red *sys.Redactor
	if !*noRedact && !*planOnly {
		key, err := sys.LoadKey(*redactKey)
		if err != nil {
			return fmt.Errorf("otlpsend: %w", err)
		}
		var deny []string
		if *denyFile != "" {
			if deny, err = sys.ReadDenyFile(*denyFile); err != nil {
				return fmt.Errorf("otlpsend: %w", err)
			}
		}
		if apiKey != "" {
			deny = append(deny, apiKey)
		}
		red = sys.NewRedactor(key, sys.HostValues(), deny)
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
	encOpts := &cudaprof.EncodeOptions{
		ServiceName:   *service,
		ScopeName:     *scope,
		ResourceAttrs: resAttrs,
	}
	s := &sender{
		client:             &http.Client{Timeout: *timeout},
		endpoint:           targetEndpoint,
		apiKey:             apiKey,
		dataset:            *dataset,
		timeout:            *timeout,
		encOpts:            encOpts,
		rebaseMonotonic:    doRebase,
		rebaseNow:          *rebaseNow,
		traceSalt:          *traceSalt,
		deterministicTrace: *deterministicTrace,
		traceMap:           make(map[string]string),
		red:                red,
		sum:                &summary,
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
		if *planOnly {
			plan := sendPlan{
				Mode:                  "proto",
				Endpoint:              targetEndpoint,
				ServiceName:           *service,
				Environment:           *envName,
				EstimatedPayloadBytes: len(payload),
				MaxSpans:              *maxSpans,
				MaxBytes:              *maxBytes,
				WithinBudget:          true,
			}
			if err := checkSendBudget(0, len(payload), *maxSpans, *maxBytes, false); err != nil {
				plan.WithinBudget = false
				plan.BudgetError = err.Error()
			}
			return json.NewEncoder(stdout).Encode(plan)
		}
		if err := checkSendBudget(0, len(payload), *maxSpans, *maxBytes, *forceSend); err != nil {
			return err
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
		spans, err := cudaprof.ReadSpansJSONL(r)
		if err != nil {
			return fmt.Errorf("otlpsend: read jsonl: %w", err)
		}
		if err := remapSpanTraceIDs(spans, *traceSalt, *deterministicTrace, s.traceMap); err != nil {
			return err
		}
		if *rebaseNow {
			rebaseSpansToNow(spans)
		} else if doRebase {
			rebaseMonotonicSpansToNow(spans)
		}
		// Already rebased and remapped above for non-stream JSONL.
		s.rebaseMonotonic = false
		s.rebaseNow = false
		s.deterministicTrace = true

		estBytes, err := estimatePayloadBytes(spans, encOpts, *batchSize)
		if err != nil {
			return fmt.Errorf("otlpsend: estimate payload bytes: %w", err)
		}
		if *planOnly {
			plan := buildSendPlan("jsonl", targetEndpoint, *service, *envName, spans, estBytes, *maxSpans, *maxBytes)
			return json.NewEncoder(stdout).Encode(plan)
		}
		if err := checkSendBudget(len(spans), estBytes, *maxSpans, *maxBytes, *forceSend); err != nil {
			return err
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
	client             *http.Client
	endpoint           string
	apiKey             string
	dataset            string
	timeout            time.Duration
	encOpts            *cudaprof.EncodeOptions
	rebaseMonotonic    bool
	rebaseNow          bool
	traceSalt          string
	deterministicTrace bool
	traceMap           map[string]string
	red                *sys.Redactor // nil sends spans as read
	rebased            bool
	delta              uint64
	sum                *sendSummary
	traces             map[string]struct{}
}

// send posts spans as one OTLP request. With rebaseNow or rebaseMonotonic, the
// first call fixes the time shift that later calls reuse, so a stream keeps its
// relative timing.
func (s *sender) send(ctx context.Context, spans []cudaprof.Span) error {
	if len(spans) == 0 {
		return nil
	}
	if err := s.redact(spans); err != nil {
		return err
	}
	if !s.deterministicTrace && s.traceMap != nil {
		if err := remapSpanTraceIDs(spans, s.traceSalt, false, s.traceMap); err != nil {
			return err
		}
	}
	if (s.rebaseNow || s.rebaseMonotonic) && !s.rebased {
		s.rebased = true
		var maxEnd uint64
		for _, sp := range spans {
			maxEnd = max(maxEnd, sp.End)
		}
		if s.rebaseNow || (s.rebaseMonotonic && maxEnd > 0 && maxEnd < uint64(minWallClockNanos)) {
			if now := uint64(time.Now().UnixNano()); maxEnd > 0 && now > maxEnd {
				s.delta = now - maxEnd
			}
		}
	}
	if s.delta != 0 {
		shiftSpans(spans, s.delta)
	}
	if s.traces == nil {
		s.traces = make(map[string]struct{})
	}
	for _, sp := range spans {
		if sp.TraceID != "" {
			s.traces[sp.TraceID] = struct{}{}
		}
		if k := sp.Attrs["span_kind"]; k == cudaprof.SpanKindStep || k == cudaprof.SpanKindPrefill {
			s.sum.Steps++
		}
	}
	payload, err := cudaprof.MarshalTraces(spans, s.encOpts)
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
func (s *sender) redact(spans []cudaprof.Span) error {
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
		var sp cudaprof.Span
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

func Run(args []string) int {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	err := run(ctx, args, os.Stdin, os.Stdout, os.Stderr)
	stop()
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}
