package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/tracedb"
)

const tracedbUsage = "usage: cudaprof tracedb load [-format sql|ndjson] [-out FILE] [-run-id ID] [-generation-id ID] [-service NAME] [-device NAME] <capture>"

func runTraceDBCommand(args []string, stdout io.Writer) error {
	if len(args) == 0 || isHelpFlag(args[0]) {
		_, err := fmt.Fprintln(stdout, tracedbUsage)
		return err
	}
	switch args[0] {
	case "load":
		return runTraceDBLoad(args[1:], stdout)
	default:
		return fmt.Errorf("cudaprof tracedb: unknown subcommand %q\n%s", args[0], tracedbUsage)
	}
}

func runTraceDBLoad(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("tracedb load", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	format := fs.String("format", "sql", "output format: sql or ndjson")
	outPath := fs.String("out", "", "write output to FILE instead of stdout")
	runID := fs.String("run-id", "", "run_id attached to exported spans")
	genID := fs.String("generation-id", "", "generation_id attached to exported spans")
	service := fs.String("service", "cudaprof", "ServiceName attached to otel_traces rows")
	device := fs.String("device", "", "device label for advise_findings rows")

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, tracedbUsage)
			return err
		}
		return fmt.Errorf("cudaprof tracedb load: %w", err)
	}
	if fs.NArg() != 1 {
		return errors.New(tracedbUsage)
	}
	switch *format {
	case "sql", "ndjson":
	default:
		return fmt.Errorf("cudaprof tracedb load: unsupported -format %q (want sql or ndjson)", *format)
	}

	capturePath := fs.Arg(0)
	cap, err := cudaprof.Open(capturePath)
	if err != nil {
		return fmt.Errorf("cudaprof tracedb load: %w", err)
	}

	digest := fileSHA256Hex(capturePath)
	traceID := digest
	if len(traceID) > 32 {
		traceID = traceID[:32]
	}
	if traceID == "" {
		sum := sha256.Sum256([]byte(filepath.Base(capturePath)))
		traceID = hex.EncodeToString(sum[:16])
	}

	devName := *device
	if devName == "" && cap.SystemInfo != nil {
		if cap.SystemInfo.SMArch != "" {
			devName = cap.SystemInfo.SMArch
		} else {
			devName = cap.SystemInfo.GPUName
		}
	}

	spans := captureToTraceSpans(cap, traceID, *service, *runID, *genID)
	findings := captureToAdviseFindings(cap, digest, devName)

	var dst io.Writer = stdout
	var outFile *os.File
	if *outPath != "" {
		outFile, err = os.Create(*outPath)
		if err != nil {
			return fmt.Errorf("cudaprof tracedb load: create %s: %w", *outPath, err)
		}
		defer outFile.Close()
		dst = outFile
	}

	switch *format {
	case "sql":
		if err := writeTraceDBSQL(dst, spans, findings); err != nil {
			return fmt.Errorf("cudaprof tracedb load: %w", err)
		}
	case "ndjson":
		if err := writeTraceDBNDJSON(dst, spans, findings); err != nil {
			return fmt.Errorf("cudaprof tracedb load: %w", err)
		}
	}
	if outFile != nil {
		if err := outFile.Close(); err != nil {
			return fmt.Errorf("cudaprof tracedb load: close %s: %w", *outPath, err)
		}
	}
	return nil
}

func fileSHA256Hex(path string) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil || fi.IsDir() {
		return ""
	}
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return ""
	}
	return hex.EncodeToString(h.Sum(nil))
}

func captureToTraceSpans(cap *cudaprof.Capture, traceID, service, runID, genID string) []tracedb.TraceSpan {
	events, _, err := timeline.JournalEvents(cap)
	if err == nil && len(events) > 0 {
		spans := make([]tracedb.TraceSpan, 0, len(events))
		for i, ev := range events {
			attrs := map[string]string{
				"cuda.subtype": ev.Subtype,
				"cuda.device":  strconv.FormatUint(uint64(ev.Device), 10),
				"cuda.stream":  strconv.FormatUint(uint64(ev.Stream), 10),
			}
			if ev.Correlation != 0 {
				attrs["cuda.correlation"] = strconv.FormatUint(uint64(ev.Correlation), 10)
			}
			if ev.GraphID != 0 {
				attrs["cuda.graph_id"] = strconv.FormatUint(uint64(ev.GraphID), 10)
			}
			if ev.Journal != "" {
				attrs["cuda.journal"] = ev.Journal
			}
			name := ev.Name
			if name == "" {
				name = ev.Subtype
			}
			spans = append(spans, tracedb.TraceSpan{
				Timestamp:      time.Unix(0, int64(ev.Start)).UTC(),
				TraceID:        traceID,
				SpanID:         fmt.Sprintf("%016x", i+1),
				SpanName:       name,
				SpanKind:       "INTERNAL",
				ServiceName:    service,
				ScopeName:      "cudaprof",
				SpanAttributes: attrs,
				DurationNs:     int64(ev.DurationNs),
				StatusCode:     "OK",
				RunID:          runID,
				GenerationID:   genID,
			})
		}
		return spans
	}

	// Fallback for pprof-only captures without an embedded journal.
	if cap == nil || cap.Profile == nil {
		return nil
	}
	baseTS := time.Unix(0, cap.Profile.TimeNanos).UTC()
	var spans []tracedb.TraceSpan
	for i, sample := range cap.Profile.Sample {
		name := "kernel"
		if len(sample.Location) > 0 && len(sample.Location[0].Line) > 0 && sample.Location[0].Line[0].Function != nil {
			name = sample.Location[0].Line[0].Function.Name
		}
		var dur int64
		if len(sample.Value) > 0 {
			dur = sample.Value[0]
		}
		spans = append(spans, tracedb.TraceSpan{
			Timestamp:    baseTS,
			TraceID:      traceID,
			SpanID:       fmt.Sprintf("%016x", i+1),
			SpanName:     name,
			SpanKind:     "INTERNAL",
			ServiceName:  service,
			ScopeName:    "cudaprof",
			DurationNs:   dur,
			StatusCode:   "OK",
			RunID:        runID,
			GenerationID: genID,
		})
	}
	return spans
}

func captureToAdviseFindings(cap *cudaprof.Capture, captureDigest, device string) []tracedb.AdviseFindingRow {
	if cap == nil {
		return nil
	}
	rep, err := advise.Analyze(cap)
	if err != nil || rep == nil || len(rep.Items) == 0 {
		return nil
	}
	now := time.Now().UTC()
	rows := make([]tracedb.AdviseFindingRow, 0, len(rep.Items))
	for _, item := range rep.Items {
		srcLoc := item.SourceLocation()
		fid := item.FindingID
		if fid == "" {
			fid = advise.FindingID(item.Rule, item.Location.Kernel, srcLoc, captureDigest)
		}
		evMap := map[string]any{
			"severity":          string(item.Severity),
			"evidence_level":    string(item.EvidenceLevel),
			"bound_class":       string(advise.InferBoundClass(item)),
			"finding":           item.Finding,
			"device_time_nanos": item.DeviceTimeNanos,
			"share_of_profile":  item.ShareOfProfile,
		}
		evBytes, _ := json.Marshal(evMap)
		ruleVer := item.RuleVersion
		if ruleVer == "" {
			ruleVer = "v1"
		}
		rows = append(rows, tracedb.AdviseFindingRow{
			FindingID:     fid,
			RuleID:        item.Rule,
			RuleVersion:   ruleVer,
			Device:        device,
			Kernel:        item.Location.Kernel,
			KernelClass:   strings.ToLower(string(item.Category)),
			SourceLoc:     srcLoc,
			CaptureDigest: captureDigest,
			Severity:      string(item.Severity),
			Summary:       item.Finding,
			MetricsJSON:   string(evBytes),
			SurfacedAt:    now,
		})
	}
	return rows
}

const tracedbSQLBatchSize = 500

func writeTraceDBSQL(w io.Writer, spans []tracedb.TraceSpan, findings []tracedb.AdviseFindingRow) error {
	spanCols := tracedb.TraceSpanColumns()
	for start := 0; start < len(spans); start += tracedbSQLBatchSize {
		end := start + tracedbSQLBatchSize
		if end > len(spans) {
			end = len(spans)
		}
		rows := make([][]any, 0, end-start)
		for _, s := range spans[start:end] {
			rows = append(rows, s.Values())
		}
		stmt, err := tracedb.BuildInsertSQL("otel_traces", spanCols, rows)
		if err != nil {
			return err
		}
		if _, err := fmt.Fprintf(w, "%s;\n", stmt); err != nil {
			return err
		}
	}

	findingCols := tracedb.AdviseFindingColumns()
	for start := 0; start < len(findings); start += tracedbSQLBatchSize {
		end := start + tracedbSQLBatchSize
		if end > len(findings) {
			end = len(findings)
		}
		rows := make([][]any, 0, end-start)
		for _, f := range findings[start:end] {
			rows = append(rows, f.Values())
		}
		stmt, err := tracedb.BuildInsertSQL("advise_findings", findingCols, rows)
		if err != nil {
			return err
		}
		if _, err := fmt.Fprintf(w, "%s;\n", stmt); err != nil {
			return err
		}
	}
	return nil
}

func writeTraceDBNDJSON(w io.Writer, spans []tracedb.TraceSpan, findings []tracedb.AdviseFindingRow) error {
	enc := json.NewEncoder(w)
	spanCols := tracedb.TraceSpanColumns()
	for _, s := range spans {
		vals := s.Values()
		rec := make(map[string]any, len(spanCols)+1)
		rec["table"] = "otel_traces"
		for i, col := range spanCols {
			if ts, ok := vals[i].(time.Time); ok {
				rec[col] = ts.UTC().Format("2006-01-02 15:04:05.999999999")
			} else {
				rec[col] = vals[i]
			}
		}
		if err := enc.Encode(rec); err != nil {
			return err
		}
	}
	findingCols := tracedb.AdviseFindingColumns()
	for _, f := range findings {
		vals := f.Values()
		rec := make(map[string]any, len(findingCols)+1)
		rec["table"] = "advise_findings"
		for i, col := range findingCols {
			if ts, ok := vals[i].(time.Time); ok {
				rec[col] = ts.UTC().Format("2006-01-02 15:04:05.999999999")
			} else {
				rec[col] = vals[i]
			}
		}
		if err := enc.Encode(rec); err != nil {
			return err
		}
	}
	return nil
}
