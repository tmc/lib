package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestOverviewTimelineEmptyAndRefused(t *testing.T) {
	records := timeline.Records{}
	report := cudaprof.AnalyzeOverview(records, "driver", nil)
	tl := buildOverviewTimeline(records, report, nil)
	if !tl.Empty {
		t.Fatalf("expected empty timeline, got %+v", tl)
	}
	if len(tl.Scopes) != 0 || len(tl.Streams) != 0 || len(tl.Gaps) != 0 {
		t.Fatalf("unexpected data in empty timeline: %+v", tl)
	}

	res := overviewResult{
		Capture:      "refused.pprof",
		Completeness: "partial",
		Overview:     report,
		Raw:          overviewRaw(records, report),
		timeline:     &tl,
	}
	var buf bytes.Buffer
	if err := writeOverviewHTML(&buf, res); err != nil {
		t.Fatal(err)
	}
	html := buf.String()
	if !strings.Contains(html, "No timeline intervals recorded (empty or refused capture).") {
		t.Fatalf("missing empty/refused notice in HTML")
	}
	if strings.Contains(html, `id="tl-canvas"`) {
		t.Fatalf("empty/refused capture must not render interactive canvas")
	}
}

func TestOverviewTimelineScopesKernelsAndIdleGap(t *testing.T) {
	const base = int64(1_700_000_000_000_000_000) // > JS MAX_SAFE_INTEGER to verify relative offset
	const ms = int64(1_000_000)

	records := timeline.Records{
		Ranges: []timeline.Range{
			{Journal: "j0", Name: "nvtx:batch", Process: 10, Thread: 1, Start: base, End: base + 5000*ms},
			{Journal: "j0", Name: "nvtx:token", Process: 10, Thread: 1, Start: base + 10*ms, End: base + 100*ms},
			{Journal: "j0", Name: "nvtx:token", Process: 10, Thread: 1, Start: base + 4900*ms, End: base + 4990*ms},
		},
		Calls: []timeline.Call{
			{Journal: "j0", Domain: "driver", Process: 10, Thread: 1, Correlation: 1, Start: base + 12*ms, End: base + 13*ms},
			{Journal: "j0", Domain: "driver", Process: 10, Thread: 1, Correlation: 2, Start: base + 4905*ms, End: base + 4906*ms},
		},
		Activities: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "cutlass_gemm_f16", Correlation: 1, Start: base + 20*ms, End: base + 80*ms},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "flash_attention_fwd", Correlation: 1, Start: base + 80*ms, End: base + 100*ms},
			// 4.8 second GPU idle canyon between 100ms and 4900ms
			{Journal: "j0", Device: 0, Stream: 8, Subtype: "kernel", Name: "rmsnorm_f16", Correlation: 2, Start: base + 4900*ms, End: base + 4980*ms},
		},
	}
	report := cudaprof.AnalyzeOverview(records, "driver", nil)
	links := timeline.Correlations(records, "driver")
	tl := buildOverviewTimeline(records, report, links)

	if tl.Empty {
		t.Fatal("expected non-empty timeline")
	}
	if tl.OriginNanos != base {
		t.Fatalf("origin = %d, want %d", tl.OriginNanos, base)
	}
	if tl.SpanNanos != 5000*ms {
		t.Fatalf("span = %d, want %d", tl.SpanNanos, 5000*ms)
	}
	if tl.MaxDepth != 2 {
		t.Fatalf("max_depth = %d, want 2 (batch depth 0, token depth 1)", tl.MaxDepth)
	}
	if len(tl.Scopes) != 3 {
		t.Fatalf("scopes = %d, want 3", len(tl.Scopes))
	}
	if tl.Scopes[0].Kind != "batch" || tl.Scopes[0].Depth != 0 {
		t.Fatalf("scope[0] = %+v, want batch at depth 0", tl.Scopes[0])
	}
	if tl.Scopes[1].Kind != "token" || tl.Scopes[1].Depth != 1 || tl.Scopes[1].Parent != "nvtx:batch" {
		t.Fatalf("scope[1] = %+v, want token at depth 1 with parent nvtx:batch", tl.Scopes[1])
	}

	if len(tl.Streams) != 2 {
		t.Fatalf("streams = %d, want 2", len(tl.Streams))
	}
	if tl.Streams[0].Kernels[0].Family != "gemm" || tl.Streams[0].Kernels[1].Family != "attn" {
		t.Fatalf("unexpected stream 0 families: %+v", tl.Streams[0].Kernels)
	}
	if tl.Streams[1].Kernels[0].Family != "norm" {
		t.Fatalf("unexpected stream 1 family: %+v", tl.Streams[1].Kernels)
	}

	// Verify 4.8s GPU idle canyon detection.
	if len(tl.Gaps) != 1 {
		t.Fatalf("gaps = %d, want 1 (%+v)", len(tl.Gaps), tl.Gaps)
	}
	if tl.Gaps[0].Nanos != 4800*ms {
		t.Fatalf("gap duration = %d ns, want %d ns", tl.Gaps[0].Nanos, 4800*ms)
	}
	if !strings.Contains(tl.Gaps[0].Label, "4.80 s") {
		t.Fatalf("gap label = %q, want 4.80 s", tl.Gaps[0].Label)
	}
	if tl.Summary.BatchCount != 1 || tl.Summary.TokenCount != 2 || tl.Summary.KernelCount != 3 {
		t.Fatalf("summary counts = %+v", tl.Summary)
	}
	if !tl.Summary.HasGPUUtilization || tl.Summary.GPUActiveNanos != 160*ms {
		t.Fatalf("summary GPU utilization = %+v", tl.Summary)
	}

	// Verify HTML rendering, JSON validity, and determinism.
	res := overviewResult{
		Capture:      "stall.pprof",
		Completeness: "passed",
		Overview:     report,
		Submission:   links,
		Raw:          overviewRaw(records, report),
		timeline:     &tl,
	}
	var out1, out2 bytes.Buffer
	if err := writeOverviewHTML(&out1, res); err != nil {
		t.Fatal(err)
	}
	if err := writeOverviewHTML(&out2, res); err != nil {
		t.Fatal(err)
	}
	if out1.String() != out2.String() {
		t.Fatal("HTML output is not deterministic")
	}
	html := out1.String()
	for _, want := range []string{
		`id="tl-canvas"`,
		`aria-label="Timeline. Plus and minus zoom, arrows pan, Home resets."`,
		`id="tl-reset"`,
		`id="tl-largest-gap"`,
		`id="tl-token-select"`,
		"4.80 s",
		"NVTX batch",
		"GEMM / MatMul",
	} {
		if !strings.Contains(html, want) {
			t.Errorf("HTML missing %q", want)
		}
	}

	// Extract and validate embedded JSON payload.
	jsPayload, err := marshalTimelineJSON(tl)
	if err != nil {
		t.Fatal(err)
	}
	var roundtrip overviewTimeline
	if err := json.Unmarshal([]byte(jsPayload), &roundtrip); err != nil {
		t.Fatalf("embedded JSON invalid: %v", err)
	}
	if roundtrip.SpanNanos != tl.SpanNanos || len(roundtrip.Gaps) != 1 {
		t.Fatalf("roundtrip mismatch: %+v", roundtrip)
	}
}

func TestOverviewTimelineHTMLEscaping(t *testing.T) {
	malicious := `</script><script>alert("xss")</script><img src=x onerror=alert(1)>`
	records := timeline.Records{
		Ranges: []timeline.Range{
			{Journal: "j0", Name: "nvtx:token " + malicious, Process: 1, Thread: 2, Start: 100, End: 500},
		},
		Activities: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 1, Subtype: "kernel", Name: malicious, Start: 200, End: 400},
		},
	}
	report := cudaprof.AnalyzeOverview(records, "driver", nil)
	tl := buildOverviewTimeline(records, report, nil)
	res := overviewResult{
		Capture:      malicious,
		Completeness: "passed",
		Overview:     report,
		Raw:          overviewRaw(records, report),
		timeline:     &tl,
	}
	var buf bytes.Buffer
	if err := writeOverviewHTML(&buf, res); err != nil {
		t.Fatal(err)
	}
	html := buf.String()

	// Ensure no bare <script> or unescaped malicious tags appear anywhere.
	if strings.Contains(html, "<script>") {
		t.Fatal("found bare <script> tag in HTML output")
	}
	if strings.Contains(html, `<img src=x`) {
		t.Fatal("found unescaped <img> tag in HTML output")
	}
	if strings.Contains(html, `alert("xss")`) && !strings.Contains(html, `\u003c/script\u003e`) {
		t.Fatal("expected JSON-escaped </script> sequence")
	}
	// Verify only our single closing </script> exists in the document.
	if count := strings.Count(html, "</script>"); count != 1 {
		t.Fatalf("expected exactly 1 </script> tag, got %d", count)
	}
}

func TestOverviewTimelineBoundedDownsampling(t *testing.T) {
	const n = timelineMaxKernels + 3000
	acts := make([]timeline.Activity, n)
	for i := 0; i < n; i++ {
		start := int64(i * 1000) // 1 µs apart
		acts[i] = timeline.Activity{
			Journal: "j0",
			Device:  0,
			Stream:  0,
			Subtype: "kernel",
			Name:    fmt.Sprintf("gemm_micro_%d", i),
			Start:   start,
			End:     start + 500,
		}
	}
	records := timeline.Records{Activities: acts}
	report := cudaprof.AnalyzeOverview(records, "driver", nil)
	tl := buildOverviewTimeline(records, report, nil)

	if !tl.Downsampled {
		t.Fatal("expected downsampled=true for huge trace")
	}
	if tl.Summary.KernelCount != n {
		t.Fatalf("kernel count = %d, want %d", tl.Summary.KernelCount, n)
	}
	if tl.Summary.RenderedKernels > timelineMaxKernels {
		t.Fatalf("rendered kernels = %d exceeds cap %d", tl.Summary.RenderedKernels, timelineMaxKernels)
	}
	if len(tl.Streams) != 1 || len(tl.Streams[0].Kernels) == 0 {
		t.Fatalf("unexpected streams after downsampling: %d", len(tl.Streams))
	}

	// Verify HTML rendering stays bounded (hierarchy children + raw rows capped).
	res := overviewResult{
		Capture:      "huge.pprof",
		Completeness: "passed",
		Overview:     report,
		Raw:          overviewRaw(records, report),
		timeline:     &tl,
	}
	var buf bytes.Buffer
	if err := writeOverviewHTML(&buf, res); err != nil {
		t.Fatal(err)
	}
	if buf.Len() > 2*1024*1024 {
		t.Fatalf("HTML output size %d bytes exceeds 2 MiB budget", buf.Len())
	}
	html := buf.String()
	if !strings.Contains(html, "omitted from HTML") {
		t.Fatalf("expected omission notice in capped HTML")
	}
}

func TestOverviewTimelineTokenLabelsDisambiguated(t *testing.T) {
	const ms = int64(1_000_000)
	records := timeline.Records{
		Ranges: []timeline.Range{
			{Journal: "j0", Name: "token", Process: 1, Thread: 1, Start: 100 * ms, End: 200 * ms},
			{Journal: "j0", Name: "token", Process: 1, Thread: 1, Start: 500 * ms, End: 650 * ms},
		},
	}
	report := cudaprof.AnalyzeOverview(records, "driver", nil)
	tl := buildOverviewTimeline(records, report, nil)
	if len(tl.Tokens) != 2 {
		t.Fatalf("tokens = %d, want 2", len(tl.Tokens))
	}
	if tl.Tokens[0].Label == tl.Tokens[1].Label {
		t.Fatalf("token jump labels must be disambiguated, both got %q", tl.Tokens[0].Label)
	}
	if !strings.Contains(tl.Tokens[0].Label, "#1") || !strings.Contains(tl.Tokens[1].Label, "#2") {
		t.Fatalf("expected numbered token labels, got %q and %q", tl.Tokens[0].Label, tl.Tokens[1].Label)
	}
}

func TestTimelineActivityCounts(t *testing.T) {
	records := timeline.Records{Activities: []timeline.Activity{
		{Subtype: "kernel", Start: 1, End: 2},
		{Subtype: "memcpy", Start: 2, End: 3},
		{Subtype: "memset", Start: 3, End: 4},
		{Subtype: "kernel", Start: 4, End: 4},
	}}
	report := cudaprof.AnalyzeOverview(records, "driver", nil)
	tl := buildOverviewTimeline(records, report, nil)
	s := tl.Summary
	if s.Launches != 1 || s.Copies != 1 || s.OtherActivities != 1 || s.KernelCount != 3 {
		t.Fatalf("activity counts: %+v", s)
	}
	var buf bytes.Buffer
	if err := writeOverviewHTML(&buf, overviewResult{Overview: report, Raw: overviewRaw(records, report), timeline: &tl}); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"Device activities <strong>3</strong>", "Kernels <strong>1</strong>",
		"Copies <strong>1</strong>", "Other activities <strong>1</strong>",
		`href="#records"`, `id="record-filter"`, `id="hierarchy"`,
	} {
		if !strings.Contains(buf.String(), want) {
			t.Errorf("missing %q", want)
		}
	}
}
