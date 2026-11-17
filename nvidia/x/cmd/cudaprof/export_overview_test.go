package main

import (
	"bytes"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestExportOverviewUnions(t *testing.T) {
	r := cudaprof.AnalyzeOverview(timeline.Records{Activities: []timeline.Activity{{Journal: "j", Name: "raw", Start: 10, End: 30, Subtype: "kernel"}, {Journal: "j", Name: "other", Start: 20, End: 40, Subtype: "kernel"}}}, "driver", nil)
	var b bytes.Buffer
	if err := writeOverviewTrace(&b, r, 10, 1<<48); err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{"GPU 0 activity union", "summed_kernel_ns", "raw_references", "unattributed"} {
		if !bytes.Contains(b.Bytes(), []byte(text)) {
			t.Fatalf("trace lacks %q", text)
		}
	}
	if bytes.Contains(b.Bytes(), []byte("observed delivered")) {
		t.Fatal("invented delivery")
	}
}

func TestExportSummaryFlags(t *testing.T) {
	opts, err := parseExportArgs([]string{"-summary", "capture.pprof"})
	if err != nil || !opts.summary {
		t.Fatalf("parse flags: %+v %v", opts, err)
	}
	if !strings.HasSuffix(opts.outPath, ".pftrace") {
		t.Fatal(opts.outPath)
	}
}

func TestExportObservedAndInferredEvents(t *testing.T) {
	delivered := int64(40)
	r := cudaprof.OverviewReport{Hierarchy: &cudaprof.OverviewNode{Kind: "capture", Label: "capture"}, Tokens: []cudaprof.Token{{Index: 2, Journal: "j", ID: "token2", Provenance: "observed", Delivery: &delivered, References: []cudaprof.Reference{{Journal: "j", Kind: "marker", Index: 3}}, Materialization: []cudaprof.Reference{{Journal: "j", Kind: "range", Index: 1}}, MaterializationRanges: []cudaprof.Interval{{Journal: "j", Start: 30, End: 35}}}}, Inferred: []cudaprof.Token{{Index: 0, Journal: "j", InferredBoundary: &cudaprof.Interval{Journal: "j", Start: 10, End: 20}}}}
	var b bytes.Buffer
	if err := writeOverviewTrace(&b, r, 10, 1<<48); err != nil {
		t.Fatal(err)
	}
	for _, v := range []string{"observed delivered", "host materialization scope", "inferred kernel interval", "not delivered/materialized", "marker", "token2"} {
		if !bytes.Contains(b.Bytes(), []byte(v)) {
			t.Fatalf("missing %q", v)
		}
	}
}

func TestExportOverviewReferencesOnce(t *testing.T) {
	const count = 500
	records := timeline.Records{}
	for i := 0; i < count; i++ {
		records.Activities = append(records.Activities, timeline.Activity{Journal: "j", Name: "spin", Subtype: "kernel", Start: int64(i*3 + 1), End: int64(i*3 + 2)})
	}
	r := cudaprof.AnalyzeOverview(records, "driver", nil)
	var b bytes.Buffer
	if err := writeOverviewTrace(&b, r, 1, 1<<48); err != nil {
		t.Fatal(err)
	}
	if got := bytes.Count(b.Bytes(), []byte("raw_references")); got != count+2 {
		t.Fatalf("reference annotations=%d want %d", got, count+2)
	}
	if b.Len() > count*3000 {
		t.Fatalf("summary repeats group evidence: %d bytes", b.Len())
	}
}
