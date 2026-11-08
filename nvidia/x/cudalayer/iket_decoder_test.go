package cudalayer

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func TestDecoderLayerIKET(t *testing.T) {
	cfg := ProjectionNormConfig{
		Dim:     16,
		Threads: 32,
		Epsilon: 1e-5,
	}
	const tokens = 3

	src, entry, err := InstrumentDecoderKernelSource(cfg)
	if err != nil {
		t.Fatalf("InstrumentDecoderKernelSource: %v", err)
	}
	if entry != "InstrumentedDecoderLayer" {
		t.Fatalf("entry = %q, want InstrumentedDecoderLayer", entry)
	}
	for _, want := range []string{
		`#include "cudaprofile.cuh"`,
		"cudaprofile_range_start",
		"cudaprofile_range_end",
		"cudaprofile_mark",
	} {
		if !strings.Contains(src, want) {
			t.Fatalf("instrumented source missing %q", want)
		}
	}

	dag, err := DecoderIKETDAG()
	if err != nil {
		t.Fatalf("DecoderIKETDAG: %v", err)
	}
	wantRegions := DecoderIKETRegions()
	wantSortedRegions := slices.Clone(wantRegions)
	slices.Sort(wantSortedRegions)
	if !slices.Equal(dag.Regions, wantSortedRegions) {
		t.Fatalf("dag.Regions = %v, want %v", dag.Regions, wantSortedRegions)
	}
	if len(dag.Edges) != 5 {
		t.Fatalf("len(dag.Edges) = %d, want 5", len(dag.Edges))
	}

	trace, out, err := TraceDecoderLayer(context.Background(), cfg, tokens)
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("TraceDecoderLayer: %v", err)
	}
	if len(out) != tokens*cfg.Dim {
		t.Fatalf("len(out) = %d, want %d", len(out), tokens*cfg.Dim)
	}
	for i, v := range out {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("out[%d] = %v, want finite activation", i, v)
		}
	}

	summaries, err := trace.SummarizeRegions()
	if err != nil {
		t.Fatalf("SummarizeRegions: %v", err)
	}
	byRegion := make(map[string]iket.RegionSummary, len(summaries))
	for _, s := range summaries {
		byRegion[s.Name] = s
	}
	for _, name := range wantRegions {
		s, ok := byRegion[name]
		if !ok {
			t.Fatalf("region %q missing from SummarizeRegions: %+v", name, summaries)
		}
		if s.Ranges != tokens {
			t.Fatalf("region %q Ranges = %d, want %d", name, s.Ranges, tokens)
		}
	}
	if done, ok := byRegion[MarkerTokenDone]; !ok || done.Markers != tokens {
		t.Fatalf("marker %q summary = %+v, want Markers=%d", MarkerTokenDone, done, tokens)
	}

	if len(trace.Launches) != 1 {
		t.Fatalf("len(trace.Launches) = %d, want 1", len(trace.Launches))
	}
	for i, r := range trace.Launches[0].Ranges {
		if r.PayloadType != iket.PayloadUI32 {
			t.Fatalf("range[%d] PayloadType = %d, want PayloadUI32 (%d)", i, r.PayloadType, iket.PayloadUI32)
		}
		wantTok := iket.Uint64Payload(uint64(i / len(wantRegions)))
		if r.PayloadVal != wantTok {
			t.Fatalf("range[%d] PayloadVal = %q, want %q", i, r.PayloadVal, wantTok)
		}
	}

	edgeSums, viols, err := dag.CheckTraceWithOptions(trace, iket.DAGCheckOptions{
		Scope:         iket.ScopeBlock,
		PairByPayload: true,
	})
	if err != nil {
		t.Fatalf("CheckTraceWithOptions: %v", err)
	}
	if len(viols) != 0 {
		t.Fatalf("CheckTraceWithOptions reported %d violations, want 0: %+v", len(viols), viols)
	}
	for i, es := range edgeSums {
		if es.Count != tokens || es.Violations != 0 {
			t.Fatalf("edgeSums[%d] (%s->%s) = %+v, want Count=%d Violations=0",
				i, es.Source, es.Target, es, tokens)
		}
	}

	// Mutation 1: drop the qkv range for token_id=0.
	// Positional pairing (PairByPayload: false) must report ViolationCountMismatch,
	// whereas payload pairing (PairByPayload: true) must pair token_id=1..tokens-1 with 0 violations.
	dropped := cloneIKETTrace(trace)
	qkvIdx := slices.Index(dropped.StringTable, RegionQKV)
	kept := make([]iket.Range, 0, len(dropped.Launches[0].Ranges)-1)
	droppedOne := false
	for _, r := range dropped.Launches[0].Ranges {
		if !droppedOne && r.RangeNameIdx == qkvIdx && r.PayloadVal == "0" {
			droppedOne = true
			continue
		}
		kept = append(kept, r)
	}
	if !droppedOne {
		t.Fatal("failed to locate qkv range for token_id=0")
	}
	dropped.Launches[0].Ranges = kept

	_, posViols, err := dag.CheckTraceWithOptions(dropped, iket.DAGCheckOptions{
		Scope:         iket.ScopeBlock,
		PairByPayload: false,
	})
	if err != nil {
		t.Fatalf("positional CheckTraceWithOptions: %v", err)
	}
	hasCountMismatch := false
	for _, v := range posViols {
		if v.Kind == iket.ViolationCountMismatch {
			hasCountMismatch = true
			break
		}
	}
	if !hasCountMismatch {
		t.Fatalf("positional pairing after dropping qkv(token_id=0) did not report ViolationCountMismatch: %+v", posViols)
	}

	paySums, payViols, err := dag.CheckTraceWithOptions(dropped, iket.DAGCheckOptions{
		Scope:         iket.ScopeBlock,
		PairByPayload: true,
	})
	if err != nil {
		t.Fatalf("payload CheckTraceWithOptions: %v", err)
	}
	if len(payViols) != 0 {
		t.Fatalf("payload pairing after dropping qkv(token_id=0) reported %d false violations, want 0: %+v", len(payViols), payViols)
	}
	for _, es := range paySums {
		wantCount := tokens
		if es.Source == RegionQKV || es.Target == RegionQKV {
			wantCount = tokens - 1
		}
		if es.Count != wantCount {
			t.Fatalf("payload pairing edge %s->%s Count = %d, want %d", es.Source, es.Target, es.Count, wantCount)
		}
	}

	// Mutation 2: invert attn and o_proj timestamps for token_id=1.
	inverted := cloneIKETTrace(trace)
	attnIdx := slices.Index(inverted.StringTable, RegionAttn)
	oProjIdx := slices.Index(inverted.StringTable, RegionOProj)
	var attnRange, oProjRange *iket.Range
	for i := range inverted.Launches[0].Ranges {
		r := &inverted.Launches[0].Ranges[i]
		if r.PayloadVal == "1" && r.RangeNameIdx == attnIdx {
			attnRange = r
		}
		if r.PayloadVal == "1" && r.RangeNameIdx == oProjIdx {
			oProjRange = r
		}
	}
	if attnRange == nil || oProjRange == nil {
		t.Fatal("failed to find attn and o_proj ranges for token_id=1")
	}
	oProjRange.StartTs = attnRange.StartTs
	oProjRange.EndTs = attnRange.StartTs + 1
	attnRange.StartTs = oProjRange.EndTs + 10
	if attnRange.EndTs <= attnRange.StartTs {
		attnRange.EndTs = attnRange.StartTs + 10
	}

	_, invViols, err := dag.CheckTraceWithOptions(inverted, iket.DAGCheckOptions{
		Scope:         iket.ScopeBlock,
		PairByPayload: true,
	})
	if err != nil {
		t.Fatalf("inverted CheckTraceWithOptions: %v", err)
	}
	foundOrdering := false
	for _, v := range invViols {
		if v.Kind == iket.ViolationOrdering && v.Source == RegionAttn && v.Target == RegionOProj && v.PayloadVal == "1" {
			foundOrdering = true
			break
		}
	}
	if !foundOrdering {
		t.Fatalf("inverting attn->o_proj for token_id=1 did not report ViolationOrdering with PayloadVal=1: %+v", invViols)
	}
}

func TestDecoderPayloadFromDeviceHostEmu(t *testing.T) {
	cfg := ProjectionNormConfig{
		Dim:     16,
		Threads: 32,
		Epsilon: 1e-5,
	}
	const tokens = 3
	const payloadExpr = "((unsigned int)((tok) * 7 + 3))"
	regionsPerToken := len(DecoderIKETRegions())

	// 1. Fail-before control: legacy host-side stamping (i / regionsPerToken)
	// ignores the device payload expression tok*7 + 3 and stamps tok (0, 1, 2).
	legacyTrace, _, err := traceDecoderLayerWithPayloadExpr(context.Background(), cfg, tokens, payloadExpr, false)
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("legacy traceDecoderLayerWithPayloadExpr: %v", err)
	}
	var failBeforeMismatches []string
	for tok := 0; tok < tokens; tok++ {
		want := uint64(tok*7 + 3)
		r := legacyTrace.Launches[0].Ranges[tok*regionsPerToken]
		got, err := r.PayloadVal.Uint()
		if err != nil {
			t.Fatalf("legacy range[%d] PayloadVal.Uint: %v", tok*regionsPerToken, err)
		}
		if got != want {
			failBeforeMismatches = append(failBeforeMismatches, fmt.Sprintf("token %d: got payload %d, want %d", tok, got, want))
		}
	}
	if len(failBeforeMismatches) != tokens {
		t.Fatalf("expected all %d tokens to mismatch under host stamping, got %v", tokens, failBeforeMismatches)
	}
	t.Logf("fail-before verified (host stamping i/regionsPerToken ignores device payload tok*7+3): %s", strings.Join(failBeforeMismatches, "; "))

	// 2. Pass-after verification: iket.cuh records tok*7 + 3 directly on the device.
	trace, out, err := traceDecoderLayerWithPayloadExpr(context.Background(), cfg, tokens, payloadExpr, true)
	if err != nil {
		t.Fatalf("device traceDecoderLayerWithPayloadExpr: %v", err)
	}
	if len(out) != tokens*cfg.Dim {
		t.Fatalf("len(out) = %d, want %d", len(out), tokens*cfg.Dim)
	}
	if len(trace.Launches) != 1 {
		t.Fatalf("len(trace.Launches) = %d, want 1", len(trace.Launches))
	}
	l := trace.Launches[0]
	if len(l.Ranges) != tokens*regionsPerToken {
		t.Fatalf("len(l.Ranges) = %d, want %d", len(l.Ranges), tokens*regionsPerToken)
	}
	if len(l.Markers) != tokens {
		t.Fatalf("len(l.Markers) = %d, want %d", len(l.Markers), tokens)
	}
	for i, r := range l.Ranges {
		tok := i / regionsPerToken
		want := uint64(tok*7 + 3)
		if r.PayloadType != iket.PayloadUI32 {
			t.Fatalf("range[%d] PayloadType = %d, want PayloadUI32 (%d)", i, r.PayloadType, iket.PayloadUI32)
		}
		got, err := r.PayloadVal.Uint()
		if err != nil || got != want {
			t.Fatalf("range[%d] (token %d) got payload %d (err=%v), want %d", i, tok, got, err, want)
		}
	}
	for tok, m := range l.Markers {
		want := uint64(tok*7 + 3)
		if m.PayloadType != iket.PayloadUI32 {
			t.Fatalf("marker[%d] PayloadType = %d, want PayloadUI32 (%d)", tok, m.PayloadType, iket.PayloadUI32)
		}
		got, err := m.PayloadVal.Uint()
		if err != nil || got != want {
			t.Fatalf("marker[%d] got payload %d (err=%v), want %d", tok, got, err, want)
		}
	}
	t.Logf("pass-after verified (device iket.cuh payload tok*7+3): token 0=%s, token 1=%s, token 2=%s",
		l.Markers[0].PayloadVal, l.Markers[1].PayloadVal, l.Markers[2].PayloadVal)
}

func cloneIKETTrace(it *iket.Trace) *iket.Trace {
	out := &iket.Trace{
		StringTable:   slices.Clone(it.StringTable),
		LocationTable: slices.Clone(it.LocationTable),
		Launches:      make([]iket.Launch, len(it.Launches)),
	}
	for i, l := range it.Launches {
		out.Launches[i] = iket.Launch{
			ContextID:     l.ContextID,
			GridID:        l.GridID,
			KernelName:    l.KernelName,
			GridDimX:      l.GridDimX,
			GridDimY:      l.GridDimY,
			GridDimZ:      l.GridDimZ,
			BlockDimX:     l.BlockDimX,
			BlockDimY:     l.BlockDimY,
			BlockDimZ:     l.BlockDimZ,
			Ranges:        slices.Clone(l.Ranges),
			Markers:       slices.Clone(l.Markers),
			WarpLifetimes: slices.Clone(l.WarpLifetimes),
		}
	}
	return out
}

func ExampleDecoderIKETDAG() {
	dag, err := DecoderIKETDAG()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("name=%s regions=%d edges=%d first=%s->%s last=%s->%s\n",
		dag.Name, len(dag.Regions), len(dag.Edges),
		dag.Edges[0].Source, dag.Edges[0].Target,
		dag.Edges[len(dag.Edges)-1].Source, dag.Edges[len(dag.Edges)-1].Target)
	// Output:
	// name=decoder_layer regions=6 edges=5 first=rmsnorm->qkv last=o_proj->mlp
}
