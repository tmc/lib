package cudalayer

import (
	"context"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/internal/cudatest"
)

func openNativeCudalayerGate(t *testing.T) *cuda.Device {
	t.Helper()
	if os.Getenv("CUDALAYER_NATIVE_TEST") != "1" && os.Getenv("CUDA_LAYER_NATIVE") != "1" {
		t.Skip("set CUDALAYER_NATIVE_TEST=1 to run native GPU cudalayer IKET tests")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled requires inherited GPU lock: %v", err)
	}
	cudatest.NVCC(t)
	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatalf("nvrtc.Load: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	t.Cleanup(func() { _ = dev.Close() })
	return dev
}

func TestNativeDecoderLayerIKET(t *testing.T) {
	dev := openNativeCudalayerGate(t)

	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("ComputeCapability: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	cfg := ProjectionNormConfig{
		Dim:     128,
		Threads: 32,
		Epsilon: 1e-5,
	}
	const tokens = 4

	trace, out, err := LaunchDecoderLayerIKET(ctx, dev, cfg, tokens)
	if err != nil {
		t.Fatalf("LaunchDecoderLayerIKET: %v", err)
	}
	if len(out) != tokens*cfg.Dim {
		t.Fatalf("len(out) = %d, want %d", len(out), tokens*cfg.Dim)
	}
	nonZero := false
	for i, v := range out {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("out[%d] = %v, want finite GPU activation", i, v)
		}
		if v != 0 {
			nonZero = true
		}
	}
	if !nonZero {
		t.Fatal("all GPU output activations are zero")
	}

	summaries, err := trace.SummarizeRegions()
	if err != nil {
		t.Fatalf("SummarizeRegions: %v", err)
	}
	byRegion := make(map[string]iket.RegionSummary, len(summaries))
	for _, s := range summaries {
		byRegion[s.Name] = s
	}
	for _, name := range DecoderIKETRegions() {
		s, ok := byRegion[name]
		if !ok {
			t.Fatalf("region %q missing from GPU SummarizeRegions: %+v", name, summaries)
		}
		if s.Ranges != tokens {
			t.Fatalf("region %q Ranges = %d, want %d", name, s.Ranges, tokens)
		}
		if s.TotalDurNs == 0 {
			t.Fatalf("region %q TotalDurNs = 0, want positive %%globaltimer duration", name)
		}
	}
	if done, ok := byRegion[MarkerTokenDone]; !ok || done.Markers != tokens {
		t.Fatalf("marker %q summary = %+v, want Markers=%d", MarkerTokenDone, done, tokens)
	}

	dag, err := DecoderIKETDAG()
	if err != nil {
		t.Fatalf("DecoderIKETDAG: %v", err)
	}
	edgeSums, viols, err := dag.CheckTraceWithOptions(trace, iket.DAGCheckOptions{
		Scope:         iket.ScopeBlock,
		PairByPayload: true,
		ToleranceNs:   trace.TimerResolutionNs,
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

	// Refused control: invalid ProjectionNormConfig must be rejected before launch.
	_, _, refusedErr := LaunchDecoderLayerIKET(ctx, dev, ProjectionNormConfig{Dim: 0, Threads: 32, Epsilon: 1e-5}, tokens)

	// Planted mutant control: swapping attn and o_proj timestamps for token_id=1
	// in the GPU trace must report a ViolationOrdering with PayloadVal == 1.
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
		t.Fatal("failed to locate attn and o_proj ranges for token_id=1")
	}
	oProjRange.StartTs = attnRange.StartTs
	oProjRange.EndTs = attnRange.StartTs + 1
	attnRange.StartTs = oProjRange.EndTs + trace.TimerResolutionNs + 100
	if attnRange.EndTs <= attnRange.StartTs {
		attnRange.EndTs = attnRange.StartTs + 100
	}
	_, invViols, err := dag.CheckTraceWithOptions(inverted, iket.DAGCheckOptions{
		Scope:         iket.ScopeBlock,
		PairByPayload: true,
		ToleranceNs:   trace.TimerResolutionNs,
	})
	if err != nil {
		t.Fatalf("inverted CheckTraceWithOptions: %v", err)
	}
	plantedCaught := 0
	for _, v := range invViols {
		if v.Kind == iket.ViolationOrdering && v.Source == RegionAttn && v.Target == RegionOProj && v.PayloadVal == "1" {
			plantedCaught = 1
			break
		}
	}

	if err := cudaliveness.Assert(
		cudaliveness.Refused{Site: "LaunchDecoderLayerIKET with invalid Dim=0", Rejected: refusedErr != nil, Ran: true},
		cudaliveness.Planted{Site: "inverted GPU attn->o_proj for token_id=1", Reported: plantedCaught, Ran: true},
	); err != nil {
		t.Fatal(err)
	}

	t.Logf("Native DecoderLayerIKET verified on sm_%d%d: tokens=%d rmsnorm=%dns qkv=%dns rope=%dns attn=%dns o_proj=%dns mlp=%dns",
		major, minor, tokens,
		byRegion[RegionRMSNorm].TotalDurNs,
		byRegion[RegionQKV].TotalDurNs,
		byRegion[RegionRoPE].TotalDurNs,
		byRegion[RegionAttn].TotalDurNs,
		byRegion[RegionOProj].TotalDurNs,
		byRegion[RegionMLP].TotalDurNs,
	)
}

func TestNativeDecoderPayloadFromDevice(t *testing.T) {
	dev := openNativeCudalayerGate(t)

	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("ComputeCapability: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	cfg := ProjectionNormConfig{
		Dim:     128,
		Threads: 32,
		Epsilon: 1e-5,
	}
	const tokens = 3
	const payloadExpr = "((unsigned int)((tok) * 7 + 3))"
	regionsPerToken := len(DecoderIKETRegions())

	// 1. GPU fail-before contrast: legacy host-stamping (i / regionsPerToken)
	// ignores the device payload tok*7 + 3 and stamps tok (0, 1, 2).
	legacyTrace, _, err := launchDecoderLayerWithPayloadExpr(ctx, dev, cfg, tokens, payloadExpr, false)
	if err != nil {
		t.Fatalf("legacy launchDecoderLayerWithPayloadExpr: %v", err)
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
	t.Logf("GPU fail-before verified (host stamping i/regionsPerToken ignores device payload tok*7+3): %s", strings.Join(failBeforeMismatches, "; "))

	// 2. GPU pass-after verification: iket.cuh records tok*7 + 3 directly on the device.
	trace, out, err := launchDecoderLayerWithPayloadExpr(ctx, dev, cfg, tokens, payloadExpr, true)
	if err != nil {
		t.Fatalf("device launchDecoderLayerWithPayloadExpr: %v", err)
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

	dag, err := DecoderIKETDAG()
	if err != nil {
		t.Fatalf("DecoderIKETDAG: %v", err)
	}
	edgeSums, viols, err := dag.CheckTraceWithOptions(trace, iket.DAGCheckOptions{
		Scope:         iket.ScopeBlock,
		PairByPayload: true,
		ToleranceNs:   trace.TimerResolutionNs,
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

	// Refused control: invalid token count.
	_, _, refusedErr := launchDecoderLayerWithPayloadExpr(ctx, dev, cfg, 0, payloadExpr, true)

	// Planted mutant control: swapping attn and o_proj timestamps for token 1 (payload = 10)
	// must report ViolationOrdering with PayloadVal == "10".
	inverted := cloneIKETTrace(trace)
	attnIdx := slices.Index(inverted.StringTable, RegionAttn)
	oProjIdx := slices.Index(inverted.StringTable, RegionOProj)
	var attnRange, oProjRange *iket.Range
	for i := range inverted.Launches[0].Ranges {
		r := &inverted.Launches[0].Ranges[i]
		if r.PayloadVal == "10" && r.RangeNameIdx == attnIdx {
			attnRange = r
		}
		if r.PayloadVal == "10" && r.RangeNameIdx == oProjIdx {
			oProjRange = r
		}
	}
	if attnRange == nil || oProjRange == nil {
		t.Fatal("failed to locate attn and o_proj ranges for device payload 10 (token 1)")
	}
	oProjRange.StartTs = attnRange.StartTs
	oProjRange.EndTs = attnRange.StartTs + 1
	attnRange.StartTs = oProjRange.EndTs + trace.TimerResolutionNs + 100
	if attnRange.EndTs <= attnRange.StartTs {
		attnRange.EndTs = attnRange.StartTs + 100
	}
	_, invViols, err := dag.CheckTraceWithOptions(inverted, iket.DAGCheckOptions{
		Scope:         iket.ScopeBlock,
		PairByPayload: true,
		ToleranceNs:   trace.TimerResolutionNs,
	})
	if err != nil {
		t.Fatalf("inverted CheckTraceWithOptions: %v", err)
	}
	plantedCaught := 0
	for _, v := range invViols {
		if v.Kind == iket.ViolationOrdering && v.Source == RegionAttn && v.Target == RegionOProj && v.PayloadVal == "10" {
			plantedCaught = 1
			break
		}
	}
	if err := cudaliveness.Assert(
		cudaliveness.Refused{Site: "launchDecoderLayerWithPayloadExpr tokens=0", Rejected: refusedErr != nil, Ran: true},
		cudaliveness.Planted{Site: "inverted GPU attn->o_proj for device payload=10", Reported: plantedCaught, Ran: true},
	); err != nil {
		t.Fatal(err)
	}

	t.Logf("GPU pass-after verified on sm_%d%d: device iket.cuh recorded payloads token 0=%s, token 1=%s, token 2=%s",
		major, minor, l.Markers[0].PayloadVal, l.Markers[1].PayloadVal, l.Markers[2].PayloadVal)
}
