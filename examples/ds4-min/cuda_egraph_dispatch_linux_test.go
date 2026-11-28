package main

import (
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

func TestEGraphRoutedFFNAdmission(t *testing.T) {
	const experts = 256
	makeLayer := func() cudaLayer {
		gate := cudaModelTensor{typeID: typeIQ2XXS, dimensions: []uint64{4096, 2048, experts}, device: 4096, bytes: experts * 2048 * (4096 / 256) * 66}
		up := gate
		up.device = 8192
		down := cudaModelTensor{typeID: typeQ2K, dimensions: []uint64{2048, 4096, experts}, device: 12288, bytes: experts * 4096 * (2048 / 256) * 84}
		return cudaLayer{expertGate: gate, expertUp: up, expertDown: down}
	}
	for _, tc := range []struct {
		name                         string
		change                       func(*cudaRuntime, *cudaLayer, *[7]int)
		projection, aligned, foreign bool
		want                         bool
	}{
		{name: "eligible", want: true},
		{name: "no foundation", change: func(r *cudaRuntime, _ *cudaLayer, _ *[7]int) { r.cudaFoundation = nil }},
		{name: "default", change: func(r *cudaRuntime, _ *cudaLayer, _ *[7]int) { r.egraphRoutedDecode = false }},
		{name: "graph", change: func(r *cudaRuntime, _ *cudaLayer, _ *[7]int) { r.disableGraphs = false }},
		{name: "unsupported device", change: func(r *cudaRuntime, _ *cudaLayer, _ *[7]int) { r.minor = 0 }},
		{name: "aligned", aligned: true},
		{name: "batched projections", projection: true},
		{name: "noncanonical scratch", foreign: true},
		{name: "scalar experts", change: func(r *cudaRuntime, _ *cudaLayer, _ *[7]int) { r.disableSIMDExperts = true }},
		{name: "collector", change: func(r *cudaRuntime, _ *cudaLayer, _ *[7]int) { r.collectors = &profileCollectors{} }},
		{name: "feature capture", change: func(r *cudaRuntime, _ *cudaLayer, _ *[7]int) { r.dspark = &cudaDSparkFeatures{} }},
		{name: "wrong weights", change: func(_ *cudaRuntime, l *cudaLayer, _ *[7]int) { l.expertDown.typeID = typeQ4K }},
		{name: "no raw weights", change: func(_ *cudaRuntime, l *cudaLayer, _ *[7]int) { l.expertDown.device = 0 }},
		{name: "truncated scratch", change: func(_ *cudaRuntime, _ *cudaLayer, n *[7]int) { n[5]-- }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := cudaRuntime{cudaFoundation: &cudaFoundation{major: 12, minor: 1}, egraphRoutedDecode: true, disableGraphs: true}
			l := makeLayer()
			extents := [7]int{4608, 6, 6, 12288, 12288, 13824, 24576}
			if tc.change != nil {
				tc.change(&r, &l, &extents)
			}
			s := &r.state.cudaTokenState
			if tc.foreign {
				s = &cudaTokenState{}
			}
			if got := r.admitEGraphRoutedFFN(s, &l, tc.aligned, tc.projection, extents); got != tc.want {
				t.Fatalf("admission = %v, want %v", got, tc.want)
			}
		})
	}
}

// A short continuation intentionally uses the decode indexer, but both
// prefill owners must keep it on production FFN. Check the actual call sites
// without allocating request state or loading a CUDA driver.
func TestEGraphRoutedFFNPrefillPhase(t *testing.T) {
	if got := prefillTokenRoute(127, 1, 0); got != indexerRouteDecode {
		t.Fatalf("short continuation indexer = %v, want decode", got)
	}
	for _, tc := range []struct {
		file string
		want []string
	}{
		{"cuda_session_linux.go", []string{
			"r.evalPosition(tokens[i], position+i, true, prefillTokenRoute(position, len(tokens), 0))",
			"r.evalPosition(token, position+i, i == len(tokens)-1, route)",
			"r.evalPosition(token, position, true, indexerRouteDecode)",
			"r.evalPositionMode(token, position, logits, false, route, cudaScalarUnqualified)",
			"if phase == cudaScalarDecode &&",
		}},
		{"cuda_state_adapter_linux.go", []string{
			"s.evalWithLogits(token, position+i, !terminalHeadOnly || i == len(tokens)-1, cudaScalarUnqualified)",
			"s.runtime.evalPositionMode(token, position, logits, false, indexerRouteDecode, phase)",
			"return s.evalWithLogits(token, position, true, cudaScalarDecode)",
		}},
	} {
		source, err := os.ReadFile(tc.file)
		if err != nil {
			t.Fatal(err)
		}
		for _, want := range tc.want {
			if !strings.Contains(string(source), want) {
				t.Errorf("%s: missing %s", tc.file, want)
			}
		}
	}
	// Every request evaluation must name its phase: the adapter may not reach
	// the runtime through a path that chooses one for it.
	adapter, err := os.ReadFile("cuda_state_adapter_linux.go")
	if err != nil {
		t.Fatal(err)
	}
	if n := strings.Count(string(adapter), "s.evalWithLogits("); n != 2 {
		t.Errorf("cuda_state_adapter_linux.go: %d evalWithLogits calls, want 2", n)
	}
	for _, bypass := range []string{"s.runtime.Eval(", "s.runtime.evalPosition(", "s.runtime.EvalGreedy("} {
		if strings.Contains(string(adapter), bypass) {
			t.Errorf("cuda_state_adapter_linux.go: phase bypass %s", bypass)
		}
	}
}

func TestEGraphRoutedFFNSource(t *testing.T) {
	src, err := cudaEGraphRoutedSource()
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range cudaEGraphRoutedEntries {
		if n := strings.Count(src, "void "+entry.entry+"("); n != 1 {
			t.Errorf("entry %s count = %d, want 1", entry.entry, n)
		}
	}
}

func TestEGraphRoutedFFNCompile(t *testing.T) {
	cudatest.RequireNVRTC(t)
	src, err := cudaEGraphRoutedSource()
	if err != nil {
		t.Fatal(err)
	}
	opts := append(cudaMathCompileOptions(12, 1), nvrtc.WithName("ds4_egraph_routed_ffn.cu"), nvrtc.WithNoCache())
	if _, err := nvrtc.Compile(src, opts...); err != nil {
		t.Fatal(err)
	}
}
