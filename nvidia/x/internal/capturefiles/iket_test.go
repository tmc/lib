package capturefiles

import (
	"bytes"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func sampleIKETBytes(t *testing.T) []byte {
	t.Helper()
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1500, SM: 0, Block: 0, Warp: 0, ID: 1},
			{Start: 1600, End: 2200, SM: 0, Block: 0, Warp: 0, ID: 2},
		},
	}
	names := map[uint16]string{1: "load_gmem", 2: "mma_main"}
	var buf bytes.Buffer
	if err := iket.WriteSpanTrace(&buf, tr, "sm100_gemm", [3]int{1, 1, 1}, [3]int{128, 1, 1}, names); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func sampleIKETDAGBytes(t *testing.T) []byte {
	t.Helper()
	dag, err := iket.NewDAG("gemm_pipeline")
	if err != nil {
		t.Fatal(err)
	}
	if err := dag.AddEdge("load_gmem", "mma_main", "tma_to_mma", "mbarrier"); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := dag.WriteJSON(&buf); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestIKET(t *testing.T) {
	traceData := sampleIKETBytes(t)
	dagData := sampleIKETDAGBytes(t)

	tests := []struct {
		name       string
		cap        *cudacapture.Capture
		wantName   string
		wantNil    bool
		wantErr    bool
		wantSubstr []string
	}{
		{
			name:    "nil_capture",
			cap:     nil,
			wantNil: true,
		},
		{
			name:    "no_iket_sidecar",
			cap:     &cudacapture.Capture{Files: map[string][]byte{"kernels.ptx": []byte("// PTX")}},
			wantNil: true,
		},
		{
			name: "iket_trace_json_with_dag_coexisting",
			cap: &cudacapture.Capture{Files: map[string][]byte{
				"iket.trace.json": traceData,
				"iket.dag.json":   dagData,
			}},
			wantName: "iket.trace.json",
		},
		{
			name: "iket_underscore_trace_json",
			cap: &cudacapture.Capture{Files: map[string][]byte{
				"iket_trace.json": traceData,
			}},
			wantName: "iket_trace.json",
		},
		{
			name: "wildcard_iket_json",
			cap: &cudacapture.Capture{Files: map[string][]byte{
				"gemm.iket.json":     traceData,
				"gemm.iket_dag.json": dagData,
			}},
			wantName: "gemm.iket.json",
		},
		{
			name: "wildcard_trace_json",
			cap: &cudacapture.Capture{Files: map[string][]byte{
				"step.trace.json": traceData,
			}},
			wantName: "step.trace.json",
		},
		{
			name: "two_candidates_fail_closed",
			cap: &cudacapture.Capture{Files: map[string][]byte{
				"b.iket.json": traceData,
				"a.iket.json": traceData,
			}},
			wantErr:    true,
			wantSubstr: []string{"a.iket.json, b.iket.json"},
		},
		{
			name: "malformed_json_fails_closed",
			cap: &cudacapture.Capture{Files: map[string][]byte{
				"iket.trace.json": []byte("{bad"),
			}},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tr, gotName, err := IKET(tc.cap)
			if (err != nil) != tc.wantErr {
				t.Fatalf("IKET() error = %v, wantErr %v", err, tc.wantErr)
			}
			if tc.wantErr {
				for _, sub := range tc.wantSubstr {
					if !strings.Contains(err.Error(), sub) {
						t.Errorf("error %q missing %q", err.Error(), sub)
					}
				}
				return
			}
			if (tr == nil) != tc.wantNil {
				t.Fatalf("IKET() trace nil = %v, wantNil %v", tr == nil, tc.wantNil)
			}
			if gotName != tc.wantName {
				t.Errorf("IKET() name = %q, want %q", gotName, tc.wantName)
			}
		})
	}
}

func TestIKETDAG(t *testing.T) {
	traceData := sampleIKETBytes(t)
	dagData := sampleIKETDAGBytes(t)

	tests := []struct {
		name       string
		cap        *cudacapture.Capture
		wantName   string
		wantNil    bool
		wantErr    bool
		wantSubstr []string
	}{
		{
			name:    "nil_capture",
			cap:     nil,
			wantNil: true,
		},
		{
			name:    "no_dag_sidecar",
			cap:     &cudacapture.Capture{Files: map[string][]byte{"iket.trace.json": traceData}},
			wantNil: true,
		},
		{
			name: "iket_dag_json",
			cap: &cudacapture.Capture{Files: map[string][]byte{
				"iket.trace.json": traceData,
				"iket.dag.json":   dagData,
			}},
			wantName: "iket.dag.json",
		},
		{
			name: "iket_underscore_dag_json",
			cap: &cudacapture.Capture{Files: map[string][]byte{
				"iket_dag.json": dagData,
			}},
			wantName: "iket_dag.json",
		},
		{
			name: "wildcard_iket_dag_json",
			cap: &cudacapture.Capture{Files: map[string][]byte{
				"gemm.iket_dag.json": dagData,
			}},
			wantName: "gemm.iket_dag.json",
		},
		{
			name: "two_dag_candidates_fail_closed",
			cap: &cudacapture.Capture{Files: map[string][]byte{
				"z.iket_dag.json": dagData,
				"a.iket_dag.json": dagData,
			}},
			wantErr:    true,
			wantSubstr: []string{"a.iket_dag.json, z.iket_dag.json"},
		},
		{
			name: "malformed_dag_fails_closed",
			cap: &cudacapture.Capture{Files: map[string][]byte{
				"iket.dag.json": []byte("{bad"),
			}},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			dag, gotName, err := IKETDAG(tc.cap)
			if (err != nil) != tc.wantErr {
				t.Fatalf("IKETDAG() error = %v, wantErr %v", err, tc.wantErr)
			}
			if tc.wantErr {
				for _, sub := range tc.wantSubstr {
					if !strings.Contains(err.Error(), sub) {
						t.Errorf("error %q missing %q", err.Error(), sub)
					}
				}
				return
			}
			if (dag == nil) != tc.wantNil {
				t.Fatalf("IKETDAG() dag nil = %v, wantNil %v", dag == nil, tc.wantNil)
			}
			if gotName != tc.wantName {
				t.Errorf("IKETDAG() name = %q, want %q", gotName, tc.wantName)
			}
		})
	}
}
