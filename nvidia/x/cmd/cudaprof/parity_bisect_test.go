package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/host/eval"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestParityBisectTP4(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, graph, mutant, reordered bool) string {
		t.Helper()
		files := make(map[string][]byte)
		var modules []cudaprof.Module
		for rank := range 4 {
			pid := uint64(100 + rank)
			j := newProcessJournalBuilder(pid, 1)
			r := eval.KernelBoundaryReceipt{Process: pid}
			module := fmt.Sprintf("worker-process-%d-1-module", pid)
			modules = append(modules, cudaprof.Module{ID: module, DriverID: 1, ImageSHA256: sha256Hex([]byte(module))})
			for idx := range 2 {
				kernel := fmt.Sprintf("kernel_%d", idx)
				if reordered && idx == 1 {
					kernel = "different_graph_kernel"
				}
				a := map[string]any{
					"kind": "activity", "subtype": "kernel", "name": kernel,
					"valid": true, "device": rank, "module_id": 1, "correlation": idx + 1,
					"start": 100 + 100*idx, "end": 150 + 100*idx,
				}
				if graph {
					a["graph_id"], a["graph_node_id"] = 7, idx+1
				}
				j.append(wire.KindActivity, a)
				if !graph {
					value := []byte{0}
					if mutant && rank == 3 && idx == 1 {
						value[0] = 1
					}
					d, err := eval.ChecksumKernelBuffer(0, "", value, false)
					if err != nil {
						t.Fatal(err)
					}
					r.Launches = append(r.Launches, eval.KernelBoundaryRecord{
						LaunchIndex: idx, Correlation: uint32(idx + 1), Kernel: kernel,
						Outputs: []eval.BufferChecksum{d},
					})
				}
			}
			files[fmt.Sprintf("worker-process-%d-1-capture.journal", pid)] = j.finalize()
			if !graph {
				data, err := json.Marshal(r)
				if err != nil {
					t.Fatal(err)
				}
				files[fmt.Sprintf("parity-rank%d.json", rank)] = data
			}
		}
		cap := testCapture(files, completeStatus())
		cap.Modules = modules
		var data bytes.Buffer
		if err := cudaprof.Write(&data, cap); err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(dir, name+".pprof")
		if err := os.WriteFile(path, data.Bytes(), 0600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	base := write("base", false, false, false)
	target := write("target", false, true, false)
	graph := write("graph", true, false, false)
	mismatch := write("graph-mismatch", true, false, true)
	var out bytes.Buffer
	err := runParityBisect([]string{"-base-graph", graph, "-target-graph", graph, "-json", base, target}, &out)
	var code *exitCodeError
	if !errors.As(err, &code) || code.Code != 2 || !strings.Contains(err.Error(), "rank3 launch_idx 1") {
		t.Fatalf("bisect error = %v, output %s", err, out.String())
	}
	var results []parityRankResult
	if err := json.Unmarshal(out.Bytes(), &results); err != nil || len(results) != 4 ||
		results[0].Difference != nil || results[3].Difference == nil {
		t.Fatalf("invalid per-rank result %s: %v", out.String(), err)
	}
	out.Reset()
	err = runParityBisect([]string{"-base-graph", graph, "-target-graph", mismatch, base, target}, &out)
	if err == nil || !strings.Contains(err.Error(), "eager and graph launch provenance differs") || out.Len() != 0 {
		t.Fatalf("bisect mismatch error = %v, output %s", err, out.String())
	}
}

func TestParityCaptureRequestsEagerWorkloadReceipts(t *testing.T) {
	o, err := parseCaptureArgs([]string{
		"--graphs=off", "--parity-checksums", "--", "python3", "-m", "sglang.launch_server",
	})
	if err != nil {
		t.Fatal(err)
	}
	if o.GraphTrace != graphTraceNode || o.command[len(o.command)-1] != "--disable-cuda-graph" {
		t.Fatalf("capture graph settings mode=%s command=%q", o.GraphTrace, o.command)
	}
	dir := t.TempDir()
	env := captureEnvironment(o, "session", dir)
	for k, want := range map[string]string{
		"CUDA_LAUNCH_BLOCKING": "1", "CUDAPROF_GRAPHS": "off", "CUDAPROF_PARITY_DIR": filepath.Join(dir, "parity"),
	} {
		if got := lookupEnv(env, k); got != want {
			t.Errorf("%s = %q, want %q", k, got, want)
		}
	}
}
