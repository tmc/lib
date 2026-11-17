package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	stepplan "github.com/tmc/lib/nvidia/x/ir/plan"
)

var planCheckOps = []stepplan.LaunchOp{
	{Stage: "embed", Kernel: "ServeEmbed", Grid: [3]uint32{4, 1, 1}, Block: [3]uint32{256, 1, 1}},
	{Stage: "qkv", Kernel: "cublaslt:qkv"},
	{Stage: "rope-store", Kernel: "ServeRoPEStore", Grid: [3]uint32{4, 1, 1}, Block: [3]uint32{1024, 1, 1}},
	{Stage: "argmax", Kernel: "ServeArgmax", Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{1024, 1, 1}},
}

type planCheckLaunch struct {
	name        string
	grid, block [3]uint32
	correlation uint32
}

// planCheckJournal records launches out of correlation order, as a journal
// may hold them, to check that the command orders them by launch.
func planCheckJournal(ls []planCheckLaunch) []byte {
	b := newJournalBuilder()
	for i := len(ls) - 1; i >= 0; i-- {
		l := ls[i]
		start := uint64(10_000 + 1_000*l.correlation)
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": l.name,
			"start": start, "end": start + 500, "device": 0, "correlation": l.correlation,
			"grid_x": l.grid[0], "grid_y": l.grid[1], "grid_z": l.grid[2],
			"block_x": l.block[0], "block_y": l.block[1], "block_z": l.block[2],
		})
	}
	return b.finalize()
}

func faithfulLaunches(steps int) []planCheckLaunch {
	var ls []planCheckLaunch
	c := uint32(1)
	for range steps {
		for _, op := range planCheckOps {
			if stepplan.LibraryOp(op) {
				ls = append(ls, planCheckLaunch{"sm90_xmma_gemm_bf16", [3]uint32{8, 1, 1}, [3]uint32{128, 1, 1}, c})
			} else {
				ls = append(ls, planCheckLaunch{fmt.Sprintf("_Z%d%sPfi", len(op.Kernel), op.Kernel), op.Grid, op.Block, c})
			}
			c++
		}
	}
	return ls
}

func TestPlanCheck(t *testing.T) {
	dir := t.TempDir()
	planPath := filepath.Join(dir, "ops.json")
	data, err := json.Marshal(planCheckOps)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(planPath, data, 0o644); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name    string
		edit    func([]planCheckLaunch) []planCheckLaunch
		args    []string
		wantErr bool
		want    string
	}{
		{"faithful", nil, []string{"-steps", "2"}, false, "8 launches carry out the 8-op plan"},
		{"grid", func(ls []planCheckLaunch) []planCheckLaunch { ls[6].grid[0] = 5; return ls }, []string{"-steps", "2"}, true,
			"diverged at step 1: op 6 (rope-store ServeRoPEStore), launch 6: grid [5 1 1], plan says [4 1 1]"},
		{"order", func(ls []planCheckLaunch) []planCheckLaunch {
			ls[2].correlation, ls[3].correlation = ls[3].correlation, ls[2].correlation
			return ls
		}, []string{"-steps", "2"}, true, "diverged at step 0: op 2 (rope-store), launch 2: kernel _Z11ServeArgmaxPfi, plan says ServeRoPEStore"},
		{"short", func(ls []planCheckLaunch) []planCheckLaunch { return ls[:7] }, []string{"-steps", "2"}, true,
			"op 7 (argmax ServeArgmax): no launch after 7 launches"},
		{"extra", nil, nil, true, "launch 4 (_Z10ServeEmbedPfi): past the end of the 4-op plan"},
		{"skip", func(ls []planCheckLaunch) []planCheckLaunch {
			return append([]planCheckLaunch{{"warmup", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, 0}}, ls...)
		}, []string{"-steps", "2", "-skip", "1"}, false, "8 launches carry out the 8-op plan"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ls := faithfulLaunches(2)
			if tt.edit != nil {
				ls = tt.edit(ls)
			}
			path := writeGapCapture(t, filepath.Join(t.TempDir(), "c.pprof"), planCheckJournal(ls), completeStatus())
			var out bytes.Buffer
			err := runPlanCheckCommand(append(append([]string{"-plan", planPath}, tt.args...), path), &out)
			if (err != nil) != tt.wantErr {
				t.Fatalf("plan-check error = %v, want error %t\n%s", err, tt.wantErr, out.String())
			}
			if !strings.Contains(out.String(), tt.want) {
				t.Errorf("plan-check printed %q, want %q", out.String(), tt.want)
			}
		})
	}
}

func TestPlanCheckRefusesDroppedRecords(t *testing.T) {
	dir := t.TempDir()
	planPath := filepath.Join(dir, "ops.json")
	data, _ := json.Marshal(planCheckOps)
	if err := os.WriteFile(planPath, data, 0o644); err != nil {
		t.Fatal(err)
	}
	status := completeStatus()
	status["dropped_records"] = 3
	path := writeGapCapture(t, filepath.Join(dir, "c.pprof"), planCheckJournal(faithfulLaunches(1)), status)
	err := runPlanCheckCommand([]string{"-plan", planPath, path}, new(bytes.Buffer))
	if err == nil || !strings.Contains(err.Error(), "dropped 3 record(s)") {
		t.Fatalf("plan-check of a lossy capture = %v, want it refused", err)
	}
}
