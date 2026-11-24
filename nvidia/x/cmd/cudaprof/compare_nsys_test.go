package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// buildCompareNsysCapture builds a synthetic 2-rank (TP0, TP1) multi-process
// .pprof capture with:
//   - warmup kernel outside [2_000_000, 5_000_000]
//   - 1 graph replay (cuGraphLaunch) launching 2 graphed kernels (graph_id=9)
//   - eager kernels on 2 streams with overlap (so union_ms < sum_ms)
//   - 2 all-reduce barriers where TP1 arrives later than TP0 on both barriers
func buildCompareNsysCapture(t *testing.T) string {
	t.Helper()
	files := map[string][]byte{"capture.journal": newProcessJournalBuilder(10, 1).finalize()}
	generations := []map[string]any{{
		"process": 10, "generation": 1, "role": "target", "command": "python3 -m sglang.launch_server",
		"state": "empty", "selected": true, "disposition": "finalized",
	}}
	commands := map[uint64]string{
		20: "sglang::scheduler_TP0",
		21: "sglang::scheduler_TP1",
	}

	for rank := uint64(0); rank < 2; rank++ {
		pid := 20 + rank
		b := newProcessJournalBuilder(pid, 1)

		// Warmup outside window [2_000_000, 5_000_000].
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
			"process_id": uint32(pid), "thread_id": 1, "correlation": 1, "start": 500_000, "end": 505_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "warmup_init",
			"start": 510_000, "end": 550_000, "device": rank, "stream": 7, "correlation": 1,
		})

		// Graph replay 1 (cuGraphLaunch) with 2 graphed kernels:
		//   decode_attn: 100 us (2_120_000..2_220_000)
		//   decode_ffn:  150 us (2_220_000..2_370_000)
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
			"process_id": uint32(pid), "thread_id": 1, "correlation": 10, "start": 2_100_000, "end": 2_110_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "decode_attn",
			"start": 2_120_000, "end": 2_220_000, "device": rank, "stream": 7, "correlation": 10, "graph_id": 9,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "decode_ffn",
			"start": 2_220_000, "end": 2_370_000, "device": rank, "stream": 7, "correlation": 10, "graph_id": 9,
		})

		// Eager overlapping kernels on streams 7 and 8:
		//   prefill_gemm (stream 7): 2_500_000..2_700_000 (200 us)
		//   prefill_norm (stream 8): 2_600_000..2_750_000 (150 us) -> 100 us overlap!
		//   Union for these two = 250 us; Sum = 350 us.
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
			"process_id": uint32(pid), "thread_id": 1, "correlation": 11, "start": 2_490_000, "end": 2_495_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "prefill_gemm",
			"start": 2_500_000, "end": 2_700_000, "device": rank, "stream": 7, "correlation": 11,
		})
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "runtime", "callback_id": uint32(cupti.RuntimeCBIDCudaLaunchKernelV7000),
			"process_id": uint32(pid), "thread_id": 1, "correlation": 12, "start": 2_590_000, "end": 2_595_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "prefill_norm",
			"start": 2_600_000, "end": 2_750_000, "device": rank, "stream": 8, "correlation": 12,
		})

		// Two all-reduce barriers (eager kernels):
		//   Barrier 1: TP0 arrives at 3_000_000..3_100_000 (100 us), TP1 arrives at 3_040_000..3_140_000 (100 us) -> skew 40 us, straggler TP1
		//   Barrier 2: TP0 arrives at 3_500_000..3_620_000 (120 us), TP1 arrives at 3_560_000..3_680_000 (120 us) -> skew 60 us, straggler TP1
		// Total per rank inside window:
		//   GraphReplays = 1
		//   GraphedKernels = 2 (250 us)
		//   EagerKernels = 4 (200 + 150 + 100 + 120 = 570 us sum; 250 + 100 + 120 = 470 us union)
		//   Total GPU busy sum = 250 + 570 = 820 us = 0.820 ms
		//   Total GPU busy union = 250 + 470 = 720 us = 0.720 ms
		//   AllReduceCount = 2, AllReduceTotalMS = 0.220 ms
		//   Mean skew = (40 + 60) / 2 = 50 us = 0.050 ms
		skew1 := int64(rank) * 40_000
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
			"process_id": uint32(pid), "thread_id": 1, "correlation": 13, "start": 2_990_000 + skew1, "end": 2_995_000 + skew1,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "ncclDevKernel_AllReduce_Sum_bf16",
			"start": 3_000_000 + skew1, "end": 3_100_000 + skew1, "device": rank, "stream": 7, "correlation": 13,
		})

		skew2 := int64(rank) * 60_000
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
			"process_id": uint32(pid), "thread_id": 1, "correlation": 14, "start": 3_490_000 + skew2, "end": 3_495_000 + skew2,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "custom_all_reduce_2stage",
			"start": 3_500_000 + skew2, "end": 3_620_000 + skew2, "device": rank, "stream": 7, "correlation": 14,
		})

		files[fmt.Sprintf("worker-process-%d-1-capture.journal", pid)] = b.finalize()
		generations = append(generations, map[string]any{
			"process": pid, "generation": 1, "role": "child", "command": commands[pid],
			"state": "finalized", "selected": true, "disposition": "finalized",
		})
	}

	status := completeStatus()
	status["capability"] = map[string]any{"clocks_unified": true}
	status["process_completeness"] = map[string]any{
		"schema": 1, "selection": "all", "complete": true, "finalized": 2, "empty": 1, "generations": generations,
	}
	cap := testCapture(files, status)

	path := filepath.Join(t.TempDir(), "serve.pprof")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudaprof.Write(f, cap); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return path
}

func execSQLiteScript(t *testing.T, dbPath, script string) {
	t.Helper()
	if tool, err := exec.LookPath("sqlite3"); err == nil {
		cmd := exec.Command(tool, "-batch", "-init", "/dev/null", dbPath)
		cmd.Stdin = strings.NewReader(script)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("sqlite3 init failed: %v\n%s", err, string(out))
		}
		return
	}
	pyTool, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("neither sqlite3 CLI nor python3 available")
	}
	cmd := exec.Command(pyTool, "-I", "-c", "import sqlite3, sys; c = sqlite3.connect(sys.argv[1]); c.executescript(sys.stdin.read()); c.commit(); c.close()", dbPath)
	cmd.Stdin = strings.NewReader(script)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("python3 sqlite3 init failed: %v\n%s", err, string(out))
	}
}

// buildNsysSQLite2026 creates a real SQLite database matching nsys 2026.4 schema
// (with both graphId and graphNodeId, RUNTIME + DRIVER tables, PROCESSES,
// TARGET_INFO_CUDA_DEVICE, StringIds, and NVTX_EVENTS).
// When tp1ExtraEager is true, adds one extra 80 us eager kernel on TP1 so
// non-zero deltas are exercised.
func buildNsysSQLite2026(t *testing.T, tp1ExtraEager bool) string {
	t.Helper()
	dbPath := filepath.Join(t.TempDir(), "report.sqlite")
	// Encode nsys globalPid = (1 << 48) | (pid << 24)
	gpid0 := (int64(1) << 48) | (int64(20) << 24)
	gpid1 := (int64(1) << 48) | (int64(21) << 24)
	gtid0 := gpid0 | 1
	gtid1 := gpid1 | 1

	var sb strings.Builder
	sb.WriteString(`
CREATE TABLE StringIds (
	id INTEGER NOT NULL PRIMARY KEY,
	value TEXT NOT NULL
);
CREATE TABLE TARGET_INFO_CUDA_DEVICE (
	id INTEGER NOT NULL,
	name TEXT,
	uuid TEXT
);
CREATE TABLE PROCESSES (
	pid INTEGER NOT NULL,
	globalPid INTEGER,
	name TEXT,
	commandLine TEXT
);
CREATE TABLE NVTX_EVENTS (
	start INTEGER NOT NULL,
	end INTEGER,
	text TEXT,
	textId INTEGER
);
CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
	start INTEGER NOT NULL,
	end INTEGER NOT NULL,
	globalTid INTEGER,
	correlationId INTEGER,
	nameId INTEGER NOT NULL
);
CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER (
	start INTEGER NOT NULL,
	end INTEGER NOT NULL,
	globalTid INTEGER,
	correlationId INTEGER,
	nameId INTEGER NOT NULL
);
CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
	start INTEGER NOT NULL,
	end INTEGER NOT NULL,
	deviceId INTEGER NOT NULL,
	streamId INTEGER NOT NULL,
	correlationId INTEGER,
	globalPid INTEGER,
	demangledName INTEGER NOT NULL,
	shortName INTEGER NOT NULL,
	graphId INTEGER,
	graphNodeId INTEGER
);

INSERT INTO StringIds (id, value) VALUES
	(1, 'warmup_init'),
	(2, 'decode_attn'),
	(3, 'decode_ffn'),
	(4, 'prefill_gemm'),
	(5, 'prefill_norm'),
	(6, 'ncclDevKernel_AllReduce_Sum_bf16'),
	(7, 'custom_all_reduce_2stage'),
	(8, 'cudaGraphLaunch_v10000'),
	(9, 'cuGraphLaunch'),
	(10, 'cudaLaunchKernel'),
	(11, 'waves'),
	(12, 'extra_eager_op');

INSERT INTO TARGET_INFO_CUDA_DEVICE (id, name, uuid) VALUES
	(0, 'NVIDIA B200', 'GPU-0000'),
	(1, 'NVIDIA B200', 'GPU-0001');
`)
	fmt.Fprintf(&sb, `
INSERT INTO PROCESSES (pid, globalPid, name, commandLine) VALUES
	(20, %d, 'sglang::scheduler_TP0', 'sglang::scheduler_TP0'),
	(21, %d, 'sglang::scheduler_TP1', 'sglang::scheduler_TP1');

INSERT INTO NVTX_EVENTS (start, end, text, textId) VALUES
	(2000000, 5000000, NULL, 11);

-- Both RUNTIME and DRIVER carry correlationId=10 to verify dedup (still 1 replay per rank).
INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME (start, end, globalTid, correlationId, nameId) VALUES
	(2100000, 2110000, %d, 10, 8),
	(2100000, 2110000, %d, 10, 8),
	(2490000, 2495000, %d, 11, 10),
	(2490000, 2495000, %d, 11, 10);

INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER (start, end, globalTid, correlationId, nameId) VALUES
	(2100000, 2110000, %d, 10, 9),
	(2100000, 2110000, %d, 10, 9);

INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL (start, end, deviceId, streamId, correlationId, globalPid, demangledName, shortName, graphId, graphNodeId) VALUES
	-- Warmup outside window
	(510000, 550000, 0, 7, 1, %d, 1, 1, 0, 0),
	(510000, 550000, 1, 7, 1, %d, 1, 1, 0, 0),
	-- TP0 inside window
	(2120000, 2220000, 0, 7, 10, %d, 2, 2, 9, 101),
	(2220000, 2370000, 0, 7, 10, %d, 3, 3, 9, 102),
	(2500000, 2700000, 0, 7, 11, %d, 4, 4, 0, 0),
	(2600000, 2750000, 0, 8, 12, %d, 5, 5, 0, 0),
	(3000000, 3100000, 0, 7, 13, %d, 6, 6, 0, 0),
	(3500000, 3620000, 0, 7, 14, %d, 7, 7, 0, 0),
	-- TP1 inside window
	(2120000, 2220000, 1, 7, 10, %d, 2, 2, 9, 101),
	(2220000, 2370000, 1, 7, 10, %d, 3, 3, 9, 102),
	(2500000, 2700000, 1, 7, 11, %d, 4, 4, 0, 0),
	(2600000, 2750000, 1, 8, 12, %d, 5, 5, 0, 0),
	(3040000, 3140000, 1, 7, 13, %d, 6, 6, 0, 0),
	(3560000, 3680000, 1, 7, 14, %d, 7, 7, 0, 0);
`,
		gpid0, gpid1,
		gtid0, gtid1, gtid0, gtid1,
		gtid0, gtid1,
		gpid0, gpid1,
		gpid0, gpid0, gpid0, gpid0, gpid0, gpid0,
		gpid1, gpid1, gpid1, gpid1, gpid1, gpid1,
	)

	if tp1ExtraEager {
		// Adds 1 extra eager kernel of 80 us on TP1 (4000000..4080000):
		// nsys TP1 eager_kernels = 5 (cudaprof = 4 -> -20.0%)
		// nsys TP1 gpu_busy_union_ms = 0.800 (cudaprof = 0.720 -> -10.0%)
		// nsys TP1 gpu_busy_sum_ms = 0.900 (cudaprof = 0.820 -> -8.9%)
		fmt.Fprintf(&sb, `
INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL (start, end, deviceId, streamId, correlationId, globalPid, demangledName, shortName, graphId, graphNodeId) VALUES
	(4000000, 4080000, 1, 7, 15, %d, 12, 12, 0, 0);
`, gpid1)
	}

	execSQLiteScript(t, dbPath, sb.String())
	return dbPath
}

func TestCompareNsysCLIExactMatchAndJSON(t *testing.T) {
	pprofPath := buildCompareNsysCapture(t)
	sqlitePath := buildNsysSQLite2026(t, false)

	// 1. JSON output with -window START:END and -rank-pattern.
	var jsonBuf bytes.Buffer
	if err := runCompareNsysCommand([]string{
		"-window", "2000000:5000000",
		"-rank-pattern", `TP\d+`,
		"-json",
		pprofPath, sqlitePath,
	}, &jsonBuf); err != nil {
		t.Fatalf("runCompareNsysCommand(-json): %v", err)
	}

	var rep CompareNsysReport
	if err := json.Unmarshal(jsonBuf.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal json: %v\n%s", err, jsonBuf.String())
	}
	if rep.Window != "2000000:5000000" || !rep.NsysWindowApplied {
		t.Fatalf("window = (%q, applied=%v), want (2000000:5000000, true)", rep.Window, rep.NsysWindowApplied)
	}
	if len(rep.NsysDevices) != 2 || rep.NsysDevices[0].Name != "NVIDIA B200" {
		t.Errorf("NsysDevices = %+v, want 2 NVIDIA B200 devices", rep.NsysDevices)
	}
	if len(rep.Ranks) != 2 {
		t.Fatalf("len(Ranks) = %d, want 2", len(rep.Ranks))
	}

	for i, wantRank := range []string{"TP0", "TP1"} {
		row := rep.Ranks[i]
		if row.Rank != wantRank || !row.Matched || row.Cudaprof == nil || row.Nsys == nil {
			t.Fatalf("row[%d] = %+v, want matched %s", i, row, wantRank)
		}
		for side, m := range map[string]*CompareNsysMetrics{"cudaprof": row.Cudaprof, "nsys": row.Nsys} {
			if m.GraphReplays != 1 {
				t.Errorf("%s %s GraphReplays = %d, want 1", wantRank, side, m.GraphReplays)
			}
			if m.GraphedKernels != 2 {
				t.Errorf("%s %s GraphedKernels = %d, want 2", wantRank, side, m.GraphedKernels)
			}
			if m.EagerKernels != 4 {
				t.Errorf("%s %s EagerKernels = %d, want 4", wantRank, side, m.EagerKernels)
			}
			if math.Abs(m.GPUBusyUnionMS-0.720) > 1e-6 {
				t.Errorf("%s %s GPUBusyUnionMS = %.6f, want 0.720", wantRank, side, m.GPUBusyUnionMS)
			}
			if math.Abs(m.GPUBusySumMS-0.820) > 1e-6 {
				t.Errorf("%s %s GPUBusySumMS = %.6f, want 0.820", wantRank, side, m.GPUBusySumMS)
			}
			if m.AllReduceCount != 2 {
				t.Errorf("%s %s AllReduceCount = %d, want 2", wantRank, side, m.AllReduceCount)
			}
			if math.Abs(m.AllReduceTotalMS-0.220) > 1e-6 {
				t.Errorf("%s %s AllReduceTotalMS = %.6f, want 0.220", wantRank, side, m.AllReduceTotalMS)
			}
		}
		if row.Delta.GraphReplaysPct == nil || *row.Delta.GraphReplaysPct != 0 {
			t.Errorf("%s GraphReplaysPct = %v, want 0", wantRank, row.Delta.GraphReplaysPct)
		}
		if row.Delta.GPUBusyUnionMSPct == nil || math.Abs(*row.Delta.GPUBusyUnionMSPct) > 1e-6 {
			t.Errorf("%s GPUBusyUnionMSPct = %v, want 0", wantRank, row.Delta.GPUBusyUnionMSPct)
		}
	}

	if !rep.Straggler.Agree {
		t.Errorf("Straggler.Agree = false, want true (%+v)", rep.Straggler)
	}
	if rep.Straggler.Cudaprof.Rank != "TP1" || rep.Straggler.Cudaprof.Count != 2 || rep.Straggler.Cudaprof.Barriers != 2 {
		t.Errorf("Straggler.Cudaprof = %+v, want TP1 2/2", rep.Straggler.Cudaprof)
	}
	if rep.Straggler.Nsys.Rank != "TP1" || rep.Straggler.Nsys.Count != 2 || rep.Straggler.Nsys.Barriers != 2 {
		t.Errorf("Straggler.Nsys = %+v, want TP1 2/2", rep.Straggler.Nsys)
	}
	if math.Abs(rep.Straggler.Cudaprof.MeanSkewMS-0.050) > 1e-6 {
		t.Errorf("Straggler.Cudaprof.MeanSkewMS = %.6f, want 0.050", rep.Straggler.Cudaprof.MeanSkewMS)
	}

	// 2. Table output with named window via -window-file (matches NVTX_EVENTS in nsys).
	winFile := filepath.Join(t.TempDir(), "windows.txt")
	if err := os.WriteFile(winFile, []byte("waves 2000000 5000000\n"), 0600); err != nil {
		t.Fatal(err)
	}
	var textBuf bytes.Buffer
	if err := runCompareNsysCommand([]string{
		"-window", "waves",
		"-window-file", winFile,
		"-rank-pattern", `TP\d+`,
		pprofPath, sqlitePath,
	}, &textBuf); err != nil {
		t.Fatalf("runCompareNsysCommand(table): %v", err)
	}
	out := textBuf.String()
	for _, want := range []string{
		"RANK", "METRIC", "CUDAPROF", "NSYS", "DELTA",
		"graph_replays", "graphed_kernels", "eager_kernels",
		"gpu_busy_union_ms", "gpu_busy_sum_ms",
		"all_reduce_count", "all_reduce_total_ms", "last_arriving",
		"+0.0%", "match",
		"last-arriving rank (dominant straggler):",
		"TP1 (2/2, 100.0%, mean skew 0.050 ms)",
		"verdict:  agree",
		"[nsys: window applied]",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("table output missing %q:\n%s", want, out)
		}
	}
}

func TestCompareNsysCLIDeltaFormatting(t *testing.T) {
	pprofPath := buildCompareNsysCapture(t)
	sqlitePath := buildNsysSQLite2026(t, true)

	var textBuf bytes.Buffer
	if err := runCompareNsysCommand([]string{
		"-window", "2000000:5000000",
		"-rank-pattern", `TP\d+`,
		pprofPath, sqlitePath,
	}, &textBuf); err != nil {
		t.Fatalf("runCompareNsysCommand: %v", err)
	}
	out := textBuf.String()
	// TP1 has eager_kernels 4 vs 5 (-20.0%), gpu_busy_union_ms 0.720 vs 0.800 (-10.0%),
	// gpu_busy_sum_ms 0.820 vs 0.900 (-8.9%).
	for _, want := range []string{"-20.0%", "-10.0%", "-8.9%"} {
		if !strings.Contains(out, want) {
			t.Errorf("delta output missing %q:\n%s", want, out)
		}
	}
}

func TestCompareNsysSchema2025GraphNodeIDOnly(t *testing.T) {
	// nsys 2025.3 schema: CUPTI_ACTIVITY_KIND_KERNEL has graphNodeId but NO graphId,
	// and NO PROCESSES table (aligns by deviceId fallback).
	pprofPath := buildCompareNsysCapture(t)
	dbPath := filepath.Join(t.TempDir(), "nsys-2025.sqlite")

	execSQLiteScript(t, dbPath, `
CREATE TABLE StringIds (
	id INTEGER NOT NULL PRIMARY KEY,
	value TEXT NOT NULL
);
CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
	start INTEGER NOT NULL,
	end INTEGER NOT NULL,
	globalTid INTEGER,
	correlationId INTEGER,
	nameId INTEGER NOT NULL
);
CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
	start INTEGER NOT NULL,
	end INTEGER NOT NULL,
	deviceId INTEGER NOT NULL,
	streamId INTEGER NOT NULL,
	correlationId INTEGER,
	demangledName INTEGER NOT NULL,
	shortName INTEGER NOT NULL,
	graphNodeId INTEGER
);

INSERT INTO StringIds (id, value) VALUES
	(1, 'decode_attn'),
	(2, 'decode_ffn'),
	(3, 'prefill_gemm'),
	(4, 'ncclDevKernel_AllReduce_Sum_bf16'),
	(5, 'cudaGraphLaunch');

INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME (start, end, globalTid, correlationId, nameId) VALUES
	(2100000, 2110000, NULL, 10, 5);

INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL (start, end, deviceId, streamId, correlationId, demangledName, shortName, graphNodeId) VALUES
	-- GPU 0: 2 graphed (via graphNodeId != 0), 2 eager (1 all-reduce)
	(2120000, 2220000, 0, 7, 10, 1, 1, 501),
	(2220000, 2370000, 0, 7, 10, 2, 2, 502),
	(2500000, 2700000, 0, 7, 11, 3, 3, NULL),
	(3000000, 3100000, 0, 7, 13, 4, 4, 0),
	-- GPU 1: 2 graphed (via graphNodeId != 0), 2 eager (1 all-reduce, arriving later)
	(2120000, 2220000, 1, 7, 10, 1, 1, 601),
	(2220000, 2370000, 1, 7, 10, 2, 2, 602),
	(2500000, 2700000, 1, 7, 11, 3, 3, NULL),
	(3050000, 3150000, 1, 7, 13, 4, 4, 0);
`)

	var buf bytes.Buffer
	if err := runCompareNsysCommand([]string{
		"-window", "2000000:5000000",
		"-rank-pattern", `TP\d+`,
		"-json",
		pprofPath, dbPath,
	}, &buf); err != nil {
		t.Fatalf("runCompareNsysCommand(2025 schema): %v", err)
	}
	var rep CompareNsysReport
	if err := json.Unmarshal(buf.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if len(rep.Ranks) != 2 || !rep.Ranks[0].Matched || !rep.Ranks[1].Matched {
		t.Fatalf("expected 2 device-matched ranks, got %+v", rep.Ranks)
	}
	if rep.Ranks[0].Nsys.GraphedKernels != 2 || rep.Ranks[0].Nsys.EagerKernels != 2 {
		t.Errorf("TP0 nsys graphed/eager = %d/%d, want 2/2", rep.Ranks[0].Nsys.GraphedKernels, rep.Ranks[0].Nsys.EagerKernels)
	}
	if !rep.Straggler.Agree {
		t.Errorf("expected straggler agreement across device-matched ranks (TP1 <-> gpu1), got %+v", rep.Straggler)
	}
}

func TestCompareNsysUnitHelpers(t *testing.T) {
	// 1. nsysOSPID decoding
	if got := nsysOSPID((1 << 48) | (12345 << 24) | 99); got != 12345 {
		t.Errorf("nsysOSPID(shifted tid) = %d, want 12345", got)
	}
	if got := nsysOSPID((1 << 48) | (678 << 24)); got != 678 {
		t.Errorf("nsysOSPID(shifted pid) = %d, want 678", got)
	}
	if got := nsysOSPID(42); got != 42 {
		t.Errorf("nsysOSPID(raw) = %d, want 42", got)
	}
	if got := nsysOSPID(0); got != 0 {
		t.Errorf("nsysOSPID(0) = %d, want 0", got)
	}

	// 2. isAllReduceKernel
	for _, name := range []string{
		"ncclDevKernel_AllReduce_Sum_bf16_RING_LL",
		"vllm::custom_all_reduce_kernel",
		"cross_device_reduce_2stage",
		"sglang_allreduce_fusion",
		"triton_all_reduce_f16",
	} {
		if !isAllReduceKernel(name) {
			t.Errorf("isAllReduceKernel(%q) = false, want true", name)
		}
	}
	for _, name := range []string{
		"ncclDevKernel_ReduceScatter_Sum_bf16",
		"nvjet_tst_128x128_64x4_2x1_v_bz_TNT",
		"fused_add_rmsnorm",
	} {
		if isAllReduceKernel(name) {
			t.Errorf("isAllReduceKernel(%q) = true, want false", name)
		}
	}

	// 3. pctDeltaPtr & formatPctDelta
	if got := formatPctDelta(pctDeltaPtr(0, 0)); got != "+0.0%" {
		t.Errorf("formatPctDelta(0, 0) = %q, want +0.0%%", got)
	}
	if got := formatPctDelta(pctDeltaPtr(5, 0)); got != "n/a" {
		t.Errorf("formatPctDelta(5, 0) = %q, want n/a", got)
	}
	if got := formatPctDelta(pctDeltaPtr(110, 100)); got != "+10.0%" {
		t.Errorf("formatPctDelta(110, 100) = %q, want +10.0%%", got)
	}
	if got := formatPctDelta(pctDeltaPtr(90, 100)); got != "-10.0%" {
		t.Errorf("formatPctDelta(90, 100) = %q, want -10.0%%", got)
	}

	// 4. Command registration & help
	cmd, ok := lookupCommand("compare-nsys")
	if !ok || cmd.name != "compare-nsys" {
		t.Fatalf("lookupCommand(compare-nsys) = (%+v, %v), want registered", cmd, ok)
	}
	var helpBuf bytes.Buffer
	if err := runCompareNsysCommand([]string{"-h"}, &helpBuf); err != nil {
		t.Fatalf("runCompareNsysCommand(-h): %v", err)
	}
	if !strings.Contains(helpBuf.String(), "cudaprof compare-nsys") {
		t.Errorf("help output = %q, want usage", helpBuf.String())
	}

	// 5. Missing CUPTI_ACTIVITY_KIND_KERNEL error via query seam
	pprofPath := buildCompareNsysCapture(t)
	emptyQuery := func(ctx context.Context, dbPath, sql string) ([]byte, error) {
		return []byte("[]"), nil
	}
	err := runCompareNsysCommandWithQuery(context.Background(), []string{pprofPath, "dummy.sqlite"}, &bytes.Buffer{}, emptyQuery)
	if err == nil || !strings.Contains(err.Error(), "missing CUPTI_ACTIVITY_KIND_KERNEL") {
		t.Errorf("err = %v, want missing CUPTI_ACTIVITY_KIND_KERNEL", err)
	}
}

func TestCompareNsysPython3FallbackParity(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 not available")
	}

	pprofPath := buildCompareNsysCapture(t)
	sqlitePath := buildNsysSQLite2026(t, true)
	winFile := filepath.Join(t.TempDir(), "windows.txt")
	if err := os.WriteFile(winFile, []byte("waves 2000000 5000000\n"), 0600); err != nil {
		t.Fatal(err)
	}

	// Force sqlite3 lookup to fail so resolveSQLiteQuery selects python3 fallback.
	noSQLite3 := func(file string) (string, error) {
		if file == "sqlite3" {
			return "", exec.ErrNotFound
		}
		return exec.LookPath(file)
	}
	pyQuery, err := resolveSQLiteQuery(context.Background(), noSQLite3)
	if err != nil {
		t.Fatalf("resolveSQLiteQuery(python3 fallback): %v", err)
	}

	// Verify read-only URI mode rejects writes and does not create missing DBs.
	if _, err := pyQuery(context.Background(), sqlitePath, "CREATE TABLE should_fail (x INTEGER);"); err == nil {
		t.Fatalf("expected write query on read-only python3 sqlite3 connection to fail")
	}
	missingDB := filepath.Join(t.TempDir(), "does-not-exist.sqlite")
	if _, err := pyQuery(context.Background(), missingDB, "SELECT 1;"); err == nil {
		t.Fatalf("expected query on missing DB to fail")
	}
	if _, statErr := os.Stat(missingDB); !os.IsNotExist(statErr) {
		t.Fatalf("read-only query created missing DB file %s", missingDB)
	}

	// Run both JSON and table modes via python3 fallback.
	jsonArgs := []string{
		"-window", "2000000:5000000",
		"-rank-pattern", `TP\d+`,
		"-json",
		pprofPath, sqlitePath,
	}
	tableArgs := []string{
		"-window", "waves",
		"-window-file", winFile,
		"-rank-pattern", `TP\d+`,
		pprofPath, sqlitePath,
	}

	var pyJSON, pyTable bytes.Buffer
	if err := runCompareNsysCommandWithQuery(context.Background(), jsonArgs, &pyJSON, pyQuery); err != nil {
		t.Fatalf("python3 fallback (-json): %v", err)
	}
	if err := runCompareNsysCommandWithQuery(context.Background(), tableArgs, &pyTable, pyQuery); err != nil {
		t.Fatalf("python3 fallback (table): %v", err)
	}

	// Validate python3 fallback report contents even if sqlite3 CLI is absent on host.
	var pyRep CompareNsysReport
	if err := json.Unmarshal(pyJSON.Bytes(), &pyRep); err != nil {
		t.Fatalf("unmarshal python3 fallback json: %v\n%s", err, pyJSON.String())
	}
	if len(pyRep.Ranks) != 2 || !pyRep.Straggler.Agree || len(pyRep.NsysDevices) != 2 {
		t.Fatalf("unexpected python3 fallback report: %+v", pyRep)
	}
	for _, want := range []string{"-20.0%", "-10.0%", "-8.9%", "[nsys: window applied]", "verdict:  agree"} {
		if !strings.Contains(pyTable.String(), want) {
			t.Errorf("python3 fallback table output missing %q:\n%s", want, pyTable.String())
		}
	}

	// When sqlite3 CLI is also installed, verify byte-for-byte identical output.
	if sqliteTool, err := exec.LookPath("sqlite3"); err == nil {
		cliQuery := sqlite3CLIQuery(sqliteTool)
		var cliJSON, cliTable bytes.Buffer
		if err := runCompareNsysCommandWithQuery(context.Background(), jsonArgs, &cliJSON, cliQuery); err != nil {
			t.Fatalf("sqlite3 CLI (-json): %v", err)
		}
		if err := runCompareNsysCommandWithQuery(context.Background(), tableArgs, &cliTable, cliQuery); err != nil {
			t.Fatalf("sqlite3 CLI (table): %v", err)
		}
		if pyJSON.String() != cliJSON.String() {
			t.Errorf("JSON output mismatch between python3 fallback and sqlite3 CLI:\n--- python3 ---\n%s\n--- sqlite3 ---\n%s", pyJSON.String(), cliJSON.String())
		}
		if pyTable.String() != cliTable.String() {
			t.Errorf("table output mismatch between python3 fallback and sqlite3 CLI:\n--- python3 ---\n%s\n--- sqlite3 ---\n%s", pyTable.String(), cliTable.String())
		}
	}
}

func TestCompareNsysSQLiteFallbackErrors(t *testing.T) {
	// 1. Neither sqlite3 nor python3 in PATH.
	noneFound := func(file string) (string, error) {
		return "", exec.ErrNotFound
	}
	_, err := resolveSQLiteQuery(context.Background(), noneFound)
	if err == nil {
		t.Fatal("resolveSQLiteQuery(noneFound) = nil, want error")
	}
	if !strings.Contains(err.Error(), "sqlite3") || !strings.Contains(err.Error(), "python3") {
		t.Errorf("error %q must name both sqlite3 and python3", err.Error())
	}

	// 2. sqlite3 absent and python3 lacks stdlib sqlite3 module.
	fakePy := filepath.Join(t.TempDir(), "python3")
	if err := os.WriteFile(fakePy, []byte("#!/bin/sh\necho \"ModuleNotFoundError: No module named '_sqlite3'\" >&2\nexit 1\n"), 0755); err != nil {
		t.Fatal(err)
	}
	brokenPy := func(file string) (string, error) {
		if file == "python3" {
			return fakePy, nil
		}
		return "", exec.ErrNotFound
	}
	_, err = resolveSQLiteQuery(context.Background(), brokenPy)
	if err == nil {
		t.Fatal("resolveSQLiteQuery(brokenPy) = nil, want error")
	}
	for _, want := range []string{"sqlite3", "python3", "_sqlite3"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q missing %q", err.Error(), want)
		}
	}

	// 3. Up-front failure in runCompareNsysCommand when PATH has neither tool
	// (must fail before attempting to open the capture file).
	t.Setenv("PATH", t.TempDir())
	err = runCompareNsysCommand([]string{"/nonexistent/capture.pprof", "/nonexistent/report.sqlite"}, &bytes.Buffer{})
	if err == nil {
		t.Fatal("runCompareNsysCommand with empty PATH = nil, want error")
	}
	if !strings.Contains(err.Error(), "sqlite3") || !strings.Contains(err.Error(), "python3") {
		t.Errorf("up-front error %q must name both sqlite3 and python3", err.Error())
	}
}
