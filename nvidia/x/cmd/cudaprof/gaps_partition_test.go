package main

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
)

// twoStreamJournal runs stream 13 at [10,20) and [30,40) us and stream 14 at
// [15,35) us, all in context 1 on device 0: the streams are busy together for
// 5 us twice.
func twoStreamJournal() []byte {
	b := newJournalBuilder()
	for i, k := range []struct {
		stream     uint32
		start, end uint64
	}{{13, 10_000, 20_000}, {14, 15_000, 35_000}, {13, 30_000, 40_000}} {
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "start": k.start, "end": k.end,
			"device": 0, "context": 1, "stream": k.stream, "correlation": i + 1,
		})
	}
	return b.finalize()
}

func TestGapsByPartition(t *testing.T) {
	path := filepath.Join(t.TempDir(), "split.pprof")
	writeTestCaptureFile(t, path, testCapture(map[string][]byte{"capture.journal": twoStreamJournal()}, completeStatus()))

	text := captureStdout(t, func() error { return runGapsCommand([]string{"--by", "partition", "--warmup-ms=0", path}) })
	for _, want := range []string{
		"partitions by stream: CUPTI stream id within its context and process generation; green-context identity and SM count are not recorded",
		"capture.journal         1 13                    2     0.020 ms   66.67%     0.010 ms     0.010 ms",
		"capture.journal         1 14                    1     0.020 ms   66.67%     0.010 ms     0.010 ms",
		"union of partition busy     0.030 ms  (the device active time)",
		"2 or more busy              0.010 ms  (33.33% of span, at most 2 at once)",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("text report missing %q:\n%s", want, text)
		}
	}

	out := captureStdout(t, func() error { return runGapsCommand([]string{"--by=partition", "--json", "--warmup-ms=0", path}) })
	var report GapReport
	if err := json.Unmarshal([]byte(out), &report); err != nil {
		t.Fatalf("json report: %v\n%s", err, out)
	}
	s := report.Devices[0].Overall
	p := s.Partitions
	if p == nil || len(p.Partitions) != 2 {
		t.Fatalf("json partitions = %+v\n%s", p, out)
	}
	if p.UnionNanos != s.ActiveNanos || p.ConcurrentNanos != 10_000 {
		t.Errorf("union %d concurrent %d, want device active %d and 10000", p.UnionNanos, p.ConcurrentNanos, s.ActiveNanos)
	}
	for _, q := range p.Partitions {
		if q.BusyNanos != 20_000 || q.IdleNanos != 10_000 || q.OverlapNanos != 10_000 {
			t.Errorf("stream %v: busy %d idle %d overlap %d, want 20000 10000 10000", q.Streams, q.BusyNanos, q.IdleNanos, q.OverlapNanos)
		}
	}
	if !strings.Contains(out, `"overlap_ns": 10000`) || !strings.Contains(out, `"concurrent_ns": 10000`) {
		t.Errorf("json field names changed:\n%s", out)
	}

	// The control: without --by the report carries no partitions.
	plain := captureStdout(t, func() error { return runGapsCommand([]string{"--warmup-ms=0", path}) })
	if strings.Contains(plain, "partitions by") {
		t.Errorf("partitions reported without --by:\n%s", plain)
	}
}

// TestGapsByPartitionColumns checks that the partition table's rows line up
// under its header whatever the journal is called. A capture names its
// journal after the worker process, which is longer than a fixed column.
func TestGapsByPartitionColumns(t *testing.T) {
	for _, journal := range []string{
		"capture.journal",
		"worker-process-4242-2762450634692775-capture.journal",
	} {
		t.Run(journal, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "split.pprof")
			writeTestCaptureFile(t, path, testCapture(map[string][]byte{journal: twoStreamJournal()}, completeStatus()))
			text := captureStdout(t, func() error { return runGapsCommand([]string{"--by", "partition", "--warmup-ms=0", path}) })
			// Each device section prints a table: a header and one row
			// per stream.
			var header string
			var headers, rows int
			for line := range strings.Lines(text) {
				line = strings.TrimRight(line, "\n")
				switch {
				case strings.HasPrefix(strings.TrimSpace(line), "journal ") && strings.Contains(line, " overlapped"):
					header = line
					headers++
				case header != "" && strings.Contains(line, journal):
					rows++
					if len(line) != len(header) {
						t.Errorf("row is %d bytes, header %d:\n%s\n%s", len(line), len(header), header, line)
					}
				}
			}
			if headers == 0 || rows != 2*headers {
				t.Fatalf("found %d tables and %d rows, want 2 rows each:\n%s", headers, rows, text)
			}
		})
	}
}
