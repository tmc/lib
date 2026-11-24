package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/iket/ring"
)

func TestCaptureIKETHelperProcess(t *testing.T) {
	if os.Getenv("CUDAPROF_PROTOCOL") == "" {
		return
	}
	mode := ""
	for i, arg := range os.Args {
		if arg == "--" && i+1 < len(os.Args) {
			mode = os.Args[i+1]
			break
		}
	}
	switch mode {
	case "write-one":
		out := os.Getenv("CUDAPROFILE_IKET_OUT")
		if out == "" {
			os.Exit(2)
		}
		trace := `{"schema_version":1,"device":"NVIDIA GB10","launches":[{"kernel_name":"megakernel","grid":[1,1,1],"block":[32,1,1],"events":[{"region_id":1,"region_name":"dma","block_x":0,"warp":0,"start_ts":1000,"end_ts":2000}]}]}` + "\n"
		if err := os.WriteFile(out, []byte(trace), 0600); err != nil {
			os.Exit(3)
		}
	case "write-two":
		dir := os.Getenv("CUDAPROFILE_IKET_OUT_DIR")
		if dir == "" {
			os.Exit(2)
		}
		for rank := 0; rank < 2; rank++ {
			trace := fmt.Sprintf(`{"schema_version":1,"device":"NVIDIA GB10","launches":[{"kernel_name":"megakernel_rank%d","grid":[1,1,1],"block":[32,1,1],"events":[{"region_id":1,"region_name":"dma","block_x":0,"warp":0,"rank":%d,"start_ts":%d,"end_ts":%d}]}]}`+"\n",
				rank, rank, 1000+rank*100, 2000+rank*100)
			name := filepath.Join(dir, fmt.Sprintf("rank%d.iket.json", rank))
			if err := os.WriteFile(name, []byte(trace), 0600); err != nil {
				os.Exit(3)
			}
		}
	case "write-nothing":
		// Intentionally write no IKET sidecar.
	}
	os.Exit(0)
}

func readCaptureAndManifest(t *testing.T, capturePath string) (*cudaprof.Capture, cudaprof.Manifest) {
	t.Helper()
	f, err := os.Open(capturePath)
	if err != nil {
		t.Fatalf("open capture: %v", err)
	}
	defer f.Close()
	cap, err := cudaprof.Read(f)
	if err != nil {
		t.Fatalf("cudacapture.Read: %v", err)
	}
	unpackDir := filepath.Join(t.TempDir(), "unpacked")
	if err := cudaprof.WriteDir(unpackDir, cap); err != nil {
		t.Fatalf("cudacapture.WriteDir: %v", err)
	}
	manifestBytes, err := os.ReadFile(filepath.Join(unpackDir, "manifest.json"))
	if err != nil {
		t.Fatalf("read manifest.json: %v", err)
	}
	var m cudaprof.Manifest
	if err := json.Unmarshal(manifestBytes, &m); err != nil {
		t.Fatalf("unmarshal manifest.json: %v", err)
	}
	return cap, m
}

func TestCaptureRecordIKETSidecar(t *testing.T) {
	t.Run("single_sidecar", func(t *testing.T) {
		tmp := t.TempDir()
		iketPath := filepath.Join(tmp, "trace.iket.json")
		outPath := filepath.Join(tmp, "capture.pprof")
		t.Setenv("CUDAPROFILE_IKET_OUT", iketPath)

		err := runCaptureCommand([]string{
			"--no-inject", "-o", outPath, "--",
			os.Args[0], "-test.run=TestCaptureIKETHelperProcess", "--", "write-one",
		})
		if err != nil {
			t.Fatalf("runCaptureCommand: %v", err)
		}
		wantBytes, err := os.ReadFile(iketPath)
		if err != nil {
			t.Fatalf("child did not write %s: %v", iketPath, err)
		}
		cap, manifest := readCaptureAndManifest(t, outPath)
		gotBytes, ok := cap.Files["trace.iket.json"]
		if !ok {
			t.Fatalf("cap.Files missing trace.iket.json; keys = %v", slices.Sorted(maps.Keys(cap.Files)))
		}
		if !bytes.Equal(gotBytes, wantBytes) {
			t.Fatalf("cap.Files[trace.iket.json] mismatch: got %d bytes, want %d bytes", len(gotBytes), len(wantBytes))
		}
		wantSum := fmt.Sprintf("%x", sha256.Sum256(wantBytes))
		if gotSum := manifest.SHA256["trace.iket.json"]; gotSum != wantSum {
			t.Fatalf("manifest.json sha256[trace.iket.json] = %q, want %q", gotSum, wantSum)
		}
		if got := manifest.Unavailable["iket"]; got != "" {
			t.Fatalf("unexpected code_unavailable[iket] = %q", got)
		}
	})

	t.Run("child_writes_nothing", func(t *testing.T) {
		tmp := t.TempDir()
		iketPath := filepath.Join(tmp, "missing.iket.json")
		outPath := filepath.Join(tmp, "capture.pprof")
		t.Setenv("CUDAPROFILE_IKET_OUT", iketPath)

		err := runCaptureCommand([]string{
			"--no-inject", "-o", outPath, "--",
			os.Args[0], "-test.run=TestCaptureIKETHelperProcess", "--", "write-nothing",
		})
		if err != nil {
			t.Fatalf("runCaptureCommand: %v", err)
		}
		cap, manifest := readCaptureAndManifest(t, outPath)
		const wantUnavailable = "iket: requested, none produced"
		if got := cap.CodeUnavailable["iket"]; got != wantUnavailable {
			t.Fatalf("cap.CodeUnavailable[iket] = %q, want %q", got, wantUnavailable)
		}
		if got := manifest.Unavailable["iket"]; got != wantUnavailable {
			t.Fatalf("manifest.json code_unavailable[iket] = %q, want %q", got, wantUnavailable)
		}
	})

	t.Run("glob_no_match", func(t *testing.T) {
		tmp := t.TempDir()
		globPattern := filepath.Join(tmp, "*.iket.json")
		outPath := filepath.Join(tmp, "capture.pprof")

		err := runCaptureCommand([]string{
			"--no-inject", "-iket", globPattern, "-o", outPath, "--",
			os.Args[0], "-test.run=TestCaptureIKETHelperProcess", "--", "write-nothing",
		})
		if err != nil {
			t.Fatalf("runCaptureCommand: %v", err)
		}
		cap, manifest := readCaptureAndManifest(t, outPath)
		const wantUnavailable = "iket: requested, none produced"
		if got := cap.CodeUnavailable["iket"]; got != wantUnavailable {
			t.Fatalf("cap.CodeUnavailable[iket] = %q, want %q", got, wantUnavailable)
		}
		if got := manifest.Unavailable["iket"]; got != wantUnavailable {
			t.Fatalf("manifest.json code_unavailable[iket] = %q, want %q", got, wantUnavailable)
		}
	})

	t.Run("glob_two_matches", func(t *testing.T) {
		tmp := t.TempDir()
		globPattern := filepath.Join(tmp, "*.iket.json")
		outPath := filepath.Join(tmp, "capture.pprof")
		t.Setenv("CUDAPROFILE_IKET_OUT_DIR", tmp)

		err := runCaptureCommand([]string{
			"--no-inject", "-iket", globPattern, "-o", outPath, "--",
			os.Args[0], "-test.run=TestCaptureIKETHelperProcess", "--", "write-two",
		})
		if err != nil {
			t.Fatalf("runCaptureCommand: %v", err)
		}
		cap, manifest := readCaptureAndManifest(t, outPath)
		for _, name := range []string{"rank0.iket.json", "rank1.iket.json"} {
			diskBytes, err := os.ReadFile(filepath.Join(tmp, name))
			if err != nil {
				t.Fatalf("read %s: %v", name, err)
			}
			gotBytes, ok := cap.Files[name]
			if !ok {
				t.Fatalf("cap.Files missing %s; keys = %v", name, slices.Sorted(maps.Keys(cap.Files)))
			}
			if !bytes.Equal(gotBytes, diskBytes) {
				t.Fatalf("cap.Files[%s] bytes mismatch", name)
			}
			wantSum := fmt.Sprintf("%x", sha256.Sum256(diskBytes))
			if gotSum := manifest.SHA256[name]; gotSum != wantSum {
				t.Fatalf("manifest.json sha256[%s] = %q, want %q", name, gotSum, wantSum)
			}
		}
		if got := manifest.Unavailable["iket"]; got != "" {
			t.Fatalf("unexpected code_unavailable[iket] = %q", got)
		}
	})
}

func writeSyntheticRingFile(t *testing.T, path string, events []ring.Event) {
	t.Helper()
	cfg := ring.Config{Rings: 1, Capacity: 4}
	buf, err := ring.NewBuffer(cfg)
	if err != nil {
		t.Fatalf("ring.NewBuffer: %v", err)
	}
	const (
		headerSize  = 32
		counterSize = 8
		seal        = 0x4c414553
	)
	le := binary.LittleEndian
	le.PutUint64(buf[headerSize:], uint64(len(events)))
	off0 := headerSize + counterSize
	for i, ev := range events {
		off := off0 + i*ring.EventSize
		le.PutUint64(buf[off+0:], ev.Start)
		le.PutUint64(buf[off+8:], ev.End)
		le.PutUint32(buf[off+16:], ev.SM)
		le.PutUint32(buf[off+20:], ev.Block)
		le.PutUint16(buf[off+24:], ev.ID)
		le.PutUint16(buf[off+26:], ev.Warp)
		le.PutUint32(buf[off+28:], seal)
	}
	if err := os.WriteFile(path, buf, 0600); err != nil {
		t.Fatalf("write ring %s: %v", path, err)
	}
}

func writeAllReduceWorkerJSON(t *testing.T, path string, spinNs, copyNs uint64) {
	t.Helper()
	tr := &iket.RingTrace{
		Events: []iket.Event{
			{Start: 1000, End: 1000 + spinNs, SM: 0, Block: 0, Warp: 0, ID: 1},
			{Start: 1000 + spinNs + 100, End: 1000 + spinNs + 100 + copyNs, SM: 0, Block: 0, Warp: 0, ID: 2},
		},
	}
	it, err := iket.FromSpanTrace(tr, "custom_all_reduce", [3]int{2, 1, 1}, [3]int{128, 1, 1}, map[uint16]string{
		1: "spin",
		2: "copy",
	})
	if err != nil {
		t.Fatalf("FromSpanTrace: %v", err)
	}
	var buf bytes.Buffer
	if err := it.WriteJSON(&buf); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0600); err != nil {
		t.Fatalf("write json %s: %v", path, err)
	}
}

func TestIKETSidecars_MultiProcessWorkersAttributed(t *testing.T) {
	scratch := t.TempDir()
	// Simulate 3 TP worker processes writing identically named all_reduce sidecars
	// inside their own process-<pid>-<gen>/ directories so they must not collide.
	type workerFixture struct {
		pid, gen uint64
		dev      int
		spinNs   uint64
		copyNs   uint64
		asRing   bool
	}
	fixtures := []workerFixture{
		{pid: 4101, gen: 1, dev: 0, spinNs: 4200, copyNs: 1100},
		{pid: 4102, gen: 1, dev: 1, spinNs: 7600, copyNs: 1200},
		{pid: 4102, gen: 2, dev: 1, spinNs: 1900, copyNs: 1300},
		{pid: 4103, gen: 1, dev: 2, spinNs: 5100, copyNs: 1400, asRing: true},
	}
	for _, wf := range fixtures {
		wdir := filepath.Join(scratch, fmt.Sprintf("process-%d-%d", wf.pid, wf.gen))
		if err := os.MkdirAll(wdir, 0700); err != nil {
			t.Fatal(err)
		}
		if wf.asRing {
			p := filepath.Join(wdir, fmt.Sprintf("dev%d-all_reduce.iket.ring", wf.dev))
			writeSyntheticRingFile(t, p, []ring.Event{
				{Start: 1000, End: 1000 + wf.spinNs, SM: 0, Block: 0, Warp: 0, ID: 1},
				{Start: 1000 + wf.spinNs + 100, End: 1000 + wf.spinNs + 100 + wf.copyNs, SM: 0, Block: 0, Warp: 0, ID: 2},
			})
			continue
		}
		p := filepath.Join(wdir, fmt.Sprintf("dev%d-all_reduce.iket.json", wf.dev))
		writeAllReduceWorkerJSON(t, p, wf.spinNs, wf.copyNs)
	}

	taken := map[string]bool{"capture-status.json": true}
	sidecars, requested := iketSidecars(captureResult{ScratchDir: scratch}, taken)
	if requested {
		t.Errorf("requested = true without CUDAPROFILE_IKET_OUT, want false")
	}
	if len(sidecars) != len(fixtures) {
		t.Fatalf("len(sidecars) = %d, want %d", len(sidecars), len(fixtures))
	}

	cap := &cudaprof.Capture{Files: make(map[string][]byte, len(sidecars))}
	for _, sc := range sidecars {
		data, err := os.ReadFile(sc.path)
		if err != nil {
			t.Fatalf("read sidecar %s: %v", sc.path, err)
		}
		cap.Files[sc.name] = data
	}

	sums, err := cudaprof.SummarizeMultiProcessIKET(cap)
	if err != nil {
		t.Fatalf("SummarizeMultiProcessIKET: %v", err)
	}
	if len(sums) != len(fixtures) {
		t.Fatalf("len(sums) = %d, want %d", len(sums), len(fixtures))
	}
	for i, wf := range fixtures {
		wantAttr := cudaprof.IKETAttribution{PID: wf.pid, Generation: wf.gen, DeviceID: wf.dev}
		if sums[i].Attribution != wantAttr {
			t.Errorf("sums[%d].Attribution = %+v, want %+v (name=%s)", i, sums[i].Attribution, wantAttr, sums[i].Name)
		}
		if !wf.asRing {
			byName := make(map[string]uint64, len(sums[i].Regions))
			for _, r := range sums[i].Regions {
				byName[r.Name] = r.TotalDurNs
			}
			if byName["spin"] != wf.spinNs || byName["copy"] != wf.copyNs {
				t.Errorf("worker %+v spin/copy = (%d, %d), want (%d, %d)", wantAttr, byName["spin"], byName["copy"], wf.spinNs, wf.copyNs)
			}
		}
	}
}
