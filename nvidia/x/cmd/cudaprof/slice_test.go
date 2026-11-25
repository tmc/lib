package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/journal"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	obs_cudaprof "github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func buildSliceTestCapture(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	const sessionHex = "0123456789abcdef0123456789abcdef"
	var sid [16]byte
	raw, _ := hex.DecodeString(sessionHex)
	copy(sid[:], raw)

	writeGen := func(pid, gen uint64, kernelPrefix string) {
		gdir := filepath.Join(dir, fmt.Sprintf("process-%d-%d", pid, gen))
		if err := os.MkdirAll(gdir, 0700); err != nil {
			t.Fatal(err)
		}
		j, err := journal.Create(filepath.Join(gdir, "capture.journal"), sid, journal.Options{})
		if err != nil {
			t.Fatal(err)
		}
		var seq uint64
		add := func(kind uint16, ts uint64, payload string) {
			seq++
			if err := j.Append(wire.Record{
				Kind:      kind,
				Payload:   []byte(payload),
				Sequence:  seq,
				Timestamp: ts,
				Identity:  wire.Identity{Session: sid, Process: pid, Generation: gen},
			}); err != nil {
				t.Fatal(err)
			}
		}
		add(wire.KindBootstrap, 100, `{"kind":"bootstrap"}`)
		add(wire.KindCapability, 110, `{"kind":"capability","clocks_unified":true,"device_active_note":true}`)
		add(wire.KindActivity, 120, `{"kind":"activity","subtype":"device_active"}`)

		// Warmup kernels outside [2000, 5000).
		for i := uint64(0); i < 3; i++ {
			st := 500 + i*200
			corr := uint32(10 + i)
			add(wire.KindAPI, st-10, fmt.Sprintf(`{"kind":"api","domain":"runtime","name":"cudaLaunchKernel","correlation":%d,"start":%d,"end":%d,"valid":true}`, corr, st-10, st-5))
			add(wire.KindActivity, st, fmt.Sprintf(`{"kind":"activity","subtype":"kernel","name":"%s_warmup","valid":true,"start":%d,"end":%d,"device":0,"stream":1,"correlation":%d}`, kernelPrefix, st, st+100, corr))
		}

		// NVTX range "decode" spanning [2000, 5000).
		add(wire.KindActivity, 2000, `{"kind":"activity","subtype":"marker","valid":true,"name":"decode","start":2000,"end":2000,"marker_id":1,"marker_flags":2,"process_id":1,"thread_id":1}`)
		for i := uint64(0); i < 2; i++ {
			st := 2500 + i*800
			corr := uint32(100 + i)
			add(wire.KindAPI, st-10, fmt.Sprintf(`{"kind":"api","domain":"runtime","name":"cudaLaunchKernel","correlation":%d,"start":%d,"end":%d,"valid":true}`, corr, st-10, st-5))
			add(wire.KindActivity, st, fmt.Sprintf(`{"kind":"activity","subtype":"kernel","name":"%s_decode","valid":true,"start":%d,"end":%d,"device":0,"stream":1,"correlation":%d}`, kernelPrefix, st, st+400, corr))
		}
		add(wire.KindActivity, 5000, `{"kind":"activity","subtype":"marker","valid":true,"name":"decode","start":5000,"end":5000,"marker_id":1,"marker_flags":4,"process_id":1,"thread_id":1}`)

		// Cooldown kernels after 5000.
		for i := uint64(0); i < 3; i++ {
			st := 7000 + i*300
			corr := uint32(200 + i)
			add(wire.KindAPI, st-10, fmt.Sprintf(`{"kind":"api","domain":"runtime","name":"cudaLaunchKernel","correlation":%d,"start":%d,"end":%d,"valid":true}`, corr, st-10, st-5))
			add(wire.KindActivity, st, fmt.Sprintf(`{"kind":"activity","subtype":"kernel","name":"%s_cooldown","valid":true,"start":%d,"end":%d,"device":0,"stream":1,"correlation":%d}`, kernelPrefix, st, st+100, corr))
		}

		add(wire.KindFinalized, 9000, `{"state":"collected","trigger":"exit","activity":8}`)
		if err := j.Close(); err != nil {
			t.Fatal(err)
		}
		hs, _ := json.Marshal(captureHandshake{
			Protocol:       captureProtocolVersion,
			Session:        sessionHex,
			Process:        pid,
			Generation:     gen,
			TransportReady: true,
		})
		if err := os.WriteFile(filepath.Join(gdir, "handshake.json"), hs, 0600); err != nil {
			t.Fatal(err)
		}
	}

	writeGen(4100, 1, "rank0")
	writeGen(4200, 1, "rank1")

	res := captureResult{
		Protocol:   captureProtocolVersion,
		Session:    sessionHex,
		State:      captureStateFinalized,
		TargetPID:  4100,
		ScratchDir: dir,
	}
	res = observeCaptureSession(res, dir, sessionHex, observeOptions{injectionRequested: true})
	if !res.CaptureSuccess || res.RunCompleteness != runComplete {
		t.Fatalf("fixture capture not complete: success=%v completeness=%q err=%q", res.CaptureSuccess, res.RunCompleteness, res.CaptureError)
	}
	outPath := filepath.Join(t.TempDir(), "full.pprof")
	if _, err := writeCapture(outPath, res, captureArtifactBudget{}); err != nil {
		t.Fatal(err)
	}
	return outPath
}

func TestSliceNamedWindowAndProcess(t *testing.T) {
	fullPath := buildSliceTestCapture(t)
	outDir := t.TempDir()

	// 1. Slice by named NVTX window across all processes.
	slicedPath := filepath.Join(outDir, "decode.pprof")
	var stdout bytes.Buffer
	if err := runSliceCommand([]string{"-window", "nvtx:decode", "-o", slicedPath, fullPath}, &stdout); err != nil {
		t.Fatalf("runSliceCommand(nvtx:decode): %v", err)
	}
	if !strings.Contains(stdout.String(), "wrote "+slicedPath) {
		t.Errorf("unexpected stdout: %q", stdout.String())
	}

	// Verify the multi-process sliced capture refuses un-filtered kernels (T3)
	// and yields only decode kernels when each process is selected (T4).
	if err := runKernelsCommand([]string{"-json", slicedPath}, &bytes.Buffer{}); err == nil {
		t.Fatalf("kernels on multi-process sliced capture without -process succeeded, want refusal")
	}
	for _, tc := range []struct {
		pid  string
		want string
	}{
		{"4100", "rank0_decode"},
		{"4200", "rank1_decode"},
	} {
		var kernelsOut bytes.Buffer
		if err := runKernelsCommand([]string{"-process", tc.pid, "-json", slicedPath}, &kernelsOut); err != nil {
			t.Fatalf("kernels -process %s on sliced capture: %v", tc.pid, err)
		}
		var kr KernelReport
		if err := json.Unmarshal(kernelsOut.Bytes(), &kr); err != nil {
			t.Fatalf("unmarshal kernels report (-process %s): %v", tc.pid, err)
		}
		if len(kr.Kernels) != 1 || kr.Kernels[0].Kernel != tc.want || kr.Kernels[0].Launches != 2 {
			t.Errorf("kernels -process %s = %+v, want 1 kernel %q with 2 launches", tc.pid, kr.Kernels, tc.want)
		}
	}

	// Verify sliced capture is smaller than full capture.
	fullStat, err := os.Stat(fullPath)
	if err != nil {
		t.Fatal(err)
	}
	slicedStat, err := os.Stat(slicedPath)
	if err != nil {
		t.Fatal(err)
	}
	if slicedStat.Size() >= fullStat.Size() {
		t.Errorf("sliced size %d >= full size %d", slicedStat.Size(), fullStat.Size())
	}

	// 2. Slice by window AND -process 4200.
	procPath := filepath.Join(outDir, "rank1-decode.pprof")
	stdout.Reset()
	if err := runSliceCommand([]string{"-window", "nvtx:decode", "-process", "4200", "-o", procPath, fullPath}, &stdout); err != nil {
		t.Fatalf("runSliceCommand(-process 4200): %v", err)
	}
	cap, err := readCapturePath(procPath)
	if err != nil {
		t.Fatal(err)
	}
	journalCount := 0
	for name := range cap.Files {
		if obs_cudaprof.IsJournalName(name) {
			journalCount++
			if strings.Contains(name, "4100") {
				t.Errorf("excluded process 4100 journal still present: %s", name)
			}
		}
	}
	if journalCount != 1 {
		t.Errorf("got %d journals in process-filtered slice, want 1", journalCount)
	}
	var kernelsOut bytes.Buffer
	if err := runKernelsCommand([]string{"-json", procPath}, &kernelsOut); err != nil {
		t.Fatalf("kernels on process-filtered slice: %v", err)
	}
	var kr KernelReport
	if err := json.Unmarshal(kernelsOut.Bytes(), &kr); err != nil {
		t.Fatal(err)
	}
	if len(kr.Kernels) != 1 || kr.Kernels[0].Kernel != "rank1_decode" {
		t.Errorf("process-filtered kernels = %+v, want only rank1_decode", kr.Kernels)
	}

	// 3. Slice by explicit numeric window.
	numPath := filepath.Join(outDir, "num.pprof")
	if err := runSliceCommand([]string{"-window", "2000..5000", "-o", numPath, fullPath}, &bytes.Buffer{}); err != nil {
		t.Fatalf("runSliceCommand(2000..5000): %v", err)
	}
	var procOut bytes.Buffer
	if err := runProcessesCommand([]string{"-json", numPath}, &procOut); err != nil {
		t.Fatalf("processes on sliced capture: %v", err)
	}

	// 4. Refusals on missing flags or unmatched process.
	if err := runSliceCommand([]string{"-window", "nvtx:decode", "-process", "9999", "-o", filepath.Join(outDir, "none.pprof"), fullPath}, &bytes.Buffer{}); err == nil {
		t.Error("expected error for unmatched -process 9999")
	}
	if err := runSliceCommand([]string{"-o", filepath.Join(outDir, "missing-win.pprof"), fullPath}, &bytes.Buffer{}); err == nil {
		t.Error("expected error when -window is omitted")
	}
	if err := runSliceCommand([]string{"-window", "nvtx:decode", fullPath}, &bytes.Buffer{}); err == nil {
		t.Error("expected error when -o is omitted")
	}
}
func TestGraphTraceOnlyObserveAndSlice(t *testing.T) {
	dir := t.TempDir()
	const sessionHex = "fedcba9876543210fedcba9876543210"
	var sid [16]byte
	raw, _ := hex.DecodeString(sessionHex)
	copy(sid[:], raw)

	const pid uint64 = 6161
	const gen uint64 = 1
	gdir := filepath.Join(dir, fmt.Sprintf("process-%d-%d", pid, gen))
	if err := os.MkdirAll(gdir, 0700); err != nil {
		t.Fatal(err)
	}
	j, err := journal.Create(filepath.Join(gdir, "capture.journal"), sid, journal.Options{})
	if err != nil {
		t.Fatal(err)
	}
	var seq uint64
	add := func(kind uint16, ts uint64, payload string) {
		seq++
		if err := j.Append(wire.Record{
			Kind:      kind,
			Payload:   []byte(payload),
			Sequence:  seq,
			Timestamp: ts,
			Identity:  wire.Identity{Session: sid, Process: pid, Generation: gen},
		}); err != nil {
			t.Fatal(err)
		}
	}
	add(wire.KindBootstrap, 100, `{"kind":"bootstrap","state":"bootstrapped"}`)
	add(wire.KindCapability, 101, `{"kind":"capability","activity":true,"graph_traces":true,"graph_trace_mode":"graph","clocks_unified":true}`)
	add(wire.KindActivity, 1000, `{"kind":"activity","subtype":"graph_trace","name":"","valid":true,"start":1000,"end":2000,"device":0,"context":1,"stream":7,"correlation":1,"graph_id":42}`)
	add(wire.KindActivity, 2500, `{"kind":"activity","subtype":"graph_trace","name":"","valid":true,"start":2500,"end":3500,"device":0,"context":1,"stream":7,"correlation":2,"graph_id":42}`)
	add(wire.KindFinalized, 4000, `{"state":"collected","trigger":"exit","activity":2,"dropped":0}`)
	if err := j.Close(); err != nil {
		t.Fatal(err)
	}
	hs, _ := json.Marshal(captureHandshake{
		Protocol:       captureProtocolVersion,
		Session:        sessionHex,
		Process:        pid,
		Generation:     gen,
		TransportReady: true,
	})
	if err := os.WriteFile(filepath.Join(gdir, "handshake.json"), hs, 0600); err != nil {
		t.Fatal(err)
	}

	res := captureResult{
		Protocol:   captureProtocolVersion,
		Session:    sessionHex,
		State:      captureStateFinalized,
		TargetPID:  int(pid),
		ScratchDir: dir,
	}
	res = observeCaptureSession(res, dir, sessionHex, observeOptions{injectionRequested: true})
	if !res.CaptureSuccess || res.RunCompleteness != runComplete {
		t.Fatalf("graph_trace-only capture not complete: success=%v completeness=%q activity=%d err=%q",
			res.CaptureSuccess, res.RunCompleteness, res.ActivityRecords, res.CaptureError)
	}
	if res.ActivityRecords != 2 {
		t.Fatalf("ActivityRecords = %d, want 2", res.ActivityRecords)
	}
	if res.Outcome != "" && res.Outcome != "collected" {
		t.Fatalf("Outcome = %q, want collected", res.Outcome)
	}

	inPath := filepath.Join(dir, "graph-only.pprof")
	if _, err := writeCapture(inPath, res, captureArtifactBudget{}); err != nil {
		t.Fatalf("writeCapture(graph_trace-only): %v", err)
	}
	outPath := filepath.Join(dir, "graph-only-sliced.pprof")
	var outBuf bytes.Buffer
	if err := runSliceCommand([]string{"-window", "1000..4000", "-o", outPath, inPath}, &outBuf); err != nil {
		t.Fatalf("runSliceCommand(graph_trace-only): %v", err)
	}
	if _, err := readCapturePath(outPath); err != nil {
		t.Fatalf("readCapturePath(sliced): %v", err)
	}
}
