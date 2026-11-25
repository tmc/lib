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
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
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

func TestSlicePreservesProvenanceAndMetadata(t *testing.T) {
	fullPath := buildSliceTestCapture(t)
	fullCap, err := readCapturePath(fullPath)
	if err != nil {
		t.Fatal(err)
	}

	wantProv := []byte(`{"device":"NVIDIA H200","compute_capability":"9.0","arch":"sm_90","sm_count":132,"producer_extension":{"kept":true}}`)
	wantManifest := []byte(`{"schema":"capture-manifest.v1","job":"gb300-proj-test"}`)
	wantNVML := []byte(`{"samples":[{"power_w":420.5}]}`)
	wantMeta := json.RawMessage(`{"workload":"decode-step","device":"NVIDIA H200"}`)

	fullCap.Files["capture-provenance.json"] = wantProv
	fullCap.Files["capture-manifest.json"] = wantManifest
	fullCap.Files["nvml-telemetry.json"] = wantNVML
	fullCap.Metadata = wantMeta
	// Strip existing embedded capture comments before re-writing the modified fixture.
	var userComments []string
	for _, c := range fullCap.Profile.Comments {
		if strings.HasPrefix(c, "#cudaprof:capture:") {
			continue
		}
		userComments = append(userComments, c)
	}
	fullCap.Profile.Comments = userComments

	outDir := t.TempDir()
	enrichedPath := filepath.Join(outDir, "enriched.pprof")
	f, err := os.Create(enrichedPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := obs_cudaprof.WriteLimits(f, fullCap, obs_cudaprof.Limits{}); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	// Slice with -process 4200 and verify provenance, sidecars, metadata, and advise -target gb300.
	slicedPath := filepath.Join(outDir, "sliced.pprof")
	if err := runSliceCommand([]string{"-window", "nvtx:decode", "-process", "4200", "-o", slicedPath, enrichedPath}, &bytes.Buffer{}); err != nil {
		t.Fatalf("runSliceCommand: %v", err)
	}
	slicedCap, err := readCapturePath(slicedPath)
	if err != nil {
		t.Fatalf("readCapturePath(sliced): %v", err)
	}
	if !bytes.Equal(slicedCap.Files["capture-provenance.json"], wantProv) {
		t.Errorf("capture-provenance.json = %q, want %q", slicedCap.Files["capture-provenance.json"], wantProv)
	}
	if !bytes.Equal(slicedCap.Files["capture-manifest.json"], wantManifest) {
		t.Errorf("capture-manifest.json = %q, want %q", slicedCap.Files["capture-manifest.json"], wantManifest)
	}
	if !bytes.Equal(slicedCap.Files["nvml-telemetry.json"], wantNVML) {
		t.Errorf("nvml-telemetry.json = %q, want %q", slicedCap.Files["nvml-telemetry.json"], wantNVML)
	}
	if !bytes.Equal(slicedCap.Metadata, wantMeta) {
		t.Errorf("Metadata = %q, want %q", slicedCap.Metadata, wantMeta)
	}

	report, err := advise.Analyze(slicedCap)
	if err != nil {
		t.Fatalf("advise.Analyze(sliced): %v", err)
	}
	if err := report.ProjectTo(slicedCap, "gb300"); err != nil {
		t.Fatalf("ProjectTo(gb300) on sliced capture: %v", err)
	}
	if report.Target == nil {
		t.Fatal("ProjectTo(gb300) left report.Target nil")
	}
	if report.Target.Product != "GB300" || report.Target.SourceProduct != "H200" {
		t.Errorf("ProjectTo(gb300) target=%q source=%q, want GB300 / H200", report.Target.Product, report.Target.SourceProduct)
	}
	if report.Target.SourceGBps <= 0 || report.Target.TargetGBps <= 0 {
		t.Errorf("ProjectTo(gb300) bandwidths source=%v target=%v, want >0", report.Target.SourceGBps, report.Target.TargetGBps)
	}

	// Verify fallback when capture-provenance.json is absent from input Files
	// but device provenance is present in capture-status.json capability.
	delete(fullCap.Files, "capture-provenance.json")
	fullCap.Metadata = nil
	if statusRaw, ok := fullCap.Files["capture-status.json"]; ok {
		var env map[string]map[string]any
		if err := json.Unmarshal(statusRaw, &env); err == nil && env["status"] != nil {
			env["status"]["capability"] = json.RawMessage(wantProv)
			if updated, err := json.Marshal(env); err == nil {
				fullCap.Files["capture-status.json"] = updated
			}
		}
	}
	noProvPath := filepath.Join(outDir, "no-prov.pprof")
	f2, err := os.Create(noProvPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := obs_cudaprof.WriteLimits(f2, fullCap, obs_cudaprof.Limits{}); err != nil {
		f2.Close()
		t.Fatal(err)
	}
	if err := f2.Close(); err != nil {
		t.Fatal(err)
	}
	fallbackSliced := filepath.Join(outDir, "fallback-sliced.pprof")
	if err := runSliceCommand([]string{"-window", "nvtx:decode", "-process", "4200", "-o", fallbackSliced, noProvPath}, &bytes.Buffer{}); err != nil {
		t.Fatalf("runSliceCommand(fallback): %v", err)
	}
	fallbackCap, err := readCapturePath(fallbackSliced)
	if err != nil {
		t.Fatalf("readCapturePath(fallback): %v", err)
	}
	if len(fallbackCap.Files["capture-provenance.json"]) == 0 {
		t.Fatal("expected capture-provenance.json synthesized from capability when absent")
	}
	fallbackReport, err := advise.Analyze(fallbackCap)
	if err != nil {
		t.Fatalf("advise.Analyze(fallback): %v", err)
	}
	if err := fallbackReport.ProjectTo(fallbackCap, "gb300"); err != nil {
		t.Fatalf("ProjectTo(gb300) on fallback sliced capture: %v", err)
	}
}

func TestSliceGraphTraceOnlyCapture(t *testing.T) {
	dir := t.TempDir()
	const sessionHex = "abcdef0123456789abcdef0123456789"
	var sid [16]byte
	raw, _ := hex.DecodeString(sessionHex)
	copy(sid[:], raw)

	gdir := filepath.Join(dir, "process-5100-1")
	cubin := []byte("test cubin")
	modDir := filepath.Join(gdir, "modules")
	if err := os.MkdirAll(modDir, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modDir, "module-0001.cubin"), cubin, 0600); err != nil {
		t.Fatal(err)
	}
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
			Identity:  wire.Identity{Session: sid, Process: 5100, Generation: 1},
		}); err != nil {
			t.Fatal(err)
		}
	}
	add(wire.KindBootstrap, 100, `{"kind":"bootstrap"}`)
	add(wire.KindCapability, 110, `{"kind":"capability","clocks_unified":true,"capture_range":"cudaProfilerApi","graph_traces":true,"graph_trace_mode":"graph","device_active_note":true}`)
	add(wire.KindActivity, 120, `{"kind":"activity","subtype":"device_active"}`)
	add(wire.KindModule, 130, `{"kind":"module","module_id":1,"module_size":10,"module_stored":true,"module_file":"modules/module-0001.cubin"}`)
	add(wire.KindActivity, 500, `{"kind":"activity","subtype":"capture_range","edge":"start","api":"cudaProfilerStart","index":1}`)

	// Warmup graph_trace outside [2000, 5000).
	add(wire.KindActivity, 600, `{"kind":"activity","subtype":"graph_trace","name":"","valid":true,"start":600,"end":900,"device":0,"context":1,"stream":2,"correlation":10,"graph_id":7}`)

	// NVTX range "decode" spanning [2000, 5000) with two graph_trace envelopes and no node kernels.
	add(wire.KindActivity, 2000, `{"kind":"activity","subtype":"marker","valid":true,"name":"decode","start":2000,"end":2000,"marker_id":1,"marker_flags":2,"process_id":5100,"thread_id":1}`)
	add(wire.KindAPI, 2490, `{"kind":"api","domain":"runtime","name":"cudaGraphLaunch","correlation":100,"start":2490,"end":2495,"valid":true}`)
	add(wire.KindActivity, 2500, `{"kind":"activity","subtype":"graph_trace","name":"","valid":true,"start":2500,"end":3000,"device":0,"context":1,"stream":2,"correlation":100,"graph_id":7}`)
	add(wire.KindAPI, 3490, `{"kind":"api","domain":"runtime","name":"cudaGraphLaunch","correlation":101,"start":3490,"end":3495,"valid":true}`)
	add(wire.KindActivity, 3500, `{"kind":"activity","subtype":"graph_trace","name":"","valid":true,"start":3500,"end":4100,"device":0,"context":1,"stream":2,"correlation":101,"graph_id":7}`)
	add(wire.KindActivity, 5000, `{"kind":"activity","subtype":"marker","valid":true,"name":"decode","start":5000,"end":5000,"marker_id":1,"marker_flags":4,"process_id":5100,"thread_id":1}`)

	// Cooldown graph_trace after 5000.
	add(wire.KindActivity, 6000, `{"kind":"activity","subtype":"graph_trace","name":"","valid":true,"start":6000,"end":6400,"device":0,"context":1,"stream":2,"correlation":200,"graph_id":7}`)
	add(wire.KindActivity, 6500, `{"kind":"activity","subtype":"capture_range","edge":"stop","api":"cudaProfilerStop","index":1}`)
	add(wire.KindFinalized, 7000, `{"state":"collected","trigger":"exit","activity":4}`)
	if err := j.Close(); err != nil {
		t.Fatal(err)
	}
	hs, _ := json.Marshal(captureHandshake{
		Protocol:       captureProtocolVersion,
		Session:        sessionHex,
		Process:        5100,
		Generation:     1,
		TransportReady: true,
	})
	if err := os.WriteFile(filepath.Join(gdir, "handshake.json"), hs, 0600); err != nil {
		t.Fatal(err)
	}

	res := captureResult{
		Protocol:   captureProtocolVersion,
		Session:    sessionHex,
		State:      captureStateFinalized,
		TargetPID:  5100,
		ScratchDir: dir,
	}
	res = observeCaptureSession(res, dir, sessionHex, observeOptions{injectionRequested: true})
	if !res.CaptureSuccess || res.Outcome != captureOutcomeCollected || res.RunCompleteness != runComplete {
		t.Fatalf("graph_trace-only fixture not collected/complete: success=%v outcome=%q completeness=%q err=%q", res.CaptureSuccess, res.Outcome, res.RunCompleteness, res.CaptureError)
	}
	if res.ActivityRecords != 4 {
		t.Fatalf("graph_trace-only ActivityRecords = %d, want 4", res.ActivityRecords)
	}

	outDir := t.TempDir()
	fullPath := filepath.Join(outDir, "graph-only.pprof")
	if _, err := writeCapture(fullPath, res, captureArtifactBudget{}); err != nil {
		t.Fatal(err)
	}
	fullCap, err := readCapturePath(fullPath)
	if err != nil {
		t.Fatal(err)
	}
	wantProv := []byte(`{"device":"NVIDIA GB10","compute_capability":"12.1","arch":"sm_121a"}`)
	fullCap.Files["capture-provenance.json"] = wantProv
	var userComments []string
	for _, c := range fullCap.Profile.Comments {
		if strings.HasPrefix(c, "#cudaprof:capture:") {
			continue
		}
		userComments = append(userComments, c)
	}
	fullCap.Profile.Comments = userComments
	enrichedPath := filepath.Join(outDir, "graph-only-prov.pprof")
	f, err := os.Create(enrichedPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := obs_cudaprof.WriteLimits(f, fullCap, obs_cudaprof.Limits{}); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		name   string
		window string
	}{
		{name: "nvtx", window: "nvtx:decode"},
		{name: "explicit", window: "2000..5000"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			slicedPath := filepath.Join(outDir, "sliced-"+tc.name+".pprof")
			var stdout bytes.Buffer
			if err := runSliceCommand([]string{"-window", tc.window, "-o", slicedPath, enrichedPath}, &stdout); err != nil {
				t.Fatalf("runSliceCommand(%s): %v", tc.window, err)
			}
			slicedCap, err := readCapturePath(slicedPath)
			if err != nil {
				t.Fatalf("readCapturePath(sliced): %v", err)
			}
			if !bytes.Equal(slicedCap.Files["capture-provenance.json"], wantProv) {
				t.Errorf("capture-provenance.json = %q, want %q", slicedCap.Files["capture-provenance.json"], wantProv)
			}
			status, records, err := decodeSliceInput(slicedCap, 0, 0)
			if err != nil {
				t.Fatalf("decodeSliceInput(sliced): %v", err)
			}
			if len(status.Modules) != 1 || !status.Modules[0].Stored {
				t.Fatalf("graph-only slice lost module: %+v", status.Modules)
			}
			var gotCubin []byte
			for name, data := range slicedCap.Files {
				if strings.HasSuffix(name, "module-0001.cubin") {
					gotCubin = data
				}
			}
			if !bytes.Equal(gotCubin, cubin) {
				t.Errorf("graph-only slice cubin = %q, want %q", gotCubin, cubin)
			}
			if status.ActivityRecords != 2 {
				t.Errorf("sliced status.ActivityRecords = %d, want 2", status.ActivityRecords)
			}
			if status.Outcome != captureOutcomeCollected || !status.CaptureSuccess {
				t.Errorf("sliced status outcome=%q success=%v, want collected/true", status.Outcome, status.CaptureSuccess)
			}
			if len(records.Activities) != 0 {
				t.Errorf("sliced records.Activities = %d, want 0 (graph_trace-only)", len(records.Activities))
			}
			if len(records.Graphs) != 2 {
				t.Fatalf("sliced records.Graphs = %d, want 2", len(records.Graphs))
			}
			if records.Graphs[0].Start != 2500 || records.Graphs[0].End != 3000 || records.Graphs[0].GraphID != 7 {
				t.Errorf("sliced graph[0] = %+v, want start=2500 end=3000 graph_id=7", records.Graphs[0])
			}
			if records.Graphs[1].Start != 3500 || records.Graphs[1].End != 4100 || records.Graphs[1].GraphID != 7 {
				t.Errorf("sliced graph[1] = %+v, want start=3500 end=4100 graph_id=7", records.Graphs[1])
			}
		})
	}
}

func TestSlicePrunesUnreferencedCubins(t *testing.T) {
	dir := t.TempDir()
	const sessionHex = "11112222333344445555666677778888"
	var sid [16]byte
	raw, _ := hex.DecodeString(sessionHex)
	copy(sid[:], raw)

	gdir := filepath.Join(dir, "process-6100-1")
	modDir := filepath.Join(gdir, "modules")
	if err := os.MkdirAll(modDir, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modDir, "module-0001.cubin"), bytes.Repeat([]byte("A"), 2048), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modDir, "module-0002.cubin"), bytes.Repeat([]byte("B"), 4096), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modDir, "module-0003.cubin"), bytes.Repeat([]byte("C"), 4096), 0600); err != nil {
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
			Identity:  wire.Identity{Session: sid, Process: 6100, Generation: 1},
		}); err != nil {
			t.Fatal(err)
		}
	}
	add(wire.KindBootstrap, 100, `{"kind":"bootstrap"}`)
	add(wire.KindCapability, 110, `{"kind":"capability","clocks_unified":true,"modules":"collected","device_active_note":true}`)
	add(wire.KindActivity, 120, `{"kind":"activity","subtype":"device_active"}`)
	add(wire.KindModule, 130, `{"kind":"module","module_id":1,"module_size":2048,"module_stored":true,"module_file":"modules/module-0001.cubin"}`)
	add(wire.KindModule, 131, `{"kind":"module","module_id":2,"module_size":4096,"module_stored":true,"module_file":"modules/module-0002.cubin"}`)
	add(wire.KindModule, 132, `{"kind":"module","module_id":3,"module_size":4096,"module_stored":true,"module_file":"modules/module-0003.cubin"}`)
	// Module 1 used outside window [2000, 4000).
	add(wire.KindActivity, 500, `{"kind":"activity","subtype":"kernel","name":"warmup_k","valid":true,"start":500,"end":800,"device":0,"stream":1,"correlation":1,"module_id":1}`)
	// Module 2 used inside window [2000, 4000).
	add(wire.KindActivity, 2500, `{"kind":"activity","subtype":"kernel","name":"decode_k","valid":true,"start":2500,"end":3000,"device":0,"stream":1,"correlation":2,"module_id":2}`)
	// Module 3 never used.
	add(wire.KindFinalized, 5000, `{"state":"collected","trigger":"exit","activity":2}`)
	if err := j.Close(); err != nil {
		t.Fatal(err)
	}
	hs, _ := json.Marshal(captureHandshake{
		Protocol:       captureProtocolVersion,
		Session:        sessionHex,
		Process:        6100,
		Generation:     1,
		TransportReady: true,
	})
	if err := os.WriteFile(filepath.Join(gdir, "handshake.json"), hs, 0600); err != nil {
		t.Fatal(err)
	}

	res := captureResult{
		Protocol:   captureProtocolVersion,
		Session:    sessionHex,
		State:      captureStateFinalized,
		TargetPID:  6100,
		ScratchDir: dir,
	}
	res = observeCaptureSession(res, dir, sessionHex, observeOptions{injectionRequested: true})
	outDir := t.TempDir()
	fullPath := filepath.Join(outDir, "full-cubins.pprof")
	if _, err := writeCapture(fullPath, res, captureArtifactBudget{}); err != nil {
		t.Fatal(err)
	}
	slicedPath := filepath.Join(outDir, "sliced-cubins.pprof")
	if err := runSliceCommand([]string{"-window", "2000..4000", "-o", slicedPath, fullPath}, &bytes.Buffer{}); err != nil {
		t.Fatalf("runSliceCommand: %v", err)
	}
	slicedCap, err := readCapturePath(slicedPath)
	if err != nil {
		t.Fatal(err)
	}
	var cubinFiles []string
	for name := range slicedCap.Files {
		if strings.HasSuffix(name, ".cubin") {
			cubinFiles = append(cubinFiles, name)
		}
	}
	if len(cubinFiles) != 1 || !strings.Contains(cubinFiles[0], "module-0002.cubin") {
		t.Errorf("sliced cubin files = %v, want only module-0002.cubin", cubinFiles)
	}
	status, _, err := decodeSliceInput(slicedCap, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(status.Modules) != 1 || status.Modules[0].ID != 2 {
		t.Errorf("sliced status.Modules = %+v, want only module_id 2", status.Modules)
	}
	if status.ModuleCode != nil && status.ModuleCode.StoredModules != 1 {
		t.Errorf("sliced status.ModuleCode.StoredModules = %d, want 1", status.ModuleCode.StoredModules)
	}
}
