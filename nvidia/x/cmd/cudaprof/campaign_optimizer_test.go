package main

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

func TestOptimizerCampaignEvidence(t *testing.T) {
	o := testCampaignOptions(t)
	root := filepath.Dir(o.dir)
	write := func(name string, data []byte) string {
		t.Helper()
		path := filepath.Join(root, name)
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	basePTX := []byte(".version 9.4\n.target sm_103a\n.address_size 64\n.visible .entry k() { ret; }")
	base := write("base.ptx", basePTX)
	target := filepath.Join(root, "target.ptx")
	baseImage, targetImage := optimizerCampaignCubins(t)
	baseModule := write("base.cubin", baseImage)
	targetModule := write("target.cubin", targetImage)
	args := []string{
		"-o", o.dir, "-manifest", o.manifest,
		"-base", "true " + baseModule, "-target", "true " + targetModule,
		"-expected-output", o.expected,
		"-stamp-file", "source=" + o.expected, "-stamp-file", "input=" + o.expected,
		"-stamp-file", "base_ptx=" + base, "-stamp-file", "target_ptx=" + target,
		"-stamp-file", "base_cubin=" + baseModule, "-stamp-file", "target_cubin=" + targetModule,
		"-blocks", "6", "-domain", "driver", "-iteration-marker", "boundary",
		"-base-expect-markers", "3", "-target-expect-markers", "3", "-skip-iterations", "0",
		"--", "--inject", o.agent, "--metrics", "off",
	}
	marshal := func(v any) []byte {
		t.Helper()
		data, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	seed, err := BuildKernelReport(KernelReportInput{
		KernelName: "k", DeviceName: "fixture GPU", Arch: "sm_103a",
		Counters: map[string]float64{
			"gpu__time_duration.sum":                              120,
			"dram__throughput.avg.pct_of_peak_sustained_elapsed":  5,
			"smsp__issue_active.avg.pct_of_peak_sustained_active": 10,
			"sm__warps_active.avg.pct_of_peak_sustained_active":   8,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	proposal, err := kernelfuzz.ProposeOptimizerCandidate(t.Context(), kernelfuzz.GateRequest{
		KernelName: "k", TargetArch: "sm_103a", PTX: basePTX,
	}, marshal(seed), nil, baseImage, 64, args)
	if err != nil {
		t.Fatal(err)
	}
	targetPTX := []byte(proposal.CandidatePTX)
	write("target.ptx", targetPTX)
	for i, arg := range proposal.CampaignArgs {
		if arg == "true "+targetModule {
			proposal.CampaignArgs[i] = arg + " changed-input"
			if _, err := parseOptimizerCampaign(marshal(proposal), io.Discard); err == nil ||
				!strings.Contains(err.Error(), "same command") {
				t.Fatalf("different workload: %v", err)
			}
			proposal.CampaignArgs[i] = arg
		}
	}
	planBytes := marshal(proposal)
	planPath := write("plan.json", planBytes)
	t.Run("compiler witness and inherited group", func(t *testing.T) {
		var plan optimizerCampaignPlan
		if err := json.Unmarshal(planBytes, &plan); err != nil {
			t.Fatal(err)
		}
		stage := &plan.Candidate.Stage1
		stage.KernelName, stage.Cubin = "BatchArgmax", campaignDigest(targetImage)
		witness := []byte("compiler receipt bytes")
		path := write("compiler.json", witness)
		plan.CompilerReceipt = campaignDigest(witness)
		if _, err := parseOptimizerCampaign(marshal(plan), io.Discard); err == nil || !strings.Contains(err.Error(), "requires the compiler receipt stamp") {
			t.Fatalf("missing compiler stamp: %v", err)
		}
		plan.CampaignArgs = append([]string{"-stamp-file", "compiler_receipt=" + path}, plan.CampaignArgs...)
		if _, err := parseOptimizerCampaign(marshal(plan), io.Discard); err == nil || !strings.Contains(err.Error(), "--process-group=inherited") {
			t.Fatalf("default capture group: %v", err)
		}
		plan.CampaignArgs = append(plan.CampaignArgs, "--process-group=inherited")
		if _, err := parseOptimizerCampaign(marshal(plan), io.Discard); err != nil {
			t.Fatal(err)
		}
		write("compiler.json", []byte("different bytes"))
		if _, err := parseOptimizerCampaign(marshal(plan), io.Discard); err == nil || !strings.Contains(err.Error(), "compiler_receipt differs") {
			t.Fatalf("changed compiler witness: %v", err)
		}
	})
	parsed, err := parseOptimizerCampaign(planBytes, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	o.commands, o.stamps, o.optimizer = parsed.commands, parsed.stamps, parsed.optimizer
	o.measure = o.measureCapture
	const gpu, device, driver, cuda = "GPU-test", "fixture GPU", "fixture driver", "fixture CUDA"
	hardware := &cudaprof.SystemInfo{UUID: gpu, GPUName: device, DriverVersion: driver, CUDADriverVersion: cuda}
	run := o.run
	sequence := 0
	o.run = func(ctx context.Context, j campaignJob) error {
		if err := run(ctx, j); err != nil {
			return err
		}
		if j.Capture == "" {
			return nil
		}
		sequence++
		arm := 0
		if j.Command[1] == targetModule {
			arm = 1
		}
		journal := newProcessJournalBuilder(123, 2)
		for i := range 3 {
			at := 100 + sequence + i*(50-5*arm)
			journal.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "name": "boundary", "valid": true,
				"start": at, "end": at + 1, "correlation": 2*i + 1,
			})
			journal.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "name": "k", "valid": true,
				"start": at + 1, "end": at + 20, "correlation": 2*i + 2, "module_id": 12,
				"grid_x": 8, "grid_y": 1, "grid_z": 1, "block_x": 32, "block_y": 1, "block_z": 1,
			})
		}
		image := [2][]byte{baseImage, targetImage}[arm]
		status := completeStatus()
		status["metrics"] = &captureMetrics{Requested: metricsOff}
		cap := testCapture(map[string][]byte{"capture.journal": journal.finalize(), "workload.cubin": image}, status)
		cap.SystemInfo = hardware
		cap.Modules = []cudaprof.Module{{ID: "workload", DriverID: 12, ImageSHA256: campaignDigest(image),
			Code: cudaprof.CodeFiles{CUBIN: "workload.cubin"}}}
		var archive bytes.Buffer
		if err := cudaprof.Write(&archive, cap); err != nil {
			return err
		}
		return os.WriteFile(j.Capture, archive.Bytes(), 0600)
	}

	var out bytes.Buffer
	if err := runCampaign(o, &out, io.Discard); err != nil {
		t.Fatal(err)
	}
	var campaign campaignReport
	if err := json.Unmarshal(out.Bytes(), &campaign); err != nil {
		t.Fatal(err)
	}
	campaignPath := filepath.Join(o.dir, "campaign.json")
	reports := optimizerReportSet{
		CampaignSHA256: campaignDigest(out.Bytes()), DeviceName: device,
		DriverVersion: driver, CUDAVersion: cuda,
	}
	var firstCapture string
	var baseline, candidate [][]byte
	for _, block := range campaign.Blocks {
		for _, run := range block.Runs {
			if !run.Profiled {
				continue
			}
			if firstCapture == "" {
				firstCapture = run.Capture
			}
			arm := 0
			if run.Arm == "G1" || run.Arm == "G2" {
				arm = 1
			}
			i := len(reports.Trials)
			cap, _ := trialCapture(t, func(activity map[string]any, m *captureMetrics) {
				activity["end"] = 150 + []int{110, 60}[arm] + i
				m.Names = []string{
					"dram__throughput.avg.pct_of_peak_sustained_elapsed",
					"smsp__issue_active.avg.pct_of_peak_sustained_active",
					"sm__warps_active.avg.pct_of_peak_sustained_active",
				}
				m.Kernels[0].Sets[0].Values = [2][]float64{{5, 10, 8}, {5, 95, 85}}[arm]
			})
			cap.SystemInfo.GPUName = reports.DeviceName
			cap.SystemInfo.DriverVersion = reports.DriverVersion
			cap.SystemInfo.CUDADriverVersion = reports.CUDAVersion
			artifact := [2][]byte{baseImage, targetImage}[arm]
			cap.Files[cap.Modules[0].Code.CUBIN] = artifact
			cap.Modules[0].ImageSHA256 = campaignDigest(artifact)

			var envelope map[string]json.RawMessage
			var status map[string]json.RawMessage
			if err := json.Unmarshal(cap.Files["capture-status.json"], &envelope); err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(envelope["status"], &status); err != nil {
				t.Fatal(err)
			}
			status["target_environment"] = marshal(targetEnvironment{
				Command: run.Command, Executable: &executableIdentity{SHA256: campaign.ArtifactSHA256["base_binary"]},
			})
			status["output_digest"] = marshal(run.OutputSHA256)
			status["modules"] = marshal([]captureModule{{ID: 12, Stored: true, SHA256: cap.Modules[0].ImageSHA256, File: "module.cubin"}})
			envelope["status"] = marshal(status)
			cap.Files["capture-status.json"] = marshal(envelope)
			var archive bytes.Buffer
			if err := cudaprof.Write(&archive, cap); err != nil {
				t.Fatal(err)
			}
			capturePath := write(filepath.Base(run.Capture)+".diagnostic", archive.Bytes())
			var report bytes.Buffer
			if err := runKernelCLI([]string{"kernel", "trial", "-kernel", "k", "-arch", "sm_103a",
				"-module-sha256", cap.Modules[0].ImageSHA256, capturePath}, &report); err != nil {
				t.Fatalf("trial %d producer: %v", i+1, err)
			}
			data := report.Bytes()
			if arm == 0 {
				baseline = append(baseline, data)
			} else {
				candidate = append(candidate, data)
			}
			path := write(filepath.Base(run.Capture)+".json", data)
			reports.Trials = append(reports.Trials, optimizerTrialReport{
				CaptureSHA256: run.CaptureSHA256, Report: filepath.Base(path), ReportSHA256: campaignDigest(data),
				DiagnosticCapture: filepath.Base(capturePath),
			})
		}
	}
	manifest := write("reports.json", marshal(reports))
	export := func() ([]byte, error) {
		var out bytes.Buffer
		err := runCampaignEvidence([]string{"-campaign", campaignPath, "-plan", planPath,
			"-reports", manifest}, &out, io.Discard)
		return out.Bytes(), err
	}

	data, err := export()
	if err != nil {
		t.Fatal(err)
	}
	evidence, err := benchfmt.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if len(evidence.Samples) != 24 {
		t.Fatalf("got %d samples, want 24", len(evidence.Samples))
	}
	for i, sample := range evidence.Samples {
		id := []string{"A", "B", "B", "A"}[i%4]
		wantPTX := proposal.BaselinePTXSHA256
		wantCubin := campaignDigest(baseImage)
		if id == "B" {
			wantPTX = proposal.Candidate.Stage1.PTXSHA256
			wantCubin = campaignDigest(targetImage)
		}
		if p := sample.Provenance; p["arm"] != id || p["ptx_sha256"] != wantPTX || p["cubin_sha256"] != wantCubin ||
			p["limiter_report_sha256"] != reports.Trials[i].ReportSHA256 ||
			p["capture_sha256"] != reports.Trials[i].CaptureSHA256 ||
			p["campaign_sha256"] != reports.CampaignSHA256 || p["diagnostic_capture_sha256"] == "" {
			t.Errorf("trial %d wrong provenance: %v", i, p)
		}
	}
	if got, err := kernelfuzz.ImportCudaprofReceipt(data, nil, "k"); got != nil || err == nil ||
		!strings.Contains(err.Error(), "requires the planned optimizer") {
		t.Fatalf("generic import of planned campaign = %+v, %v", got, err)
	}

	request := kernelfuzz.GateRequest{KernelName: "k", TargetArch: "sm_103a", PTX: targetPTX, Threads: 32, CTAsPerSM: 1}
	entry, err := proposal.Evaluate(t.Context(), request, data, nil, baseline, candidate)
	if err != nil || entry.Verdict != kernelfuzz.PendingGPU ||
		!strings.Contains(entry.Reason, "independent site window verification required") {
		t.Fatalf("promotion without independent verification = %+v, %v", entry, err)
	}

	for _, path := range []string{firstCapture, filepath.Join(root, reports.Trials[0].Report),
		base, target, baseModule, targetModule} {
		old, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, append(old, '\n'), 0600); err != nil {
			t.Fatal(err)
		}
		if data, err := export(); len(data) != 0 || err == nil {
			t.Errorf("changed %s exported %d bytes, error %v", path, len(data), err)
		}
		if err := os.WriteFile(path, old, 0600); err != nil {
			t.Fatal(err)
		}
	}

	firstReport := reports.Trials[0].Report
	var changedReport KernelProfileReport
	if err := json.Unmarshal(baseline[0], &changedReport); err != nil {
		t.Fatal(err)
	}
	changedReport.TrialEvidence.DeviceNanos++
	changed := marshal(changedReport)
	write(firstReport, changed)
	reports.Trials[0].ReportSHA256 = campaignDigest(changed)
	write("reports.json", marshal(reports))
	if data, err := export(); len(data) != 0 || err == nil || !strings.Contains(err.Error(), "differs from the report rebuilt") {
		t.Fatalf("rehashed modified report exported %d bytes, error %v", len(data), err)
	}
	write(firstReport, baseline[0])
	reports.Trials[0].ReportSHA256 = campaignDigest(baseline[0])

	originalDiagnostic := reports.Trials[0].DiagnosticCapture
	reports.Trials[0].DiagnosticCapture = reports.Trials[1].DiagnosticCapture
	write("reports.json", marshal(reports))
	if data, err := export(); len(data) != 0 || err == nil {
		t.Fatalf("misbound diagnostic exported %d bytes, error %v", len(data), err)
	}
	reports.Trials[0].DiagnosticCapture = originalDiagnostic

	originalCapture := campaign.Blocks[0].Runs[3].CaptureSHA256
	originalCampaignSHA := reports.CampaignSHA256
	campaign.Blocks[0].Runs[3].CaptureSHA256 = reports.Trials[0].CaptureSHA256
	reports.Trials[1].CaptureSHA256 = reports.Trials[0].CaptureSHA256
	modified := marshal(campaign)
	write(filepath.Join("runs", "campaign.json"), modified)
	reports.CampaignSHA256 = campaignDigest(modified)
	write("reports.json", marshal(reports))
	if data, err := export(); len(data) != 0 || err == nil || !strings.Contains(err.Error(), "repeats a retained capture") {
		t.Fatalf("reused capture exported %d bytes, error %v", len(data), err)
	}
	write(filepath.Join("runs", "campaign.json"), out.Bytes())
	reports.CampaignSHA256 = originalCampaignSHA
	reports.Trials[1].CaptureSHA256 = originalCapture

	reports.Trials[0], reports.Trials[1] = reports.Trials[1], reports.Trials[0]
	write("reports.json", marshal(reports))
	if data, err := export(); len(data) != 0 || err == nil || !strings.Contains(err.Error(), "bound capture") {
		t.Fatalf("reordered trials exported %d bytes, error %v", len(data), err)
	}
}

// The checked-in NVIDIA cubin supplies the real target, text and resource
// sections. A test-only section name stands in for host ABI metadata, which
// is absent from the fixture. These images are never loaded on a GPU.
func optimizerCampaignCubins(t *testing.T) ([]byte, []byte) {
	t.Helper()
	raw, err := os.ReadFile("../../isa/sass/testdata/target-13.5-sm_103a.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	image, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
	if err != nil {
		t.Fatal(err)
	}
	f, err := elfinspect.OpenCubin(bytes.NewReader(image))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	names := f.Section(".shstrtab")
	if names == nil {
		t.Fatal("NVIDIA fixture has no section names")
	}
	table := image[names.Offset : names.Offset+names.Size]
	note := []byte(".note.nv.cuinfo\x00")
	i := bytes.Index(table, note)
	if i < 0 {
		t.Fatal("NVIDIA fixture has no cuinfo section")
	}
	clear(table[i : i+len(note)])
	copy(table[i:], ".nv.host")
	return image, append(bytes.Clone(image), 1)
}

func TestOptimizerCampaignNativeOptIn(t *testing.T) {
	t.Setenv("GPU_LOCKDIR", filepath.Join(t.TempDir(), "lock"))
	t.Setenv("GPU_LOCK_HELD", "")
	if err := runOptimizerCampaign([]string{"-plan", "nonexistent"}, io.Discard, io.Discard); err == nil || !strings.Contains(err.Error(), "-native") {
		t.Fatalf("without -native: error = %v, want -native required", err)
	}
	if err := runOptimizerCampaign([]string{"-plan", "nonexistent", "-native"}, io.Discard, io.Discard); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("with -native: error = %v, want os.ErrNotExist after lock.Ensure", err)
	}
	t.Setenv("GPU_LOCK_DISABLED", "1")
	if err := runOptimizerCampaign([]string{"-plan", "nonexistent", "-native"}, io.Discard, io.Discard); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("with -native and GPU_LOCK_DISABLED=1: error = %v, want os.ErrNotExist", err)
	}
}

func TestOptimizerCaptureImage(t *testing.T) {
	ptx := []byte("candidate")
	cubin := campaignDigest([]byte("assembled candidate"))
	o := optimizerCampaign{kernel: "gemv", artifacts: map[string]string{
		"target_ptx": campaignDigest(ptx), "target_cubin": cubin,
	}}
	cap := &cudaprof.Capture{
		SystemInfo: &cudaprof.SystemInfo{
			GPUName: "fixture GPU", UUID: "fixture UUID",
			DriverVersion: "fixture driver", CUDARuntimeVersion: "fixture CUDA",
		},
		Modules: []cudaprof.Module{
			{DriverID: 5, ImageSHA256: cubin},
			{DriverID: 6, ImageSHA256: campaignDigest([]byte("wrong image"))},
		},
	}
	records := timeline.Records{Activities: []timeline.Activity{{Name: "gemv", Subtype: "kernel", Module: 5}}}
	if h, err := o.checkCapture(cap, records, 1); err != nil || h.uuid != cap.SystemInfo.UUID {
		t.Fatalf("check capture = %+v, %v", h, err)
	}
	records.Activities[0].Module = 6
	if _, err := o.checkCapture(cap, records, 1); err == nil {
		t.Fatal("wrong launched image accepted despite expected image being loaded")
	}
	records.Activities[0].Module = 5
	delete(o.artifacts, "target_cubin")
	cap.Files = map[string][]byte{"candidate.ptx": ptx}
	cap.Modules[0].Code.PTX = "candidate.ptx"
	if _, err := o.checkCapture(cap, records, 1); err == nil {
		t.Fatal("detached PTX accepted as loaded image")
	}
	cap.Modules[0].ImageSHA256 = campaignDigest(ptx)
	if _, err := o.checkCapture(cap, records, 1); err != nil {
		t.Fatalf("captured PTX image digest: %v", err)
	}
}
