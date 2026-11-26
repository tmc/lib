package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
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
	basePTX := []byte("reference")
	targetPTX := []byte("candidate")
	base := write("base.ptx", basePTX)
	target := write("target.ptx", targetPTX)
	var plan optimizerCampaignPlan
	plan.BaselinePTX = campaignDigest(basePTX)
	plan.CandidatePTX = string(targetPTX)
	plan.Candidate.Verdict = "pending_gpu"
	plan.Candidate.Stage1.Pass = true
	plan.Candidate.Stage1.PTX = campaignDigest(targetPTX)
	plan.Candidate.Stage1.KernelName = "gemv"
	plan.Candidate.Stage1.TargetArch = "sm_103a"
	plan.CampaignArgs = []string{
		"-o", o.dir, "-manifest", o.manifest,
		"-base", "true " + base, "-target", "true " + target,
		"-expected-output", o.expected,
		"-stamp-file", "source=" + o.expected, "-stamp-file", "input=" + o.expected,
		"-stamp-file", "base_ptx=" + base, "-stamp-file", "target_ptx=" + target,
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
	for i, arg := range plan.CampaignArgs {
		if arg == "true "+target {
			plan.CampaignArgs[i] = arg + " changed-input"
			if _, err := parseOptimizerCampaign(marshal(plan), io.Discard); err == nil ||
				!strings.Contains(err.Error(), "same command") {
				t.Fatalf("different workload: %v", err)
			}
			plan.CampaignArgs[i] = arg
		}
	}
	planBytes := marshal(plan)
	planPath := write("plan.json", planBytes)
	parsed, err := parseOptimizerCampaign(planBytes, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	o.commands, o.stamps, o.optimizer = parsed.commands, parsed.stamps, parsed.optimizer

	run := o.run
	o.run = func(ctx context.Context, j campaignJob) error {
		if err := run(ctx, j); err != nil {
			return err
		}
		if j.Capture != "" {
			return os.WriteFile(j.Capture, []byte(filepath.Base(j.Capture)), 0600)
		}
		return nil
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
		CampaignSHA256: campaignDigest(out.Bytes()), DeviceName: "fixture GPU",
		DriverVersion: "fixture driver", CUDAVersion: "fixture CUDA",
	}
	var firstCapture string
	for _, block := range campaign.Blocks {
		for _, run := range block.Runs {
			if !run.Profiled {
				continue
			}
			if firstCapture == "" {
				firstCapture = run.Capture
			}
			data := marshal(map[string]any{
				"arch": "sm_103a", "device_name": reports.DeviceName, "kernel_name": "gemv",
				"limiter":         map[string]any{"kernel": "gemv"},
				"fixture_capture": run.CaptureSHA256,
			})
			path := write(filepath.Base(run.Capture)+".json", data)
			reports.Trials = append(reports.Trials, optimizerTrialReport{
				CaptureSHA256: run.CaptureSHA256, Report: filepath.Base(path), ReportSHA256: campaignDigest(data),
			})
		}
	}
	manifest := write("reports.json", marshal(reports))
	measure := func(_ *campaignOptions, path string, arm int) (campaignMeasurement, error) {
		m, err := o.measure(path, arm)
		m.hardware = optimizerHardware{reports.DeviceName, "fixture-uuid", reports.DriverVersion, reports.CUDAVersion}
		return m, err
	}
	export := func() ([]byte, error) {
		var out bytes.Buffer
		err := exportCampaignEvidence(campaignPath, planPath, manifest, &out, measure)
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
		wantPTX := plan.BaselinePTX
		if id == "B" {
			wantPTX = plan.Candidate.Stage1.PTX
		}
		if p := sample.Provenance; p["arm"] != id || p["ptx_sha256"] != wantPTX ||
			p["limiter_report_sha256"] != reports.Trials[i].ReportSHA256 ||
			p["capture_sha256"] != reports.Trials[i].CaptureSHA256 ||
			p["campaign_sha256"] != reports.CampaignSHA256 {
			t.Errorf("trial %d wrong provenance: %v", i, p)
		}
	}
	got, err := kernelfuzz.ImportCudaprofReceipt(data, nil, "gemv")
	if err != nil || !got.ABBAConsistent || got.BaselineMedianNs != 100 || got.CandidateMedianNs != 110 {
		t.Fatalf("import = %+v, %v", got, err)
	}

	for _, path := range []string{firstCapture, filepath.Join(root, reports.Trials[0].Report), base} {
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

func TestOptimizerCampaignNativeOptIn(t *testing.T) {
	for _, tt := range []struct {
		lock string
		args []string
	}{
		{"held", []string{"-plan", "nonexistent"}},
		{"", []string{"-plan", "nonexistent", "-native"}},
		{"1", []string{"-plan", "nonexistent", "-native"}},
	} {
		t.Setenv("GPU_LOCKDIR", t.TempDir())
		t.Setenv("GPU_LOCK_HELD", tt.lock)
		err := runOptimizerCampaign(tt.args, io.Discard, io.Discard)
		if !errors.Is(err, lock.ErrNotInherited) && (err == nil || !strings.Contains(err.Error(), "GPU_LOCK_HELD")) {
			t.Errorf("lock %q, args %q: error = %v", tt.lock, tt.args, err)
		}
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
