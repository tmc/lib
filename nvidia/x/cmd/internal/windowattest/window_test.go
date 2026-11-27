package windowattest

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

const testGPU = "GPU-01000000-0000-0000-0000-000000000001"

func TestVerifySiteWindow(t *testing.T) {
	for _, tt := range []struct {
		name        string
		change      func(*Options, *[]byte, *[]byte)
		mutateStage bool
		refuse      bool
		wantCall    bool
		valid       bool
	}{
		{name: "approved exact window", wantCall: true, valid: true},
		{name: "changed verifier", change: func(o *Options, _, _ *[]byte) { o.ExecutableSHA256 = hash([]byte("other")) }},
		{name: "changed plan", change: func(_ *Options, _, plan *[]byte) { *plan = []byte("other plan") }},
		{name: "changed GPU", change: func(o *Options, _, _ *[]byte) { o.GPU = "GPU-02000000-0000-0000-0000-000000000001" }},
		{name: "local observation refused", change: func(o *Options, _, _ *[]byte) {
			if err := os.WriteFile(o.Receipt, []byte(`{"schema":"cudaprof-campaign-window/v1"}`), 0600); err != nil {
				t.Fatal(err)
			}
		}},
		{name: "missing ordinary window", change: func(_ *Options, c, _ *[]byte) {
			*c = bytes.Replace(*c, []byte(`"host_window":`), []byte(`"missing_window":`), 1)
		}},
		{name: "refused by site verifier", wantCall: true, refuse: true},
		{name: "changed private bytes", wantCall: true, mutateStage: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			exe, receipt := filepath.Join(dir, "candidate-verifier"), filepath.Join(dir, "window.receipt")
			executable := []byte("fixture executable; never executed")
			if err := os.WriteFile(exe, executable, 0700); err != nil {
				t.Fatal(err)
			}
			site := []byte("fixture site window")
			if err := os.WriteFile(receipt, site, 0600); err != nil {
				t.Fatal(err)
			}
			o := Options{Executable: exe, ExecutableSHA256: hash(executable), Receipt: receipt, GPU: testGPU}
			plan := []byte("exact proposal JSON bytes")
			campaign := testCampaign(t, plan)
			if tt.change != nil {
				tt.change(&o, &campaign, &plan)
			}
			called := false
			e, err := verify(t.Context(), o, campaign, plan, func(_ context.Context, path string, args []string) error {
				called = true
				if path == exe || len(args) != 3 || args[2] != o.GPU || args[1] == receipt {
					t.Fatalf("wrong staged verifier arguments %q", args)
				}
				for file, want := range map[string][]byte{path: executable, args[0]: campaign, args[1]: site} {
					got, err := os.ReadFile(file)
					if err != nil || !bytes.Equal(got, want) {
						t.Fatalf("staged %s = %q, %v", file, got, err)
					}
				}
				if tt.mutateStage {
					if err := os.Chmod(args[0], 0600); err != nil {
						return err
					}
					if err := os.WriteFile(args[0], []byte("changed"), 0600); err != nil {
						return err
					}
				}
				if tt.refuse {
					return errors.New("fixture verifier failed")
				}
				return nil
			})
			if called != tt.wantCall || (err == nil) != tt.valid || e.Binding().Valid() != tt.valid {
				t.Fatalf("verified = %+v, called %t, error %v", e.Binding(), called, err)
			}
			if !tt.valid {
				return
			}
			b := e.Binding()
			var bench benchfmt.Run
			for _, w := range e.trials {
				v := float64(w.ns)
				bench.Samples = append(bench.Samples, benchfmt.Sample{
					ID: w.id, Operations: 1,
					Measurements: []benchfmt.Measurement{{Unit: "gpu-ns/op", Kind: "device-elapsed", Basis: "total", Value: &v}},
					Provenance: map[string]string{
						"arm": w.arm, "capture_sha256": w.capture, "output_sha256": w.output,
						"binary_sha256": w.binary, "ptx_sha256": w.ptx, "cubin_sha256": w.cubin,
						"campaign_sha256": b.CampaignSHA256, "optimizer_plan_sha256": b.PlanSHA256,
						"site_window_receipt_sha256": b.ReceiptSHA256, "site_window_verifier_sha256": b.VerifierSHA256,
						"device_uuid": b.GPU,
					},
				})
			}
			if err := e.CheckBench(bench); err != nil {
				t.Fatal(err)
			}
			old := *bench.Samples[0].Measurements[0].Value
			*bench.Samples[0].Measurements[0].Value = old + 1
			if err := e.CheckBench(bench); err == nil {
				t.Fatal("accepted altered timing")
			}
			*bench.Samples[0].Measurements[0].Value = old
			bench.Samples[0].Provenance["site_window_receipt_sha256"] = hash([]byte("substituted receipt"))
			if err := e.CheckBench(bench); err == nil {
				t.Fatal("accepted substituted site proof")
			}
		})
	}
}

func testCampaign(t *testing.T, plan []byte) []byte {
	t.Helper()
	var blocks []any
	n := int64(100)
	digest := hash([]byte("output"))
	arms := [4]string{"C1", "G1", "G2", "C2"}
	for i := range 6 {
		var runs []any
		for j := range 8 {
			runs = append(runs, map[string]any{
				"arm": arms[j/2], "profiled": (j%2 == 1) != (j/2 >= 2), "outcome": "passed",
				"host_window": map[string]any{"domain": "CLOCK_MONOTONIC", "start": n, "end": n + 10},
				"wall_ns":     n + 5, "window_ns": n + 1, "capture_sha256": hash([]byte(fmt.Sprint(n))), "output_sha256": digest,
			})
			n += 11
		}
		blocks = append(blocks, map[string]any{"number": i + 1, "runs": runs, "device_window_effect_pct": 0})
	}
	raw, err := json.Marshal(map[string]any{
		"version": 1, "shape_gate": "nvtx", "optimizer_plan_sha256": hash(plan), "window_gpu": testGPU, "expected_output_sha256": digest,
		"window_process": map[string]any{"host": "site", "pid": 10, "start": "boot:11"}, "blocks": blocks,
		"artifact_sha256": map[string]string{
			"base_ptx": hash([]byte("base ptx")), "target_ptx": hash([]byte("target ptx")),
			"base_binary": hash([]byte("base binary")), "target_binary": hash([]byte("target binary")),
			"base_cubin": hash([]byte("base image")), "target_cubin": hash([]byte("target image")),
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	return raw
}
