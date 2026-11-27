package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"github.com/tmc/lib/nvidia/x/cmd/internal/sasstest"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

func TestEvaluateCommand(t *testing.T) {
	dir := t.TempDir()
	write := func(name, s string) string {
		t.Helper()
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(s), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	ptx := ".version 9.4\n.target sm_103a\n.address_size 64\n.visible .entry k() { ret; }\n"
	write("k.ptx", ptx)
	write("base.sass", sasstest.Listing("k", "EXIT"))
	write("spill.sass", sasstest.Listing("k", "STL", "EXIT"))
	req := write("request.json", `{"ptx":"k.ptx"}`)
	bad := write("bad.json", `{"ptx":"k.ptx","baseline_sass":"base.sass","sass":"spill.sass"}`)
	fast := write("gpu.json", `{"baseline_median_ns":200,"candidate_median_ns":100,"abba_consistent":true}`)
	ledger := filepath.Join(dir, "ledger.jsonl")
	run := func(want int, args ...string) kernelfuzz.HillClimbEntry {
		t.Helper()
		var out, errs bytes.Buffer
		status := runEvaluate(append([]string{"-ledger", ledger, "-json"}, args...), &out, &errs)
		if status != want {
			t.Fatalf("exit %d, want %d. stdout=%s stderr=%s", status, want, &out, &errs)
		}
		var e kernelfuzz.HillClimbEntry
		if out.Len() != 0 {
			if err := json.Unmarshal(out.Bytes(), &e); err != nil {
				t.Fatal(err)
			}
		}
		return e
	}
	run(1, "-best")
	run(2, "-best", "-optimizer", "-ledger-signature", "candidate.sig")
	run(2, "-best", "-ledger-signature", "candidate.sig",
		"-ledger-allowed-signers", "trusted-signers", "-ledger-signer", "reviewer")
	run(2, "-request", req, "-optimizer", "-ledger-signature", "candidate.sig",
		"-ledger-allowed-signers", "trusted-signers", "-ledger-signer", "reviewer")
	pending := run(0, "-request", req)
	if pending.Verdict != kernelfuzz.PendingGPU || pending.Attempt != 1 {
		t.Fatalf("pending: %+v", pending)
	}
	rejected := run(1, "-request", bad, "-gpu-receipt", fast)
	if rejected.Verdict != kernelfuzz.RejectedHostGate || rejected.Stage2 != nil {
		t.Fatalf("rejected: %+v", rejected)
	}
	accepted := run(0, "-request", req, "-gpu-receipt", fast)
	best := run(0, "-best")
	if accepted.Verdict != kernelfuzz.Accepted || accepted.CandidateID != pending.CandidateID ||
		accepted.Attempt != 2 || best.CandidateID != accepted.CandidateID || best.Attempt != 2 {
		t.Fatalf("accepted %+v best %+v", accepted, best)
	}
	run(2, "-request", filepath.Join(dir, "missing.json"))

	advice := write("advice.json", `{"items":[{"rule":"launch_gap","finding":"Launch gaps dominate."}]}`)
	for _, tc := range []struct {
		name    string
		values  [4]float64
		request string
		exit    int
		verdict string
	}{
		{"fast", [4]float64{200, 100, 110, 220}, req, 0, kernelfuzz.Accepted},
		{"inconsistent", [4]float64{200, 100, 240, 220}, req, 1, kernelfuzz.RejectedInconsistent},
		{"regression", [4]float64{100, 200, 220, 110}, req, 1, kernelfuzz.RejectedRegression},
		{"host-reject", [4]float64{200, 100, 110, 220}, bad, 1, kernelfuzz.RejectedHostGate},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bench := benchfmt.Run{Version: 1}
			for i, ns := range tc.values {
				bench.Samples = append(bench.Samples, benchfmt.Sample{
					Name: "BenchmarkKernel", ID: fmt.Sprint(i), Source: "capture.json", Operations: 1, Scope: "isolated",
					Provenance:   map[string]string{"arm": string("ABBA"[i]), "device_name": "test device", "driver_version": "580.1", "cuda_version": "13.0"},
					Measurements: []benchfmt.Measurement{{Unit: "gpu-ns/op", Value: &ns, Basis: "per-operation", Kind: "device-elapsed"}},
				})
			}
			data, err := json.Marshal(bench)
			if err != nil {
				t.Fatal(err)
			}
			path := write(tc.name+".json", string(data))
			e := run(tc.exit, "-request", tc.request, "-cudaprof-compare", path, "-cudaprof-advise", advice)
			if e.Verdict != tc.verdict {
				t.Fatalf("verdict %s, want %s", e.Verdict, tc.verdict)
			}
			if tc.name == "fast" && (e.Stage2 == nil || len(e.Stage2.AdviseTopCauses) != 1 || e.Stage2.AdviseTopCauses[0] != "launch_gap: Launch gaps dominate.") {
				t.Fatalf("missing imported finding: %+v", e.Stage2)
			}
			if tc.name == "host-reject" && e.Stage2 != nil {
				t.Fatal("host rejection should discard timing")
			}
		})
	}
	t.Run("proposal", func(t *testing.T) {
		report := write("occupancy.json", `{
			"kernel_name":"k","arch":"sm_103a","limiter":{
				"kernel":"k","limiter":"occupancy","confidence":0.65,
				"scores":[{"limiter":"occupancy","score":0.55}],
				"evidence":[{"name":"duration","unit":"ns","value":200}],
				"actions":[{"id":"raise-occupancy","relieves":"occupancy"}]
			}
		}`)
		var out, errs bytes.Buffer
		status := runEvaluate([]string{"propose", "-request", req, "-kernel-report", report, "-max-registers", "48",
			"--", "-manifest", "actual-campaign.json"}, &out, &errs)
		if status != 0 {
			t.Fatalf("proposal exit %d: %s", status, &errs)
		}
		p := write("plan.json", out.String())
		var plan kernelfuzz.OptimizerPlan
		if err := readGateJSON(p, &plan); err != nil {
			t.Fatal(err)
		}
		if plan.Candidate.ParentID != pending.CandidateID || plan.Candidate.Verdict != kernelfuzz.PendingGPU ||
			len(plan.CampaignArgs) != 2 || plan.CampaignArgs[1] != "actual-campaign.json" {
			t.Fatalf("unexpected plan: %+v", plan)
		}
		run(2, "-request", req, "-optimizer", "-plan", p, "-cudaprof-compare", report)
	})
	t.Run("optimizer", func(t *testing.T) {
		run(1, "-best", "-optimizer")
		run(2, "-request", req, "-optimizer", "-gpu-receipt", fast)
		noReports := run(1, "-request", req, "-optimizer", "-cudaprof-compare", filepath.Join(dir, "fast.json"))
		if noReports.Verdict != kernelfuzz.RejectedLimiter {
			t.Fatalf("expected limiter rejection without reports, got %+v", noReports)
		}

		var flags []string
		bench := benchfmt.Run{Version: 1}
		for i, ns := range []float64{200, 109, 110, 201} {
			arm := string("ABBA"[i])
			mode, flag, dram := "memory-bandwidth", "-baseline-kernel-report", 0.95
			if arm == "B" {
				mode, flag, dram = "issue", "-candidate-kernel-report", 0.30
			}
			report := fmt.Sprintf(`{"kernel_name":"k","device_name":"test device","arch":"sm_103a",
				"validity":{"liveness_controls":{"passed":2},"contention":{"status":"uncontended"}},
				"limiter":{"kernel":"k","limiter":%q,"confidence":0.8,"scores":[{"limiter":"memory-bandwidth","score":%g},{"limiter":"issue","score":0.8}],
				"evidence":[{"name":"duration","value":%g,"unit":"ns"},{"name":"dram_bandwidth","basis":"counter-peak","unit":"%%","value":%g}]}}`,
				mode, dram, ns, dram*100)
			flags = append(flags, flag, write(fmt.Sprintf("report-%d.json", i), report))
			bench.Samples = append(bench.Samples, benchfmt.Sample{
				Name: "BenchmarkKernel", ID: fmt.Sprint(i), Source: "capture.json", Operations: 1, Scope: "isolated",
				Provenance: map[string]string{"arm": arm, "device_name": "test device", "driver_version": "580.1", "cuda_version": "13.0",
					"limiter_report_sha256": contract.SHA256Hex([]byte(report)), "ptx_sha256": contract.SHA256Hex([]byte(ptx))},
				Measurements: []benchfmt.Measurement{{Unit: "gpu-ns/op", Value: &ns, Basis: "per-operation", Kind: "device-elapsed"}},
			})
		}
		data, err := json.Marshal(bench)
		if err != nil {
			t.Fatal(err)
		}
		got := run(0, append([]string{"-request", req, "-optimizer", "-cudaprof-compare", write("optimizer.json", string(data))}, flags...)...)
		best := run(0, "-best", "-optimizer")
		if got.Optimizer == nil || !got.Optimizer.Comparison.LimiterChanged || got.Attempt != best.Attempt {
			t.Fatalf("optimizer acceptance or best mismatch: %+v and %+v", got, best)
		}
	})

	compare := write("compare.json", `{"base":{"device":"test device"},"target":{"device":"test device"},"ops":[{"op":"k","base_median_ns":100,"target_median_ns":50}]}`)
	plain := run(1, "-request", req, "-cudaprof-compare", compare)
	if plain.Verdict != kernelfuzz.RejectedInconsistent || plain.Stage2 == nil || plain.Stage2.CandidateMedianNs != 50 || plain.Stage2.SpeedupPct != 50 {
		t.Fatalf("unexpected plain comparison: %+v", plain)
	}
	run(2, "-request", req, "-gpu-receipt", fast, "-cudaprof-compare", compare)
	run(2, "-request", req, "-cudaprof-advise", advice)

}
