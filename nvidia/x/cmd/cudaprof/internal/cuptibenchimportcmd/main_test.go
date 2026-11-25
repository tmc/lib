package cuptibenchimportcmd

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	xperfbenchfmt "golang.org/x/perf/benchfmt"
)

func TestRun(t *testing.T) {
	input := `{"version":1,"config":{"pkg":"example.com/decode"},"samples":[{"name":"BenchmarkDecode/full-8","sample_id":"run-1","source":"synthetic-c.json","scope":"full","operations":128,"measurements":[{"unit":"gpu-ns/op","value":256000,"kind":"device-elapsed","basis":"total"}]}]}`
	var out, diagnostics bytes.Buffer
	if err := run(nil, strings.NewReader(input), &out, &diagnostics); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "BenchmarkDecode/full-8 128 2000 gpu-ns/op\n") {
		t.Fatal(out.String())
	}
}

func TestRunRejectsMalformedAndMultipleFiles(t *testing.T) {
	for _, input := range []string{`{`, `{"version":1,"samples":[]}`, `{"unknown":1}`} {
		var out bytes.Buffer
		if run(nil, strings.NewReader(input), &out, &bytes.Buffer{}) == nil {
			t.Fatal("accepted", input)
		}
		if out.Len() != 0 {
			t.Fatal("invalid input wrote output")
		}
	}
	if run([]string{"a", "b"}, strings.NewReader(""), &bytes.Buffer{}, &bytes.Buffer{}) == nil {
		t.Fatal("accepted multiple files")
	}
}

const sampleTileIRMeta = `{
  "device_name": "NVIDIA GB300 Max-Q",
  "arch": "sm_103",
  "nvml": {
    "available": true,
    "driver_version": "580.178.04",
    "device_name": "NVIDIA GB300 Max-Q",
    "sm_clock_mhz_min": 2070,
    "sm_clock_mhz_max": 2070,
    "throttle_hits": 0
  },
  "slot1_bf16_gemm_stats": [
    {
      "shape_name": "bf16_tp4_m32_n240_k960",
      "held_out": false,
      "parity_passed": true,
      "max_err": 1.049041748046875e-05,
      "med_a_us": 2.379,
      "med_b_us": 56.87,
      "speedup_pct": -2290.87,
      "a_tflops": 6.2,
      "b_tflops": 0.26
    },
    {
      "shape_name": "bf16_prefill_m2048_n1920_k960",
      "held_out": false,
      "parity_passed": true,
      "max_err": 1.621246337890625e-05,
      "med_a_us": 7.942,
      "med_b_us": 188.762,
      "speedup_pct": -2276.64,
      "a_tflops": 950.56,
      "b_tflops": 40.0
    }
  ],
  "slot3_grouped_moe_stats": [
    {
      "shape_name": "moe_e144_bs4_act12",
      "held_out": false,
      "parity_passed": true,
      "max_err": 0.0,
      "med_a_us": 24.696,
      "med_b_us": 555.761,
      "speedup_pct": -2150.41
    }
  ]
}`

const sampleTileIRVerdict = `{
  "nvml_driver": "580.178.04",
  "nvml_device": "NVIDIA GB300 Max-Q",
  "result": {
    "verdict": "significant_regression",
    "outcome": "hurt",
    "parity_passed": true,
    "held_out_passed": false,
    "mean_speedup_pct": -2563.378245556735,
    "median_speedup_pct": -2295.668475403226,
    "t_stat": -49.75178482206638,
    "valid_blocks": 84,
    "device_arch": "sm_103"
  }
}`

func TestRunScoreABBAWithVerdictAndResourcesParsesWithXPerfBenchfmt(t *testing.T) {
	dir := t.TempDir()
	metaPath := filepath.Join(dir, "tileir_benchmark_meta.json")
	verdictPath := filepath.Join(dir, "slot1_verdict.json")
	resPath := filepath.Join(dir, "resources.json")

	resJSON := `{
		"bf16_tp4_m32_n240_k960:base": {
			"gb_per_s": 1480.0,
			"pct_roofline": 0.62,
			"blocks_per_sm": 4,
			"occ_pct": 50.0,
			"wave_eff_pct": 92.0,
			"regs_per_thread": 96,
			"smem_bytes": 32768,
			"sm_busy_pct": 71.0,
			"dram_pct": 22.0,
			"l2_hit_pct": 85.0
		},
		"bf16_tp4_m32_n240_k960:cand": {
			"gb_per_s": 62.5,
			"pct_roofline": 0.03,
			"blocks_per_sm": 2,
			"occ_pct": 25.0,
			"wave_eff_pct": 62.5,
			"regs_per_thread": 168,
			"smem_bytes": 65536,
			"tmem_cols": 256,
			"sm_busy_pct": 18.0,
			"dram_pct": 4.5,
			"l2_hit_pct": 79.0
		}
	}`
	for path, body := range map[string]string{
		metaPath:    sampleTileIRMeta,
		verdictPath: sampleTileIRVerdict,
		resPath:     resJSON,
	} {
		if err := os.WriteFile(path, []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
	}

	var out, diag bytes.Buffer
	args := []string{
		"-format=auto",
		"-verdict=" + verdictPath,
		"-resources=" + resPath,
		"-pkg=example.com/tileir",
		metaPath,
	}
	if err := run(args, strings.NewReader(""), &out, &diag); err != nil {
		t.Fatalf("run failed: %v (stderr=%s)", err, diag.String())
	}

	// Verify the emitted output parses cleanly with golang.org/x/perf/benchfmt.
	rd := xperfbenchfmt.NewReader(bytes.NewReader(out.Bytes()), "scoreabba.txt")
	var results []*xperfbenchfmt.Result
	for rd.Scan() {
		switch rec := rd.Result().(type) {
		case *xperfbenchfmt.SyntaxError:
			t.Fatalf("x/perf/benchfmt syntax error: %v\noutput:\n%s", rec, out.String())
		case *xperfbenchfmt.Result:
			results = append(results, rec.Clone())
		}
	}
	if err := rd.Err(); err != nil {
		t.Fatalf("x/perf/benchfmt reader error: %v", err)
	}
	if len(results) != 6 {
		t.Fatalf("parsed %d benchmark rows, want 6 (3 shapes x 2 arms):\n%s", len(results), out.String())
	}

	// Inspect first two rows (bf16_tp4_m32_n240_k960 base and cand).
	wantBaseUnits := []string{
		"gpu-ns/op", "tflops", "gb/s", "pct-roofline",
		"blk/sm", "occ-pct", "wave-eff-pct", "regs/thr", "smem-B",
		"sm-busy-pct", "dram-pct", "l2-hit-pct",
	}
	wantCandUnits := []string{
		"gpu-ns/op", "tflops", "gb/s", "pct-roofline",
		"blk/sm", "occ-pct", "wave-eff-pct", "regs/thr", "smem-B", "tmem-cols",
		"sm-busy-pct", "dram-pct", "l2-hit-pct",
		"max-err", "speedup-pct",
	}

	checkUnits := func(rec *xperfbenchfmt.Result, wantName string, wantUnits []string) {
		t.Helper()
		if gotName := rec.Name.String(); gotName != wantName {
			t.Fatalf("name = %q, want %q", gotName, wantName)
		}
		if len(rec.Values) != len(wantUnits) {
			t.Fatalf("%s: got %d values (%+v), want %d (%v)", wantName, len(rec.Values), rec.Values, len(wantUnits), wantUnits)
		}
		for i, wantUnit := range wantUnits {
			unit := rec.Values[i].Unit
			if rec.Values[i].OrigUnit != "" {
				unit = rec.Values[i].OrigUnit
			}
			if unit != wantUnit {
				t.Fatalf("%s value[%d] unit = %q, want %q", wantName, i, unit, wantUnit)
			}
		}
	}

	checkUnits(results[0], "ScoreABBA/slot=slot1_bf16_gemm/shape=bf16_tp4_m32_n240_k960/arm=base", wantBaseUnits)
	checkUnits(results[1], "ScoreABBA/slot=slot1_bf16_gemm/shape=bf16_tp4_m32_n240_k960/arm=cand", wantCandUnits)

	// Verify signed negative speedup-pct survived benchfmt parsing.
	lastVal := results[1].Values[len(results[1].Values)-1]
	if lastVal.Value != -2290.87 {
		t.Fatalf("speedup-pct = %v, want -2290.87", lastVal.Value)
	}
}

func TestRunScoreABBAWithCudaprofKernelsJSON(t *testing.T) {
	dir := t.TempDir()
	metaPath := filepath.Join(dir, "meta.json")
	kernelsPath := filepath.Join(dir, "kernels.json")

	kernelsJSON := `{
		"arch": "sm_103",
		"kernels": [
			{
				"kernel": "bf16_tp4_m32_n240_k960",
				"launches": 120,
				"resources": {
					"registers_per_thread": {"value": 128, "known": true},
					"static_shared_bytes": {"value": 16384, "known": true},
					"dynamic_shared_bytes": {"value": 32768, "known": true},
					"threads_per_block": {"value": 256, "known": true},
					"blocks_per_sm": 4
				}
			}
		]
	}`
	if err := os.WriteFile(metaPath, []byte(sampleTileIRMeta), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(kernelsPath, []byte(kernelsJSON), 0600); err != nil {
		t.Fatal(err)
	}

	var out, diag bytes.Buffer
	args := []string{
		"-format=scoreabba",
		"-slot=slot1_bf16_gemm",
		"-resources=" + kernelsPath,
		"-max-threads-per-sm=2048",
		metaPath,
	}
	if err := run(args, strings.NewReader(""), &out, &diag); err != nil {
		t.Fatalf("run failed: %v", err)
	}

	rd := xperfbenchfmt.NewReader(bytes.NewReader(out.Bytes()), "kernels.txt")
	var count int
	for rd.Scan() {
		switch rec := rd.Result().(type) {
		case *xperfbenchfmt.SyntaxError:
			t.Fatalf("syntax error: %v", rec)
		case *xperfbenchfmt.Result:
			count++
		}
	}
	if err := rd.Err(); err != nil {
		t.Fatal(err)
	}
	if count != 4 {
		t.Fatalf("got %d rows, want 4 (slot1 has 2 shapes x 2 arms):\n%s", count, out.String())
	}
	if !strings.Contains(out.String(), "4 blk/sm 50 occ-pct 128 regs/thr 49152 smem-B") {
		t.Fatalf("missing joined cudaprof kernel resources in:\n%s", out.String())
	}
}

func TestRunFormatValidation(t *testing.T) {
	// -format=benchfmt rejects ScoreABBA receipt.
	var out bytes.Buffer
	if run([]string{"-format=benchfmt"}, strings.NewReader(sampleTileIRMeta), &out, &bytes.Buffer{}) == nil {
		t.Fatal("-format=benchfmt accepted ScoreABBA input")
	}
	if out.Len() != 0 {
		t.Fatal("invalid input wrote output")
	}

	// -format=scoreabba rejects canonical benchfmt Run.
	canonical := `{"version":1,"samples":[{"name":"BenchmarkA","sample_id":"1","source":"a","scope":"full","operations":1,"measurements":[{"unit":"gpu-ns/op","value":100,"kind":"device-elapsed","basis":"total"}]}]}`
	if run([]string{"-format=scoreabba"}, strings.NewReader(canonical), &out, &bytes.Buffer{}) == nil {
		t.Fatal("-format=scoreabba accepted canonical benchfmt Run")
	}

	// Unsupported -format fails cleanly.
	if run([]string{"-format=csv"}, strings.NewReader(canonical), &out, &bytes.Buffer{}) == nil {
		t.Fatal("accepted unsupported -format=csv")
	}
}
