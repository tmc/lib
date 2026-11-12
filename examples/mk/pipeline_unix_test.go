package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestUnixFilterPipelineStdinStdoutChaining(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}
	batchBuckets := []int{1, 4, 8, 16}

	// Stage 1: FilterEmitIR -> .mkir JSONL stream
	var irStream bytes.Buffer
	if err := FilterEmitIR(topo, batchBuckets, &irStream); err != nil {
		t.Fatalf("FilterEmitIR failed: %v", err)
	}
	if irStream.Len() == 0 {
		t.Fatal("FilterEmitIR produced empty .mkir stream")
	}

	// Verify .mkir JSONL records
	var irRecords []IRRecord
	irScanner := bufio.NewScanner(bytes.NewReader(irStream.Bytes()))
	for irScanner.Scan() {
		var rec IRRecord
		if err := json.Unmarshal(irScanner.Bytes(), &rec); err != nil {
			t.Fatalf("unmarshal IRRecord: %v", err)
		}
		if rec.OpID == "" || rec.SExpr == "" || len(rec.BatchBuckets) != 4 {
			t.Fatalf("invalid IRRecord: %+v", rec)
		}
		if len(rec.MutableRoles) == 0 {
			t.Fatalf("IRRecord %s missing MutableRoles", rec.OpID)
		}
		irRecords = append(irRecords, rec)
	}
	if len(irRecords) < 2 {
		t.Fatalf("expected >= 2 IRRecords, got %d", len(irRecords))
	}

	// Stage 2: FilterExpandRewrites (with mutants enabled) -> .mkcand JSONL stream
	var candStream bytes.Buffer
	if err := FilterExpandRewrites(bytes.NewReader(irStream.Bytes()), &candStream, true); err != nil {
		t.Fatalf("FilterExpandRewrites failed: %v", err)
	}

	var candRecords []CandidateRecord
	mutantCountInCand := 0
	candScanner := bufio.NewScanner(bytes.NewReader(candStream.Bytes()))
	for candScanner.Scan() {
		var rec CandidateRecord
		if err := json.Unmarshal(candScanner.Bytes(), &rec); err != nil {
			t.Fatalf("unmarshal CandidateRecord: %v", err)
		}
		if rec.CandidateID == "" || rec.SourceSHA256 == "" {
			t.Fatalf("invalid CandidateRecord: %+v", rec)
		}
		if rec.Mutant != "" && rec.Mutant != "none" {
			mutantCountInCand++
		}
		candRecords = append(candRecords, rec)
	}
	if len(candRecords) == 0 || mutantCountInCand == 0 {
		t.Fatalf("expected non-empty candidates and mutants, got total=%d mutants=%d", len(candRecords), mutantCountInCand)
	}

	// Stage 3: FilterScoreAndPruneCost -> ranked .mkcand JSONL stream
	var costStream bytes.Buffer
	if err := FilterScoreAndPruneCost(bytes.NewReader(candStream.Bytes()), &costStream, "NVIDIA H200", "sm_90a", 6); err != nil {
		t.Fatalf("FilterScoreAndPruneCost failed: %v", err)
	}

	var costRecords []CostedCandidateRecord
	costScanner := bufio.NewScanner(bytes.NewReader(costStream.Bytes()))
	for costScanner.Scan() {
		var rec CostedCandidateRecord
		if err := json.Unmarshal(costScanner.Bytes(), &rec); err != nil {
			t.Fatalf("unmarshal CostedCandidateRecord: %v", err)
		}
		if rec.AnalyticalUs <= 0 || rec.GlobalBytesMoved <= 0 || rec.RankInBucket <= 0 {
			t.Fatalf("invalid CostedCandidateRecord metrics: %+v", rec)
		}
		// Verify weight reuse factor reflects batch amortization for multi-row / Tensor Core tiles.
		if rec.BatchSize >= 4 && (rec.Tiling == "vec8_4row" || rec.Tiling == "mma_m16n8k16" || rec.Tiling == "tcgen05_mxfp8") {
			if rec.WeightReuseFactor < 4.0 {
				t.Fatalf("expected WeightReuseFactor >= 4.0 for tiling=%s at B=%d, got %.2f",
					rec.Tiling, rec.BatchSize, rec.WeightReuseFactor)
			}
		}
		costRecords = append(costRecords, rec)
	}
	if len(costRecords) == 0 {
		t.Fatal("FilterScoreAndPruneCost produced 0 records")
	}

	// Stage 4: FilterVerifyAndBench -> .mkres JSONL stream
	var benchStream bytes.Buffer
	if err := FilterVerifyAndBench(bytes.NewReader(costStream.Bytes()), &benchStream); err != nil {
		t.Fatalf("FilterVerifyAndBench failed: %v", err)
	}

	var benchRecords []BenchResultRecord
	rejectedMutants := 0
	winnersByOpAndBatch := make(map[string]map[int]BenchResultRecord)
	benchScanner := bufio.NewScanner(bytes.NewReader(benchStream.Bytes()))
	for benchScanner.Scan() {
		var rec BenchResultRecord
		if err := json.Unmarshal(benchScanner.Bytes(), &rec); err != nil {
			t.Fatalf("unmarshal BenchResultRecord: %v", err)
		}
		isMutant := rec.Mutant != "" && rec.Mutant != "none"
		if isMutant {
			if rec.ContractPassed {
				t.Fatalf("mutant candidate %s (%s) unexpectedly passed verification gate", rec.CandidateID, rec.Mutant)
			}
			if rec.IsBucketWinner {
				t.Fatalf("mutant candidate %s marked as bucket winner", rec.CandidateID)
			}
			if strings.TrimSpace(rec.RejectReason) == "" {
				t.Fatalf("rejected mutant %s missing RejectReason", rec.CandidateID)
			}
			rejectedMutants++
		} else {
			if !rec.ContractPassed {
				t.Fatalf("clean candidate %s unexpectedly failed verification: %s", rec.CandidateID, rec.RejectReason)
			}
			if !rec.StateDigestOK {
				t.Fatalf("clean candidate %s failed StateDigestOK", rec.CandidateID)
			}
		}
		if rec.IsBucketWinner {
			if winnersByOpAndBatch[rec.OpID] == nil {
				winnersByOpAndBatch[rec.OpID] = make(map[int]BenchResultRecord)
			}
			winnersByOpAndBatch[rec.OpID][rec.BatchSize] = rec
		}
		benchRecords = append(benchRecords, rec)
	}

	if rejectedMutants != mutantCountInCand {
		t.Fatalf("rejectedMutants=%d, want %d (all injected mutants must be rejected)", rejectedMutants, mutantCountInCand)
	}

	// Verify batch-specialized winner selection across B in {1, 4, 8, 16}:
	// - B=1 must select `vec8_1row`
	// - B >= 4 must select multi-row / Tensor Core tiled kernels (`vec8_4row`, `mma_m16n8k16`, or `tcgen05_mxfp8`)
	for _, ir := range irRecords {
		opWinners := winnersByOpAndBatch[ir.OpID]
		if len(opWinners) != len(batchBuckets) {
			t.Fatalf("op %s has %d bucket winners, want %d", ir.OpID, len(opWinners), len(batchBuckets))
		}
		for _, b := range batchBuckets {
			win, ok := opWinners[b]
			if !ok {
				t.Fatalf("op %s missing winner for batch bucket B=%d", ir.OpID, b)
			}
			if win.Fusion == "unfused" {
				t.Fatalf("op %s B=%d selected unfused baseline over fused kernel", ir.OpID, b)
			}
			if b == 1 {
				if win.Tiling != "vec8_1row" {
					t.Fatalf("op %s B=1 winner tiling=%q, want \"vec8_1row\"", ir.OpID, win.Tiling)
				}
			} else {
				switch win.Tiling {
				case "vec8_4row", "mma_m16n8k16", "tcgen05_mxfp8":
				default:
					t.Fatalf("op %s B=%d winner tiling=%q, want multi-row or Tensor Core tile (vec8_4row, mma_m16n8k16, tcgen05_mxfp8)",
						ir.OpID, b, win.Tiling)
				}
				if win.WeightReuseFactor < 4.0 {
					t.Fatalf("op %s B=%d winner WeightReuseFactor=%.2f, want >= 4.0", ir.OpID, b, win.WeightReuseFactor)
				}
			}
		}
	}

	// Stage 5: FilterCompareBenchStats -> benchstat table + Geomean speedup > 1.5x
	summary, err := ComputeBenchStatSummary(benchRecords)
	if err != nil {
		t.Fatalf("ComputeBenchStatSummary failed: %v", err)
	}
	if summary.GeomeanSpeedup <= 1.5 {
		t.Fatalf("GeomeanSpeedup=%.2fx, want > 1.50x", summary.GeomeanSpeedup)
	}
	if summary.RejectedMutants != mutantCountInCand {
		t.Fatalf("summary.RejectedMutants=%d, want %d", summary.RejectedMutants, mutantCountInCand)
	}

	var statOut bytes.Buffer
	if err := FilterCompareBenchStats(bytes.NewReader(benchStream.Bytes()), &statOut); err != nil {
		t.Fatalf("FilterCompareBenchStats failed: %v", err)
	}
	tableStr := statOut.String()
	for _, token := range []string{"BatchBucket", "BaselineKernel", "WinnerKernel", "Speedup", "BytesSavedPct", "WinnerPTXSHA256", "geomean"} {
		if !strings.Contains(tableStr, token) {
			t.Fatalf("stat output table missing %q:\n%s", token, tableStr)
		}
	}
}

func TestUnixCLISubcommands(t *testing.T) {
	tmpDir := t.TempDir()
	irFile := filepath.Join(tmpDir, "workload.mkir")
	candFile := filepath.Join(tmpDir, "candidates.mkcand")
	costFile := filepath.Join(tmpDir, "costed.mkcand")
	resFile := filepath.Join(tmpDir, "results.mkres")

	// 1. `mk ir`
	var irOut, stderr bytes.Buffer
	if code := run([]string{"ir", "-preset", "small", "-batches", "1,4,8,16"}, &irOut, &stderr); code != 0 {
		t.Fatalf("mk ir exit=%d stderr=%s", code, stderr.String())
	}
	if err := os.WriteFile(irFile, irOut.Bytes(), 0o644); err != nil {
		t.Fatalf("write %s: %v", irFile, err)
	}

	// 2. `mk rewrite` reading from -in irFile with -include-mutants
	var candOut bytes.Buffer
	stderr.Reset()
	if code := run([]string{"rewrite", "-in", irFile, "-include-mutants"}, &candOut, &stderr); code != 0 {
		t.Fatalf("mk rewrite exit=%d stderr=%s", code, stderr.String())
	}
	if err := os.WriteFile(candFile, candOut.Bytes(), 0o644); err != nil {
		t.Fatalf("write %s: %v", candFile, err)
	}

	// 3. `mk cost` reading from -in candFile
	var costOut bytes.Buffer
	stderr.Reset()
	if code := run([]string{"cost", "-in", candFile, "-device", "NVIDIA H200", "-top", "6"}, &costOut, &stderr); code != 0 {
		t.Fatalf("mk cost exit=%d stderr=%s", code, stderr.String())
	}
	if err := os.WriteFile(costFile, costOut.Bytes(), 0o644); err != nil {
		t.Fatalf("write %s: %v", costFile, err)
	}

	// 4. `mk bench` reading from -in costFile
	var benchOut bytes.Buffer
	stderr.Reset()
	if code := run([]string{"bench", "-in", costFile, "-device", "NVIDIA H200"}, &benchOut, &stderr); code != 0 {
		t.Fatalf("mk bench exit=%d stderr=%s", code, stderr.String())
	}
	if err := os.WriteFile(resFile, benchOut.Bytes(), 0o644); err != nil {
		t.Fatalf("write %s: %v", resFile, err)
	}

	// 5. `mk stat` reading from -in resFile (text table and -json)
	var statTextOut bytes.Buffer
	stderr.Reset()
	if code := run([]string{"stat", "-in", resFile, "-device", "NVIDIA H200"}, &statTextOut, &stderr); code != 0 {
		t.Fatalf("mk stat exit=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(statTextOut.String(), "geomean") {
		t.Fatalf("mk stat output missing geomean row:\n%s", statTextOut.String())
	}

	var statJSONOut bytes.Buffer
	stderr.Reset()
	if code := run([]string{"stat", "-in", resFile, "-json", "-device", "NVIDIA H200"}, &statJSONOut, &stderr); code != 0 {
		t.Fatalf("mk stat -json exit=%d stderr=%s", code, stderr.String())
	}
	var parsedSummary StatSummaryReport
	if err := json.Unmarshal(statJSONOut.Bytes(), &parsedSummary); err != nil {
		t.Fatalf("unmarshal mk stat -json: %v", err)
	}
	if parsedSummary.GeomeanSpeedup <= 1.5 {
		t.Fatalf("parsedSummary.GeomeanSpeedup=%.2f, want > 1.5", parsedSummary.GeomeanSpeedup)
	}

	// Also verify standalone `-synthetic` execution for each CLI subcommand.
	for _, args := range [][]string{
		{"rewrite", "-synthetic"},
		{"cost", "-synthetic", "-device", "NVIDIA H200"},
		{"bench", "-synthetic", "-device", "NVIDIA H200"},
		{"stat", "-synthetic", "-device", "NVIDIA H200"},
	} {
		var out, errBuf bytes.Buffer
		if code := run(args, &out, &errBuf); code != 0 {
			t.Fatalf("mk %v exit=%d stderr=%s", args, code, errBuf.String())
		}
		if out.Len() == 0 {
			t.Fatalf("mk %v produced empty output", args)
		}
	}

	// Without a device or an arch there is nothing to price against.
	for _, sub := range []string{"cost", "bench", "stat"} {
		var out, errBuf bytes.Buffer
		if code := run([]string{sub, "-synthetic"}, &out, &errBuf); code == 0 {
			t.Fatalf("mk %s -synthetic succeeded with no target", sub)
		}
		if !strings.Contains(errBuf.String(), "no target") {
			t.Fatalf("mk %s -synthetic error = %q, want no target", sub, errBuf.String())
		}
	}
}

func TestExecuteStatefulKernelCandidateAndQuantizationPaths(t *testing.T) {
	cases := []struct {
		name        string
		kind        string
		fusion      string
		quantFormat string
		batchSize   int
		maxTol      float32
	}{
		{
			name:        "shared_input_qkv_bf16",
			kind:        "rmsnorm_qkv_proj",
			fusion:      "shared_input_qkv_proj",
			quantFormat: "bf16",
			batchSize:   4,
			maxTol:      0.02,
		},
		{
			name:        "shared_input_qkv_fp8_per_token",
			kind:        "rmsnorm_qkv_proj",
			fusion:      "paged_kv_fp8",
			quantFormat: string(ActQuantFP8PerToken),
			batchSize:   4,
			maxTol:      0.15,
		},
		{
			name:        "shared_input_gate_up_swiglu_bf16",
			kind:        "gate_up_swiglu_ffn",
			fusion:      "shared_input_gate_up_swiglu",
			quantFormat: "bf16",
			batchSize:   4,
			maxTol:      0.05,
		},
		{
			name:        "small_m_gemm_mxfp8_block32",
			kind:        "rmsnorm_qkv_proj",
			fusion:      "small_m_gemm_mxfp8",
			quantFormat: string(ActQuantMXFP8Block32),
			batchSize:   8,
			maxTol:      0.25,
		},
		{
			name:        "grouped_moe_compact_bf16",
			kind:        "grouped_moe_compact",
			fusion:      "grouped_moe_compact",
			quantFormat: "bf16",
			batchSize:   8,
			maxTol:      1e-4,
		},
		{
			name:        "grouped_moe_compact_mxfp8",
			kind:        "grouped_moe_compact",
			fusion:      "grouped_moe_compact",
			quantFormat: string(ActQuantMXFP8Block32),
			batchSize:   8,
			maxTol:      0.25,
		},
		{
			name:        "proj_argmax_epilogue_bf16",
			kind:        "proj_argmax_epilogue",
			fusion:      "proj_argmax_epilogue",
			quantFormat: "bf16",
			batchSize:   4,
			maxTol:      1e-4,
		},
		{
			name:        "proj_topk_epilogue_fp8_per_token",
			kind:        "proj_topk_epilogue",
			fusion:      "proj_topk_epilogue",
			quantFormat: string(ActQuantFP8PerToken),
			batchSize:   4,
			maxTol:      0.15,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			candOut, refOut, greedyID, err := ExecuteStatefulKernelCandidate(
				tc.kind, tc.fusion, tc.quantFormat, tc.batchSize, 64, 48, 64,
			)
			if err != nil {
				t.Fatalf("ExecuteStatefulKernelCandidate(%s): %v", tc.name, err)
			}
			if len(candOut) == 0 || len(candOut) != len(refOut) {
				t.Fatalf("len(candOut)=%d len(refOut)=%d", len(candOut), len(refOut))
			}
			for i := range refOut {
				diff := candOut[i] - refOut[i]
				if diff < 0 {
					diff = -diff
				}
				if diff > tc.maxTol {
					t.Fatalf("elem %d: cand=%f ref=%f diff=%f > tol=%f", i, candOut[i], refOut[i], diff, tc.maxTol)
				}
			}
			if greedyID < 0 {
				t.Fatalf("unexpected negative greedyTokenID=%d", greedyID)
			}
		})
	}
}

func TestPipelineMultiSampleBenchAndStatWithNewKernels(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}
	topo.DType = DTypeMXFP8
	spec := NewPipelineSpec(topo, []int{1, 4, 8}, DTypeMXFP8)
	spec.TargetArch, spec.Device = "sm_90a", "NVIDIA H200"
	spec.Contract.AllowedQuantVariance = QuantVarianceBlock32MXFP8
	spec.AuthoritativeContract = spec.Contract

	// 1. FilterEmitIR -> .mkir
	var irBuf bytes.Buffer
	if err := FilterEmitIRWithSpec(spec, &irBuf); err != nil {
		t.Fatalf("FilterEmitIRWithSpec: %v", err)
	}

	// 2. FilterExpandRewrites -> .mkcand
	var candBuf bytes.Buffer
	if err := FilterExpandRewritesWithSpec(spec, &irBuf, &candBuf, false); err != nil {
		t.Fatalf("FilterExpandRewritesWithSpec: %v", err)
	}

	sawFusion := make(map[string]bool)
	candScan := bufio.NewScanner(bytes.NewReader(candBuf.Bytes()))
	for candScan.Scan() {
		var c CandidateRecord
		if err := json.Unmarshal(candScan.Bytes(), &c); err != nil {
			t.Fatalf("unmarshal CandidateRecord: %v", err)
		}
		sawFusion[c.Fusion] = true
	}
	for _, required := range []string{
		"unfused_bf16",
		"shared_input_qkv_proj",
		"shared_input_gate_up_swiglu",
		"small_m_gemm_mxfp8",
		"grouped_moe_compact",
		"proj_argmax_epilogue",
		"proj_topk_epilogue",
		"paged_kv_fp8",
	} {
		if !sawFusion[required] {
			t.Fatalf("FilterExpandRewrites missing required fusion %q; saw=%v", required, sawFusion)
		}
	}

	// 3. FilterCostRank -> ranked .mkcand (keep all clean candidates with topN=0)
	var costBuf bytes.Buffer
	if err := FilterCostRank(&candBuf, &costBuf, "NVIDIA H200", "sm_90a", 0); err != nil {
		t.Fatalf("FilterCostRank: %v", err)
	}

	// 4. FilterBenchVerify -> multi-sample .mkres
	var benchBuf bytes.Buffer
	if err := FilterBenchVerify(&costBuf, &benchBuf); err != nil {
		t.Fatalf("FilterBenchVerify: %v", err)
	}

	records, err := readBenchResultStream(bytes.NewReader(benchBuf.Bytes()))
	if err != nil {
		t.Fatalf("readBenchResultStream: %v", err)
	}
	if len(records) == 0 {
		t.Fatal("expected non-empty BenchRecord stream")
	}

	baselineTokenByBucket := make(map[string]int32)
	for _, rec := range records {
		if !rec.ContractPassed {
			t.Fatalf("clean candidate %s failed verification: %s", rec.CandidateID, rec.RejectReason)
		}
		if rec.Samples < DefaultPipelineBenchSamples || len(rec.SamplesUs) < DefaultPipelineBenchSamples {
			t.Fatalf("candidate %s has Samples=%d len(SamplesUs)=%d, want >= %d",
				rec.CandidateID, rec.Samples, len(rec.SamplesUs), DefaultPipelineBenchSamples)
		}
		if len(rec.BaselineSamplesUs) < DefaultPipelineBenchSamples {
			t.Fatalf("candidate %s missing BaselineSamplesUs (len=%d)", rec.CandidateID, len(rec.BaselineSamplesUs))
		}
		if rec.BaselineCandidateID != "unfused_bf16" {
			t.Fatalf("candidate %s BaselineCandidateID=%q, want \"unfused_bf16\"", rec.CandidateID, rec.BaselineCandidateID)
		}
		if rec.MinUs <= 0 || rec.MedianUs <= 0 || rec.BaselineMedianUs <= 0 || rec.SpeedupVsBaseline <= 0 {
			t.Fatalf("candidate %s invalid multi-sample metrics: min=%f med=%f baseMed=%f speedup=%f",
				rec.CandidateID, rec.MinUs, rec.MedianUs, rec.BaselineMedianUs, rec.SpeedupVsBaseline)
		}
		bKey := rec.OpID + "_b" + string(rune('0'+rec.BatchSize))
		if rec.Fusion == "unfused_bf16" {
			baselineTokenByBucket[bKey] = rec.GreedyTokenID
		}
	}
	for _, rec := range records {
		bKey := rec.OpID + "_b" + string(rune('0'+rec.BatchSize))
		if wantTok, ok := baselineTokenByBucket[bKey]; ok {
			if rec.GreedyTokenID != wantTok {
				t.Fatalf("candidate %s GreedyTokenID=%d != baseline GreedyTokenID=%d",
					rec.CandidateID, rec.GreedyTokenID, wantTok)
			}
		}
	}

	// 5. FilterStat -> multi-sample stat summary and table
	summary, err := ComputeBenchStatSummary(records)
	if err != nil {
		t.Fatalf("ComputeBenchStatSummary: %v", err)
	}
	for _, row := range summary.Rows {
		if row.Samples < DefaultPipelineBenchSamples {
			t.Fatalf("row %s B=%d Samples=%d, want >= %d", row.OpID, row.BatchBucket, row.Samples, DefaultPipelineBenchSamples)
		}
		if row.MeanUs <= 0 || row.MedianUs <= 0 || row.SpeedupVsBaseline <= 0 || row.PValue <= 0 || row.PValue > 1.0 {
			t.Fatalf("row %s B=%d invalid stat metrics: %+v", row.OpID, row.BatchBucket, row)
		}
		if !row.GreedyTokenParity {
			t.Fatalf("row %s B=%d GreedyTokenParity=false", row.OpID, row.BatchBucket)
		}
	}

	var statTable bytes.Buffer
	if err := FilterStat(bytes.NewReader(benchBuf.Bytes()), &statTable); err != nil {
		t.Fatalf("FilterStat: %v", err)
	}
	if !strings.Contains(statTable.String(), "PValue") || !strings.Contains(statTable.String(), "Samples") {
		t.Fatalf("FilterStat output missing multi-sample columns:\n%s", statTable.String())
	}
}
