package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	nnparity "github.com/tmc/lib/nvidia/x/nn/parity"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	cudaprofparity "github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

func TestParitySubcommands(t *testing.T) {
	td := t.TempDir()
	binDigest := strings.Repeat("a", 64)
	promptDigest := strings.Repeat("b", 64)
	capDigest := strings.Repeat("c", 64)

	t.Run("tensor_bos_svd_and_strict_receipt", func(t *testing.T) {
		ref := []float64{
			50, 50, 50, 50,
			1, 1, 1, 1,
			2, 2, 2, 2,
		}
		cand := []float64{
			50, 50, 50, 50,
			1, 1, 1.5, 1,
			2, 2, 3.0, 2,
		}
		refBytes, err := nnparity.Encode(ref, nnparity.DTypeBF16, 3, 4)
		if err != nil {
			t.Fatal(err)
		}
		candBytes, err := nnparity.Encode(cand, nnparity.DTypeF32, 3, 4)
		if err != nil {
			t.Fatal(err)
		}
		refPath := filepath.Join(td, "ref.bf16")
		candPath := filepath.Join(td, "cand.f32")
		recPath := filepath.Join(td, "tensor_receipt.json")
		if err := os.WriteFile(refPath, refBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(candPath, candBytes, 0o644); err != nil {
			t.Fatal(err)
		}

		var out bytes.Buffer
		code, err := runCLI([]string{
			"tensor",
			"-ref-dtype", "bf16",
			"-dtype", "f32",
			"-shape", "3,4",
			"-exit-blocked",
			"-receipt-out", recPath,
			"-binary", binDigest,
			"-prompt", promptDigest,
			"-capture", capDigest,
			"-override-flag", "DS4_CUDA_MMQ=0",
			refPath, candPath,
		}, &out)
		if err != nil {
			t.Fatalf("runCLI(tensor): %v", err)
		}
		if code != diff.ExitBlocked {
			t.Fatalf("code = %d, want %d (ExitBlocked)", code, diff.ExitBlocked)
		}
		var rep nnparity.TensorReport
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal tensor report: %v", err)
		}
		if !rep.OutlierDominated || rep.TopDims[0].Dim != 2 || rep.Sigma1EnergyFrac < 0.999999 {
			t.Fatalf("unexpected tensor report: %+v", rep)
		}

		recRaw, err := os.ReadFile(recPath)
		if err != nil {
			t.Fatal(err)
		}
		var rec cudaprofparity.Receipt
		if err := json.Unmarshal(recRaw, &rec); err != nil {
			t.Fatal(err)
		}
		pi := cudaprofparity.ValidateReceipt(&rec, binDigest, promptDigest, capDigest, true)
		if pi.Status != diff.StatusMeasured || pi.Passed || !strings.Contains(pi.Detail, "OUTLIER_DOMINATED") {
			t.Fatalf("validated receipt = %+v", pi)
		}
	})

	t.Run("tensor_logits_pass", func(t *testing.T) {
		refPath := filepath.Join(td, "ref_logits.json")
		candPath := filepath.Join(td, "cand_logits.json")
		if err := os.WriteFile(refPath, []byte(`{"logits":[4.0, 9.0, 1.0, 0.5]}`), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(candPath, []byte(`{"logits":[4.0, 2.0, 1.0, 0.5]}`), 0o644); err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		pass, err := run([]string{
			"tensor", "-shape", "4", "-logits", "-topk", "2", "-exclude-id", "1", refPath, candPath,
		}, &out)
		if err != nil || !pass {
			t.Fatalf("tensor -logits pass=%v err=%v\n%s", pass, err, out.String())
		}
		var rep nnparity.TensorReport
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatal(err)
		}
		if rep.Logits == nil || rep.Logits.TokenAgree != 1 || math.Abs(rep.Logits.MaxKL) > 1e-12 {
			t.Fatalf("unexpected logit summary: %+v", rep.Logits)
		}
	})

	t.Run("router_cli_and_receipt", func(t *testing.T) {
		var refLog, candLog strings.Builder
		for l := 0; l < 2; l++ {
			fmt.Fprintf(&refLog, "ROUTE %d 0 1 2 3 4 5 0.25 0.25 0.25 0.25 0.25 0.25", l)
			fmt.Fprintf(&candLog, "ROUTE %d", l)
			if l == 0 {
				candLog.WriteString(" 0 1 2 3 4 5 0.25 0.25 0.25 0.25 0.25 0.25")
			} else {
				candLog.WriteString(" 0 1 2 3 4 6 0.25 0.25 0.25 0.25 0.25 0.25")
			}
			for e := 0; e < 8; e++ {
				rScore := 1.0 - 0.1*float64(e)
				cScore := rScore
				if l == 1 && e == 6 {
					cScore = 0.55 // flips expert 6 ahead of expert 5 (0.50)
				}
				fmt.Fprintf(&refLog, " %.6f", rScore)
				fmt.Fprintf(&candLog, " %.6f", cScore)
			}
			refLog.WriteByte('\n')
			candLog.WriteByte('\n')
		}
		refPath := filepath.Join(td, "ref_route.log")
		candPath := filepath.Join(td, "cand_route.log")
		recPath := filepath.Join(td, "router_receipt.json")
		if err := os.WriteFile(refPath, []byte(refLog.String()), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(candPath, []byte(candLog.String()), 0o644); err != nil {
			t.Fatal(err)
		}

		var out bytes.Buffer
		code, err := runCLI([]string{
			"router",
			"-experts", "8",
			"-topk", "6",
			"-layers", "2",
			"-exit-blocked",
			"-receipt-out", recPath,
			"-binary", binDigest,
			"-prompt", promptDigest,
			"-capture", capDigest,
			refPath, candPath,
		}, &out)
		if err != nil {
			t.Fatalf("runCLI(router): %v", err)
		}
		if code != diff.ExitBlocked {
			t.Fatalf("router code = %d, want %d", code, diff.ExitBlocked)
		}
		var rep nnparity.RouterReport
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatal(err)
		}
		if rep.FirstSetMismatchLayer != 1 || rep.FirstDifferingLayer != 1 {
			t.Fatalf("unexpected router report: %+v", rep)
		}
		raw, err := os.ReadFile(recPath)
		if err != nil {
			t.Fatal(err)
		}
		var rec cudaprofparity.Receipt
		if err := json.Unmarshal(raw, &rec); err != nil {
			t.Fatal(err)
		}
		if rec.FirstDiffPos != -1 || rec.TokenTotal != 0 || !strings.Contains(rec.Detail, "first_set_layer=1") {
			t.Fatalf("router receipt confused layer with position: %+v", rec)
		}
	})

	t.Run("binflip_cli", func(t *testing.T) {
		vals := make([]float64, 64)
		for i := range vals {
			vals[i] = 1.0 + 0.01*float64(i)
		}
		raw, err := nnparity.Encode(vals, nnparity.DTypeF32, 2, 32)
		if err != nil {
			t.Fatal(err)
		}
		refPath := filepath.Join(td, "binflip_ref.f32")
		if err := os.WriteFile(refPath, raw, 0o644); err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		pass, err := run([]string{
			"binflip", "-quant", "q8_1", "-shape", "2,32", "-eps", "1e-4", refPath,
		}, &out)
		if err != nil || !pass {
			t.Fatalf("binflip pass=%v err=%v\n%s", pass, err, out.String())
		}
		var rep nnparity.BinFlipReport
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatal(err)
		}
		if rep.Quant != nnparity.DTypeQ8_1 || rep.TheoreticalAmplification <= 1.0 {
			t.Fatalf("unexpected binflip report: %+v", rep)
		}
	})

	t.Run("tap_dir_p0_gates_receipt_and_tap_map", func(t *testing.T) {
		writeF32 := func(dir, name string, vals []float64) {
			t.Helper()
			b, err := nnparity.Encode(vals, nnparity.DTypeF32, 1, len(vals))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, name), b, 0o644); err != nil {
				t.Fatal(err)
			}
		}

		refDir := filepath.Join(t.TempDir(), "ref")
		candDir := filepath.Join(t.TempDir(), "cand")
		if err := os.MkdirAll(refDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(candDir, 0o755); err != nil {
			t.Fatal(err)
		}
		writeF32(refDir, "P31.L0.ffn_norm.f32", []float64{1, 2})
		writeF32(candDir, "P31.L0.ffn_norm.f32", []float64{1, 2})
		writeF32(refDir, "P31.L0.ffn_shexp.f32", []float64{1, 2})

		// (a) Missing reference tap fails closed by default.
		var out bytes.Buffer
		code, err := runCLI([]string{"tensor", "-tap-dir", "-rel-tol", "0.001", refDir, candDir}, &out)
		if err != nil {
			t.Fatalf("missing tap err = %v", err)
		}
		if code != diff.ExitError {
			t.Fatalf("missing tap code = %d, want %d\n%s", code, diff.ExitError, out.String())
		}
		var rep nnparity.TapBisectReport
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatal(err)
		}
		if rep.Passed || rep.ChainVerified || rep.VerifiedEdgeCount != 0 || len(rep.MissingRefKeys) != 1 || rep.MissingRefKeys[0] != "P0031.L00.ffn_shexp" {
			t.Fatalf("missing tap rep = %+v", rep)
		}

		// (b) Opt-in -allow-partial reports partial=true, chain_verified=false, and non-qualifying receipt.
		out.Reset()
		partRecPath := filepath.Join(td, "tap_partial_receipt.json")
		code, err = runCLI([]string{
			"tensor", "-tap-dir", "-allow-partial", "-rel-tol", "0.001",
			"-receipt-out", partRecPath, "-binary", binDigest, "-prompt", promptDigest, "-capture", capDigest,
			refDir, candDir,
		}, &out)
		if err != nil || code != diff.ExitOK {
			t.Fatalf("allow-partial code=%d err=%v\n%s", code, err, out.String())
		}
		var partRep nnparity.TapBisectReport
		if err := json.Unmarshal(out.Bytes(), &partRep); err != nil {
			t.Fatal(err)
		}
		if !partRep.Partial || partRep.ChainVerified || partRep.VerifiedEdgeCount != 0 {
			t.Fatalf("allow-partial rep = %+v, want Partial=true ChainVerified=false", partRep)
		}
		partRecRaw, err := os.ReadFile(partRecPath)
		if err != nil {
			t.Fatal(err)
		}
		var partRec cudaprofparity.Receipt
		if err := json.Unmarshal(partRecRaw, &partRec); err != nil {
			t.Fatal(err)
		}
		if partRec.Passed {
			t.Fatalf("allow-partial receipt must be non-qualifying (Passed=false): %+v", partRec)
		}

		// (c) Combined -rel-tol 0.5 -max-abs 0.05 must reject [1,3] vs [1,2].
		writeF32(candDir, "P31.L0.ffn_shexp.f32", []float64{1, 3})
		out.Reset()
		code, err = runCLI([]string{"tensor", "-tap-dir", "-rel-tol", "0.5", "-max-abs", "0.05", refDir, candDir}, &out)
		if err != nil {
			t.Fatalf("combined thresholds err = %v", err)
		}
		if code != diff.ExitError {
			t.Fatalf("combined thresholds code = %d, want %d\n%s", code, diff.ExitError, out.String())
		}
		var combRep nnparity.TapBisectReport
		if err := json.Unmarshal(out.Bytes(), &combRep); err != nil {
			t.Fatal(err)
		}
		if combRep.Passed || combRep.FirstBadPos != 31 || combRep.FirstBadLayer != 0 || combRep.FirstBadTap != "ffn_shexp" {
			t.Fatalf("combined thresholds rep = %+v", combRep)
		}

		// Unsupported flag on -tap-dir must exit 2 (ExitUsage), never silently ignored.
		for _, badArgs := range [][]string{
			{"tensor", "-tap-dir", "-max-kl", "0.1", refDir, candDir},
			{"tensor", "-tap-dir", "-logits", refDir, candDir},
			{"tensor", "-tap-dir", "-shape", "1,2", refDir, candDir},
			{"tensor", "-tap-dir", "-dtype", "bf16", refDir, candDir},
		} {
			out.Reset()
			code, err = runCLI(badArgs, &out)
			if code != diff.ExitUsage || err == nil {
				t.Fatalf("args %v => code=%d err=%v, want ExitUsage (2) + error", badArgs, code, err)
			}
		}

		// (d) Receipt FirstDiffPos must record token position (31), NEVER layer (2).
		posRefDir := filepath.Join(t.TempDir(), "pos_ref")
		posCandDir := filepath.Join(t.TempDir(), "pos_cand")
		if err := os.MkdirAll(posRefDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(posCandDir, 0o755); err != nil {
			t.Fatal(err)
		}
		writeF32(posRefDir, "P31.L2.ffn_shexp.f32", []float64{1, 2})
		writeF32(posCandDir, "P31.L2.ffn_shexp.f32", []float64{1, 3})
		tapRecPath := filepath.Join(td, "tap_coord_receipt.json")
		out.Reset()
		code, err = runCLI([]string{
			"tensor", "-tap-dir", "-max-abs", "0.05",
			"-receipt-out", tapRecPath, "-binary", binDigest, "-prompt", promptDigest, "-capture", capDigest,
			posRefDir, posCandDir,
		}, &out)
		if err != nil || code != diff.ExitError {
			t.Fatalf("coord test code=%d err=%v", code, err)
		}
		tapRecRaw, err := os.ReadFile(tapRecPath)
		if err != nil {
			t.Fatal(err)
		}
		var tapRec cudaprofparity.Receipt
		if err := json.Unmarshal(tapRecRaw, &tapRec); err != nil {
			t.Fatal(err)
		}
		if tapRec.FirstDiffPos != 31 {
			t.Fatalf("tap receipt FirstDiffPos = %d, want 31 (never FirstBadLayer=2)", tapRec.FirstDiffPos)
		}

		// (e) -tap-map maps DS4 producer filenames cleanly.
		ds4Ref := filepath.Join(t.TempDir(), "ds4_ref")
		ds4Cand := filepath.Join(t.TempDir(), "ds4_cand")
		if err := os.MkdirAll(ds4Ref, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(ds4Cand, 0o755); err != nil {
			t.Fatal(err)
		}
		writeF32(ds4Ref, "c_ffn_norm-0_pos31.bin", []float64{1, 2})
		writeF32(ds4Cand, "go-L00-ffn_norm-pos31.f32le", []float64{1, 2})
		tapMapFile := filepath.Join(t.TempDir(), "tap_map.json")
		if err := os.WriteFile(tapMapFile, []byte(`{
			"c_ffn_norm-0_pos31.bin":      {"position": 31, "layer": 0, "tap": "ffn_norm", "dtype": "f32"},
			"go-L00-ffn_norm-pos31.f32le": {"position": 31, "layer": 0, "tap": "ffn_norm", "dtype": "f32le"}
		}`), 0o644); err != nil {
			t.Fatal(err)
		}
		out.Reset()
		code, err = runCLI([]string{"tensor", "-tap-dir", "-tap-map", tapMapFile, "-rel-tol", "0.001", ds4Ref, ds4Cand}, &out)
		if err != nil || code != diff.ExitOK {
			t.Fatalf("tap-map code=%d err=%v\n%s", code, err, out.String())
		}
		var mapRep nnparity.TapBisectReport
		if err := json.Unmarshal(out.Bytes(), &mapRep); err != nil {
			t.Fatal(err)
		}
		if !mapRep.Passed || mapRep.MatchedCount != 1 || mapRep.RefCount != 1 || mapRep.CandCount != 1 {
			t.Fatalf("tap-map rep = %+v", mapRep)
		}
	})
}
