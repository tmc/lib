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
}
