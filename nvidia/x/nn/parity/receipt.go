package parity

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	cudaprofparity "github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

// ReceiptMeta supplies provenance bindings for hash-bound [cudaprofparity.Receipt] emission.
// Binary, Prompt, and Capture accept either a 64-character hex SHA-256 digest or a file path.
type ReceiptMeta struct {
	Binary        string
	Prompt        string
	Capture       string
	GitSHA        string
	GitDirty      bool
	OverrideFlags []string
	ProcessWallMS float64
}

// ResolveDigest returns a lowercase 64-hex SHA-256 digest when pathOrSHA is already a
// 64-hex digest (and no file exists at that path), or hashes the file at pathOrSHA.
func ResolveDigest(pathOrSHA string) (string, error) {
	s := strings.TrimSpace(pathOrSHA)
	if s == "" {
		return "", nil
	}
	if isHexSHA256(s) {
		if _, err := os.Stat(s); os.IsNotExist(err) {
			return strings.ToLower(s), nil
		}
	}
	return cudaprofparity.SHA256File(s)
}

func isHexSHA256(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < 64; i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
			return false
		}
	}
	return true
}

func (m ReceiptMeta) resolveBase(passed bool) (*cudaprofparity.Receipt, error) {
	binSHA, err := ResolveDigest(m.Binary)
	if err != nil {
		return nil, fmt.Errorf("parity: hash binary %q: %w", m.Binary, err)
	}
	promptSHA, err := ResolveDigest(m.Prompt)
	if err != nil {
		return nil, fmt.Errorf("parity: hash prompt %q: %w", m.Prompt, err)
	}
	capSHA, err := ResolveDigest(m.Capture)
	if err != nil {
		return nil, fmt.Errorf("parity: hash capture %q: %w", m.Capture, err)
	}
	return &cudaprofparity.Receipt{
		ParityInput: diff.ParityInput{
			Status:        diff.StatusMeasured,
			Passed:        passed,
			MTimeOnly:     false,
			BinarySHA256:  binSHA,
			PromptSHA256:  promptSHA,
			CaptureSHA256: capSHA,
			FirstDiffPos:  -1,
		},
		GitSHA:        strings.TrimSpace(m.GitSHA),
		GitDirty:      m.GitDirty,
		OverrideFlags: slices.Clone(m.OverrideFlags),
		ProcessWallMS: m.ProcessWallMS,
	}, nil
}

// BuildTensorReceipt constructs a hash-bound [cudaprofparity.Receipt] from a [TensorReport].
func BuildTensorReceipt(rep *TensorReport, meta ReceiptMeta) (*cudaprofparity.Receipt, error) {
	if rep == nil {
		return nil, fmt.Errorf("parity: nil tensor report")
	}
	r, err := meta.resolveBase(rep.Passed)
	if err != nil {
		return nil, err
	}
	allFinite := rep.AllFinite
	r.AllFinite = &allFinite
	r.FirstDiffPos = rep.FirstDiffPos
	if !rep.AllFinite {
		r.Detail = strings.Join(rep.Warnings, "; ")
		return r, nil
	}

	maxAbs := rep.MaxAbsDiff
	outFrac := rep.OutsideFrac
	cosSim := rep.AllRows.MinCosine
	if rep.NonBOS != nil {
		cosSim = rep.NonBOS.MinCosine
	}
	r.MaxAbsDiff = &maxAbs
	r.OutsideFrac = &outFrac
	r.CosineSim = &cosSim

	var parts []string
	if rep.OutlierDominated {
		parts = append(parts, fmt.Sprintf("OUTLIER_DOMINATED(row%d=%.1f%%)", rep.DominantRefRow, rep.DominantRefEnergyShare*100.0))
	}
	parts = append(parts, fmt.Sprintf("agg_rel=%.5f", rep.AggregateRelRMSE))
	if rep.NonBOS != nil {
		parts = append(parts, fmt.Sprintf("nonbos_rel=%.5f", rep.NonBOS.MedianRelRMSE))
	}
	if len(rep.TopDims) > 0 && rep.TopDimsCumulativeShare > 0 {
		limit := min(2, len(rep.TopDims))
		dims := make([]string, 0, limit)
		var share float64
		for i := 0; i < limit; i++ {
			dims = append(dims, strconv.Itoa(rep.TopDims[i].Dim))
			share += rep.TopDims[i].EnergyShare
		}
		parts = append(parts, fmt.Sprintf("top_dims=%s(%.1f%%)", strings.Join(dims, ","), share*100.0))
	}
	if rep.Sigma1EnergyFrac > 0 {
		parts = append(parts, fmt.Sprintf("svd1=%.1f%%", rep.Sigma1EnergyFrac*100.0))
	}
	if rep.Logits != nil {
		r.TokenAgree = rep.Logits.TokenAgree
		r.TokenTotal = rep.Logits.TokenTotal
		parts = append(parts, fmt.Sprintf("top1=%d/%d", rep.Logits.TokenAgree, rep.Logits.TokenTotal))
		parts = append(parts, fmt.Sprintf("kl=%.3e", rep.Logits.MaxKL))
	}
	r.Detail = strings.Join(parts, "; ")
	return r, nil
}

// BuildRouterReceipt constructs a hash-bound [cudaprofparity.Receipt] from a [RouterReport].
func BuildRouterReceipt(rep *RouterReport, meta ReceiptMeta) (*cudaprofparity.Receipt, error) {
	if rep == nil {
		return nil, fmt.Errorf("parity: nil router report")
	}
	r, err := meta.resolveBase(rep.Passed)
	if err != nil {
		return nil, err
	}
	allFinite := true
	r.AllFinite = &allFinite
	r.TokenAgree = rep.Counts[string(RouterExactMatch)]
	r.TokenTotal = rep.NumLayers
	r.FirstDiffPos = rep.FirstDifferingLayer

	parts := []string{
		fmt.Sprintf("router=%s", rep.Verdict),
		fmt.Sprintf("exact=%d/%d", r.TokenAgree, rep.NumLayers),
	}
	if rep.FirstDifferingLayer >= 0 {
		parts = append(parts, fmt.Sprintf("first_diff_layer=%d", rep.FirstDifferingLayer))
	}
	if len(rep.ScoreLayers) > 0 {
		parts = append(parts, fmt.Sprintf("min_margin=%.3e", rep.MinScoreMargin))
	}
	if rep.ResidualBisection != nil {
		var minCos float64 = 2.0
		for _, e := range rep.ResidualBisection.Layers {
			minCos = min(minCos, e.CosineSim)
		}
		if rep.ResidualBisection.FallbackLayer != nil {
			minCos = min(minCos, rep.ResidualBisection.FallbackLayer.CosineSim)
		}
		if minCos <= 1.0 {
			r.CosineSim = &minCos
		}
		if rep.ResidualBisection.EffectiveFirstDropLayer >= 0 {
			parts = append(parts, fmt.Sprintf("residual_drop_layer=%d", rep.ResidualBisection.EffectiveFirstDropLayer))
		}
	}
	r.Detail = strings.Join(parts, "; ")
	return r, nil
}

// BuildBinFlipReceipt constructs a hash-bound [cudaprofparity.Receipt] from a [BinFlipReport].
func BuildBinFlipReceipt(rep *BinFlipReport, passed bool, meta ReceiptMeta) (*cudaprofparity.Receipt, error) {
	if rep == nil {
		return nil, fmt.Errorf("parity: nil binflip report")
	}
	r, err := meta.resolveBase(passed && rep.AllFinite)
	if err != nil {
		return nil, err
	}
	allFinite := rep.AllFinite
	r.AllFinite = &allFinite
	r.FirstDiffPos = rep.FirstFlipRow
	outFrac := rep.ObservedFlipFrac
	r.OutsideFrac = &outFrac
	r.Detail = fmt.Sprintf("quant=%s; eps=%.3e; flips=%d; pred_rmse=%.3e; post_rmse=%.3e; amp=%.1fx",
		rep.Quant, rep.Eps, rep.ObservedFlips, rep.PredictedRMSE, rep.PostQuantRMSE, rep.EmpiricalAmplification)
	return r, nil
}

// WriteReceipt marshals r as indented JSON to path.
func WriteReceipt(path string, r *cudaprofparity.Receipt) error {
	if r == nil {
		return fmt.Errorf("parity: nil receipt")
	}
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}
