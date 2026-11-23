// SPDX-License-Identifier: Apache-2.0

package nvl72

import (
	"encoding/json"
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/nn/moe"
)

const wideEPRunbookPath = "runbooks/wide-ep-nvl72.md"

func readWideEPRunbook(t *testing.T) string {
	t.Helper()
	b, err := os.ReadFile(wideEPRunbookPath)
	if err != nil {
		t.Fatalf("read %s: %v", wideEPRunbookPath, err)
	}
	return string(b)
}

func TestEPRunbookExistsAndEvidenceBoundaries(t *testing.T) {
	doc := readWideEPRunbook(t)

	requiredSubstrings := []string{
		"MODELLED",
		"EMULATED",
		"UNMEASURED",
		"nvl72doctor",
		"IMEX",
		"ncclboot",
		"nccllaunch",
		"NVL72WideEPPlan",
		"NVL72WideEPDispatch",
		"NVL72WideEPHelpers",
		"NOT IMPLEMENTED",
		"#error",
		"eg_nvl72_rank",
		"cuMulticast",
		"eg_wait_ge_sys",
		"AbortDeadline",
		"ncclx.CheckRecv",
		"ErrRecvOverflow",
		"moe.RebalanceExpertsGlobal",
		"moe.PlanExpertShuffle",
		"nvidia/x/nn/moe/ep",
	}
	for _, want := range requiredSubstrings {
		if !strings.Contains(doc, want) {
			t.Errorf("%s missing required content %q", wideEPRunbookPath, want)
		}
	}

	// Guard against accidentally asserting measured NVL72 rack hardware results.
	if !strings.Contains(doc, "No claim in this runbook reports a measured 72-GPU NVL72 hardware run") {
		t.Errorf("%s missing explicit non-hardware-measurement disclaimer", wideEPRunbookPath)
	}
}

func collectExportedSymbols(dir string) (map[string]bool, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	fset := token.NewFileSet()
	syms := make(map[string]bool)
	for _, ent := range entries {
		name := ent.Name()
		if ent.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, filepath.Join(dir, name), nil, 0)
		if err != nil {
			return nil, fmt.Errorf("parse %s/%s: %w", dir, name, err)
		}
		for _, decl := range f.Decls {
			switch d := decl.(type) {
			case *ast.FuncDecl:
				if !d.Name.IsExported() {
					continue
				}
				if d.Recv == nil {
					syms[d.Name.Name] = true
				} else if recvName := receiverTypeName(d.Recv.List[0].Type); recvName != "" {
					syms[recvName+"."+d.Name.Name] = true
				}
			case *ast.GenDecl:
				for _, spec := range d.Specs {
					switch s := spec.(type) {
					case *ast.TypeSpec:
						if s.Name.IsExported() {
							syms[s.Name.Name] = true
						}
					case *ast.ValueSpec:
						for _, id := range s.Names {
							if id.IsExported() {
								syms[id.Name] = true
							}
						}
					}
				}
			}
		}
	}
	return syms, nil
}

func receiverTypeName(expr ast.Expr) string {
	switch e := expr.(type) {
	case *ast.Ident:
		return e.Name
	case *ast.StarExpr:
		return receiverTypeName(e.X)
	case *ast.IndexExpr:
		return receiverTypeName(e.X)
	case *ast.IndexListExpr:
		return receiverTypeName(e.X)
	default:
		return ""
	}
}

func verifySymbolRefs(pkgDirs map[string]string, refs []string) error {
	cache := make(map[string]map[string]bool, len(pkgDirs))
	for _, ref := range refs {
		pkg, sym, ok := strings.Cut(ref, ".")
		if !ok {
			return fmt.Errorf("malformed symbol ref %q", ref)
		}
		dir, ok := pkgDirs[pkg]
		if !ok {
			return fmt.Errorf("unknown package %q in ref %q", pkg, ref)
		}
		syms, loaded := cache[pkg]
		if !loaded {
			var err error
			syms, err = collectExportedSymbols(dir)
			if err != nil {
				return err
			}
			cache[pkg] = syms
		}
		if !syms[sym] {
			return fmt.Errorf("symbol %s not exported by package %s (%s)", sym, pkg, dir)
		}
	}
	return nil
}

func TestEPRunbookReferencedSymbolsExist(t *testing.T) {
	doc := readWideEPRunbook(t)
	pkgDirs := map[string]string{
		"nvl72":    ".",
		"ncclx":    filepath.Join("..", "ncclx"),
		"ncclboot": filepath.Join("..", "ncclx", "ncclboot"),
		"moe":      filepath.Join("..", "..", "nn", "moe"),
		"ep":       filepath.Join("..", "..", "nn", "moe", "ep"),
	}

	referenced := []string{
		"nvl72.NVL72WideEP",
		"nvl72.NVL72WideEPPlan",
		"nvl72.NVL72WideEPPlan.MaxSlotsPerRank",
		"nvl72.NVL72WideEPDispatch",
		"nvl72.NVL72WideEPDispatch.ReferenceInto",
		"nvl72.NVL72WideEPExpertScale",
		"nvl72.NVL72WideEPCombine",
		"nvl72.NVL72WideEPHelpers",
		"nvl72.FusedMoERouter",
		"nvl72.ComputeRoutingPlan",
		"nvl72.EstimateEPAllToAll",
		"nvl72.EstimateMultiRackPodEP",
		"nvl72.LookupPodSpec",
		"nvl72.PlanGINMultiRackEP",
		"nvl72.ReadIMEX",
		"nvl72.DCGMSpec58030",
		"nvl72.Limits",
		"nvl72.IMEXLinkIssues",
		"nvl72.VerifyNVL72IMEXDomain",
		"nvl72.GB200NVL72",
		"nvl72.GB300NVL72",
		"nvl72.DomainUp",
		"nvl72.NodeReady",
		"nvl72.ConnectionConnected",
		"nvl72.ErrRecvOverflow",
		"nvl72.ErrRecvBufferTooSmall",
		"ncclx.Config",
		"ncclx.NewLayout",
		"ncclx.WorstCaseRecvRows",
		"ncclx.CheckRecv",
		"ncclx.ErrRecvOverflow",
		"ncclboot.Config",
		"ncclboot.ConfigFromEnv",
		"ncclboot.ShareID",
		"ncclboot.InitComm",
		"ncclboot.DefaultTimeout",
		"moe.EPLBConfig",
		"moe.EPLBPlacement",
		"moe.ResolveNumPhysicalExperts",
		"moe.RebalanceExpertsGlobal",
		"moe.PlanExpertShuffle",
		"ep.RankWorker",
		"ep.PlanRebalance",
		"ep.Rebalance",
		"ep.MonolithicForward",
	}

	for _, ref := range referenced {
		_, sym, _ := strings.Cut(ref, ".")
		if !strings.Contains(doc, ref) && !strings.Contains(doc, sym) {
			t.Errorf("runbook does not cite %s", ref)
		}
	}
	if err := verifySymbolRefs(pkgDirs, referenced); err != nil {
		t.Fatalf("runbook symbol check failed: %v", err)
	}

	// Negative self-control: verify a nonexistent symbol is rejected.
	if err := verifySymbolRefs(pkgDirs, []string{"nvl72.NonExistentWideEPSymbol"}); err == nil {
		t.Fatalf("verifySymbolRefs accepted nonexistent symbol")
	}
}

type runbookSizingConfig struct {
	Gen                 string  `json:"gen"`
	NumRacks            int     `json:"num_racks"`
	Ranks               int     `json:"ranks"`
	TokensPerRank       int     `json:"tokens_per_rank"`
	HiddenSize          int     `json:"hidden_size"`
	ExpertInter         int     `json:"expert_inter"`
	TopK                int     `json:"top_k"`
	NumLogicalExperts   int     `json:"num_logical_experts"`
	NumRedundantExperts int     `json:"num_redundant_experts"`
	TotalExperts        int     `json:"total_experts"`
	NumSMs              int     `json:"num_sms"`
	VMMGranBytes        uintptr `json:"vmm_gran_bytes"`
	McGranBytes         uintptr `json:"mc_gran_bytes"`
	RankDedup           bool    `json:"rank_dedup"`
}

func extractJSONBlock(doc string) (string, error) {
	const startTag = "```json\n"
	i := strings.Index(doc, startTag)
	if i < 0 {
		return "", errors.New("missing ```json block")
	}
	rest := doc[i+len(startTag):]
	j := strings.Index(rest, "\n```")
	if j < 0 {
		return "", errors.New("unterminated ```json block")
	}
	return rest[:j], nil
}

func TestEPRunbookSizingConfigValid(t *testing.T) {
	doc := readWideEPRunbook(t)
	rawJSON, err := extractJSONBlock(doc)
	if err != nil {
		t.Fatalf("extractJSONBlock: %v", err)
	}

	var cfg runbookSizingConfig
	if err := json.Unmarshal([]byte(rawJSON), &cfg); err != nil {
		t.Fatalf("unmarshal sizing config: %v", err)
	}

	// 1. Validate Wide-EP plan & worst-case receive row consistency.
	plan := NVL72WideEPPlan{
		TokensPerRank: cfg.TokensPerRank,
		TopK:          cfg.TopK,
		TotalExperts:  cfg.TotalExperts,
		Ranks:         cfg.Ranks,
	}
	if _, err := plan.norm(); err != nil {
		t.Fatalf("NVL72WideEPPlan.norm: %v", err)
	}
	if got, want := plan.MaxSlotsPerRank(), ncclx.WorstCaseRecvRows(cfg.Ranks, cfg.TokensPerRank, cfg.TopK); got != want {
		t.Fatalf("MaxSlotsPerRank = %d, want WorstCaseRecvRows = %d", got, want)
	}

	// 2. Validate modelled intra-rack all-to-all & pod estimates.
	estDedup, err := EstimateEPAllToAll(EPAllToAll{
		Gen:           cfg.Gen,
		Ranks:         cfg.Ranks,
		TokensPerRank: cfg.TokensPerRank,
		Hidden:        cfg.HiddenSize,
		TopK:          cfg.TopK,
		Experts:       cfg.TotalExperts,
		ExpertInter:   cfg.ExpertInter,
		RankDedup:     cfg.RankDedup,
	})
	if err != nil {
		t.Fatalf("EstimateEPAllToAll(dedup): %v", err)
	}
	estNaive, err := EstimateEPAllToAll(EPAllToAll{
		Gen:           cfg.Gen,
		Ranks:         cfg.Ranks,
		TokensPerRank: cfg.TokensPerRank,
		Hidden:        cfg.HiddenSize,
		TopK:          cfg.TopK,
		Experts:       cfg.TotalExperts,
		ExpertInter:   cfg.ExpertInter,
		RankDedup:     false,
	})
	if err != nil {
		t.Fatalf("EstimateEPAllToAll(naive): %v", err)
	}
	if !(estDedup.DispatchBytes < estNaive.DispatchBytes && estDedup.CombineBytes < estNaive.CombineBytes) {
		t.Fatalf("rank dedup did not reduce modelled traffic: dedup=(%.0f, %.0f) naive=(%.0f, %.0f)",
			estDedup.DispatchBytes, estDedup.CombineBytes, estNaive.DispatchBytes, estNaive.CombineBytes)
	}

	pod, err := EstimateMultiRackPodEP(cfg.Gen, cfg.NumRacks, cfg.TokensPerRank, cfg.HiddenSize, cfg.TopK, cfg.TotalExperts)
	if err != nil {
		t.Fatalf("EstimateMultiRackPodEP: %v", err)
	}
	if pod.TotalGPUs != cfg.Ranks {
		t.Fatalf("pod.TotalGPUs = %d, want %d", pod.TotalGPUs, cfg.Ranks)
	}

	// 3. Validate MoonEP symmetric layout & CheckRecv overflow behavior.
	layout, err := ncclx.NewLayout(ncclx.Config{
		S:      cfg.TokensPerRank,
		H:      cfg.HiddenSize,
		K:      cfg.TopK,
		E:      cfg.TotalExperts,
		R:      cfg.Ranks,
		NumSMs: cfg.NumSMs,
	}, cfg.VMMGranBytes, cfg.McGranBytes)
	if err != nil {
		t.Fatalf("ncclx.NewLayout: %v", err)
	}
	if layout.HiddenChunkBytes() == 0 || layout.MetaChunkBytes() == 0 {
		t.Fatalf("expected non-zero MoonEP layout chunks: hidden=%d meta=%d", layout.HiddenChunkBytes(), layout.MetaChunkBytes())
	}

	// Balanced routing fits in NvSCapacity.
	balancedTPE := make([]int32, cfg.Ranks*cfg.TotalExperts)
	epn := cfg.TotalExperts / cfg.Ranks
	for src := 0; src < cfg.Ranks; src++ {
		for dst := 0; dst < cfg.Ranks; dst++ {
			// Spread S*K routes evenly across the 72 destination ranks (64*8 = 512 routes/src -> ~7 per dst).
			balancedTPE[src*cfg.TotalExperts+dst*epn] = int32((cfg.TokensPerRank * cfg.TopK) / cfg.Ranks)
		}
	}
	if err := layout.CheckRecv(balancedTPE); err != nil {
		t.Fatalf("balanced routing rejected by Layout.CheckRecv: %v", err)
	}

	// Skewed routing sending every rank's routes to expert 0 overflows NvSCapacity.
	skewedTPE := make([]int32, cfg.Ranks*cfg.TotalExperts)
	for src := 0; src < cfg.Ranks; src++ {
		skewedTPE[src*cfg.TotalExperts+0] = int32(cfg.TokensPerRank * cfg.TopK)
	}
	if err := layout.CheckRecv(skewedTPE); !errors.Is(err, ErrRecvOverflow) {
		t.Fatalf("skewed routing CheckRecv err = %v, want ErrRecvOverflow", err)
	}

	// 4. Validate EPLB physical slot resolution, global rebalance, and 3-phase shuffle planning.
	resolved, err := moe.ResolveNumPhysicalExperts(cfg.NumLogicalExperts, cfg.NumRedundantExperts, cfg.Ranks)
	if err != nil {
		t.Fatalf("ResolveNumPhysicalExperts: %v", err)
	}
	if resolved != cfg.TotalExperts {
		t.Fatalf("ResolveNumPhysicalExperts = %d, want %d", resolved, cfg.TotalExperts)
	}
	oldPlacement := make([]int32, cfg.TotalExperts)
	for i := 0; i < cfg.NumLogicalExperts; i++ {
		oldPlacement[i] = int32(i)
	}
	for i := cfg.NumLogicalExperts; i < cfg.TotalExperts; i++ {
		oldPlacement[i] = int32(cfg.NumLogicalExperts - 1)
	}
	loads := make([]float64, cfg.NumLogicalExperts)
	for e := range loads {
		loads[e] = 1000.0 / float64(e+1)
	}
	eplb, err := moe.RebalanceExpertsGlobal(loads, moe.EPLBConfig{
		NumRoutedExperts:   cfg.NumLogicalExperts,
		NumPhysicalExperts: cfg.TotalExperts,
		EPSize:             cfg.Ranks,
		Decay:              0.9,
	})
	if err != nil {
		t.Fatalf("RebalanceExpertsGlobal: %v", err)
	}
	shuffle, err := moe.PlanExpertShuffle(oldPlacement, eplb.PhysicalToLogical, cfg.Ranks)
	if err != nil {
		t.Fatalf("PlanExpertShuffle: %v", err)
	}
	if len(shuffle.P2PWaves) == 0 {
		t.Fatalf("expected non-empty P2PWaves for 72-rank EPLB rebalance")
	}
}
