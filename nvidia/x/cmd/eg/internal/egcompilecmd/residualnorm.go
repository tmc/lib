package egcompilecmd

import (
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"regexp"

	"github.com/tmc/lib/nvidia/x/ir/lower"
)

// This stage accepts exactly the ModelIR program exercised by
// TestPL20ResidualNormFixture in examples/internal/egraphfacts. Binding its
// serialized bytes to the term below keeps this path independent of any
// unimplemented whole-model ModelIR import.
const (
	residualNormModelIRSHA = "67ae595d7793dddc3fff82e9987d206040c1971bcaa83b9cfa87e3a2058adec1"
	residualNormHandoffSHA = "beff35159ab374125f4a7010217b3796ebdde7317a00bf776d4cea77f4cb3b43"
)

var residualNormArtifact = regexp.MustCompile(`^residual-norm-kernel[0-9]+\.tileir$`)

type residualNormReceipt struct {
	Version       int               `json:"version"`
	Scope         string            `json:"scope"`
	Provenance    string            `json:"provenance"`
	HandoffSHA256 string            `json:"handoff_sha256"`
	ModelIRSHA256 string            `json:"modelir_sha256"`
	Target        string            `json:"target"`
	Epsilon       float32           `json:"epsilon"`
	Inputs        []lower.Tensor    `json:"inputs"`
	Outputs       []lower.Tensor    `json:"outputs"`
	CUDA          residualNormCUDA  `json:"cuda"`
	TileIR        []qkTileLaunch    `json:"tileir"`
	SHA256        map[string]string `json:"artifact_sha256"`
}

type residualNormCUDA struct {
	File      string   `json:"file"`
	Entry     string   `json:"entry"`
	Rows      int      `json:"rows"`
	Arguments []string `json:"tensor_arguments"`
	Grid      [3]int   `json:"grid"`
	Block     [3]int   `json:"block"`
}

func runResidualNorm(args []string, stderr io.Writer) int {
	fs := flag.NewFlagSet("eg compile residual-norm", flag.ContinueOnError)
	fs.SetOutput(stderr)
	modelIR := fs.String("modelir", "", "path to the pinned PL20 residual-norm ModelIR fixture")
	out := fs.String("aot-out", "", "write artifacts to a new directory")
	check := fs.String("aot-check", "", "compare artifacts with an existing directory")
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		return 2
	}
	if *modelIR == "" || (*out == "") == (*check == "") || fs.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: eg compile residual-norm -modelir pl20-residual-norm.modelir {-aot-out dir | -aot-check dir}")
		return 2
	}
	artifacts, err := residualNormArtifacts(*modelIR)
	if err == nil {
		err = publishAOT(compileOptions{aotOut: *out, aotCheck: *check}, artifacts, residualNormArtifact.MatchString)
	}
	if err != nil {
		fmt.Fprintf(stderr, "egcompile: residual-norm: %v\n", err)
		return 1
	}
	return 0
}

func residualNormArtifacts(path string) ([]aotArtifact, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read ModelIR: %w", err)
	}
	if digest := fmt.Sprintf("%x", sha256.Sum256(data)); digest != residualNormModelIRSHA {
		return nil, fmt.Errorf("unsupported ModelIR sha256 %s, want pinned substrate %s", digest, residualNormModelIRSHA)
	}
	const (
		rows   = 1
		width  = 960
		eps    = 1e-5
		target = "sm_103a"
	)
	b := lower.NewBuilder()
	residual := b.Input("residual", lower.BF16, rows, width)
	branch := b.Input("branch", lower.BF16, rows, width)
	weight := b.Input("norm_weight", lower.F32, width)
	root := b.ResidualRMSNormOutputsWithPrecision(residual, branch, weight, width, eps, lower.BF16, lower.SumPrecisionBF16)
	expr, _, err := lower.OptimizeRewrites(b.G, root)
	if err != nil {
		return nil, fmt.Errorf("optimize residual norm: %w", err)
	}
	p, err := lower.CompileWithOptions(expr, "residual_norm", lower.BF16, lower.CompileOptions{
		Target: target, SumPrecision: lower.SumPrecisionBF16,
	})
	if err != nil {
		return nil, fmt.Errorf("compile residual norm: %w", err)
	}
	if len(p.Kernels) != 1 || p.Kernels[0].Row == nil || len(p.Temps) != 0 {
		return nil, fmt.Errorf("residual norm did not lower to one row kernel without workspace")
	}
	source, err := p.Source()
	if err != nil {
		return nil, fmt.Errorf("emit CUDA: %w", err)
	}
	tileFiles, tileLaunches, err := qkTileArtifacts("residual-norm", p)
	if err != nil {
		return nil, fmt.Errorf("emit Tile IR: %w", err)
	}

	const cudaFile = "residual-norm.cu"
	k := p.Kernels[0]
	launch := k.Row.Launch(rows)
	receipt := residualNormReceipt{
		Version: 1, Scope: "residual_add_rmsnorm_row",
		Provenance: "handoff-derived substrate", HandoffSHA256: residualNormHandoffSHA, ModelIRSHA256: residualNormModelIRSHA,
		Target: target, Epsilon: eps, Inputs: p.Inputs, Outputs: p.AllOutputs(),
		CUDA:   residualNormCUDA{cudaFile, launch.Kernel, rows, k.Args, launch.Grid, launch.Block},
		TileIR: tileLaunches,
		SHA256: make(map[string]string),
	}
	artifacts := append([]aotArtifact{{cudaFile, []byte(source)}}, tileFiles...)
	for _, file := range artifacts {
		receipt.SHA256[file.name] = fmt.Sprintf("%x", sha256.Sum256(file.data))
	}
	plan, err := json.MarshalIndent(receipt, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("encode residual norm launch plan: %w", err)
	}
	return append(artifacts, aotArtifact{"plan.json", append(plan, '\n')}), nil
}
