package egcompilecmd

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/ir/lower"
)

// The rotary table ABI uses the same nonnegative i32 position domain
// as decoder position buffers. The facts record has no context ceiling.
const maxRoPEPosition = math.MaxInt32

var qkRoPEArtifactName = regexp.MustCompile(`^(rope_(cos|sin)_[qk]\.[^.]+|[qk]-kernel[0-9]+\.tileir)$`)

type qkRoPEReceipt struct {
	Version     int               `json:"version"`
	Scope       string            `json:"scope"`
	FactsSHA256 string            `json:"facts_sha256"`
	Layer       int               `json:"layer"`
	PositionMax int               `json:"position_max"`
	Positions   []int             `json:"positions"`
	RoPE        graph.RoPE        `json:"rope"`
	Layout      string            `json:"output_layout"`
	Stages      []qkRoPEStage     `json:"stages"`
	SHA256      map[string]string `json:"artifact_sha256"`
}

type qkRoPEStage struct {
	Name          string         `json:"name"`
	Entry         string         `json:"entry"`
	Heads         int            `json:"heads"`
	Inputs        []lower.Tensor `json:"inputs"`
	Weights       []lower.Weight `json:"weights"`
	Temporaries   []lower.Tensor `json:"temporaries"`
	Output        lower.Tensor   `json:"output"`
	TableEncoding string         `json:"table_encoding"`
	Tables        []string       `json:"tables"`
	TileIR        []qkTileLaunch `json:"tileir,omitempty"`
}

func runQKRoPE(args []string, stderr io.Writer) int {
	fs := flag.NewFlagSet("eg compile qk-rope", flag.ContinueOnError)
	fs.SetOutput(stderr)
	facts := fs.String("facts", "", "path to a model facts JSON record")
	layer := fs.Int("layer", 0, "physical decoder layer index")
	positionSpec := fs.String("positions", "", "comma-separated token positions, in input row order")
	out := fs.String("aot-out", "", "write artifacts to a new directory")
	check := fs.String("aot-check", "", "compare artifacts with an existing directory")
	withTileIR := fs.Bool("tileir", false, "include executable Tile IR and its launch bindings")
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		return 2
	}
	if *facts == "" || *positionSpec == "" || (*out == "") == (*check == "") || fs.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: eg compile qk-rope -facts facts.json [-layer index] -positions 0,1 [-tileir] {-aot-out dir | -aot-check dir}")
		return 2
	}
	var positions []int
	for _, s := range strings.Split(*positionSpec, ",") {
		p, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil || p < 0 || p > maxRoPEPosition {
			fmt.Fprintf(stderr, "egcompile: invalid token position %q, want 0..%d\n", s, maxRoPEPosition)
			return 2
		}
		positions = append(positions, p)
	}
	artifacts, err := qkRoPEArtifacts(*facts, *layer, positions, *withTileIR)
	if err == nil {
		err = publishAOT(compileOptions{aotOut: *out, aotCheck: *check}, artifacts, qkRoPEArtifactName.MatchString)
	}
	if err != nil {
		fmt.Fprintf(stderr, "egcompile: qk-rope: %v\n", err)
		return 1
	}
	return 0
}

func qkRoPEArtifacts(path string, layer int, positions []int, withTileIR bool) ([]aotArtifact, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read model facts: %w", err)
	}
	m, err := graph.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("decode model facts: %w", err)
	}
	imported, err := lower.ImportLayer(m, layer, len(positions))
	if err != nil {
		return nil, err
	}
	facts := &m.Layers[layer]
	receipt := qkRoPEReceipt{
		Version: 1, Scope: "q_k_projections_and_rotary_embedding",
		FactsSHA256: fmt.Sprintf("%x", sha256.Sum256(data)),
		Layer:       layer, PositionMax: maxRoPEPosition, Positions: positions, RoPE: facts.RoPE,
		Layout: "token_head_column_interleaved", SHA256: make(map[string]string),
	}
	var artifacts []aotArtifact
	for _, stage := range imported.Stages {
		heads := facts.Heads
		switch stage.Name {
		case "q":
		case "k":
			heads = facts.KVHeads
		default:
			continue
		}
		p, err := lower.Compile(stage.Expr, "stage_"+stage.Name, stage.Out)
		if err != nil {
			return nil, fmt.Errorf("compile %s: %w", stage.Name, err)
		}
		source, err := p.Source()
		if err != nil {
			return nil, fmt.Errorf("emit %s CUDA: %w", stage.Name, err)
		}
		js, err := json.MarshalIndent(p, "", "  ")
		if err != nil {
			return nil, fmt.Errorf("encode %s plan: %w", stage.Name, err)
		}
		cos, sin := lower.RoPETables(facts, heads, positions)
		cosName, sinName := "rope_cos_"+stage.Name, "rope_sin_"+stage.Name
		cosData, err := encodeRoPETable(cosName, cos.Data)
		if err != nil {
			return nil, err
		}
		sinData, err := encodeRoPETable(sinName, sin.Data)
		if err != nil {
			return nil, err
		}
		artifacts = append(artifacts,
			aotArtifact{stage.Name + ".cu", []byte(source)},
			aotArtifact{stage.Name + ".plan.json", append(js, '\n')},
			aotArtifact{cosName + ".f32le", cosData},
			aotArtifact{sinName + ".f32le", sinData},
		)
		stageReceipt := qkRoPEStage{
			Name: stage.Name, Entry: p.Name + "_run", Heads: heads,
			Inputs: p.Inputs, Weights: stage.Weights, Temporaries: p.Temps, Output: p.Output,
			TableEncoding: "float32_little_endian_row_major",
			Tables:        []string{cosName + ".f32le", sinName + ".f32le"},
		}
		if withTileIR {
			files, launches, err := qkTileArtifacts(stage.Name, p)
			if err != nil {
				return nil, fmt.Errorf("export %s Tile IR: %w", stage.Name, err)
			}
			artifacts = append(artifacts, files...)
			stageReceipt.TileIR = launches
		}
		receipt.Stages = append(receipt.Stages, stageReceipt)
	}
	if len(receipt.Stages) != 2 {
		return nil, fmt.Errorf("imported layer did not provide both q and k stages")
	}
	for _, a := range artifacts {
		receipt.SHA256[a.name] = fmt.Sprintf("%x", sha256.Sum256(a.data))
	}
	js, err := json.MarshalIndent(receipt, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("encode qk-rope receipt: %w", err)
	}
	return append(artifacts, aotArtifact{"stage.json", append(js, '\n')}), nil
}

func encodeRoPETable(name string, values []float64) ([]byte, error) {
	data := make([]byte, 0, 4*len(values))
	for i, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("%s table element %d is nonfinite", name, i)
		}
		data = binary.LittleEndian.AppendUint32(data, math.Float32bits(float32(v)))
	}
	return data, nil
}
