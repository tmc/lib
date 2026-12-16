package cudacallgraph

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"slices"

	"github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// Position is a source coordinate. A zero line or column is unknown.
type Position struct {
	File   string `json:"file"`
	Line   int    `json:"line,omitempty"`
	Column int    `json:"column,omitempty"`
}

// ConstInt distinguishes a constant zero from an unknown value.
type ConstInt struct {
	Value int64 `json:"value"`
	Known bool  `json:"known"`
}

// Graph is an offline account of launches and GPU functions. Its zero value
// is an empty graph. IDs include artifact contents and symbols, so two modules
// with identically named kernels remain distinct.
type Graph struct {
	Inputs   []Input       `json:"inputs,omitempty"`
	Kernels  []*Kernel     `json:"kernels,omitempty"`
	Launches []*LaunchSite `json:"launches,omitempty"`
	Edges    []Edge        `json:"edges,omitempty"`
	Unknowns []Unknown     `json:"unknowns,omitempty"`
}

// Input identifies the exact bytes that were inspected.
type Input struct {
	File   string `json:"file"`
	Format string `json:"format"`
	SHA256 string `json:"sha256"`
}

// Kernel is a GPU entry or device function. Only layers actually read from an
// input are populated. Source and compiled artifacts are joined only with
// explicit provenance, never by an unqualified function name.
type Kernel struct {
	ID     string      `json:"id"`
	Name   string      `json:"name"`
	Entry  bool        `json:"entry"`
	Pos    Position    `json:"position"`
	Source *SourceFact `json:"source,omitempty"`
	TileIR *TileIRFact `json:"tileir,omitempty"`
	PTX    *ptx.Kernel `json:"ptx,omitempty"`
	Cubin  *CubinFact  `json:"cubin,omitempty"`
	SASS   *SASSFact   `json:"sass,omitempty"`
}

// SourceFact contains a lexically recognized CUDA function. It does not claim
// C++ semantic analysis, template instantiation, or compiler output.
type SourceFact struct {
	Language string   `json:"language"`
	Text     string   `json:"text"`
	Includes []string `json:"includes,omitempty"`
}

// TileIRFact preserves parsed operations, parameter types, shapes, source
// locations, and attached compiler remarks using the repository's Tile IR AST.
// It is a peer of CUDA C input and does not imply a PTX intermediate.
type TileIRFact struct {
	Function *tileir.Function `json:"function"`
}

// CubinFact contains recorded ELF metadata. TextBytes is read from the text
// section, not estimated from a source file or instruction count.
type CubinFact struct {
	Arch      string     `json:"arch"`
	Metadata  elf.Kernel `json:"metadata"`
	TextBytes uint64     `json:"text_bytes"`
}

// SASSFact contains decoded or explicitly supplied instructions. CFG is kept
// out of JSON because it contains links back to the instruction graph.
type SASSFact struct {
	Arch     string         `json:"arch,omitempty"`
	Function *sass.Function `json:"function"`
	CFG      *sass.CFG      `json:"-"`
}

// LaunchSite describes a source or profile-observed host launch. KernelID is
// empty when the target has not been resolved. Language need not be Go.
type LaunchSite struct {
	Process   string `json:"process,omitempty"`
	GraphNode string `json:"graph_node,omitempty"`

	HostFrames  []HostFrame `json:"host_frames,omitempty"`
	NVTX        []string    `json:"nvtx,omitempty"`
	Attribution string      `json:"attribution,omitempty"`

	ID           string       `json:"id"`
	Pos          Position     `json:"position"`
	Language     string       `json:"language"`
	Caller       string       `json:"caller"`
	Kind         string       `json:"kind"`
	KernelID     string       `json:"kernel_id,omitempty"`
	KernelName   string       `json:"kernel_name,omitempty"`
	ModuleSHA256 string       `json:"module_sha256,omitempty"`
	InClosure    bool         `json:"in_closure,omitempty"`
	Grid         [3]ConstInt  `json:"grid"`
	Block        [3]ConstInt  `json:"block"`
	DynamicSmem  ConstInt     `json:"dynamic_smem"`
	Stream       string       `json:"stream,omitempty"`
	Compile      *CompileFact `json:"compile,omitempty"`
}

// HostFrame is a retained profile frame with its original and display symbols.
type HostFrame struct {
	Symbol   string   `json:"symbol"`
	Name     string   `json:"name"`
	Language string   `json:"language,omitempty"`
	Pos      Position `json:"position"`
}

// CompileFact records observed compiler inputs. FlagsKnown is false when
// flags are computed dynamically, including when Flags has some known entries.
type CompileFact struct {
	Tool         string   `json:"tool"`
	Flags        []string `json:"flags,omitempty"`
	FlagsKnown   bool     `json:"flags_known"`
	SourceSHA256 string   `json:"source_sha256,omitempty"`
	OutputSHA256 string   `json:"output_sha256,omitempty"`
}

// Edge records a relationship with its evidence. Kind distinguishes host
// launches, device calls, and compiler-observed lowering relationships.
type Edge struct {
	From     string   `json:"from"`
	To       string   `json:"to"`
	Kind     string   `json:"kind"`
	Pos      Position `json:"position"`
	Evidence string   `json:"evidence"`
}

// Unknown explains a missing fact or unsupported input without substituting a
// zero measurement or inventing a cross-artifact relationship.
type Unknown struct {
	Pos     Position `json:"position"`
	Subject string   `json:"subject"`
	Reason  string   `json:"reason"`
}

func digest(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func kernelID(input Input, symbol string) string {
	return input.Format + ":" + input.SHA256 + ":" + symbol
}

// Merge adds other's records, preserving distinct artifact identities. It
// rejects conflicting definitions of the same ID. Other and g must be nonnil.
func (g *Graph) Merge(other *Graph) error {
	if g == nil || other == nil {
		return fmt.Errorf("merge callgraph: nil graph")
	}
	existing := make(map[string][]byte)
	for _, k := range g.Kernels {
		if k == nil || k.ID == "" {
			return fmt.Errorf("merge callgraph: kernel has no identity")
		}
		copy := *k
		copy.Pos = Position{}
		data, err := json.Marshal(&copy)
		if err != nil {
			return err
		}
		existing[k.ID] = data
	}
	var add []*Kernel
	for _, k := range other.Kernels {
		if k == nil || k.ID == "" {
			return fmt.Errorf("merge callgraph: kernel has no identity")
		}
		copy := *k
		copy.Pos = Position{}
		data, err := json.Marshal(&copy)
		if err != nil {
			return err
		}
		if prev, ok := existing[k.ID]; ok {
			if string(prev) != string(data) {
				return fmt.Errorf("merge callgraph: conflicting kernel %s", k.ID)
			}
			continue
		}
		existing[k.ID] = data
		add = append(add, k)
	}
	g.Kernels = append(g.Kernels, add...)
	for _, in := range other.Inputs {
		if !slices.Contains(g.Inputs, in) {
			g.Inputs = append(g.Inputs, in)
		}
	}
	g.Launches = append(g.Launches, other.Launches...)
	g.Edges = append(g.Edges, other.Edges...)
	g.Unknowns = append(g.Unknowns, other.Unknowns...)
	return nil
}

// WriteJSON writes g as indented JSON.
func (g *Graph) WriteJSON(w io.Writer) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(g)
}

// ReadJSON reads a call graph written by [Graph.WriteJSON].
func ReadJSON(r io.Reader) (*Graph, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("read callgraph json: %w", err)
	}
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil, fmt.Errorf("read callgraph json: expected JSON object")
	}
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	var g Graph
	if err := dec.Decode(&g); err != nil {
		return nil, fmt.Errorf("read callgraph json: %w", err)
	}
	if _, err := dec.Token(); err != io.EOF {
		if err == nil {
			return nil, fmt.Errorf("read callgraph json: trailing data after JSON object")
		}
		return nil, fmt.Errorf("read callgraph json: %w", err)
	}
	for _, k := range g.Kernels {
		if k == nil || k.ID == "" {
			return nil, fmt.Errorf("read callgraph json: kernel has no identity")
		}
		if k.SASS != nil && k.SASS.Function != nil && k.SASS.CFG == nil {
			if cfg, err := sass.NewCFG(k.SASS.Function); err == nil {
				k.SASS.CFG = cfg
			}
		}
	}
	return &g, nil
}
