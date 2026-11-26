package ptxast

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"maps"
	"slices"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// LitmusReplay binds an outcome oracle and its input buffers to an audited PTX
// artifact. AllowedOutputs lists complete alternatives for the out parameter.
type LitmusReplay struct {
	Seed           uint64              `json:"seed"`
	Family         string              `json:"family"`
	Target         string              `json:"target"`
	LaunchShape    LitmusShape         `json:"launch_shape"`
	PTX            string              `json:"ptx"`
	PTXDigest      string              `json:"ptx_sha256"`
	InitialState   map[string][]uint32 `json:"initial_state"`
	AllowedOutputs [][]uint32          `json:"allowed_outputs,omitempty"`
	ProtocolValid  bool                `json:"protocol_valid"`
}

// BuildLitmusReplay reconstructs and audits the template for a specific
// target. An empty target preserves the template's original target.
func BuildLitmusReplay(seed uint64, target string) (LitmusReplay, error) {
	c, err := ReplayLitmus(seed)
	if err != nil {
		return LitmusReplay{}, err
	}
	if target != "" && target != c.Target {
		m, err := Parse([]byte(c.PTX))
		if err != nil {
			return LitmusReplay{}, err
		}
		for _, decl := range m.Decls {
			if t, ok := decl.(*Target); ok {
				t.Names[0] = target
			}
		}
		var b bytes.Buffer
		if err := Print(&b, m); err != nil {
			return LitmusReplay{}, err
		}
		audit, err := ptx.ParseString(b.String())
		if err != nil {
			return LitmusReplay{}, err
		}
		if err := audit.AuditVersion(""); err != nil {
			return LitmusReplay{}, err
		}
		if err := audit.AuditArchitecture(""); err != nil {
			return LitmusReplay{}, err
		}
		c.Target, c.PTX = target, b.String()
		c.PTXDigest = fmt.Sprintf("%x", sha256.Sum256(b.Bytes()))
	}
	out := LitmusReplay{
		Seed: c.Seed, Family: c.Family, Target: c.Target, LaunchShape: c.LaunchShape,
		PTX: c.PTX, PTXDigest: c.PTXDigest, InitialState: c.InitialState,
		ProtocolValid: c.ProtocolValid,
	}
	if !out.ProtocolValid {
		return out, nil
	}
	switch c.Family {
	case "relaxed_flag_poll":
		out.AllowedOutputs = [][]uint32{{0, 1}}
		if c.pollWriter {
			out.AllowedOutputs = append(out.AllowedOutputs, []uint32{1, 0})
		}
	case "mbarrier":
		out.AllowedOutputs = [][]uint32{{c.InitialState["in"][0]}}
	case "clc":
		counts := make([]uint32, c.LaunchShape.Grid)
		for i := range counts {
			counts[i] = 1
		}
		out.AllowedOutputs = [][]uint32{counts}
	case "tcgen05":
		words := make([]uint32, len(c.InitialState["out"]))
		for i := range words {
			words[i] = c.sentinel + uint32(i/(len(words)/2))
		}
		out.AllowedOutputs = [][]uint32{words}
	default:
		return LitmusReplay{}, fmt.Errorf("no outcome oracle for %q", c.Family)
	}
	return out, nil
}

// CheckOutput evaluates an observation using a regenerated replay oracle.
// Caller-edited replay metadata cannot change the set of allowed outcomes.
func (r LitmusReplay) CheckOutput(got []uint32) error {
	canonical, err := BuildLitmusReplay(r.Seed, r.Target)
	if err != nil {
		return err
	}
	if r.PTXDigest != canonical.PTXDigest || r.PTX != canonical.PTX ||
		r.LaunchShape != canonical.LaunchShape || r.Family != canonical.Family ||
		r.ProtocolValid != canonical.ProtocolValid ||
		!maps.EqualFunc(r.InitialState, canonical.InitialState, slices.Equal[[]uint32]) ||
		!slices.EqualFunc(r.AllowedOutputs, canonical.AllowedOutputs, slices.Equal[[]uint32]) {
		return fmt.Errorf("litmus replay identity mismatch for seed %d", r.Seed)
	}
	if !canonical.ProtocolValid {
		return fmt.Errorf("litmus seed %d has an invalid protocol", r.Seed)
	}
	for _, want := range canonical.AllowedOutputs {
		if slices.Equal(got, want) {
			return nil
		}
	}
	return fmt.Errorf("%s seed %d: observed %v, allowed %v", r.Family, r.Seed, got, canonical.AllowedOutputs)
}
