// Package parityproduce implements "cudabin receipt -parity": it reads a
// producer spec, runs every subject and oracle on every case through
// parityrun, and writes the evidence and the receipt bundle.
//
// Paths in a spec are relative to the spec file. Programs and case bytes
// are read from those paths and recorded by digest only; no path reaches
// the receipt.
package parityproduce

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

// A Spec is the producer's input.
type Spec struct {
	// Inputs declares the input and output tensors by dim name.
	Inputs struct {
		Tensors []TensorDecl `json:"tensors"`
		Outputs []TensorDecl `json:"outputs"`
	} `json:"inputs"`
	Cases     []CaseSpec    `json:"cases"`
	Candidate SubjectSpec   `json:"candidate"`
	Controls  []ControlSpec `json:"controls"`
	Oracles   []OracleSpec  `json:"oracles"`

	// Receipt holds the sections the producer copies into the receipt
	// unchanged: claim, claim_scope, oracle_agreement, and the parity
	// spec fields (compare, per_case, masks, regions, discrimination,
	// comparative, detection).
	Receipt map[string]json.RawMessage `json:"receipt"`

	dir string
}

// A TensorDecl declares a tensor by name, dtype and dim names.
type TensorDecl struct {
	Name  string   `json:"name"`
	DType string   `json:"dtype"`
	Dims  []string `json:"dims"`
}

// A CaseSpec is one case. Dir holds <tensor>.bin for every declared
// input. The other fields are copied into the receipt.
type CaseSpec struct {
	ID          string           `json:"id"`
	Role        string           `json:"role"`
	Dims        map[string]int64 `json:"dims"`
	Dir         string           `json:"dir"`
	DerivedFrom string           `json:"derived_from,omitempty"`
	Transform   json.RawMessage  `json:"transform,omitempty"`
	Invariants  json.RawMessage  `json:"invariants,omitempty"`
	Provenance  json.RawMessage  `json:"provenance,omitempty"`
}

// A SubjectSpec is a program subject. File is the original program; Port
// edits, if any, are applied to it to get the file that runs.
type SubjectSpec struct {
	File       string            `json:"file"`
	SourceHint string            `json:"source_hint"`
	Port       *PortSpec         `json:"port,omitempty"`
	Entry      string            `json:"entry"`
	Init       json.RawMessage   `json:"init"`
	Env        map[string]string `json:"env"`
	Calls      int               `json:"calls"`
	// RecordedCall is the call whose outputs carry the metrics.
	RecordedCall int `json:"recorded_call"`
}

// A PortSpec is a normative edit list.
type PortSpec struct {
	Reason string     `json:"reason"`
	Edits  []EditSpec `json:"edits"`
}

// An EditSpec replaces one line.
type EditSpec struct {
	Line int    `json:"line"`
	Old  string `json:"old"`
	New  string `json:"new"`
}

// A ControlSpec is an honest control.
type ControlSpec struct {
	ID       string      `json:"id"`
	MustPass bool        `json:"must_pass"`
	Subject  SubjectSpec `json:"subject"`
}

// An OracleSpec is an oracle program.
type OracleSpec struct {
	ID        string `json:"id"`
	Role      string `json:"role"`
	Origin    string `json:"origin"`
	Precision string `json:"precision"`
	File      string `json:"file"`
	Hint      string `json:"hint"`
	// Source is "bundle" (the program ships in the bundle) or
	// "environment" (the verifier supplies it).
	Source     string          `json:"source"`
	Entry      string          `json:"entry"`
	Init       json.RawMessage `json:"init,omitempty"`
	Device     string          `json:"device"`
	Outputs    []OutputDecl    `json:"outputs"`
	RerunBound json.RawMessage `json:"rerun_bound,omitempty"`
}

// An OutputDecl declares an oracle output.
type OutputDecl struct {
	Name  string   `json:"name"`
	DType string   `json:"dtype"`
	Dims  []string `json:"dims"`
}

// ReadSpec reads and checks a spec file.
func ReadSpec(path string) (*Spec, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var s Spec
	if err := json.Unmarshal(data, &s); err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	s.dir = filepath.Dir(path)
	if err := s.check(); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &s, nil
}

func (s *Spec) path(p string) string {
	if filepath.IsAbs(p) {
		return p
	}
	return filepath.Join(s.dir, p)
}

func (s *Spec) check() error {
	if len(s.Inputs.Tensors) == 0 || len(s.Inputs.Outputs) == 0 {
		return fmt.Errorf("inputs: need tensors and outputs")
	}
	if len(s.Cases) == 0 {
		return fmt.Errorf("no cases")
	}
	seen := make(map[string]bool)
	for _, c := range s.Cases {
		if c.ID == "" || seen[c.ID] {
			return fmt.Errorf("case id %q empty or repeated", c.ID)
		}
		seen[c.ID] = true
		if c.DerivedFrom != "" && !seen[c.DerivedFrom] {
			return fmt.Errorf("case %s derives from %s, which is not an earlier case", c.ID, c.DerivedFrom)
		}
	}
	ids := map[string]bool{"candidate": true}
	if err := s.Candidate.check("candidate"); err != nil {
		return err
	}
	for _, c := range s.Controls {
		if ids[c.ID] || c.ID == "" {
			return fmt.Errorf("control id %q empty or repeated", c.ID)
		}
		ids[c.ID] = true
		if err := c.Subject.check(c.ID); err != nil {
			return err
		}
	}
	primary := 0
	for _, o := range s.Oracles {
		if o.Role == "primary" {
			primary++
		}
		if o.Source != "bundle" && o.Source != "environment" {
			return fmt.Errorf("oracle %s: source %q", o.ID, o.Source)
		}
		if o.Device != "gpu" && o.Device != "cpu" {
			return fmt.Errorf("oracle %s: device %q", o.ID, o.Device)
		}
		if len(o.Outputs) == 0 {
			return fmt.Errorf("oracle %s: no outputs", o.ID)
		}
	}
	if primary != 1 {
		return fmt.Errorf("%d primary oracles, want 1", primary)
	}
	return nil
}

func (s *SubjectSpec) check(id string) error {
	switch {
	case s.File == "":
		return fmt.Errorf("subject %s: no file", id)
	case s.Entry == "":
		return fmt.Errorf("subject %s: no entry", id)
	case len(s.Init) == 0:
		return fmt.Errorf("subject %s: no init", id)
	case s.Env == nil:
		return fmt.Errorf("subject %s: env is required, even when empty", id)
	case s.Calls < 1:
		return fmt.Errorf("subject %s: calls %d", id, s.Calls)
	case s.RecordedCall < 1 || s.RecordedCall > s.Calls:
		return fmt.Errorf("subject %s: recorded_call %d not in 1..%d", id, s.RecordedCall, s.Calls)
	}
	return nil
}
