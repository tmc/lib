//go:build parity_stub

// This file is a temporary copy of the declarations lane A will land in
// nvidia/x/host/receipt (BRIEF-lane-A, "Interface for lane B"), plus the
// receipt fields the runner reads, named after their JSON. Delete it when
// the receipt package has them, and switch receiptrunner.go to the
// receipt package's types.

package parityrun

import (
	"context"
	"encoding/json"
)

type ParityRunner interface {
	RunParity(ctx context.Context, r *Receipt, b *Bundle) (*ParityRun, error)
}

type ParityRun struct {
	Device   ParityDevice
	Oracles  map[string]map[string][]Tensor
	Subjects map[string]map[string]map[int][]Tensor
	Ports    map[string]bool
	Driver   string
}

type ParityDevice struct {
	Name          string `json:"name"`
	DriverVersion string `json:"driver_version"`
}

// Bundle is the blob store; lane A's has at least a way to read a blob
// by digest.
type Bundle struct {
	Dir string
}

func (b *Bundle) Open(digest string) ([]byte, error) {
	return BlobDir(b.Dir).Open(digest)
}

type Receipt struct {
	Candidate *KernelArtifact `json:"candidate"`
	Controls  []Control       `json:"controls"`
	Inputs    *Inputs         `json:"inputs"`
	Oracles   []OracleRecord  `json:"oracles"`
	Parity    *Parity         `json:"parity"`
}

type KernelArtifact struct {
	Kind         string            `json:"kind"`
	SHA256       string            `json:"sha256"`
	SourceHint   string            `json:"source_hint"`
	Original     *ProgramRef       `json:"original"`
	Port         *Port             `json:"port"`
	Runtime      *Runtime          `json:"runtime"`
	DriverSHA256 string            `json:"driver_sha256"`
	Entry        string            `json:"entry"`
	Init         json.RawMessage   `json:"init"`
	Env          map[string]string `json:"env"`
	Process      *Process          `json:"process"`
	Replay       string            `json:"replay"`
}

type ProgramRef struct {
	SHA256 string `json:"sha256"`
	Source string `json:"source"`
}

type Port struct {
	Reason string `json:"reason"`
	Edits  []Edit `json:"edits"`
}

type Process struct {
	Mode         string `json:"mode"`
	Calls        int    `json:"calls"`
	RecordedCall int    `json:"recorded_call"`
}

type Control struct {
	ID       string         `json:"id"`
	MustPass bool           `json:"must_pass"`
	Subject  KernelArtifact `json:"subject"`
}

type Inputs struct {
	Tensors []TensorDecl `json:"tensors"`
	Outputs []TensorDecl `json:"outputs"`
	Cases   []InputCase  `json:"cases"`
}

type TensorDecl struct {
	Name  string   `json:"name"`
	DType string   `json:"dtype"`
	Dims  []string `json:"dims"`
}

type InputCase struct {
	ID     string           `json:"id"`
	Dims   map[string]int64 `json:"dims"`
	Values []Tensor         `json:"values"`
}

type OracleRecord struct {
	ID      string `json:"id"`
	Program struct {
		SHA256 string          `json:"sha256"`
		Hint   string          `json:"hint"`
		Source string          `json:"source"`
		Entry  string          `json:"entry"`
		Init   json.RawMessage `json:"init"`
	} `json:"program"`
	Device  string              `json:"device"`
	Outputs map[string][]Tensor `json:"outputs"`
}

type Parity struct {
	Refutes []string `json:"refutes"`
}
