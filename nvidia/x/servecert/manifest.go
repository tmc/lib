package servecert

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"

	"github.com/tmc/lib/nvidia/x/cudasass"
)

// Version is the manifest encoding this package reads and writes.
const Version = 1

// A Label says how a property was established.
type Label string

const (
	Proved  Label = "PROVED"  // a kernel-checked theorem with an audited trust base
	Modeled Label = "MODELED" // a theorem about a model whose tie to the code is tested
	Tested  Label = "TESTED"  // checked by tests only
	NotRun  Label = "NOT_RUN" // not established
)

func (l Label) valid() bool {
	switch l {
	case Proved, Modeled, Tested, NotRun:
		return true
	}
	return false
}

// A Binding ties a property to the SHA-256 of what it covers and of the
// evidence that established it, both in lowercase hex.
type Binding struct {
	Covers   string `json:"covers"`
	Evidence string `json:"evidence,omitempty"`
	Label    Label  `json:"label"`
}

// Bind returns the binding of a property of covered established by
// evidence, which may be nil.
func Bind(covered, evidence []byte, l Label) Binding {
	b := Binding{Covers: sum(covered), Label: l}
	if evidence != nil {
		b.Evidence = sum(evidence)
	}
	return b
}

func sum(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

// A Manifest records what has been checked about a serving image.
type Manifest struct {
	Version  int                `json:"version"`
	Model    Binding            `json:"model"`              // the model configuration
	Settings Binding            `json:"settings"`           // the serving settings
	Receipts map[string]Binding `json:"receipts,omitempty"` // such as "parity" or "memory"
	Kernels  []Kernel           `json:"kernels"`            // ordered by cubin, then name

	// Data lists, by the SHA-256 of the cubin and in order, the modules
	// that hold no code, such as one that only initializes device globals.
	Data []string `json:"data,omitempty"`
}

// A Kernel is what was read from the SASS of one kernel in one cubin.
type Kernel struct {
	Cubin  string `json:"cubin"` // SHA-256 of the cubin, hex
	Name   string `json:"name"`
	Target string `json:"target"`

	// Clauses maps each contract clause (cudasass.Clause.String) to ""
	// when it was derived from the SASS, or to why it was not.
	Clauses map[string]string `json:"clauses"`
	Params  []Param           `json:"params,omitempty"`

	// Waits counts the kernel's device-side waits by class
	// (cudasass.WaitClass.String).
	Waits map[string]int `json:"waits,omitempty"`

	Label Label `json:"label"`
}

// A Param is the contract of one pointer parameter.
type Param struct {
	Ordinal int  `json:"ordinal"`
	Align   int  `json:"align"` // what a launch must give
	Read    bool `json:"read,omitempty"`
	Write   bool `json:"write,omitempty"`
}

// NewKernel reads the entry for kernel name from cubin and its disassembly
// dis. Extraction is tested against mutants, not proved, so the entry is
// labelled TESTED.
func NewKernel(cubin []byte, dis *cudasass.Disassembly, name string) (Kernel, error) {
	im, err := cudasass.OpenCubin(cubin)
	if err != nil {
		return Kernel{}, fmt.Errorf("servecert: kernel %s: %w", name, err)
	}
	fn := dis.Function(name)
	if fn == nil {
		return Kernel{}, fmt.Errorf("servecert: kernel %s not in the disassembly", name)
	}
	c, err := im.Contract(fn, name)
	if err != nil {
		return Kernel{}, fmt.Errorf("servecert: %w", err)
	}
	k := Kernel{Cubin: sum(cubin), Name: name, Clauses: make(map[string]string), Label: Tested}
	if c.Target.SM != 0 {
		k.Target = c.Target.String()
	}
	for _, cl := range cudasass.Clauses {
		_, why := c.Derived(cl)
		k.Clauses[cl.String()] = why
	}
	if c.Effects != nil {
		for _, p := range c.Effects.Params {
			q, _ := c.Layout.Param(p.Offset)
			k.Params = append(k.Params, Param{Ordinal: q.Ordinal, Align: p.Required(), Read: p.Read, Write: p.Write})
		}
	}
	g, err := cudasass.NewCFG(fn)
	if err != nil {
		return Kernel{}, fmt.Errorf("servecert: kernel %s: %w", name, err)
	}
	for _, w := range g.Waits() {
		if k.Waits == nil {
			k.Waits = make(map[string]int)
		}
		k.Waits[w.Class.String()]++
	}
	return k, nil
}

// NewModule reads an entry for every function in dis, the disassembly of
// cubin. A function whose entry cannot be read, such as one that is not a
// kernel, gets an entry with no derived clause and label NOT_RUN, so a
// certificate holding it refuses the module rather than leaving the
// function out.
func NewModule(cubin []byte, dis *cudasass.Disassembly) ([]Kernel, error) {
	if _, err := cudasass.OpenCubin(cubin); err != nil {
		return nil, fmt.Errorf("servecert: %w", err)
	}
	if len(dis.Functions) == 0 {
		return nil, errors.New("servecert: disassembly has no functions")
	}
	var ks []Kernel
	for _, fn := range dis.Functions {
		k, err := NewKernel(cubin, dis, fn.Name)
		if err != nil {
			k = Kernel{Cubin: sum(cubin), Name: fn.Name, Clauses: make(map[string]string), Label: NotRun}
			for _, cl := range cudasass.Clauses {
				k.Clauses[cl.String()] = err.Error()
			}
		}
		ks = append(ks, k)
	}
	return ks, nil
}

// Encode writes m in its canonical form: the form ID hashes.
func (m *Manifest) Encode(w io.Writer) error {
	b, err := m.canonical()
	if err != nil {
		return err
	}
	_, err = w.Write(b)
	return err
}

func (m *Manifest) canonical() ([]byte, error) {
	if err := m.validate(); err != nil {
		return nil, err
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetIndent("", "\t")
	if err := enc.Encode(m); err != nil {
		return nil, fmt.Errorf("servecert: encode: %w", err)
	}
	return buf.Bytes(), nil
}

// ID returns the SHA-256 of m's canonical encoding, in hex.
func (m *Manifest) ID() (string, error) {
	b, err := m.canonical()
	if err != nil {
		return "", err
	}
	return sum(b), nil
}

// Sort orders m's kernels and data modules as its encoding requires.
func (m *Manifest) Sort() {
	slices.SortFunc(m.Kernels, func(a, b Kernel) int {
		return cmp.Or(cmp.Compare(a.Cubin, b.Cubin), cmp.Compare(a.Name, b.Name))
	})
	slices.Sort(m.Data)
}

// Decode reads a manifest and validates it. Unknown fields, another
// version, a malformed hash, an unknown label, or kernels or data modules
// out of order are errors.
func Decode(r io.Reader) (*Manifest, error) {
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	var m Manifest
	if err := dec.Decode(&m); err != nil {
		return nil, fmt.Errorf("servecert: decode: %w", err)
	}
	if dec.More() {
		return nil, errors.New("servecert: decode: data after the manifest")
	}
	if err := m.validate(); err != nil {
		return nil, err
	}
	return &m, nil
}

func (m *Manifest) validate() error {
	if m.Version != Version {
		return fmt.Errorf("servecert: manifest version %d, want %d", m.Version, Version)
	}
	check := func(what string, b Binding) error {
		if !isHash(b.Covers) || b.Evidence != "" && !isHash(b.Evidence) {
			return fmt.Errorf("servecert: %s: malformed hash", what)
		}
		if !b.Label.valid() {
			return fmt.Errorf("servecert: %s: unknown label %q", what, b.Label)
		}
		return nil
	}
	if err := check("model", m.Model); err != nil {
		return err
	}
	if err := check("settings", m.Settings); err != nil {
		return err
	}
	for name, b := range m.Receipts {
		if err := check("receipt "+name, b); err != nil {
			return err
		}
	}
	for i, k := range m.Kernels {
		if !isHash(k.Cubin) || k.Name == "" {
			return fmt.Errorf("servecert: kernel %d: malformed cubin hash or empty name", i)
		}
		if !k.Label.valid() {
			return fmt.Errorf("servecert: kernel %s: unknown label %q", k.Name, k.Label)
		}
		for _, cl := range cudasass.Clauses {
			if _, ok := k.Clauses[cl.String()]; !ok {
				return fmt.Errorf("servecert: kernel %s: no %s clause", k.Name, cl)
			}
		}
		if i > 0 {
			p := m.Kernels[i-1]
			if c := cmp.Or(cmp.Compare(p.Cubin, k.Cubin), cmp.Compare(p.Name, k.Name)); c >= 0 {
				return fmt.Errorf("servecert: kernel %s: out of order or repeated", k.Name)
			}
		}
	}
	for i, h := range m.Data {
		if !isHash(h) {
			return fmt.Errorf("servecert: data module %d: malformed hash", i)
		}
		if i > 0 && m.Data[i-1] >= h {
			return fmt.Errorf("servecert: data module %.12s: out of order or repeated", h)
		}
	}
	return nil
}

func isHash(s string) bool {
	if len(s) != 64 {
		return false
	}
	for _, c := range s {
		if !('0' <= c && c <= '9' || 'a' <= c && c <= 'f') {
			return false
		}
	}
	return true
}

// Load reads a manifest and refuses it unless its ID is want: a manifest
// whose fields were edited after it was pinned is not the one pinned.
func Load(r io.Reader, want string) (*Manifest, error) {
	m, err := Decode(r)
	if err != nil {
		return nil, err
	}
	id, err := m.ID()
	if err != nil {
		return nil, err
	}
	if id != want {
		return nil, fmt.Errorf("servecert: manifest %.12s, want %.12s", id, want)
	}
	return m, nil
}
