package shapesweepcmd

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/ir/rank"
)

// maxThreads is the largest thread count CUDA admits in one block.
const maxThreads = 1024

// A spec names one kernel, the knobs that shape its launch, its captured
// inputs and its reference outputs. Paths in it are relative to the
// directory of the file it was read from.
type spec struct {
	Source  string                `json:"source"`
	Entry   string                `json:"entry"`
	Arch    string                `json:"arch,omitempty"`
	Knobs   []knobSpec            `json:"knobs"`
	Launch  launchSpec            `json:"launch"`
	Args    []argSpec             `json:"args"`
	Buffers map[string]bufferSpec `json:"buffers"`
	Outputs map[string]outputSpec `json:"outputs"`

	text   string            // the source file
	inputs map[string][]byte // buffer bytes, by name
	refs   map[string][]byte // reference output bytes, by name
}

// A knobSpec is one knob. With Define it edits the source line
// "#define <Define> <Default>"; without, it changes only the launch.
type knobSpec struct {
	Name    string   `json:"name"`
	Define  string   `json:"define,omitempty"`
	Default string   `json:"default"`
	Values  []string `json:"values"`
}

// A launchSpec says which knobs give the launch its shape.
type launchSpec struct {
	Block string   `json:"block"` // knob holding threads per block
	Grid  gridSpec `json:"grid"`
}

// A gridSpec is the block count: the value of knob Knob, or Elements
// divided by the product of the PerBlock knobs' values, rounded up.
type gridSpec struct {
	Knob     string
	Elements int64
	PerBlock []string
}

func (g *gridSpec) UnmarshalJSON(data []byte) error {
	if json.Unmarshal(data, &g.Knob) == nil {
		return nil
	}
	var v struct {
		Elements int64    `json:"elements"`
		PerBlock []string `json:"per_block"`
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&v); err != nil {
		return fmt.Errorf("launch.grid: want a knob name or {elements, per_block}: %w", err)
	}
	g.Elements, g.PerBlock = v.Elements, v.PerBlock
	return nil
}

func (g gridSpec) MarshalJSON() ([]byte, error) {
	if g.Knob != "" {
		return json.Marshal(g.Knob)
	}
	return json.Marshal(struct {
		Elements int64    `json:"elements"`
		PerBlock []string `json:"per_block"`
	}{g.Elements, g.PerBlock})
}

// An argSpec is one kernel parameter: exactly one of a buffer, an output,
// a scalar constant, or a knob's value passed as a scalar of Type.
type argSpec struct {
	Buffer string  `json:"buffer,omitempty"`
	Output string  `json:"output,omitempty"`
	Int32  *int32  `json:"int32,omitempty"`
	Uint32 *uint32 `json:"uint32,omitempty"`
	Int64  *int64  `json:"int64,omitempty"`
	Knob   string  `json:"knob,omitempty"`
	Type   string  `json:"type,omitempty"`
}

// A bufferSpec is a captured input: raw bytes and their SHA-256.
type bufferSpec struct {
	File   string `json:"file"`
	SHA256 string `json:"sha256"`
}

// An outputSpec is an output buffer of Bytes bytes and the file holding
// the bytes the kernel must write to it.
type outputSpec struct {
	Bytes     int    `json:"bytes"`
	Reference string `json:"reference"`
	SHA256    string `json:"sha256"`
}

// readSpec reads and checks the spec at path, its source, its buffers and
// its reference outputs. It touches no device.
func readSpec(path string) (*spec, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read spec: %w", err)
	}
	s := new(spec)
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(s); err != nil {
		return nil, fmt.Errorf("read spec %s: %w", path, err)
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, fmt.Errorf("read spec %s: data after the spec object", path)
	}
	if err := s.check(); err != nil {
		return nil, fmt.Errorf("read spec %s: %w", path, err)
	}
	if err := s.load(filepath.Dir(path)); err != nil {
		return nil, fmt.Errorf("read spec %s: %w", path, err)
	}
	if _, _, _, err := s.space(); err != nil {
		return nil, fmt.Errorf("read spec %s: %w", path, err)
	}
	return s, nil
}

func (s *spec) knob(name string) *knobSpec {
	for i := range s.Knobs {
		if s.Knobs[i].Name == name {
			return &s.Knobs[i]
		}
	}
	return nil
}

// check validates everything about s that needs no file.
func (s *spec) check() error {
	if s.Source == "" || s.Entry == "" {
		return errors.New("source and entry are required")
	}
	if len(s.Knobs) == 0 {
		return errors.New("no knobs")
	}
	seen := make(map[string]bool)
	for _, k := range s.Knobs {
		if k.Name == "" || strings.ContainsAny(k.Name, ",=") {
			return fmt.Errorf("knob name %q is empty or contains ',' or '='", k.Name)
		}
		if seen[k.Name] {
			return fmt.Errorf("knob %s: repeated name", k.Name)
		}
		seen[k.Name] = true
		if len(k.Values) == 0 {
			return fmt.Errorf("knob %s: no values", k.Name)
		}
		for i, v := range k.Values {
			if v == "" || strings.ContainsAny(v, ",=\n") {
				return fmt.Errorf("knob %s: value %q is empty or contains ',', '=' or a newline", k.Name, v)
			}
			if slices.Contains(k.Values[:i], v) {
				return fmt.Errorf("knob %s: duplicate value %q", k.Name, v)
			}
		}
		if !slices.Contains(k.Values, k.Default) {
			return fmt.Errorf("knob %s: default %q is not one of its values", k.Name, k.Default)
		}
	}

	// The launch shape.
	if err := s.integerKnob(s.Launch.Block, "launch.block", maxThreads); err != nil {
		return err
	}
	g := s.Launch.Grid
	switch {
	case g.Knob != "":
		if err := s.integerKnob(g.Knob, "launch.grid", 0); err != nil {
			return err
		}
	case g.Elements <= 0 || len(g.PerBlock) == 0:
		return errors.New("launch.grid: want a knob name, or positive elements and a per_block list")
	default:
		for i, name := range g.PerBlock {
			if slices.Contains(g.PerBlock[:i], name) {
				return fmt.Errorf("launch.grid: knob %s repeated in per_block", name)
			}
			if err := s.integerKnob(name, "launch.grid.per_block", 0); err != nil {
				return err
			}
		}
	}

	// The arguments.
	for name := range s.Buffers {
		if _, ok := s.Outputs[name]; ok {
			return fmt.Errorf("%q is both a buffer and an output; in-place kernels are not supported", name)
		}
	}
	if len(s.Outputs) == 0 {
		return errors.New("no outputs")
	}
	used := make(map[string]int)
	for i, a := range s.Args {
		n := 0
		for _, set := range []bool{a.Buffer != "", a.Output != "", a.Int32 != nil, a.Uint32 != nil, a.Int64 != nil, a.Knob != ""} {
			if set {
				n++
			}
		}
		if n != 1 {
			return fmt.Errorf("args[%d]: want exactly one of buffer, output, int32, uint32, int64 or knob", i)
		}
		if (a.Type != "") != (a.Knob != "") {
			return fmt.Errorf("args[%d]: type goes with knob, and a knob needs one", i)
		}
		switch {
		case a.Buffer != "":
			if _, ok := s.Buffers[a.Buffer]; !ok {
				return fmt.Errorf("args[%d]: undeclared buffer %q", i, a.Buffer)
			}
			used[a.Buffer]++
		case a.Output != "":
			if _, ok := s.Outputs[a.Output]; !ok {
				return fmt.Errorf("args[%d]: undeclared output %q", i, a.Output)
			}
			used[a.Output]++
		case a.Knob != "":
			k := s.knob(a.Knob)
			if k == nil {
				return fmt.Errorf("args[%d]: undeclared knob %q", i, a.Knob)
			}
			for _, v := range k.Values {
				if _, err := scalar(a.Type, v); err != nil {
					return fmt.Errorf("args[%d]: knob %s: %w", i, a.Knob, err)
				}
			}
		}
	}
	for _, name := range slices.Sorted(keys(s.Buffers, s.Outputs)) {
		if used[name] != 1 {
			return fmt.Errorf("%q is used %d times in args, want once", name, used[name])
		}
	}
	return nil
}

func keys(b map[string]bufferSpec, o map[string]outputSpec) func(yield func(string) bool) {
	return func(yield func(string) bool) {
		for name := range b {
			if !yield(name) {
				return
			}
		}
		for name := range o {
			if !yield(name) {
				return
			}
		}
	}
}

// integerKnob returns an error unless name is a knob of s whose values
// are all positive integers, no larger than limit if limit is positive.
func (s *spec) integerKnob(name, field string, limit int64) error {
	k := s.knob(name)
	if k == nil {
		return fmt.Errorf("%s: undeclared knob %q", field, name)
	}
	for _, v := range k.Values {
		n, err := strconv.ParseInt(v, 10, 64)
		if err != nil || n <= 0 {
			return fmt.Errorf("%s: knob %s value %q is not a positive integer", field, name, v)
		}
		if limit > 0 && n > limit {
			return fmt.Errorf("%s: knob %s value %d exceeds %d threads per block", field, name, n, limit)
		}
	}
	return nil
}

// scalar parses v as a kernel scalar of type typ, "int32" or "uint32".
func scalar(typ, v string) (any, error) {
	switch typ {
	case "int32":
		n, err := strconv.ParseInt(v, 10, 32)
		if err != nil {
			return nil, fmt.Errorf("value %q is not an int32", v)
		}
		return int32(n), nil
	case "uint32":
		n, err := strconv.ParseUint(v, 10, 32)
		if err != nil {
			return nil, fmt.Errorf("value %q is not a uint32", v)
		}
		return uint32(n), nil
	}
	return nil, fmt.Errorf("type %q is not int32 or uint32", typ)
}

// load reads the source, the buffers and the references from dir and
// checks every hash and length.
func (s *spec) load(dir string) error {
	text, err := os.ReadFile(filepath.Join(dir, s.Source))
	if err != nil {
		return fmt.Errorf("source: %w", err)
	}
	s.text = string(text)
	s.inputs = make(map[string][]byte)
	for _, name := range slices.Sorted(keys(s.Buffers, nil)) {
		b := s.Buffers[name]
		data, err := readHashed(filepath.Join(dir, b.File), b.SHA256)
		if err != nil {
			return fmt.Errorf("buffer %s: %w", name, err)
		}
		if len(data) == 0 {
			return fmt.Errorf("buffer %s: %s is empty", name, b.File)
		}
		s.inputs[name] = data
	}
	s.refs = make(map[string][]byte)
	for _, name := range s.outputNames() {
		o := s.Outputs[name]
		if o.Bytes <= 0 {
			return fmt.Errorf("output %s: bytes must be positive", name)
		}
		data, err := readHashed(filepath.Join(dir, o.Reference), o.SHA256)
		if err != nil {
			return fmt.Errorf("output %s: %w", name, err)
		}
		if len(data) != o.Bytes {
			return fmt.Errorf("output %s: reference %s holds %d bytes, want %d", name, o.Reference, len(data), o.Bytes)
		}
		s.refs[name] = data
	}
	return nil
}

// readHashed reads the file at path and returns an error unless its bytes
// hash to want, a hex SHA-256.
func readHashed(path, want string) ([]byte, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(data)
	if got := hex.EncodeToString(sum[:]); got != want {
		return nil, fmt.Errorf("%s has sha256 %s, spec says %q", filepath.Base(path), got, want)
	}
	return data, nil
}

// outputNames returns the output names in the order digest hashes them.
func (s *spec) outputNames() []string {
	return slices.Sorted(keys(nil, s.Outputs))
}

// defaultConfig returns every knob at its default.
func (s *spec) defaultConfig() rank.Config {
	c := make(rank.Config, len(s.Knobs))
	for _, k := range s.Knobs {
		c[k.Name] = k.Default
	}
	return c
}

// space returns the knob space of s, the base sources and the default
// configuration, after verifying every source knob's anchor.
func (s *spec) space() (*rank.Space, rank.Sources, rank.Config, error) {
	file := filepath.Base(s.Source)
	sp := new(rank.Space)
	for _, k := range s.Knobs {
		edits := func(string) []rank.Edit { return nil }
		if k.Define != "" {
			old := "#define " + k.Define + " " + k.Default + "\n"
			edits = func(v string) []rank.Edit {
				return []rank.Edit{{File: file, Old: old, New: "#define " + k.Define + " " + v + "\n"}}
			}
		}
		sp.Knobs = append(sp.Knobs, &rank.Knob{Name: k.Name, Values: slices.Clone(k.Values), Edits: edits})
	}
	base := rank.Sources{file: s.text}
	if err := sp.Verify(base); err != nil {
		return nil, nil, nil, fmt.Errorf("knob space: %w", err)
	}
	return sp, base, s.defaultConfig(), nil
}

// shape returns the launch of configuration c: threads per block and the
// number of blocks.
func (s *spec) shape(c rank.Config) (block, grid uint32, err error) {
	value := func(name string) (int64, error) {
		n, err := strconv.ParseInt(c[name], 10, 64)
		if err != nil || n <= 0 {
			return 0, fmt.Errorf("shape %s: knob %s is not a positive integer", c.Key(), name)
		}
		return n, nil
	}
	b, err := value(s.Launch.Block)
	if err != nil {
		return 0, 0, err
	}
	if b > maxThreads {
		return 0, 0, fmt.Errorf("shape %s: %d threads per block exceeds %d", c.Key(), b, maxThreads)
	}
	var g int64
	if name := s.Launch.Grid.Knob; name != "" {
		if g, err = value(name); err != nil {
			return 0, 0, err
		}
	} else {
		per := int64(1)
		for _, name := range s.Launch.Grid.PerBlock {
			n, err := value(name)
			if err != nil {
				return 0, 0, err
			}
			if per > s.Launch.Grid.Elements/n {
				// One block already covers every element.
				per = s.Launch.Grid.Elements
				break
			}
			per *= n
		}
		g = (s.Launch.Grid.Elements + per - 1) / per
	}
	if g <= 0 || g > 1<<31-1 {
		return 0, 0, fmt.Errorf("shape %s: %d blocks is out of range", c.Key(), g)
	}
	return uint32(b), uint32(g), nil
}
