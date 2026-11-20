package launchplan

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// BundleFormat names the on-disk layout WriteBundle writes.
const BundleFormat = "launchplan-bundle/v0"

// A Manifest describes a bundle: the plan, the module images it launches,
// and the tensors of the captured run, all by digest.
type Manifest struct {
	Format  string           `json:"format"`
	Plan    string           `json:"plan_sha256"`
	Modules []ManifestModule `json:"modules"`
	Tensors []ManifestTensor `json:"tensors"`
	Notes   []string         `json:"notes,omitempty"`
	// CaptureBases are the buffers' addresses in the captured run, which
	// Compare uses to check that two captures' layouts differed.
	CaptureBases map[string]uint64 `json:"capture_bases"`
}

// A ManifestModule is one module image. Source is "environment": the image
// was taken from the producer's process and its licence is the producer's.
type ManifestModule struct {
	SHA256 string `json:"sha256"`
	File   string `json:"file"`
	Source string `json:"source"`
}

// A ManifestTensor is one input or output of the captured run.
type ManifestTensor struct {
	Name   string `json:"name"`
	Role   string `json:"role"`
	Bytes  int64  `json:"bytes"`
	SHA256 string `json:"sha256"`
	File   string `json:"file"`
}

// A Bundle is a plan with everything a replay of it needs.
type Bundle struct {
	Manifest Manifest
	Plan     *Plan
	Modules  map[string][]byte
	Inputs   map[string][]byte
	Outputs  map[string][]byte
}

// NewBundle collects a built plan's modules from its capture and its
// tensors' bytes from the files the sidecar names, relative to sidecarDir.
func NewBundle(b *Built, c *Capture, sc *Sidecar, sidecarDir string) (*Bundle, error) {
	bd := &Bundle{
		Manifest: Manifest{Format: BundleFormat, Plan: b.Plan.Digest(), Notes: b.Notes, CaptureBases: b.Bases},
		Plan:     b.Plan,
		Modules:  map[string][]byte{},
		Inputs:   map[string][]byte{},
		Outputs:  map[string][]byte{},
	}
	for _, d := range b.Modules {
		m, ok := c.Modules[d]
		if !ok {
			return nil, fmt.Errorf("module %s not in capture", d)
		}
		bd.Modules[d] = m.Bytes
	}
	used := map[string]Buffer{}
	for _, buf := range b.Plan.Buffers {
		if buf.Tensor != "" {
			used[buf.Tensor] = buf
		}
	}
	if sc != nil {
		for _, t := range sc.Tensors {
			buf, ok := used[t.Name]
			if !ok {
				continue
			}
			if t.File == "" {
				return nil, fmt.Errorf("tensor %s: sidecar names no file", t.Name)
			}
			data, err := os.ReadFile(filepath.Join(sidecarDir, t.File))
			if err != nil {
				return nil, err
			}
			if int64(len(data)) != buf.TensorBytes {
				return nil, fmt.Errorf("tensor %s: file has %d bytes, want %d", t.Name, len(data), buf.TensorBytes)
			}
			if t.Role == RoleInput {
				bd.Inputs[t.Name] = data
			} else {
				bd.Outputs[t.Name] = data
			}
		}
	}
	for name, buf := range used {
		if _, in := bd.Inputs[name]; !in {
			if _, out := bd.Outputs[name]; !out {
				return nil, fmt.Errorf("tensor %s (%s): no bytes", name, buf.Role)
			}
		}
	}
	return bd, nil
}

// Write writes the bundle to dir, which must not exist. It refuses to write
// a manifest or plan that names the current user, home directory or host
// (SLICE1 §20.4); the capture journal, which holds driver-reported paths,
// is never part of a bundle.
func (bd *Bundle) Write(dir string) error {
	return bd.write(dir, CurrentIdentity())
}

func (bd *Bundle) write(dir string, id Identity) error {
	plan, err := json.MarshalIndent(bd.Plan, "", "\t")
	if err != nil {
		return err
	}
	if err := CheckStrings(plan, id); err != nil {
		return fmt.Errorf("plan: %w", err)
	}
	for _, b := range bd.Plan.Buffers {
		if b.Tensor != "" {
			if err := checkName(b.Tensor); err != nil {
				return err
			}
		}
	}
	if err := os.Mkdir(dir, 0o755); err != nil {
		return err
	}
	for _, sub := range []string{"modules", "tensors"} {
		if err := os.Mkdir(filepath.Join(dir, sub), 0o755); err != nil {
			return err
		}
	}
	m := bd.Manifest
	m.Modules, m.Tensors = nil, nil
	for d, img := range bd.Modules {
		f := filepath.Join("modules", strings.TrimPrefix(d, "sha256:")+".cubin")
		if err := os.WriteFile(filepath.Join(dir, f), img, 0o644); err != nil {
			return err
		}
		m.Modules = append(m.Modules, ManifestModule{SHA256: d, File: f, Source: "environment"})
	}
	put := func(name, role string, data []byte) error {
		f := filepath.Join("tensors", name+".bin")
		m.Tensors = append(m.Tensors, ManifestTensor{Name: name, Role: role, Bytes: int64(len(data)), SHA256: sha256hex(data), File: f})
		return os.WriteFile(filepath.Join(dir, f), data, 0o644)
	}
	for _, buf := range bd.Plan.Buffers {
		var err error
		switch buf.Role {
		case RoleInput:
			err = put(buf.Tensor, RoleInput, bd.Inputs[buf.Tensor])
		case RoleOutput:
			err = put(buf.Tensor, RoleOutput, bd.Outputs[buf.Tensor])
		}
		if err != nil {
			return err
		}
	}
	sortModules(m.Modules)
	manifest, err := json.MarshalIndent(m, "", "\t")
	if err != nil {
		return err
	}
	if err := CheckStrings(manifest, id); err != nil {
		os.RemoveAll(dir)
		return fmt.Errorf("manifest: %w", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "plan.json"), append(plan, '\n'), 0o644); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, "manifest.json"), append(manifest, '\n'), 0o644)
}

// ReadBundle reads a bundle and checks every digest in its manifest before
// returning it: a tampered file is reported, never used.
func ReadBundle(dir string) (*Bundle, error) {
	bd := &Bundle{Modules: map[string][]byte{}, Inputs: map[string][]byte{}, Outputs: map[string][]byte{}}
	if err := readJSON(filepath.Join(dir, "manifest.json"), &bd.Manifest); err != nil {
		return nil, err
	}
	if bd.Manifest.Format != BundleFormat {
		return nil, fmt.Errorf("bundle format %q, want %q", bd.Manifest.Format, BundleFormat)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "plan.json"))
	if err != nil {
		return nil, err
	}
	if err := ValidateEncoding(raw); err != nil {
		return nil, fmt.Errorf("plan.json: %w", err)
	}
	bd.Plan = new(Plan)
	if err := readJSONStrict(filepath.Join(dir, "plan.json"), bd.Plan); err != nil {
		return nil, err
	}
	if err := bd.Plan.Validate(); err != nil {
		return nil, fmt.Errorf("plan.json: %w", err)
	}
	if got := bd.Plan.Digest(); got != bd.Manifest.Plan {
		return nil, fmt.Errorf("plan digest %s, manifest says %s", got, bd.Manifest.Plan)
	}
	for _, mm := range bd.Manifest.Modules {
		if err := checkFile(mm.File); err != nil {
			return nil, err
		}
		img, err := os.ReadFile(filepath.Join(dir, mm.File))
		if err != nil {
			return nil, err
		}
		if got := sha256hex(img); got != mm.SHA256 {
			return nil, fmt.Errorf("module %s: digest %s", mm.File, got)
		}
		bd.Modules[mm.SHA256] = img
	}
	for _, t := range bd.Manifest.Tensors {
		if err := checkFile(t.File); err != nil {
			return nil, err
		}
		data, err := os.ReadFile(filepath.Join(dir, t.File))
		if err != nil {
			return nil, err
		}
		if got := sha256hex(data); got != t.SHA256 {
			return nil, fmt.Errorf("tensor %s: digest %s, manifest says %s", t.Name, got, t.SHA256)
		}
		switch t.Role {
		case RoleInput:
			bd.Inputs[t.Name] = data
		case RoleOutput:
			bd.Outputs[t.Name] = data
		default:
			return nil, fmt.Errorf("tensor %s: role %q", t.Name, t.Role)
		}
	}
	// Every input and output buffer's tensor_bytes is its tensor's size.
	for _, b := range bd.Plan.Buffers {
		var data []byte
		var ok bool
		switch b.Role {
		case RoleInput:
			data, ok = bd.Inputs[b.Tensor]
		case RoleOutput:
			data, ok = bd.Outputs[b.Tensor]
		default:
			continue
		}
		if !ok {
			return nil, fmt.Errorf("buffer %s: no %s tensor %s in the bundle", b.Name, b.Role, b.Tensor)
		}
		if int64(len(data)) != b.TensorBytes {
			return nil, fmt.Errorf("buffer %s: tensor_bytes %d, tensor %s has %d", b.Name, b.TensorBytes, b.Tensor, len(data))
		}
	}
	return bd, nil
}

func sortModules(ms []ManifestModule) {
	sort.Slice(ms, func(i, j int) bool { return ms[i].SHA256 < ms[j].SHA256 })
}

func readJSON(path string, v any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	return nil
}

func readJSONStrict(path string, v any) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	d := json.NewDecoder(f)
	d.DisallowUnknownFields()
	if err := d.Decode(v); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	return nil
}
