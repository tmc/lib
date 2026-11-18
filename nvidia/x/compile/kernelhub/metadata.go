package kernelhub

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"slices"
)

// Metadata is the metadata.json of one build variant.
type Metadata struct {
	Name          string     `json:"name"`
	ID            string     `json:"id"` // module name; Torch ops live under torch.ops.<ID>
	Version       int        `json:"version"`
	License       string     `json:"license"`
	Upstream      string     `json:"upstream,omitempty"`
	Source        string     `json:"source,omitempty"`
	PythonDepends []string   `json:"python-depends,omitempty"`
	Backend       Backend    `json:"backend"`
	Digest        Digest     `json:"digest"`
	Provenance    Provenance `json:"provenance"`
}

// Backend is the compute backend a variant was built for.
type Backend struct {
	Type  string   `json:"type"`            // cuda, rocm, cpu, metal, xpu, ...
	Archs []string `json:"archs,omitempty"` // e.g. "9.0", "12.1+PTX"
}

// Digest holds a hash of every file of a variant, keyed by path relative to
// the variant directory.
type Digest struct {
	Algorithm string            `json:"algorithm"` // "sha256"
	Files     map[string]string `json:"files"`     // standard base64
}

// Provenance records the sources a variant was built from.
type Provenance struct {
	KernelBuilder Revision `json:"kernel-builder"`
	Kernel        Revision `json:"kernel"`
}

// A Revision is a git commit, and whether the tree had uncommitted changes.
type Revision struct {
	Version string `json:"version,omitempty"`
	Commit  string `json:"commit,omitempty"`
	Dirty   bool   `json:"dirty"`
}

// UnmarshalJSON accepts the commit as "commit", as the hub documentation
// names it, or as "sha", as published files spell it.
func (r *Revision) UnmarshalJSON(b []byte) error {
	var v struct {
		Version string `json:"version"`
		Commit  string `json:"commit"`
		SHA     string `json:"sha"`
		Dirty   bool   `json:"dirty"`
	}
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	if v.Commit != "" && v.SHA != "" && v.Commit != v.SHA {
		return fmt.Errorf("revision names two commits, %s and %s", v.Commit, v.SHA)
	}
	*r = Revision{Version: v.Version, Commit: v.Commit, Dirty: v.Dirty}
	if r.Commit == "" {
		r.Commit = v.SHA
	}
	return nil
}

// ParseMetadata decodes a metadata.json.
func ParseMetadata(data []byte) (*Metadata, error) {
	var m Metadata
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("parse metadata: %w", err)
	}
	if m.Name == "" || m.ID == "" {
		return nil, errors.New("parse metadata: no name or id")
	}
	return &m, nil
}

// ErrDigest reports a file whose contents do not match its digest.
var ErrDigest = errors.New("digest mismatch")

// Verify checks every file m.Digest names against its contents in fsys,
// which is rooted at the variant directory. A missing file, a mismatch, an
// unknown algorithm or an empty digest list is an error.
func (m *Metadata) Verify(fsys fs.FS) error {
	if m.Digest.Algorithm != "sha256" {
		return fmt.Errorf("verify %s: digest algorithm %q", m.ID, m.Digest.Algorithm)
	}
	if len(m.Digest.Files) == 0 {
		return fmt.Errorf("verify %s: metadata lists no file digests", m.ID)
	}
	for _, name := range slices.Sorted(maps.Keys(m.Digest.Files)) {
		data, err := fs.ReadFile(fsys, name)
		if err != nil {
			return fmt.Errorf("verify %s: %w", m.ID, err)
		}
		if err := checkDigest(name, data, m.Digest.Files[name]); err != nil {
			return fmt.Errorf("verify %s: %w", m.ID, err)
		}
	}
	return nil
}

func checkDigest(name string, data []byte, want string) error {
	sum := sha256.Sum256(data)
	if got := base64.StdEncoding.EncodeToString(sum[:]); got != want {
		return fmt.Errorf("%s: %w: sha256 %s, metadata says %s", name, ErrDigest, got, want)
	}
	return nil
}
