package runid

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"runtime"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
)

// An ID identifies the inputs of one run. Digest fields hold lowercase hex
// SHA-256 digests; Commit and TreeHash hold a 40- or 64-digit git object
// name. An empty field is unknown.
type ID struct {
	Commit   string   `json:"commit,omitempty"`    // source revision
	TreeHash string   `json:"tree_hash,omitempty"` // source tree built, including uncommitted changes
	Weights  string   `json:"weights,omitempty"`   // model weights
	Config   string   `json:"config,omitempty"`    // model configuration
	Settings string   `json:"settings,omitempty"`  // run settings, such as server flags
	Plan     string   `json:"plan,omitempty"`      // execution plan, such as a launch schedule
	Modules  []string `json:"modules,omitempty"`   // loaded device module images, in any order
	Arch     string   `json:"arch,omitempty"`      // device architecture, such as "sm_89"
	Driver   string   `json:"driver,omitempty"`    // driver version
	Host     Host     `json:"host"`
}

// Host identifies the class of machine a run used.
type Host struct {
	OS   string `json:"os,omitempty"`
	Arch string `json:"arch,omitempty"`
	CPUs int    `json:"cpus,omitempty"`
}

// CurrentHost returns the host class of the running process.
func CurrentHost() Host {
	return Host{OS: runtime.GOOS, Arch: runtime.GOARCH, CPUs: runtime.NumCPU()}
}

// field is one named, canonically encoded field of an ID.
type field struct{ name, value string }

// fields returns every field of id in a fixed order. Digest, Diff and
// Missing all read id through it.
func (id ID) fields() []field {
	modules := slices.Clone(id.Modules)
	slices.Sort(modules)
	cpus := ""
	if id.Host.CPUs != 0 {
		cpus = strconv.Itoa(id.Host.CPUs)
	}
	return []field{
		{"commit", id.Commit},
		{"tree_hash", id.TreeHash},
		{"weights", id.Weights},
		{"config", id.Config},
		{"settings", id.Settings},
		{"plan", id.Plan},
		{"modules", strings.Join(modules, ",")},
		{"arch", id.Arch},
		{"driver", id.Driver},
		{"host.os", id.Host.OS},
		{"host.arch", id.Host.Arch},
		{"host.cpus", cpus},
	}
}

// Digest returns a hex SHA-256 over every field of id. The order of
// Modules does not affect it.
func (id ID) Digest() string {
	h := sha256.New()
	io.WriteString(h, "runid v1\n")
	for _, f := range id.fields() {
		fmt.Fprintf(h, "%s=%s\n", f.name, strconv.Quote(f.value))
	}
	return hex.EncodeToString(h.Sum(nil))
}

// Missing returns the names of the fields of id that are unknown.
func (id ID) Missing() []string {
	var names []string
	for _, f := range id.fields() {
		if f.value == "" {
			names = append(names, f.name)
		}
	}
	return names
}

// Validate reports whether every known field of id is well formed.
func (id ID) Validate() error {
	for _, c := range []struct {
		name, v string
		sizes   []int
	}{
		{"commit", id.Commit, []int{40, 64}},
		{"tree_hash", id.TreeHash, []int{40, 64}},
		{"weights", id.Weights, []int{64}},
		{"config", id.Config, []int{64}},
		{"settings", id.Settings, []int{64}},
		{"plan", id.Plan, []int{64}},
	} {
		if c.v != "" && !isHex(c.v, c.sizes) {
			return fmt.Errorf("runid: invalid %s %q", c.name, c.v)
		}
	}
	for _, m := range id.Modules {
		if !isHex(m, []int{64}) {
			return fmt.Errorf("runid: invalid module digest %q", m)
		}
	}
	if id.Host.CPUs < 0 {
		return fmt.Errorf("runid: invalid host cpu count %d", id.Host.CPUs)
	}
	return nil
}

func isHex(s string, sizes []int) bool {
	if !slices.Contains(sizes, len(s)) || strings.ToLower(s) != s {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}

// A Change is one field that differs between two IDs.
type Change struct {
	Field string `json:"field"`
	A     string `json:"a"`
	B     string `json:"b"`
}

func (c Change) String() string { return fmt.Sprintf("%s: %q -> %q", c.Field, c.A, c.B) }

// Diff returns the fields that differ between a and b, in field order.
// It returns nil exactly when a and b have the same digest.
func Diff(a, b ID) []Change {
	fa, fb := a.fields(), b.fields()
	var changes []Change
	for i := range fa {
		if fa[i].value != fb[i].value {
			changes = append(changes, Change{fa[i].name, fa[i].value, fb[i].value})
		}
	}
	return changes
}

// Sum returns the hex SHA-256 of r's contents.
func Sum(r io.Reader) (string, error) {
	h := sha256.New()
	if _, err := io.Copy(h, r); err != nil {
		return "", fmt.Errorf("runid: sum: %w", err)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// SumJSON returns the hex SHA-256 of v's JSON encoding. Map keys are
// sorted by encoding/json, so equal settings maps sum equally.
func SumJSON(v any) (string, error) {
	data, err := json.Marshal(v)
	if err != nil {
		return "", fmt.Errorf("runid: sum json: %w", err)
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}

// Build returns the VCS revision the running binary was built from and
// whether its tree had uncommitted changes. The revision is empty when the
// build recorded none. A modified tree's revision does not identify the
// source; set ID.TreeHash too.
func Build() (commit string, modified bool) {
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return "", false
	}
	for _, s := range info.Settings {
		switch s.Key {
		case "vcs.revision":
			commit = s.Value
		case "vcs.modified":
			modified = s.Value == "true"
		}
	}
	return commit, modified
}
