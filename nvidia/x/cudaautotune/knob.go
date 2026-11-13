package cudaautotune

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// ErrAnchor reports an [Edit] whose anchor text is missing from its file
// or occurs a different number of times than the edit declares.
var ErrAnchor = errors.New("cudaautotune: anchor mismatch")

// An Edit replaces Old with New in File. Old is the anchor: it must occur
// exactly Count times, or exactly once when Count is zero. An edit whose
// anchor is missing or ambiguous is refused, so a source change that moves
// an anchor fails loudly instead of leaving a knob silently unapplied.
type Edit struct {
	File  string
	Old   string
	New   string
	Count int
}

// A Knob is one tunable choice in kernel source.
type Knob struct {
	Name string

	// Values are the knob's settings in order. The neighbors of a value
	// are the values next to it.
	Values []string

	// Edits returns the edits that set the knob to v. Edits for the
	// value the base source already holds may have Old equal to New.
	Edits func(v string) []Edit

	// Benches names the benches a change to this knob can move. Nil
	// means every bench of the [Loop].
	Benches []string
}

// A Config assigns a value to every knob, by knob name.
type Config map[string]string

// Key returns c as "name=value" pairs joined by commas, sorted by name.
// [ParseConfig] inverts it.
func (c Config) Key() string {
	names := make([]string, 0, len(c))
	for n := range c {
		names = append(names, n)
	}
	slices.Sort(names)
	var b strings.Builder
	for i, n := range names {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(n)
		b.WriteByte('=')
		b.WriteString(c[n])
	}
	return b.String()
}

// Clone returns a copy of c.
func (c Config) Clone() Config {
	out := make(Config, len(c))
	for k, v := range c {
		out[k] = v
	}
	return out
}

// ParseConfig parses a key written by [Config.Key]. Names and values may
// not contain ',' or '='.
func ParseConfig(key string) (Config, error) {
	c := make(Config)
	if key == "" {
		return c, nil
	}
	for _, kv := range strings.Split(key, ",") {
		name, value, ok := strings.Cut(kv, "=")
		if !ok || name == "" || strings.Contains(value, "=") {
			return nil, fmt.Errorf("parse config %q: malformed pair %q", key, kv)
		}
		if _, dup := c[name]; dup {
			return nil, fmt.Errorf("parse config %q: repeated knob %q", key, name)
		}
		c[name] = value
	}
	return c, nil
}

// Sources holds kernel source files by name.
type Sources map[string]string

// Apply returns a copy of s with edits applied in order. Each edit sees
// the text the edits before it produced. It returns an error wrapping
// [ErrAnchor] if an anchor is missing or occurs the wrong number of times,
// and an error if an edit names a file s does not hold.
func (s Sources) Apply(edits []Edit) (Sources, error) {
	out := make(Sources, len(s))
	for k, v := range s {
		out[k] = v
	}
	for _, e := range edits {
		text, ok := out[e.File]
		if !ok {
			return nil, fmt.Errorf("apply edit: no file %q", e.File)
		}
		if e.Old == "" {
			return nil, fmt.Errorf("apply edit to %s: empty anchor", e.File)
		}
		want := max(e.Count, 1)
		if n := strings.Count(text, e.Old); n != want {
			return nil, fmt.Errorf("apply edit to %s: anchor %q found %d times, want %d: %w", e.File, e.Old, n, want, ErrAnchor)
		}
		out[e.File] = strings.ReplaceAll(text, e.Old, e.New)
	}
	return out, nil
}

// Digest returns the hex SHA-256 of s's file names and contents in name
// order. Two Sources with the same files have the same digest.
func (s Sources) Digest() string {
	names := make([]string, 0, len(s))
	for n := range s {
		names = append(names, n)
	}
	slices.Sort(names)
	h := sha256.New()
	for _, n := range names {
		fmt.Fprintf(h, "%d:%s%d:", len(n), n, len(s[n]))
		h.Write([]byte(s[n]))
	}
	return hex.EncodeToString(h.Sum(nil))
}

// WriteDir writes every file of s under dir, creating directories as
// needed. A name that is absolute or leaves dir is an error.
func (s Sources) WriteDir(dir string) error {
	for name, text := range s {
		if !filepath.IsLocal(name) {
			return fmt.Errorf("write sources: %q is not a local path", name)
		}
		p := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			return fmt.Errorf("write sources: %w", err)
		}
		if err := os.WriteFile(p, []byte(text), 0o644); err != nil {
			return fmt.Errorf("write sources: %w", err)
		}
	}
	return nil
}
