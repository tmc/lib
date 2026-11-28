package bisect

import (
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
)

// FromEnv compiles a [Matcher] from the named environment variable.
// When the variable is unset or empty, FromEnv returns (nil, nil).
func FromEnv(envVar string) (*Matcher, error) {
	pat := os.Getenv(envVar)
	if pat == "" {
		return nil, nil
	}
	m, err := New(pat)
	if err != nil {
		return nil, fmt.Errorf("bisect: env %s: %w", envVar, err)
	}
	return m, nil
}

// FromFile compiles a [Matcher] from a control file containing a single bisect
// pattern. It is intended for no-restart pattern reloads in long-lived servers.
// When path is empty, the file does not exist, or the file is empty after
// trimming whitespace, FromFile returns (nil, nil).
func FromFile(path string) (*Matcher, error) {
	if path == "" {
		return nil, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, fmt.Errorf("bisect: read %s: %w", path, err)
	}
	pat := strings.TrimSpace(string(data))
	if pat == "" {
		return nil, nil
	}
	m, err := New(pat)
	if err != nil {
		return nil, fmt.Errorf("bisect: %s: %w", path, err)
	}
	return m, nil
}

// Gate reports whether the change identified by keys should be enabled under m.
// When m is nil, Gate returns true immediately without hashing or allocating.
//
// If m requests a report for the hashed site and w is non-nil, Gate writes
// either a marker-only line (when [Matcher.MarkerOnly] is true or desc is nil)
// or "%s %s\n" with [Marker] and desc().
func Gate(m *Matcher, w io.Writer, desc func() string, keys ...any) bool {
	if m == nil {
		return true
	}
	return gate(m, w, desc, keys...)
}

func gate(m *Matcher, w io.Writer, desc func() string, keys ...any) bool {
	h := Hash(keys...)
	if m.ShouldPrint(h) && w != nil {
		if m.MarkerOnly() || desc == nil {
			_ = PrintMarker(w, h)
		} else {
			_, _ = fmt.Fprintf(w, "%s %s\n", Marker(h), desc())
		}
	}
	return m.ShouldEnable(h)
}
