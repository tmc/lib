package advise

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"strings"
)

// EnvFamilyMap is the environment variable naming a default TSV kernel family
// map file when no explicit -family-map flag is supplied.
const EnvFamilyMap = "CUDAPROF_FAMILY_MAP"

// FamilyRule maps a kernel name pattern to a semantic family name.
type FamilyRule struct {
	Line    int
	Pattern string
	Family  string

	patternLower string
	isGlob       bool
}

// FamilyMap is an ordered list of user-supplied kernel-name-to-family rules
// parsed from a two-column TSV file (<pattern>\t<family>).
//
// Matching is case-insensitive. If a pattern contains '*' or '?', it is
// matched as a glob against the full kernel name ('*' matches any sequence of
// characters including '/' and ':'; '?' matches any single character).
// Otherwise, the pattern matches as a case-insensitive substring of the kernel
// name.
//
// Precedence: rules in a FamilyMap are evaluated in file order before built-in
// kernel family classifiers, so callers can classify new overlay kernels or
// override built-in heuristics without a code change.
type FamilyMap struct {
	Rules []FamilyRule
}

// ParseFamilyMap parses a two-column TSV kernel family map from r.
// Blank lines and lines whose first non-space character is '#' are ignored.
// Each rule line must have two tab-separated fields: <pattern>\t<family>.
func ParseFamilyMap(r io.Reader) (*FamilyMap, error) {
	sc := bufio.NewScanner(r)
	fm := &FamilyMap{}
	lineNo := 0
	for sc.Scan() {
		lineNo++
		raw := strings.TrimSuffix(sc.Text(), "\r")
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		cols := strings.Split(raw, "\t")
		if len(cols) != 2 {
			return nil, fmt.Errorf("line %d: want \"<pattern>\\t<family>\", got %q", lineNo, raw)
		}
		pat := strings.TrimSpace(cols[0])
		fam := strings.ToLower(strings.TrimSpace(cols[1]))
		if pat == "" || fam == "" {
			return nil, fmt.Errorf("line %d: empty pattern or family in %q", lineNo, raw)
		}
		if strings.ContainsAny(fam, " \t\r\n") {
			return nil, fmt.Errorf("line %d: invalid family name %q", lineNo, fam)
		}
		fm.Rules = append(fm.Rules, FamilyRule{
			Line:         lineNo,
			Pattern:      pat,
			Family:       fam,
			patternLower: strings.ToLower(pat),
			isGlob:       strings.ContainsAny(pat, "*?"),
		})
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return fm, nil
}

// ReadFamilyMap reads and parses a TSV kernel family map from path.
// An empty path returns (nil, nil).
func ReadFamilyMap(path string) (*FamilyMap, error) {
	path = strings.TrimSpace(path)
	if path == "" {
		return nil, nil
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("read family map %s: %w", path, err)
	}
	defer f.Close()
	fm, err := ParseFamilyMap(f)
	if err != nil {
		return nil, fmt.Errorf("parse family map %s: %w", path, err)
	}
	return fm, nil
}

// ResolveFamilyMapPath returns flagPath when non-empty, or falls back to
// [EnvFamilyMap] ("CUDAPROF_FAMILY_MAP").
func ResolveFamilyMapPath(flagPath string) string {
	if p := strings.TrimSpace(flagPath); p != "" {
		return p
	}
	return strings.TrimSpace(os.Getenv(EnvFamilyMap))
}

// Lookup returns the first matching family for any of the supplied kernel name
// forms (for example, raw mangled name and demangled name).
func (m *FamilyMap) Lookup(names ...string) (string, bool) {
	if m == nil || len(m.Rules) == 0 {
		return "", false
	}
	lowered := make([]string, 0, len(names))
	for _, name := range names {
		if name != "" {
			lowered = append(lowered, strings.ToLower(name))
		}
	}
	if len(lowered) == 0 {
		return "", false
	}
	for i := range m.Rules {
		r := &m.Rules[i]
		pat := r.patternLower
		isGlob := r.isGlob
		if pat == "" {
			pat = strings.ToLower(r.Pattern)
			isGlob = strings.ContainsAny(pat, "*?")
		}
		for _, cand := range lowered {
			if isGlob {
				if matchWildcard(pat, cand) {
					return r.Family, true
				}
			} else if strings.Contains(cand, pat) {
				return r.Family, true
			}
		}
	}
	return "", false
}

// matchWildcard reports whether text matches pattern, where '*' matches any
// sequence of bytes (including '/' and ':') and '?' matches any single byte.
func matchWildcard(pattern, text string) bool {
	pi, ti := 0, 0
	starIdx, matchIdx := -1, 0
	for ti < len(text) {
		if pi < len(pattern) && (pattern[pi] == '?' || pattern[pi] == text[ti]) {
			pi++
			ti++
		} else if pi < len(pattern) && pattern[pi] == '*' {
			starIdx = pi
			matchIdx = ti
			pi++
		} else if starIdx != -1 {
			pi = starIdx + 1
			matchIdx++
			ti = matchIdx
		} else {
			return false
		}
	}
	for pi < len(pattern) && pattern[pi] == '*' {
		pi++
	}
	return pi == len(pattern)
}
