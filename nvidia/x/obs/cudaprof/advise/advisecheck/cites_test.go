package advisecheck

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// citeRoots are the directories a threshold citation's path is resolved
// against, in order: the advise package, the cudaprof command, the cudaprof
// tree and nvidia/x.
var citeRoots = []string{"..", "../../../../cmd/cudaprof", "../..", "../../.."}

var (
	citeRE   = regexp.MustCompile(`([A-Za-z0-9_/]+\.go):([0-9,]+)$`)
	codeRE   = regexp.MustCompile("`([^`]+)`")
	numberRE = regexp.MustCompile(`[0-9]+(?:\.[0-9]+)?`)
	identRE  = regexp.MustCompile(`[A-Za-z_][A-Za-z0-9_]*`)
)

// A threshold is one cited entry of a rule's thresholds column.
type threshold struct {
	rule, expr, file string
	lines            []int
}

func thresholds(t *testing.T) []threshold {
	t.Helper()
	var out []threshold
	for _, r := range mustRules(t) {
		if r.Thresholds == "-" {
			continue
		}
		for _, e := range strings.Split(r.Thresholds, ";") {
			e = strings.TrimSpace(e)
			m := citeRE.FindStringSubmatch(e)
			if m == nil {
				t.Errorf("%s: threshold %q has no file:line citation", r.ID, e)
				continue
			}
			th := threshold{rule: r.ID, expr: e, file: m[1]}
			if i := strings.IndexByte(e, '['); i >= 0 {
				th.expr = e[:i]
			}
			for _, s := range strings.Split(m[2], ",") {
				n, err := strconv.Atoi(s)
				if err != nil || n < 1 {
					t.Errorf("%s: threshold %q: bad line %q", r.ID, e, s)
					continue
				}
				th.lines = append(th.lines, n)
			}
			out = append(out, th)
		}
	}
	return out
}

// citeKeys returns what a cited line must contain. Backquoted code in
// expr must appear on the line verbatim; an expr with none must have a
// line naming one of its identifiers or holding one of its numeric values.
// A value matches any literal on the line that parses to the same number,
// so 1.0 matches 1 and 0.10 matches 0.1.
func citeKeys(expr string) (code, names []string, values []float64) {
	for _, m := range codeRE.FindAllStringSubmatch(expr, -1) {
		code = append(code, m[1])
	}
	if code != nil {
		return code, nil, nil
	}
	for _, id := range identRE.FindAllString(expr, -1) {
		if codeName(id) {
			names = append(names, id)
		}
	}
	for _, s := range numberRE.FindAllString(expr, -1) {
		if v, err := strconv.ParseFloat(s, 64); err == nil {
			values = append(values, v)
		}
	}
	return nil, names, values
}

// codeName reports whether id reads as a Go identifier rather than a word
// of prose: it has an underscore, or an upper-case letter after the first.
func codeName(id string) bool {
	return strings.Contains(id, "_") || strings.ContainsAny(id[1:], "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
}

// lineHas reports whether line holds a threshold with the given keys. A
// comment holds none: it can name a constant without being its use.
func lineHas(line string, code, names []string, values []float64) bool {
	if strings.HasPrefix(strings.TrimSpace(line), "//") {
		return false
	}
	if code != nil {
		for _, c := range code {
			if !strings.Contains(line, c) {
				return false
			}
		}
		return true
	}
	for _, n := range names {
		if regexp.MustCompile(`\b` + regexp.QuoteMeta(n) + `\b`).MatchString(line) {
			return true
		}
	}
	for _, s := range numberRE.FindAllString(line, -1) {
		v, err := strconv.ParseFloat(s, 64)
		if err != nil {
			continue
		}
		for _, w := range values {
			if v == w || v == w*100 || v*100 == w {
				return true
			}
		}
	}
	return false
}

// TestThresholdCitations checks that every file:line a threshold cites
// exists and holds the threshold: its backquoted code, or else one of its
// constants' names or values (a percentage may be written as a fraction).
// A threshold with none of these, such as "one copy per loop", is prose the
// test cannot check, and fails: such a threshold quotes its code instead.
func TestThresholdCitations(t *testing.T) {
	files := make(map[string][]string)
	read := func(name string) []string {
		if lines, ok := files[name]; ok {
			return lines
		}
		for _, root := range citeRoots {
			data, err := os.ReadFile(filepath.Join(root, name))
			if err == nil {
				files[name] = strings.Split(string(data), "\n")
				return files[name]
			}
		}
		files[name] = nil
		return nil
	}
	ths := thresholds(t)
	checked := 0
	for _, th := range ths {
		lines := read(th.file)
		if lines == nil {
			t.Errorf("%s: %q cites %s, which is in none of %v", th.rule, th.expr, th.file, citeRoots)
			continue
		}
		code, names, values := citeKeys(th.expr)
		if code == nil && names == nil && values == nil {
			t.Errorf("%s: %q names no constant, value or code; quote the cited code in backquotes", th.rule, th.expr)
			continue
		}
		for _, n := range th.lines {
			checked++
			if n > len(lines) {
				t.Errorf("%s: %q cites %s:%d, past the end (%d lines)", th.rule, th.expr, th.file, n, len(lines))
				continue
			}
			if !lineHas(lines[n-1], code, names, values) {
				t.Errorf("%s: %q cites %s:%d, which does not hold it:\n\t%s", th.rule, th.expr, th.file, n, strings.TrimSpace(lines[n-1]))
			}
		}
	}
	if checked == 0 {
		t.Fatal("no citation checked")
	}
	t.Logf("checked %d cited lines over %d thresholds", checked, len(ths))
}
