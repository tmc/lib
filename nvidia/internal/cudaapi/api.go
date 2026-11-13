// Package cudaapi reads generated NVIDIA API availability records.
package cudaapi

import (
	"bufio"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"path"
	"strconv"
	"strings"
)

type Ancestry struct {
	Older    string `json:"older"`
	Newer    string `json:"newer"`
	Evidence Input  `json:"evidence"`
}
type Metadata struct {
	Schema           int        `json:"schema"`
	Package          string     `json:"package"`
	Scheme           string     `json:"scheme"`
	Product          string     `json:"product"`
	Floor            string     `json:"floor"`
	Ceiling          string     `json:"ceiling"`
	Coverage         string     `json:"coverage"`
	RequiredReleases []string   `json:"required_releases"`
	Reason           string     `json:"reason,omitempty"`
	Ancestry         []Ancestry `json:"ancestry,omitempty"`
}
type Input struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}
type GitFile struct {
	Path         string `json:"path"`
	UpstreamPath string `json:"upstream_path"`
	BlobSHA1     string `json:"blob_sha1"`
	SHA256       string `json:"sha256"`
}
type Source struct {
	Kind       string    `json:"kind"`
	Repository string    `json:"repository"`
	Revision   string    `json:"revision"`
	Tag        string    `json:"tag,omitempty"`
	Files      []GitFile `json:"files"`
}
type Release struct {
	Release          string  `json:"release"`
	Profile          string  `json:"profile"`
	DriverBranch     string  `json:"driver_branch,omitempty"`
	DriverSource     string  `json:"driver_source,omitempty"`
	ComponentVersion string  `json:"component_version"`
	ArchiveSHA256    string  `json:"archive_sha256,omitempty"`
	Source           *Source `json:"source,omitempty"`
	SourceStatus     string  `json:"source_status,omitempty"`
	Inputs           []Input `json:"inputs"`
}
type Record struct {
	Declaration string            `json:"declaration"`
	Fields      map[string]string `json:"fields"`
}
type File struct {
	Metadata Metadata
	Releases []Release
	Records  []Record
}

// CompareVersion compares dotted numeric release names. Unknown releases are errors.
func CompareVersion(a, b string) (int, error) {
	parse := func(s string) ([]int, int, error) {
		core, suffix, pack := strings.Cut(s, "-")
		revision := 0
		if pack {
			n, e := strconv.Atoi(suffix)
			if e != nil || n < 0 || suffix == "" {
				return nil, 0, fmt.Errorf("invalid packaging release %q", s)
			}
			revision = n
		}
		var v []int
		for _, p := range strings.Split(core, ".") {
			n, e := strconv.Atoi(p)
			if e != nil || n < 0 || p == "" {
				return nil, 0, fmt.Errorf("invalid release %q", s)
			}
			v = append(v, n)
		}
		return v, revision, nil
	}
	x, xr, e := parse(a)
	if e != nil {
		return 0, e
	}
	y, yr, e := parse(b)
	if e != nil {
		return 0, e
	}
	n := max(len(x), len(y))
	for i := 0; i < n; i++ {
		a, b := 0, 0
		if i < len(x) {
			a = x[i]
		}
		if i < len(y) {
			b = y[i]
		}
		if a < b {
			return -1, nil
		}
		if a > b {
			return 1, nil
		}
	}
	if xr < yr {
		return -1, nil
	}
	if xr > yr {
		return 1, nil
	}
	return 0, nil
}

// CompareRelease compares exact release labels within this file's version scheme.
// Git revisions use captured source order, never lexical or invented semver order.
func (f *File) CompareRelease(a, b string) (int, error) {
	if f.Metadata.Scheme != "revision" {
		return CompareVersion(a, b)
	}
	x, y := -1, -1
	for i, r := range f.Metadata.RequiredReleases {
		if r == a {
			x = i
		}
		if r == b {
			y = i
		}
	}
	if x < 0 || y < 0 {
		return 0, fmt.Errorf("revision release lacks captured order")
	}
	if x < y {
		return -1, nil
	}
	if x > y {
		return 1, nil
	}
	return 0, nil
}

// Read parses api.gen.txt. Coverage is explicit even when history is unavailable.
func Read(r io.Reader) (*File, error) {
	f := new(File)
	s := bufio.NewScanner(r)
	s.Buffer(make([]byte, 4096), 4<<20)
	line := 0
	for s.Scan() {
		line++
		t := strings.TrimSpace(s.Text())
		if t == "" {
			continue
		}
		var err error
		switch {
		case strings.HasPrefix(t, "# api-gen: "):
			if f.Metadata.Schema != 0 {
				return nil, fmt.Errorf("line %d: duplicate metadata", line)
			}
			err = decode(strings.TrimPrefix(t, "# api-gen: "), &f.Metadata)
		case strings.HasPrefix(t, "# release: "):
			if f.Metadata.Schema == 0 {
				return nil, fmt.Errorf("line %d: metadata must precede releases", line)
			}
			var v Release
			err = decode(strings.TrimPrefix(t, "# release: "), &v)
			f.Releases = append(f.Releases, v)
		case strings.HasPrefix(t, "#"):
			return nil, fmt.Errorf("line %d: unknown header", line)
		default:
			if f.Metadata.Schema == 0 {
				return nil, fmt.Errorf("line %d: metadata must precede rows", line)
			}
			decl, attrs, ok := strings.Cut(t, " # ")
			if !ok || !strings.HasPrefix(decl, "pkg ") {
				return nil, fmt.Errorf("line %d: invalid API row", line)
			}
			rec := Record{decl, map[string]string{}}
			for _, a := range strings.Fields(attrs) {
				k, v, ok := strings.Cut(a, "=")
				if !ok || v == "" || rec.Fields[k] != "" {
					return nil, fmt.Errorf("line %d: invalid field %q", line, a)
				}
				switch k {
				case "c", "since", "deprecated", "announced", "removed", "use", "variant", "has", "dropped-docs", "available", "unavailable", "platform", "alias", "option", "arity", "values", "default", "separator", "payload_record", "payload_since":
				default:
					return nil, fmt.Errorf("line %d: unknown field %q", line, k)
				}
				rec.Fields[k] = v
			}
			f.Records = append(f.Records, rec)
		}
		if err != nil {
			return nil, fmt.Errorf("line %d: %w", line, err)
		}
	}
	if err := s.Err(); err != nil {
		return nil, err
	}
	if err := f.Validate(); err != nil {
		return nil, err
	}
	return f, nil
}

func (f *File) Validate() error {
	m := f.Metadata
	if m.Schema != 1 || m.Package == "" || m.Product == "" || (m.Scheme != "cuda" && m.Scheme != "component" && m.Scheme != "revision") {
		return fmt.Errorf("invalid availability metadata")
	}
	if c, e := f.CompareRelease(m.Floor, m.Ceiling); e != nil || c > 0 {
		return fmt.Errorf("invalid floor/ceiling")
	}
	switch m.Coverage {
	case "complete":
	case "incomplete", "unavailable":
		if m.Reason == "" {
			return fmt.Errorf("%s: missing coverage reason", m.Package)
		}
	default:
		return fmt.Errorf("%s: missing coverage disposition", m.Package)
	}
	releases := map[string]bool{}
	for i, v := range f.Releases {
		if _, e := f.CompareRelease(v.Release, v.Release); e != nil {
			return e
		}
		if releases[v.Release] {
			return fmt.Errorf("duplicate release %s", v.Release)
		}
		if i > 0 {
			c, _ := f.CompareRelease(f.Releases[i-1].Release, v.Release)
			if c >= 0 {
				return fmt.Errorf("releases not ordered")
			}
		}
		if m.Coverage == "complete" {
			if !safePath(v.Profile) || v.ComponentVersion == "" || !sourceIdentity(v) || len(v.Inputs) == 0 {
				return fmt.Errorf("%s: incomplete source identity for %s", m.Package, v.Release)
			}
			for _, in := range v.Inputs {
				if !safePath(in.Path) || !digest(in.SHA256) {
					return fmt.Errorf("%s: invalid input identity", m.Package)
				}
			}
			if v.DriverBranch != "" && v.DriverBranch != "unknown" && !safePath(v.DriverSource) {
				return fmt.Errorf("%s: unsourced driver branch", m.Package)
			}
		}
		switch v.SourceStatus {
		case "", "released", "unreleased", "unpublished_pinned_project_version", "unversioned_revision":
		default:
			return fmt.Errorf("invalid source status %q", v.SourceStatus)
		}
		if m.Scheme == "revision" {
			if v.Source == nil || v.Source.Revision != v.Release || len(v.Release) != 40 || v.SourceStatus != "unversioned_revision" {
				return fmt.Errorf("revision source identity/status differs")
			}
			if i > 0 && f.Releases[i-1].Source.Repository != v.Source.Repository {
				return fmt.Errorf("revision repositories differ")
			}
		}
		releases[v.Release] = true
	}
	if m.Coverage == "complete" {
		if len(m.RequiredReleases) == 0 || len(f.Records) == 0 {
			return fmt.Errorf("%s: empty complete coverage", m.Package)
		}
		for i, r := range m.RequiredReleases {
			if i > 0 {
				c, e := f.CompareRelease(m.RequiredReleases[i-1], r)
				if e != nil || c >= 0 {
					return fmt.Errorf("required releases not ordered and unique")
				}
			}
			if !releases[r] {
				return fmt.Errorf("%s: missing required release %s", m.Package, r)
			}
		}
		if m.RequiredReleases[len(m.RequiredReleases)-1] != m.Ceiling || len(m.RequiredReleases) != len(f.Releases) || !releases[m.Floor] || !releases[m.Ceiling] {
			return fmt.Errorf("%s: missing floor/ceiling release", m.Package)
		}
	}
	seenRows := map[string]map[string]bool{}
	if m.Scheme == "revision" {
		if len(m.Ancestry) != max(0, len(m.RequiredReleases)-1) {
			return fmt.Errorf("revision ancestry proof incomplete")
		}
		for i, proof := range m.Ancestry {
			if proof.Older != m.RequiredReleases[i] || proof.Newer != m.RequiredReleases[i+1] || !safePath(proof.Evidence.Path) || !digest(proof.Evidence.SHA256) {
				return fmt.Errorf("invalid adjacent revision ancestry proof")
			}
		}
	}
	for _, r := range f.Records {
		scopes, e := platforms(r.Fields["platform"])
		if e != nil {
			return e
		}
		if seenRows[r.Declaration] == nil {
			seenRows[r.Declaration] = map[string]bool{}
		}
		seen := seenRows[r.Declaration]
		for _, scope := range scopes {
			if seen["*"] || seen[scope] || (scope == "*" && len(seen) > 0) {
				return fmt.Errorf("overlapping platform rows: %s", r.Declaration)
			}
			seen[scope] = true
		}
		_, decl, _ := strings.Cut(r.Declaration, ", ")
		kind, rest, _ := strings.Cut(decl, " ")
		if firstField(rest) == "" {
			return fmt.Errorf("empty API declaration")
		}
		switch kind {
		case "func", "method", "const", "var", "type", "option", "value":
		default:
			return fmt.Errorf("unknown API declaration kind %q", kind)
		}
		if !strings.HasPrefix(r.Declaration, "pkg "+m.Package+", ") || r.Fields["c"] == "" {
			return fmt.Errorf("invalid package or C identity for %s", r.Declaration)
		}
		for _, k := range []string{"since", "deprecated", "removed", "dropped-docs", "announced", "payload_since"} {
			v := r.Fields[k]
			if v != "" && v != "unknown" {
				c, e := f.CompareRelease(v, m.Floor)
				if e != nil {
					return e
				}
				if !releases[v] && !(k == "deprecated" && c < 0) {
					return fmt.Errorf("%s: unrecorded %s=%s", r.Declaration, k, v)
				}
			}
		}
		if (r.Fields["payload_record"] == "") != (r.Fields["payload_since"] == "") {
			return fmt.Errorf("payload record and introduction release must be paired")
		}
		if v := r.Fields["separator"]; v != "" && v != "," {
			return fmt.Errorf("%s: invalid option list separator", r.Declaration)
		}
		if strings.HasPrefix(r.Fields["c"], "go:") && r.Fields["since"] != "" {
			return fmt.Errorf("%s: Go helper has no NVIDIA introduction date", r.Declaration)
		}
		if v := r.Fields["arity"]; v != "" && v != "bare" && v != "value" {
			return fmt.Errorf("%s: invalid option arity", r.Declaration)
		}
		for _, pair := range []struct{ key, sep string }{{"alias", ","}, {"values", "|"}} {
			if v := r.Fields[pair.key]; v != "" {
				seen := map[string]bool{}
				for _, token := range strings.Split(v, pair.sep) {
					if token == "" || seen[token] {
						return fmt.Errorf("%s: invalid %s tokens", r.Declaration, pair.key)
					}
					seen[token] = true
				}
			}
		}
		if _, err := intervals(r.Fields["unavailable"], releases, f.CompareRelease); err != nil {
			return fmt.Errorf("%s: %w", r.Declaration, err)
		}
		if r.Fields["available"] != "" {
			return fmt.Errorf("%s: use unavailable intervals", r.Declaration)
		}
		if v := r.Fields["since"]; v != "" && v != "unknown" {
			c, _ := f.CompareRelease(v, m.Floor)
			if c > 0 && !strings.HasPrefix(r.Fields["c"], "go:") && (strings.Contains(r.Declaration, ", func ") || strings.Contains(r.Declaration, ", method ")) && r.Fields["has"] == "" {
				return fmt.Errorf("%s: missing availability predicate", r.Declaration)
			}
		}
	}
	return nil
}

// OptionSince returns a known introduction release for an option. At-floor options
// return the floor; incomplete history and absent options return an error.
func (f *File) OptionSince(option string) (string, error) { return f.OptionSinceFor(option, "") }

// OptionSinceFor looks up an exact option/value spelling for a Go target.
// Empty target accepts only matching records with unambiguous availability.
func (f *File) OptionSinceFor(option, target string) (string, error) {
	if f.Metadata.Coverage != "complete" {
		return "", fmt.Errorf("%s: option coverage is %s", f.Metadata.Package, f.Metadata.Coverage)
	}
	if target != "" {
		if _, e := platforms(target); e != nil {
			return "", e
		}
		if strings.Contains(target, ",") {
			return "", fmt.Errorf("single option target required")
		}
	}
	result := ""
	found := false
	for _, r := range f.Records {
		if r.Fields["c"] != "option:"+option && r.Fields["c"] != "value:"+option {
			continue
		}
		scopes, e := platforms(r.Fields["platform"])
		if e != nil {
			return "", e
		}
		if target != "" && !scopeContains(scopes, target) {
			continue
		}
		if r.Fields["unavailable"] != "" || r.Fields["removed"] != "" {
			return "", fmt.Errorf("%s: option requires interval-aware availability", option)
		}
		v := r.Fields["since"]
		if v == "unknown" {
			return "", fmt.Errorf("%s: introduction unknown", option)
		}
		if v == "" {
			v = f.Metadata.Floor
		}
		if found && v != result {
			return "", fmt.Errorf("%s: ambiguous platform availability", option)
		}
		result = v
		found = true
	}
	if !found {
		return "", fmt.Errorf("option %q is not recorded for target %q", option, target)
	}
	return result, nil
}

// CheckNarrowing rejects changes that withdraw documented availability.
func CheckNarrowing(old, next *File) error {
	if old.Metadata.Package != next.Metadata.Package || old.Metadata.Scheme != next.Metadata.Scheme {
		return fmt.Errorf("availability identity changed")
	}
	if old.Metadata.Coverage == "complete" && next.Metadata.Coverage != "complete" {
		return fmt.Errorf("%s: coverage weakened", old.Metadata.Package)
	}
	if old.Metadata.Coverage == "complete" {
		known := map[string]bool{}
		for _, r := range next.Metadata.RequiredReleases {
			known[r] = true
		}
		for _, r := range old.Metadata.RequiredReleases {
			if !known[r] {
				return fmt.Errorf("%s: historical release %s lost", old.Metadata.Package, r)
			}
		}
	}
	if c, _ := next.CompareRelease(next.Metadata.Floor, old.Metadata.Floor); c > 0 {
		return fmt.Errorf("%s: floor moved later", old.Metadata.Package)
	}
	by := map[string]Record{}
	for _, r := range next.Records {
		scopes, _ := platforms(r.Fields["platform"])
		for _, scope := range scopes {
			by[recordKey(r)+"\x00"+scope] = r
		}
	}
	for _, a := range old.Records {
		scopes, _ := platforms(a.Fields["platform"])
		for _, scope := range scopes {
			b, ok := by[recordKey(a)+"\x00"+scope]
			if !ok && scope != "*" {
				b, ok = by[recordKey(a)+"\x00*"]
			}
			if !ok {
				return fmt.Errorf("API removed: %s", a.Declaration)
			}
			for _, release := range old.Metadata.RequiredReleases {
				if availableAt(a, old.Metadata.Floor, release, old.CompareRelease) && !availableAt(b, next.Metadata.Floor, release, next.CompareRelease) {
					return fmt.Errorf("availability withdrawn at %s: %s", release, a.Declaration)
				}
			}
			x, y := a.Fields["since"], b.Fields["since"]
			if x == "" && old.Metadata.Coverage == "complete" {
				x = old.Metadata.Floor
			}
			if y == "" && next.Metadata.Coverage == "complete" {
				y = next.Metadata.Floor
			}
			if x != "" && x != "unknown" {
				if y == "" || y == "unknown" {
					return fmt.Errorf("availability became unknown: %s", a.Declaration)
				}
				if c, e := next.CompareRelease(y, x); e != nil || c > 0 {
					return fmt.Errorf("availability moved later: %s", a.Declaration)
				}
			}
		}
	}
	return nil
}

func digest(s string) bool {
	if len(s) != 64 {
		return false
	}
	_, e := hex.DecodeString(s)
	return e == nil
}
func safePath(s string) bool {
	return s != "" && !path.IsAbs(s) && path.Clean(s) == s && s != ".." && !strings.HasPrefix(s, "../") && !strings.Contains(s, "\\")
}

type interval struct{ start, end string }

func intervals(s string, releases map[string]bool, compare func(string, string) (int, error)) ([]interval, error) {
	if s == "" {
		return nil, nil
	}
	var out []interval
	for _, part := range strings.Split(s, ",") {
		a, b, ok := strings.Cut(part, "..")
		if !ok || !releases[a] || (b != "*" && !releases[b]) {
			return nil, fmt.Errorf("invalid unavailable interval %q", part)
		}
		if b != "*" {
			c, _ := compare(a, b)
			if c >= 0 {
				return nil, fmt.Errorf("empty unavailable interval")
			}
		}
		if len(out) > 0 {
			last := out[len(out)-1]
			if last.end == "*" {
				return nil, fmt.Errorf("interval after terminal interval")
			}
			c, _ := compare(last.end, a)
			if c >= 0 {
				return nil, fmt.Errorf("overlapping or adjacent intervals")
			}
		}
		out = append(out, interval{a, b})
	}
	return out, nil
}

func availableAt(r Record, floor, release string, compare func(string, string) (int, error)) bool {
	since := r.Fields["since"]
	if since == "" {
		since = floor
	}
	if since == "unknown" {
		return false
	}
	if payload := r.Fields["payload_since"]; payload != "" {
		c, err := compare(payload, since)
		if err != nil {
			return false
		}
		if c > 0 {
			since = payload
		}
	}
	if c, e := compare(release, since); e != nil || c < 0 {
		return false
	}
	gaps := r.Fields["unavailable"]
	if gaps == "" {
		if removed := r.Fields["removed"]; removed != "" && removed != "unknown" {
			c, e := compare(release, removed)
			if e == nil && c >= 0 {
				return false
			}
		}
		return true
	}
	for _, part := range strings.Split(gaps, ",") {
		a, b, ok := strings.Cut(part, "..")
		if !ok {
			return false
		}
		c, _ := compare(release, a)
		if c < 0 {
			continue
		}
		if b == "*" {
			return false
		}
		c, _ = compare(release, b)
		if c < 0 {
			return false
		}
	}
	return true
}

func decode(s string, v any) error {
	d := json.NewDecoder(strings.NewReader(s))
	d.DisallowUnknownFields()
	if e := d.Decode(v); e != nil {
		return e
	}
	if e := d.Decode(new(any)); e != io.EOF {
		return fmt.Errorf("trailing metadata")
	}
	return nil
}

func sourceIdentity(r Release) bool {
	if r.Source == nil {
		return digest(r.ArchiveSHA256)
	}
	s := r.Source
	if r.ArchiveSHA256 != "" || s.Kind != "git_files" || (!strings.HasPrefix(s.Repository, "https://") && !strings.HasPrefix(s.Repository, "ssh://")) || len(s.Revision) != 40 || len(s.Files) == 0 {
		return false
	}
	if _, e := hex.DecodeString(s.Revision); e != nil {
		return false
	}
	for _, f := range s.Files {
		if !safePath(f.Path) || !safePath(f.UpstreamPath) || len(f.BlobSHA1) != 40 || !digest(f.SHA256) {
			return false
		}
		if _, e := hex.DecodeString(f.BlobSHA1); e != nil {
			return false
		}
	}
	return true
}

func recordKey(r Record) string {
	_, decl, _ := strings.Cut(r.Declaration, ", ")
	kind, rest, _ := strings.Cut(decl, " ")
	if kind == "method" {
		recv, tail, ok := strings.Cut(rest, ") ")
		if ok {
			rest = recv + ") " + strings.SplitN(tail, "(", 2)[0]
		}
	}
	if kind == "func" {
		rest = strings.SplitN(rest, "(", 2)[0]
	}
	if kind == "const" || kind == "var" {
		rest = firstField(rest)
	}
	if kind == "type" {
		if head, field, ok := strings.Cut(rest, ", "); ok {
			rest = head + ", " + firstField(field)
		} else {
			rest = firstField(rest)
		}
	}
	return kind + " " + rest
}

func firstField(s string) string {
	v := strings.Fields(s)
	if len(v) == 0 {
		return ""
	}
	return v[0]
}

// ReadProvisional reads generator availability data before final Go API extraction.
// It must not be used as the canonical CUDA changelog input.
func ReadProvisional(r io.Reader) (*File, error) {
	var p struct {
		Schema   int       `json:"schema"`
		Kind     string    `json:"kind"`
		Metadata Metadata  `json:"metadata"`
		Releases []Release `json:"releases"`
		Records  []Record  `json:"records"`
	}
	d := json.NewDecoder(io.LimitReader(r, 16<<20))
	d.DisallowUnknownFields()
	if e := d.Decode(&p); e != nil {
		return nil, e
	}
	if e := d.Decode(new(any)); e != io.EOF {
		return nil, fmt.Errorf("trailing provisional data")
	}
	if p.Schema != 1 || p.Kind != "availability-provisional" {
		return nil, fmt.Errorf("invalid provisional availability identity")
	}
	f := &File{p.Metadata, p.Releases, p.Records}
	if e := f.Validate(); e != nil {
		return nil, e
	}
	return f, nil
}

func platforms(s string) ([]string, error) {
	if s == "" {
		return []string{"*"}, nil
	}
	list := strings.Split(s, ",")
	for i, p := range list {
		parts := strings.Split(p, "-")
		if len(parts) != 2 || parts[0] == "" || parts[1] == "" {
			return nil, fmt.Errorf("invalid Go platform %q", p)
		}
		for _, c := range p {
			if !(c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '-') {
				return nil, fmt.Errorf("invalid Go platform %q", p)
			}
		}
		if i > 0 && list[i-1] >= p {
			return nil, fmt.Errorf("platforms not sorted and unique")
		}
	}
	return list, nil
}
func scopeContains(scopes []string, target string) bool {
	for _, s := range scopes {
		if s == "*" || s == target {
			return true
		}
	}
	return false
}
