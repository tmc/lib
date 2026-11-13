// Cudachangelog renders the NVIDIA release availability view.
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudaapi"
)

func main() {
	root := flag.String("root", ".", "nvidia module directory")
	output := flag.String("output", "CUDA-API.md", "output relative to root")
	check := flag.Bool("check", false, "check without rewriting output")
	baseline := flag.String("baseline", "", "earlier module directory for compatibility checks")
	flag.Parse()
	if err := run(*root, *output, *check, *baseline); err != nil {
		fmt.Fprintln(os.Stderr, "cudachangelog:", err)
		os.Exit(1)
	}
}
func load(root string) (map[string]*cudaapi.File, error) {
	data, e := os.ReadFile(filepath.Join(root, "upstream.json"))
	if e != nil {
		return nil, e
	}
	var manifest struct {
		Packages map[string]json.RawMessage `json:"packages"`
	}
	if e = json.Unmarshal(data, &manifest); e != nil {
		return nil, e
	}
	if len(manifest.Packages) == 0 {
		return nil, fmt.Errorf("empty package coverage")
	}
	notes, e := loadCoverageNotes(root)
	if e != nil {
		return nil, e
	}
	out := map[string]*cudaapi.File{}
	names := make([]string, 0, len(manifest.Packages))
	for name := range manifest.Packages {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		if filepath.Base(name) != name || name == "." || name == ".." {
			return nil, fmt.Errorf("invalid package %q", name)
		}
		path := filepath.Join(root, name, "api.gen.txt")
		data, e := os.ReadFile(path)
		if e != nil {
			return nil, fmt.Errorf("%s: %w", name, e)
		}
		var f *cudaapi.File
		if !bytes.HasPrefix(bytes.TrimSpace(data), []byte("# api-gen:")) {
			if _, declared := notes[name]; !declared || !deferredHistory[name] {
				return nil, fmt.Errorf("%s: raw typed API requires an approved deferred history Note", name)
			}
			f, e = readDeferredAPI(name, data)
		} else {
			f, e = cudaapi.Read(bytes.NewReader(data))
		}
		if e != nil {
			return nil, fmt.Errorf("%s: %w", name, e)
		}
		if f.Metadata.Package != name {
			return nil, fmt.Errorf("%s: package metadata mismatch", name)
		}
		out[name] = f
	}
	return out, nil
}
func run(root, output string, check bool, baseline string) error {
	files, e := load(root)
	if e != nil {
		return e
	}
	if baseline != "" {
		old, e := load(baseline)
		if e != nil {
			return fmt.Errorf("baseline: %w", e)
		}
		for name, a := range old {
			b, ok := files[name]
			if !ok {
				return fmt.Errorf("package removed: %s", name)
			}
			if e := cudaapi.CheckNarrowing(a, b); e != nil {
				return e
			}
		}
	}
	notes, e := loadCoverageNotes(root)
	if e != nil {
		return e
	}
	data := append(render(files), renderCoverageNotes(notes)...)
	path := output
	if !filepath.IsAbs(path) {
		path = filepath.Join(root, path)
	}
	if check {
		if e := checkCoverage(root, files, notes); e != nil {
			return e
		}
		old, e := os.ReadFile(path)
		if e != nil {
			return e
		}
		if !bytes.Equal(old, data) {
			return fmt.Errorf("%s is stale; run cudachangelog", path)
		}
		return nil
	}
	return os.WriteFile(path, data, 0644)
}

type section struct {
	scheme, product, release string
	order                    int
	packages                 map[string]*cudaapi.File
}

func render(files map[string]*cudaapi.File) []byte {
	var b strings.Builder
	b.WriteString("# NVIDIA API availability\n\nGenerated from per-package api.gen.txt. Header availability is not runtime or device qualification. Generated Go helpers (`c=go:`) have no NVIDIA introduction date.\n\n")
	groups := map[string]*section{}
	for name, f := range files {
		for i, r := range f.Releases {
			key := f.Metadata.Scheme + "\x00" + f.Metadata.Product + "\x00" + r.Release
			if groups[key] == nil {
				groups[key] = &section{scheme: f.Metadata.Scheme, product: f.Metadata.Product, release: r.Release, order: i, packages: map[string]*cudaapi.File{}}
			}
			groups[key].packages[name] = f
		}
	}
	var sections []*section
	for _, s := range groups {
		sections = append(sections, s)
	}
	sort.Slice(sections, func(i, j int) bool {
		a, c := sections[i], sections[j]
		if a.scheme != c.scheme {
			rank := func(s string) int {
				if s == "cuda" {
					return 0
				}
				if s == "component" {
					return 1
				}
				return 2
			}
			return rank(a.scheme) < rank(c.scheme)
		}
		if a.product != c.product {
			return a.product < c.product
		}
		if a.scheme == "revision" {
			return a.order < c.order
		}
		n, _ := cudaapi.CompareVersion(a.release, c.release)
		return n < 0
	})
	for _, s := range sections {
		fmt.Fprintf(&b, "## %s %s\n\n", s.product, s.release)
		var names []string
		for name := range s.packages {
			names = append(names, name)
		}
		sort.Strings(names)
		for _, name := range names {
			f := s.packages[name]
			fmt.Fprintf(&b, "### %s\n\n", name)
			if c, e := f.CompareRelease(s.release, f.Metadata.Floor); e == nil && c < 0 {
				fmt.Fprintf(&b, "Historical header sample below the supported floor %s; this does not lower loader admission.\n\n", f.Metadata.Floor)
			}
			if name == "driver" || name == "nvml" {
				branch := "unknown"
				for _, r := range f.Releases {
					if r.Release == s.release && r.DriverBranch != "" {
						branch = r.DriverBranch
					}
				}
				fmt.Fprintf(&b, "CUDA %s (driver %s).\n\n", s.release, branch)
			}
			for _, r := range f.Releases {
				if r.Release == s.release {
					if r.SourceStatus == "unpublished_pinned_project_version" || r.SourceStatus == "unreleased" {
						b.WriteString("Unpublished source observation, not an official NVIDIA release.\n\n")
					}
					if r.SourceStatus == "unversioned_revision" {
						b.WriteString("Unversioned Git source observation; the revision is not a component semver release.\n\n")
					}
					fmt.Fprintf(&b, "Component version: `%s`. Source profile: `%s`; ", r.ComponentVersion, r.Profile)
					if r.Source != nil {
						fmt.Fprintf(&b, "Git source `%s` at `%s`", r.Source.Repository, r.Source.Revision)
						if r.Source.Tag != "" {
							fmt.Fprintf(&b, " (tag `%s`)", r.Source.Tag)
						}
						b.WriteString(".\n\n")
					} else {
						fmt.Fprintf(&b, "archive SHA256 `%s`.\n\n", r.ArchiveSHA256)
					}
				}
			}
			if s.release == f.Metadata.Floor {
				fmt.Fprintf(&b, "Baseline: %d API records. Coverage: %s", len(f.Records), f.Metadata.Coverage)
				if f.Metadata.Reason != "" {
					fmt.Fprintf(&b, " (%s)", f.Metadata.Reason)
				}
				b.WriteString(".\n\n")
				if f.Metadata.Coverage == "incomplete" && (name == "cupti" || name == "sanitizer" || name == "nvjitlink") {
					b.WriteString("Note: The recorded floor/history inputs support the binding plan. Full CUDA-release chronology is unqualified; unknown introduction dates are not inferred from these samples.\n\n")
				}
			}
			n := 0
			for _, kind := range []struct{ key, title string }{{"since", "Added"}, {"deprecated", "Deprecated"}, {"announced", "Announced"}, {"removed", "Removed from NVIDIA headers"}, {"dropped-docs", "Dropped from documentation"}} {
				var rows []cudaapi.Record
				for _, r := range presentationRecords(f.Records) {
					v := r.Fields[kind.key]
					if kind.key == "since" {
						if c, e := f.CompareRelease(r.Fields["payload_since"], v); e == nil && c > 0 {
							v = r.Fields["payload_since"]
						}
					}
					matches := v == s.release
					if kind.key == "deprecated" && s.release == f.Metadata.Floor && v != "" && v != "unknown" {
						c, e := f.CompareRelease(v, f.Metadata.Floor)
						matches = matches || (e == nil && c < 0)
					}
					if matches {
						rows = append(rows, r)
					}
				}
				sort.Slice(rows, func(i, j int) bool {
					if rows[i].Declaration != rows[j].Declaration {
						return rows[i].Declaration < rows[j].Declaration
					}
					return rows[i].Fields["platform"] < rows[j].Fields["platform"]
				})
				for _, r := range rows {
					label := kind.title
					if kind.key == "since" && r.Fields["payload_since"] != "" {
						label = "Buffer wrapper available"
					}
					if kind.key == "deprecated" && r.Fields["deprecated"] != s.release {
						label += " (since " + f.Metadata.Product + " " + r.Fields["deprecated"] + ")"
					}
					if kind.key == "since" && r.Fields["variant"] != "" {
						label = "New variant"
					}
					fmt.Fprintf(&b, "- %s: `%s`", label, r.Declaration)
					if p := r.Fields["platform"]; p != "" {
						fmt.Fprintf(&b, " [Go targets: %s]", p)
					}
					if c := r.Fields["c"]; c != "" {
						fmt.Fprintf(&b, " (`%s`)", c)
					}
					if p := r.Fields["payload_record"]; p != "" {
						fmt.Fprintf(&b, "; physical entry introduced in %s %s; buffer `%s` introduced in %s %s", f.Metadata.Product, r.Fields["since"], p, f.Metadata.Product, r.Fields["payload_since"])
					}
					if h := r.Fields["has"]; h != "" {
						fmt.Fprintf(&b, "; check `%s`", h)
					}
					if u := r.Fields["use"]; u != "" {
						fmt.Fprintf(&b, "; use `%s`", u)
					}
					b.WriteString(".\n")
					n++
				}
			}
			var gaps []string
			for _, r := range presentationRecords(f.Records) {
				for _, part := range strings.Split(r.Fields["unavailable"], ",") {
					start, end, ok := strings.Cut(part, "..")
					if !ok {
						continue
					}
					if start == s.release && r.Fields["removed"] != start {
						gaps = append(gaps, fmt.Sprintf("- Unavailable from this release: `%s`.", r.Declaration+platformNote(r)))
					}
					if end == s.release {
						gaps = append(gaps, fmt.Sprintf("- Reintroduced: `%s`.", r.Declaration+platformNote(r)))
					}
				}
			}
			sort.Strings(gaps)
			for _, gap := range gaps {
				b.WriteString(gap + "\n")
				n++
			}
			if n == 0 && s.release != f.Metadata.Floor {
				b.WriteString("No recorded API changes.\n")
			}
			b.WriteString("\n")
		}
	}
	var unknown []string
	for name, f := range files {
		if len(f.Releases) == 0 || f.Metadata.Coverage != "complete" {
			unknown = append(unknown, fmt.Sprintf("- %s: %s — %s", name, f.Metadata.Coverage, f.Metadata.Reason))
		}
		for _, r := range presentationRecords(f.Records) {
			for _, k := range []string{"since", "deprecated", "announced", "removed", "dropped-docs"} {
				if r.Fields[k] == "unknown" {
					unknown = append(unknown, fmt.Sprintf("- %s: %s date unknown for `%s`.", name, k, r.Declaration))
				}
			}
		}
	}
	if len(unknown) > 0 {
		sort.Strings(unknown)
		b.WriteString("## Undated or incomplete history\n\n")
		for _, s := range unknown {
			b.WriteString(s + "\n")
		}
	}
	return []byte(b.String())
}

func platformNote(r cudaapi.Record) string {
	if p := r.Fields["platform"]; p != "" {
		return " [Go targets: " + p + "]"
	}
	return ""
}

// presentationRecords combines the value and type observations of a constant
// when their availability facts agree. The canonical inventory keeps both.
func presentationRecords(records []cudaapi.Record) []cudaapi.Record {
	var out []cudaapi.Record
	seen := make(map[string]bool)
	for _, record := range records {
		if prefix, rest, ok := strings.Cut(record.Declaration, ", const "); ok {
			name, _, _ := strings.Cut(rest, " ")
			record.Declaration = prefix + ", const " + name
		}
		fields, _ := json.Marshal(record.Fields)
		key := record.Declaration + "\x00" + string(fields)
		if !seen[key] {
			seen[key] = true
			out = append(out, record)
		}
	}
	return out
}
