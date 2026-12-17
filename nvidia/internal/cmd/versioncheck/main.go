// Versioncheck checks a clean NVIDIA revision against retained API artifacts.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
)

const publishedReference = "1e04c035f320b9680f29d6c8f94a921fc5310c74"
const module = "github.com/tmc/lib/nvidia"

type bundle struct {
	Schema    int               `json:"schema"`
	Ref       string            `json:"ref"`
	Commit    string            `json:"commit"`
	Tree      string            `json:"tree"`
	Profile   string            `json:"profile"`
	GoVersion string            `json:"go_version"`
	ToolSHA   string            `json:"apidiff_sha256"`
	Exports   map[string]string `json:"exports"`
}
type redirectEvidence struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}
type redirectDecision struct {
	SHA256              string             `json:"sha256"`
	Policy              string             `json:"policy"`
	OldWrapperSignature string             `json:"old_wrapper_signature"`
	NewWrapperSignature string             `json:"new_wrapper_signature"`
	OldSymbolSignature  string             `json:"old_symbol_signature"`
	NewSymbolSignature  string             `json:"new_symbol_signature"`
	Evidence            []redirectEvidence `json:"evidence"`
}
type decision struct {
	BaselineCommit        string                      `json:"baseline_commit"`
	CurrentCommit         string                      `json:"current_commit"`
	Profile               string                      `json:"profile"`
	Incompatible          map[string]string           `json:"incompatible"`
	AvailabilityBootstrap bool                        `json:"availability_bootstrap"`
	BindingRedirects      map[string]redirectDecision `json:"binding_redirects,omitempty"`
}
type config struct {
	Root, Baseline, Ref, Exports, Artifacts, Profile, Tool, Decision string
	Retain, FirstRelease                                             bool
}
type change struct {
	Package         string `json:"package"`
	Advisory        bool   `json:"advisory"`
	FullSHA         string `json:"full_sha256"`
	IncompatibleSHA string `json:"incompatible_sha256"`
	CompatibleSHA   string `json:"compatible_sha256"`
	Accepted        bool   `json:"accepted"`
}
type report struct {
	Current          bundle                      `json:"current"`
	Baseline         bundle                      `json:"baseline"`
	FirstRelease     bool                        `json:"first_release"`
	API              []change                    `json:"api"`
	Frozen           []string                    `json:"frozen"`
	Symbols          []string                    `json:"symbols"`
	Availability     string                      `json:"availability"`
	Problems         []string                    `json:"problems"`
	Verdict          string                      `json:"verdict"`
	DecisionSHA      string                      `json:"decision_sha256,omitempty"`
	BindingRedirects map[string]redirectDecision `json:"binding_redirects,omitempty"`
	ProposedTag      string                      `json:"proposed_tag,omitempty"`
	TagCommands      []string                    `json:"tag_commands,omitempty"`
}

func main() {
	var c config
	flag.StringVar(&c.Root, "root", ".", "current nvidia module")
	flag.StringVar(&c.Baseline, "baseline", "", "clean baseline module worktree")
	flag.StringVar(&c.Ref, "baseline-ref", "", "baseline tag (or approved first-release reference)")
	flag.StringVar(&c.Exports, "baseline-exports", "", "retained baseline export bundle directory")
	flag.StringVar(&c.Artifacts, "artifacts", "", "new output directory outside source repository")
	flag.StringVar(&c.Profile, "profile", "", "GOOS-GOARCH of retained artifacts")
	flag.StringVar(&c.Tool, "apidiff", "apidiff", "apidiff executable")
	flag.StringVar(&c.Decision, "decision", "", "hash-pinned reviewed incompatibility decisions")
	flag.BoolVar(&c.Retain, "retain", false, "retain baseline artifacts only; no version verdict")
	flag.BoolVar(&c.FirstRelease, "first-release", false, "explicit published-reference bootstrap, not a prior tag")
	flag.Parse()
	if e := run(c); e != nil {
		fmt.Fprintln(os.Stderr, "versioncheck:", e)
		os.Exit(1)
	}
}
func sum(b []byte) string { h := sha256.Sum256(b); return hex.EncodeToString(h[:]) }
func fileSHA(p string) (string, error) {
	b, e := os.ReadFile(p)
	if e != nil {
		return "", e
	}
	return sum(b), nil
}
func save(p string, v any) error {
	b, e := json.MarshalIndent(v, "", "  ")
	if e != nil {
		return e
	}
	return os.WriteFile(p, append(b, '\n'), 0644)
}
func readJSON(p string, v any) error {
	b, e := os.ReadFile(p)
	if e != nil {
		return e
	}
	d := json.NewDecoder(bytes.NewReader(b))
	d.DisallowUnknownFields()
	if e = d.Decode(v); e != nil {
		return e
	}
	if e = d.Decode(new(any)); e != io.EOF {
		return fmt.Errorf("trailing JSON in %s", p)
	}
	return nil
}

var command = runCommand

func runCommand(dir string, env []string, name string, args ...string) ([]byte, error) {
	cmd := exec.Command(name, args...)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), env...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, e := cmd.Output()
	if e != nil {
		return nil, fmt.Errorf("%s %v: %w: %s", name, args, e, stderr.String())
	}
	return out, nil
}
func git(root string, args ...string) (string, error) {
	b, e := command(root, nil, "git", args...)
	return strings.TrimSpace(string(b)), e
}
func identity(root, ref, profile, tool string, first bool) (bundle, error) {
	var b bundle
	head, e := git(root, "rev-parse", "HEAD")
	if e != nil {
		return b, e
	}
	status, e := git(root, "status", "--porcelain", "--untracked-files=all")
	if e != nil {
		return b, e
	}
	if status != "" {
		return b, fmt.Errorf("source is dirty: %s", root)
	}
	if ref != "" {
		r := ref
		if first {
			if ref != publishedReference {
				return b, fmt.Errorf("unapproved first-release reference")
			}
		} else {
			r = "refs/tags/" + strings.TrimPrefix(ref, "refs/tags/")
		}
		got, e := git(root, "rev-parse", r+"^{commit}")
		if e != nil || got != head {
			return b, fmt.Errorf("baseline ref does not identify clean HEAD")
		}
	}
	tree, e := git(root, "rev-parse", "HEAD:nvidia")
	if e != nil {
		return b, e
	}
	env := []string{"GOWORK=off", "GOTOOLCHAIN=go1.27.0"}
	v, e := command(root, env, "go", "version")
	if e != nil {
		return b, e
	}
	tool, e = exec.LookPath(tool)
	if e != nil {
		return b, e
	}
	h, e := fileSHA(tool)
	if e != nil {
		return b, e
	}
	b = bundle{1, ref, head, tree, profile, strings.TrimSpace(string(v)), h, map[string]string{}}
	return b, nil
}
func env(c config) []string {
	osarch := strings.Split(c.Profile, "-")
	return []string{"GOWORK=off", "GOTOOLCHAIN=go1.27.0", "GOFLAGS=-mod=readonly", "GOOS=" + osarch[0], "GOARCH=" + osarch[1], "GOCACHE=" + filepath.Join(c.Artifacts, "cache"), "TMPDIR=" + filepath.Join(c.Artifacts, "tmp")}
}
func packageList(root string, environment []string) ([]string, error) {
	b, e := command(root, environment, "go", "list", "-json", "./...")
	if e != nil {
		return nil, e
	}
	d := json.NewDecoder(bytes.NewReader(b))
	var out []string
	for {
		var p struct{ ImportPath, Name string }
		if e = d.Decode(&p); e == io.EOF {
			break
		} else if e != nil {
			return nil, e
		}
		if p.Name == "main" || strings.Contains(p.ImportPath, "/internal/") {
			continue
		}
		if p.ImportPath != module && !strings.HasPrefix(p.ImportPath, module+"/") {
			return nil, fmt.Errorf("foreign package %s", p.ImportPath)
		}
		out = append(out, p.ImportPath)
	}
	sort.Strings(out)
	if len(out) == 0 {
		return nil, fmt.Errorf("empty public API inventory")
	}
	return out, nil
}
func exportPath(dir, pkg string) string {
	rel := strings.TrimPrefix(pkg, module)
	if rel == "" {
		rel = "module"
	}
	return filepath.Join(dir, strings.ReplaceAll(strings.TrimPrefix(rel, "/"), "/", "__")+".api")
}
func exports(c config, b *bundle) error {
	pkgs, e := packageList(c.Root, env(c))
	if e != nil {
		return e
	}
	dir := filepath.Join(c.Artifacts, "exports")
	if e = os.Mkdir(dir, 0755); e != nil {
		return e
	}
	for _, p := range pkgs {
		file := exportPath(dir, p)
		log, e := command(c.Root, env(c), c.Tool, "-w", file, p)
		if e != nil {
			return e
		}
		if e = os.WriteFile(file+".log", log, 0644); e != nil {
			return e
		}
		h, e := fileSHA(file)
		if e != nil {
			return e
		}
		b.Exports[p] = h
	}
	return save(filepath.Join(c.Artifacts, "bundle.json"), b)
}
func validateBundle(old, want bundle, dir string) error {
	if old.Schema != 1 || old.Ref != want.Ref || old.Commit != want.Commit || old.Tree != want.Tree || old.Profile != want.Profile || old.GoVersion != want.GoVersion || old.ToolSHA != want.ToolSHA || len(old.Exports) == 0 {
		return fmt.Errorf("retained export identity differs from baseline/tool/profile")
	}
	for pkg, h := range old.Exports {
		if pkg != module && !strings.HasPrefix(pkg, module+"/") {
			return fmt.Errorf("foreign retained package")
		}
		got, e := fileSHA(exportPath(filepath.Join(dir, "exports"), pkg))
		if e != nil || got != h {
			return fmt.Errorf("retained export changed: %s", pkg)
		}
	}
	return nil
}
func isX(p string) bool { return strings.HasPrefix(p, module+"/x/") || p == module+"/x" }
func run(c config) error {
	if c.Ref == "" || c.Artifacts == "" || len(strings.Split(c.Profile, "-")) != 2 {
		return fmt.Errorf("explicit baseline-ref, artifacts and GOOS-GOARCH profile required")
	}
	if !c.Retain && (c.Baseline == "" || c.Exports == "") {
		return fmt.Errorf("baseline worktree and retained exports required")
	}
	root, e := filepath.Abs(c.Root)
	if e != nil {
		return e
	}
	c.Root = root
	repository, e := git(root, "rev-parse", "--show-toplevel")
	if e != nil {
		return e
	}
	dest, e := filepath.Abs(c.Artifacts)
	if e != nil {
		return e
	}
	parent, e := filepath.EvalSymlinks(filepath.Dir(dest))
	if e != nil {
		return e
	}
	dest = filepath.Join(parent, filepath.Base(dest))
	relative, e := filepath.Rel(repository, dest)
	if e != nil || relative == "." || (!strings.HasPrefix(relative, ".."+string(filepath.Separator)) && relative != "..") {
		return fmt.Errorf("artifacts must be outside source repository")
	}
	c.Artifacts = dest
	current, e := identity(root, "", c.Profile, c.Tool, false)
	if e != nil {
		return e
	}
	if c.Retain {
		current, e = identity(root, c.Ref, c.Profile, c.Tool, c.FirstRelease)
		if e != nil {
			return e
		}
	}
	if e = os.Mkdir(c.Artifacts, 0755); e != nil {
		return fmt.Errorf("new artifacts directory required: %w", e)
	}
	for _, p := range []string{"cache", "tmp", "diffs"} {
		if e = os.Mkdir(filepath.Join(c.Artifacts, p), 0755); e != nil {
			return e
		}
	}
	if c.Retain {
		if e = exports(c, &current); e != nil {
			return e
		}
		after, e := identity(root, c.Ref, c.Profile, c.Tool, c.FirstRelease)
		if e != nil {
			return e
		}
		if after.Commit != current.Commit || after.Tree != current.Tree || after.ToolSHA != current.ToolSHA {
			return fmt.Errorf("source/tool changed during retention")
		}
		return save(filepath.Join(c.Artifacts, "retained.json"), map[string]any{"verdict": "artifacts retained only; no version verdict", "identity": current})
	}
	want, e := identity(c.Baseline, c.Ref, c.Profile, c.Tool, c.FirstRelease)
	if e != nil {
		return e
	}
	var old bundle
	if e = readJSON(filepath.Join(c.Exports, "bundle.json"), &old); e != nil {
		return e
	}
	if e = validateBundle(old, want, c.Exports); e != nil {
		return e
	}
	baselinePackages, e := packageList(c.Baseline, env(c))
	if e != nil {
		return e
	}
	if len(baselinePackages) != len(old.Exports) {
		return fmt.Errorf("retained public package inventory incomplete")
	}
	for _, p := range baselinePackages {
		if _, ok := old.Exports[p]; !ok {
			return fmt.Errorf("retained package missing: %s", p)
		}
	}
	var approved decision
	if c.Decision != "" {
		if e = readJSON(c.Decision, &approved); e != nil {
			return e
		}
		if approved.BaselineCommit != old.Commit || approved.CurrentCommit != current.Commit || approved.Profile != c.Profile {
			return fmt.Errorf("decision source/profile pins differ")
		}
	}
	if e = verifyRedirectEvidence(c.Decision, approved.BindingRedirects); e != nil {
		return e
	}
	if e = exports(c, &current); e != nil {
		return e
	}
	r := report{Current: current, Baseline: old, FirstRelease: c.FirstRelease, Verdict: "fail"}
	packages := map[string]bool{}
	for p := range old.Exports {
		packages[p] = true
	}
	for p := range current.Exports {
		packages[p] = true
	}
	var ordered []string
	for p := range packages {
		ordered = append(ordered, p)
	}
	sort.Strings(ordered)
	for _, p := range ordered {
		var full, incompatible []byte
		_, before := old.Exports[p]
		_, after := current.Exports[p]
		if !before {
			full = []byte("Compatible changes:\n- package added\n")
		} else if !after {
			full = []byte("Incompatible changes:\n- package removed\n")
			incompatible = full
		} else {
			full, e = command(root, env(c), c.Tool, exportPath(filepath.Join(c.Exports, "exports"), p), exportPath(filepath.Join(c.Artifacts, "exports"), p))
			if e != nil {
				return e
			}
			incompatible, e = command(root, env(c), c.Tool, "-incompatible", exportPath(filepath.Join(c.Exports, "exports"), p), exportPath(filepath.Join(c.Artifacts, "exports"), p))
			if e != nil {
				return e
			}
		}
		base := exportPath(filepath.Join(c.Artifacts, "diffs"), p)
		if e = os.WriteFile(base+".full.txt", full, 0644); e != nil {
			return e
		}
		if e = os.WriteFile(base+".incompatible.txt", incompatible, 0644); e != nil {
			return e
		}
		accepted := len(bytes.TrimSpace(incompatible)) > 0 && approved.Incompatible[p] == sum(incompatible)
		compatible := compatibleHalf(full)
		if e = os.WriteFile(base+".compatible.txt", compatible, 0644); e != nil {
			return e
		}
		r.API = append(r.API, change{Package: p, Advisory: isX(p), FullSHA: sum(full), IncompatibleSHA: sum(incompatible), CompatibleSHA: sum(compatible), Accepted: accepted})
		if len(bytes.TrimSpace(incompatible)) > 0 && !isX(p) && !accepted {
			r.Problems = append(r.Problems, "unreviewed incompatible API: "+p)
		}
	}
	r.Frozen, r.Symbols, e = compareBindingsWithDecisions(c.Baseline, c.Root, approved.BindingRedirects)
	if e != nil {
		r.Problems = append(r.Problems, e.Error())
	}
	hasBaseline, e := availabilityPresent(c.Baseline)
	if e != nil {
		return e
	}
	args := []string{"run", "./internal/cmd/cudachangelog", "-root", root, "-check"}
	if hasBaseline {
		args = append(args, "-baseline", c.Baseline)
		r.Availability = "current render and baseline narrowing checked"
	} else if c.FirstRelease && approved.AvailabilityBootstrap {
		r.Availability = "current render checked; published reference has no availability metadata, historical narrowing unqualified (explicit bootstrap decision)"
	} else {
		r.Problems = append(r.Problems, "baseline availability absent; explicit first-release bootstrap disposition required")
	}
	// The export target may be a different platform. cudachangelog
	// reads the two trees on this host, so build and run it here.
	host := c
	host.Profile = runtime.GOOS + "-" + runtime.GOARCH
	out, e := command(root, env(host), "go", args...)
	os.WriteFile(filepath.Join(c.Artifacts, "availability.log"), out, 0644)
	if e != nil {
		r.Problems = append(r.Problems, e.Error())
	}
	for pkg, h := range approved.Incompatible {
		found := false
		for _, row := range r.API {
			if row.Package == pkg && row.IncompatibleSHA == h && row.Accepted {
				found = true
			}
		}
		if !found {
			r.Problems = append(r.Problems, "unused or stale incompatible decision: "+pkg)
		}
	}
	for _, dir := range []string{root, c.Baseline} {
		status, e := git(dir, "status", "--porcelain", "--untracked-files=all")
		head, he := git(dir, "rev-parse", "HEAD")
		expected := current.Commit
		if dir == c.Baseline {
			expected = old.Commit
		}
		if e != nil || status != "" || he != nil || head != expected {
			r.Problems = append(r.Problems, "source changed during check: "+dir)
		}
	}
	toolpath, te := exec.LookPath(c.Tool)
	if te != nil {
		r.Problems = append(r.Problems, "apidiff tool disappeared")
	} else if h, he := fileSHA(toolpath); he != nil || h != current.ToolSHA {
		r.Problems = append(r.Problems, "apidiff tool changed during check")
	}
	if len(r.Problems) == 0 {
		r.Verdict = "patch eligible; tag not executed"
		if c.FirstRelease {
			r.Verdict = "first-release API decision satisfied; tag not executed"
		}
	}
	if len(r.Problems) == 0 {
		tag, e := nextTag(c.Ref, c.FirstRelease)
		if e != nil {
			return e
		}
		r.ProposedTag = tag
		r.TagCommands = []string{"git tag -s " + tag + " " + current.Commit, "git push origin " + tag}
	}
	if c.Decision != "" {
		if e = retainDecision(c.Decision, c.Artifacts, approved.BindingRedirects); e != nil {
			return e
		}
		r.DecisionSHA, e = fileSHA(c.Decision)
		if e != nil {
			return e
		}
		r.BindingRedirects = approved.BindingRedirects
	}
	if e = save(filepath.Join(c.Artifacts, "report.json"), r); e != nil {
		return e
	}
	fmt.Println(r.Verdict)
	if len(r.Problems) > 0 {
		return fmt.Errorf("%d version gate failures; see report.json", len(r.Problems))
	}
	return nil
}

func nextTag(ref string, first bool) (string, error) {
	if first {
		return "nvidia/v0.1.0", nil
	}
	ref = strings.TrimPrefix(ref, "refs/tags/")
	if !strings.HasPrefix(ref, "nvidia/v") {
		return "", fmt.Errorf("baseline tag is not an nvidia version")
	}
	s := strings.TrimPrefix(ref, "nvidia/v")
	parts := strings.Split(s, ".")
	if len(parts) != 3 {
		return "", fmt.Errorf("baseline tag is not a stable nvidia version")
	}
	var v [3]int
	for i, p := range parts {
		n, e := strconv.Atoi(p)
		if e != nil || n < 0 {
			return "", fmt.Errorf("invalid baseline tag")
		}
		v[i] = n
	}
	return fmt.Sprintf("nvidia/v%d.%d.%d", v[0], v[1], v[2]+1), nil
}

func compatibleHalf(full []byte) []byte {
	_, tail, ok := bytes.Cut(full, []byte("Compatible changes:\n"))
	if !ok {
		return nil
	}
	return append([]byte("Compatible changes:\n"), tail...)
}

func verifyRedirectEvidence(file string, decisions map[string]redirectDecision) error {
	for key, d := range decisions {
		if d.Policy != "versioning-macro-floor-shim" || d.OldWrapperSignature == "" || d.NewWrapperSignature == "" || d.OldSymbolSignature == "" || d.NewSymbolSignature == "" || len(d.Evidence) == 0 {
			return fmt.Errorf("%s: incomplete macro-floor-shim review evidence", key)
		}
		for _, e := range d.Evidence {
			if e.Path == "" || filepath.IsAbs(e.Path) || filepath.Clean(e.Path) != e.Path || e.Path == ".." || strings.HasPrefix(e.Path, ".."+string(filepath.Separator)) {
				return fmt.Errorf("%s: unsafe redirect evidence path", key)
			}
			h, err := fileSHA(filepath.Join(filepath.Dir(file), e.Path))
			if err != nil || h != e.SHA256 {
				return fmt.Errorf("%s: redirect evidence hash differs", key)
			}
		}
	}
	return nil
}

func retainDecision(file, artifacts string, redirects map[string]redirectDecision) error {
	dir := filepath.Join(artifacts, "review")
	if e := os.Mkdir(dir, 0755); e != nil {
		return e
	}
	data, e := os.ReadFile(file)
	if e != nil {
		return e
	}
	if e = os.WriteFile(filepath.Join(dir, "decision.json"), data, 0644); e != nil {
		return e
	}
	for _, d := range redirects {
		for _, proof := range d.Evidence {
			data, e := os.ReadFile(filepath.Join(filepath.Dir(file), proof.Path))
			if e != nil || sum(data) != proof.SHA256 {
				return fmt.Errorf("redirect evidence changed while retaining")
			}
			target := filepath.Join(dir, proof.Path)
			if e = os.MkdirAll(filepath.Dir(target), 0755); e != nil {
				return e
			}
			if e = os.WriteFile(target, data, 0644); e != nil {
				return e
			}
		}
	}
	return nil
}
