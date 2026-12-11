package main

import (
	"bufio"
	"fmt"
	"go/build/constraint"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"strings"
)

// A tagBuild is one go vet invocation that compiles files the plain vet
// checks never see: those whose //go:build line needs a custom tag.
type tagBuild struct {
	target
	tags []string
	dirs []string // module-relative package directories
}

func (b tagBuild) String() string {
	return fmt.Sprintf("-tags=%s %s/%s", strings.Join(b.tags, ","), b.goos, b.goarch)
}

// tagScan is what scanTags found in one module.
type tagScan struct {
	builds []tagBuild
	files  int      // files that need a custom tag
	missed []string // of those, files no hostgate target can build

	refused       []string   // files marked //hostgate:refuse
	refusedBuilds []tagBuild // builds a refusal file holds under, not run
}

// scanTags reads the //go:build line of every Go file in the module at dir
// and, for each file that builds only with a custom tag, finds the smallest
// set of its tags that selects it on some target. Each such tag set is
// then built on every target, for the packages of the files that need it,
// except where a refusal file's constraint holds: that combination is
// declared unsupported. Files that build without any custom tag are left
// to the plain vet checks. Directories named testdata, vendor, or starting
// with . or _ are skipped, as are nested modules.
func scanTags(dir string, targets []target, known func(string) bool) (tagScan, error) {
	return scanTagsSubdir(dir, dir, targets, known)
}

func scanTagsSubdir(dir, walkDir string, targets []target, known func(string) bool) (tagScan, error) {
	groups := make(map[string]map[string]bool) // tag set -> package dirs
	var refusals []constraint.Expr
	var scan tagScan
	err := filepath.WalkDir(walkDir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			name := d.Name()
			if path != dir && (name == "testdata" || name == "vendor" || strings.HasPrefix(name, ".") || strings.HasPrefix(name, "_")) {
				return filepath.SkipDir
			}
			if path != dir {
				if _, err := os.Stat(filepath.Join(path, "go.mod")); err == nil {
					return filepath.SkipDir
				}
			}
			return nil
		}
		if !strings.HasSuffix(path, ".go") {
			return nil
		}
		expr, refuse, err := readConstraint(path)
		if err != nil || expr == nil {
			return err
		}
		if refuse {
			rel, _ := filepath.Rel(dir, path)
			scan.refused = append(scan.refused, filepath.ToSlash(rel))
			refusals = append(refusals, expr)
			return nil
		}
		var custom []string
		ignored := false
		expr.Eval(func(tag string) bool {
			switch {
			case tag == "ignore":
				ignored = true
			case !known(tag) && !slices.Contains(custom, tag):
				custom = append(custom, tag)
			}
			return false
		})
		if ignored || len(custom) == 0 {
			return nil
		}
		sort.Strings(custom)
		rel, err := filepath.Rel(dir, path)
		if err != nil {
			return err
		}
		tags, _, ok := selectTags(expr, custom, targets)
		if tags == nil && ok {
			return nil // builds without a custom tag
		}
		scan.files++
		if !ok {
			scan.missed = append(scan.missed, filepath.ToSlash(rel))
			return nil
		}
		k := strings.Join(tags, ",")
		if groups[k] == nil {
			groups[k] = make(map[string]bool)
		}
		groups[k]["./"+filepath.ToSlash(filepath.Dir(rel))] = true
		return nil
	})
	if err != nil {
		return tagScan{}, err
	}
	for k, dirs := range groups {
		tags := strings.Split(k, ",")
		var pkgs []string
		for d := range dirs {
			pkgs = append(pkgs, d)
		}
		sort.Strings(pkgs)
		for _, t := range targets {
			b := tagBuild{target: t, tags: tags, dirs: pkgs}
			if slices.ContainsFunc(refusals, func(e constraint.Expr) bool {
				return e.Eval(func(tag string) bool { return t.satisfies(tag) || slices.Contains(tags, tag) })
			}) {
				scan.refusedBuilds = append(scan.refusedBuilds, b)
				continue
			}
			scan.builds = append(scan.builds, b)
		}
	}
	sort.Slice(scan.builds, func(i, j int) bool {
		a, b := scan.builds[i], scan.builds[j]
		if x, y := strings.Join(a.tags, ","), strings.Join(b.tags, ","); x != y {
			return x < y
		}
		return a.goos+a.goarch < b.goos+b.goarch
	})
	return scan, nil
}

// selectTags returns the smallest subset of custom, and the first target,
// under which expr holds. A nil subset with ok true means expr holds with
// no custom tag. Cgo is taken as off, as it is when cross-compiling.
func selectTags(expr constraint.Expr, custom []string, targets []target) (tags []string, tgt target, ok bool) {
	for size := 0; size <= len(custom); size++ {
		for mask := 0; mask < 1<<len(custom); mask++ {
			var set []string
			for i, tag := range custom {
				if mask&(1<<i) != 0 {
					set = append(set, tag)
				}
			}
			if len(set) != size {
				continue
			}
			for _, t := range targets {
				if expr.Eval(func(tag string) bool { return t.satisfies(tag) || slices.Contains(set, tag) }) {
					return set, t, true
				}
			}
		}
	}
	return nil, target{}, false
}

type target struct{ goos, goarch string }

func (t target) satisfies(tag string) bool {
	switch tag {
	case t.goos, t.goarch, "gc":
		return true
	case "unix":
		return t.goos != "windows" && t.goos != "plan9" && t.goos != "js" && t.goos != "wasip1"
	}
	return strings.HasPrefix(tag, "go1.")
}

// readConstraint returns the //go:build expression in the file's header,
// or nil if it has none, and whether the header holds a //hostgate:refuse
// line. That line marks a file that exists only to break the build under
// its tags, such as one refusing a combination of two tags.
func readConstraint(path string) (expr constraint.Expr, refuse bool, err error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, false, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		switch {
		case constraint.IsGoBuild(line):
			if expr, err = constraint.Parse(line); err != nil {
				return nil, false, fmt.Errorf("%s: %w", path, err)
			}
		case line == "//hostgate:refuse":
			refuse = true
		case line == "" || strings.HasPrefix(line, "//"):
		default:
			return expr, refuse, nil // reached the package clause
		}
	}
	return expr, refuse, sc.Err()
}

// knownTags reports which tags the go command sets itself: every GOOS and
// GOARCH it knows, and the toolchain, release and experiment tags.
func knownTags() (func(string) bool, error) {
	out, err := exec.Command("go", "tool", "dist", "list").Output()
	if err != nil {
		return nil, fmt.Errorf("go tool dist list: %w", err)
	}
	known := map[string]bool{"unix": true, "cgo": true, "gc": true, "gccgo": true, "ignore": true}
	for _, line := range strings.Fields(string(out)) {
		goos, goarch, _ := strings.Cut(line, "/")
		known[goos], known[goarch] = true, true
	}
	return func(tag string) bool {
		return known[tag] || strings.HasPrefix(tag, "go1.") || strings.HasPrefix(tag, "goexperiment.")
	}, nil
}

// runVetTags vets, for each custom tag set the module's files need, the
// packages holding those files. The plain vet checks build only untagged
// configurations, so a tagged test that no longer compiles passes them.
func runVetTags(dir string, targets []target) checkResult {
	return runVetTagsSubdir(dir, dir, targets)
}

func runVetTagsSubdir(dir, walkDir string, targets []target) checkResult {
	known, err := knownTags()
	if err != nil {
		return checkResult{Status: "FAIL", Failed: 1, Detail: err.Error()}
	}
	scan, err := scanTagsSubdir(dir, walkDir, targets, known)
	if err != nil {
		return checkResult{Status: "FAIL", Failed: 1, Detail: fmt.Sprintf("scan build tags: %v", err)}
	}
	var res checkResult
	var out strings.Builder
	var failed []string
	empty := 0
	gowork := goWorkForModule(dir)
	for _, b := range scan.builds {
		env := withEnv(os.Environ(), "GOWORK="+gowork, "GOOS="+b.goos, "GOARCH="+b.goarch)
		tags := "-tags=" + strings.Join(b.tags, ",")
		// A package with no file for this target cannot be vetted there.
		list := exec.Command("go", append([]string{"list", "-e", tags, "-f", "{{if or .GoFiles .TestGoFiles .XTestGoFiles}}{{.ImportPath}}{{end}}"}, b.dirs...)...)
		list.Dir, list.Env = dir, env
		o, err := list.Output()
		if err != nil {
			res.Failed++
			failed = append(failed, b.String())
			fmt.Fprintf(&out, "go list %s: %v\n", b, err)
			continue
		}
		pkgs := strings.Fields(string(o))
		if len(pkgs) == 0 {
			empty++
			continue
		}
		vet := exec.Command("go", append([]string{"vet", tags}, pkgs...)...)
		vet.Dir, vet.Env = dir, env
		if o, err := vet.CombinedOutput(); err != nil {
			res.Failed++
			failed = append(failed, b.String())
			fmt.Fprintf(&out, "go vet %s %s:\n%s", b, strings.Join(pkgs, " "), o)
			continue
		}
		res.Passed++
	}
	if scan.files > 0 && res.Passed == 0 && res.Failed == 0 {
		res.Failed = 1
		fmt.Fprintf(&out, "0 of %d tagged file(s) built across %d tag build(s)\n", scan.files, len(scan.builds))
	}
	res.OK = res.Failed == 0
	res.Status = "PASS"
	if !res.OK {
		res.Status = "FAIL"
	}
	res.Detail = fmt.Sprintf("%d tagged files in %d tag builds: %d clean, %d failed, %d with no package for the target", scan.files, len(scan.builds), res.Passed, res.Failed, empty)
	if len(scan.missed) > 0 {
		res.Detail += fmt.Sprintf("; %d files no target builds (not checked): %s", len(scan.missed), strings.Join(scan.missed, ", "))
	}
	if len(scan.refused) > 0 {
		var builds []string
		for _, b := range scan.refusedBuilds {
			builds = append(builds, b.String())
		}
		res.Detail += fmt.Sprintf("; %d refusal files not built: %s", len(scan.refused), strings.Join(scan.refused, ", "))
		if len(builds) > 0 {
			res.Detail += fmt.Sprintf("; %d tag builds refused: %s", len(builds), strings.Join(builds, ", "))
		}
	}
	if len(failed) > 0 {
		res.Detail += " [failed: " + strings.Join(failed, "; ") + "]"
	}
	res.Output = strings.TrimRight(out.String(), "\n")
	return res
}
