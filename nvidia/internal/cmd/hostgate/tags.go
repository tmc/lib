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
	goos, goarch string
	tags         []string
	dirs         []string // module-relative package directories
}

// tagScan is what scanTags found in one module.
type tagScan struct {
	builds []tagBuild
	files  int      // files that need a custom tag
	missed []string // of those, files no hostgate target can build

	refused []string // files marked //hostgate:refuse
}

// scanTags reads the //go:build line of every Go file in the module at dir
// and, for each file that builds only with a custom tag, finds the smallest
// set of its tags and the first target that select it. Files that build
// without any custom tag are left to the plain vet checks. Directories
// named testdata, vendor, or starting with . or _ are skipped, as are
// nested modules.
func scanTags(dir string, targets []target, known func(string) bool) (tagScan, error) {
	type key struct{ goos, goarch, tags string }
	groups := make(map[key]map[string]bool)
	var scan tagScan
	err := filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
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
		tags, tgt, ok := selectTags(expr, custom, targets)
		if tags == nil && ok {
			return nil // builds without a custom tag
		}
		scan.files++
		if !ok {
			scan.missed = append(scan.missed, filepath.ToSlash(rel))
			return nil
		}
		k := key{tgt.goos, tgt.goarch, strings.Join(tags, ",")}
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
		b := tagBuild{goos: k.goos, goarch: k.goarch, tags: strings.Split(k.tags, ",")}
		for d := range dirs {
			b.dirs = append(b.dirs, d)
		}
		sort.Strings(b.dirs)
		scan.builds = append(scan.builds, b)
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
	known, err := knownTags()
	if err != nil {
		return checkResult{Status: "FAIL", Failed: 1, Detail: err.Error()}
	}
	scan, err := scanTags(dir, targets, known)
	if err != nil {
		return checkResult{Status: "FAIL", Failed: 1, Detail: fmt.Sprintf("scan build tags: %v", err)}
	}
	var res checkResult
	var out strings.Builder
	var failed []string
	for _, b := range scan.builds {
		name := fmt.Sprintf("-tags=%s %s/%s", strings.Join(b.tags, ","), b.goos, b.goarch)
		cmd := exec.Command("go", append([]string{"vet", "-tags=" + strings.Join(b.tags, ",")}, b.dirs...)...)
		cmd.Dir = dir
		cmd.Env = withEnv(os.Environ(), "GOWORK=off", "GOOS="+b.goos, "GOARCH="+b.goarch)
		if o, err := cmd.CombinedOutput(); err != nil {
			res.Failed++
			failed = append(failed, name)
			fmt.Fprintf(&out, "go vet %s %s:\n%s", name, strings.Join(b.dirs, " "), o)
			continue
		}
		res.Passed++
	}
	res.OK = res.Failed == 0
	res.Status = "PASS"
	if !res.OK {
		res.Status = "FAIL"
	}
	res.Detail = fmt.Sprintf("%d tagged files in %d tag builds: %d clean, %d failed", scan.files, len(scan.builds), res.Passed, res.Failed)
	if len(scan.missed) > 0 {
		res.Detail += fmt.Sprintf("; %d files no target builds (not checked): %s", len(scan.missed), strings.Join(scan.missed, ", "))
	}
	if len(scan.refused) > 0 {
		res.Detail += fmt.Sprintf("; %d refusal files not built: %s", len(scan.refused), strings.Join(scan.refused, ", "))
	}
	if len(failed) > 0 {
		res.Detail += " [failed: " + strings.Join(failed, "; ") + "]"
	}
	res.Output = strings.TrimRight(out.String(), "\n")
	return res
}
