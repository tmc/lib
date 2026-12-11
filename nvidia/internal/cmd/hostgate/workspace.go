package main

import (
	"bufio"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
)

type moduleEntry struct {
	dir       string
	tier      string
	gpuGated  bool
	platforms []string
}

var (
	activeGoWork  = "off"
	moduleGoWorks = map[string]string{}
)

// loadModuleManifest reads scripts/modules.txt if present under root.
func loadModuleManifest(root string) ([]moduleEntry, error) {
	p := filepath.Join(root, "scripts", "modules.txt")
	f, err := os.Open(p)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var rows []moduleEntry
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line, _, _ := strings.Cut(sc.Text(), "#")
		fields := strings.Fields(line)
		if len(fields) < 4 {
			continue
		}
		var plats []string
		for _, pl := range strings.Split(fields[3], ",") {
			if pl = strings.TrimSpace(pl); pl != "" {
				plats = append(plats, pl)
			}
		}
		rows = append(rows, moduleEntry{
			dir:       fields[0],
			tier:      fields[1],
			gpuGated:  fields[2] == "yes",
			platforms: plats,
		})
	}
	return rows, sc.Err()
}

// gatedModulePaths returns the repo-relative module directories that hostgate
// checks. When scripts/modules.txt exists it is the source of truth (filtering
// to nvidia* plus examples when includeExamples is set); otherwise it falls
// back to probing the known module directories on disk.
func gatedModulePaths(root string, includeExamples bool) []string {
	if rows, err := loadModuleManifest(root); err == nil && len(rows) > 0 {
		var mods []string
		for _, r := range rows {
			if r.dir == "nvidia" || strings.HasPrefix(r.dir, "nvidia/") {
				if hasGoMod(filepath.Join(root, filepath.FromSlash(r.dir))) {
					mods = append(mods, r.dir)
				}
			} else if includeExamples && r.dir == "examples" {
				if hasGoMod(filepath.Join(root, filepath.FromSlash(r.dir))) {
					mods = append(mods, r.dir)
				}
			}
		}
		if len(mods) > 0 {
			return mods
		}
	}
	candidates := []string{
		"nvidia",
		"nvidia/x/cmd",
		"nvidia/x/cmd/cudaeval",
		"nvidia/x/cmd/cudahotswapmcp",
		"nvidia/x/cmd/cudalspmcp",
	}
	if includeExamples {
		candidates = append(candidates, "examples")
	}
	var mods []string
	for _, rel := range candidates {
		if hasGoMod(filepath.Join(root, filepath.FromSlash(rel))) {
			mods = append(mods, rel)
		}
	}
	return mods
}

// initRepoWorkspace builds one hermetic go.work per gated module containing
// only that module plus the sibling repo modules it transitively requires.
// When scripts/gowork.sh exists under root, it delegates to that shared helper
// (also used by all.bash); otherwise it uses the equivalent in-process builder.
func initRepoWorkspace(root string, includeExamples bool) (func(), error) {
	if realRoot, err := filepath.EvalSymlinks(root); err == nil {
		root = realRoot
	}
	_ = os.Unsetenv("PWD")
	tmpDir, err := os.MkdirTemp("", "hostgate-work-*")
	if err != nil {
		return nil, err
	}
	mods := gatedModulePaths(root, includeExamples)
	newMap := make(map[string]string, len(mods))
	script := filepath.Join(root, "scripts", "gowork.sh")
	_, scriptErr := os.Stat(script)
	hasScript := scriptErr == nil

	for _, rel := range mods {
		modDir := filepath.Join(root, filepath.FromSlash(rel))
		if !hasGoMod(modDir) {
			continue
		}
		if hasMissingLocalReplace(modDir) {
			fmt.Fprintf(os.Stderr, "hostgate: workspace skipped %s (missing local replace target)\n", rel)
			continue
		}
		outFile := filepath.Join(tmpDir, "go.work."+strings.ReplaceAll(rel, "/", "_"))
		if hasScript {
			cmd := exec.Command("bash", script, "--root", root, "--out", outFile, rel)
			cmd.Stderr = os.Stderr
			if _, err := cmd.Output(); err != nil {
				_ = os.RemoveAll(tmpDir)
				return nil, fmt.Errorf("gowork.sh for %s: %w", rel, err)
			}
		} else {
			used, dropped, err := buildPerModuleGoWork(root, rel, outFile)
			if err != nil {
				_ = os.RemoveAll(tmpDir)
				return nil, fmt.Errorf("build workspace for %s: %w", rel, err)
			}
			fmt.Fprintf(os.Stderr, "hostgate: workspace %s used (%d): %s\n", rel, len(used), strings.Join(used, " "))
			for _, d := range dropped {
				fmt.Fprintf(os.Stderr, "hostgate: workspace %s dropped %s\n", rel, d)
			}
		}
		newMap[canonicalPath(modDir)] = outFile
		if rel == "nvidia" {
			activeGoWork = outFile
		}
	}
	moduleGoWorks = newMap
	return func() {
		_ = os.RemoveAll(tmpDir)
	}, nil
}

func buildPerModuleGoWork(root, targetRel, outFile string) (used, dropped []string, err error) {
	seen := make(map[string]bool)
	queue := []string{targetRel}
	for len(queue) > 0 {
		m := queue[0]
		queue = queue[1:]
		if seen[m] {
			continue
		}
		seen[m] = true
		modDir := filepath.Join(root, filepath.FromSlash(m))
		if !hasGoMod(modDir) {
			dropped = append(dropped, m+" (missing go.mod)")
			continue
		}
		if missing := firstMissingLocalReplace(modDir); missing != "" {
			dropped = append(dropped, fmt.Sprintf("%s (missing replace target %s)", m, missing))
			continue
		}
		used = append(used, m)
		for _, dep := range repoRequires(modDir) {
			if hasGoMod(filepath.Join(root, filepath.FromSlash(dep))) && !seen[dep] {
				queue = append(queue, dep)
			}
		}
	}
	if len(used) == 0 {
		return nil, dropped, fmt.Errorf("no usable modules for %s", targetRel)
	}
	sort.Strings(used)
	var b strings.Builder
	b.WriteString("go 1.27.0\n\nuse (\n")
	for _, rel := range used {
		fmt.Fprintf(&b, "\t%q\n", filepath.Join(root, filepath.FromSlash(rel)))
	}
	b.WriteString(")\n")
	if err := os.WriteFile(outFile, []byte(b.String()), 0o600); err != nil {
		return nil, dropped, err
	}
	return used, dropped, nil
}

func repoRequires(modDir string) []string {
	raw, err := os.ReadFile(filepath.Join(modDir, "go.mod"))
	if err != nil {
		return nil
	}
	const prefix = "github.com/tmc/lib/"
	inReq := false
	seen := make(map[string]bool)
	var deps []string
	for _, line := range strings.Split(string(raw), "\n") {
		code, _, _ := strings.Cut(line, "//")
		fields := strings.Fields(code)
		if len(fields) == 0 {
			continue
		}
		if inReq {
			if fields[0] == ")" {
				inReq = false
				continue
			}
			if strings.HasPrefix(fields[0], prefix) {
				rel := strings.TrimPrefix(fields[0], prefix)
				if !seen[rel] {
					seen[rel] = true
					deps = append(deps, rel)
				}
			}
			continue
		}
		if fields[0] == "require" {
			if len(fields) >= 2 && fields[1] == "(" {
				inReq = true
				continue
			}
			if len(fields) >= 2 && strings.HasPrefix(fields[1], prefix) {
				rel := strings.TrimPrefix(fields[1], prefix)
				if !seen[rel] {
					seen[rel] = true
					deps = append(deps, rel)
				}
			}
		}
	}
	sort.Strings(deps)
	return deps
}

func canonicalPath(p string) string {
	if realP, err := filepath.EvalSymlinks(p); err == nil {
		return realP
	}
	return filepath.Clean(p)
}

func goWorkForModule(dir string) string {
	if hasMissingLocalReplace(dir) {
		return "off"
	}
	if w, ok := moduleGoWorks[canonicalPath(dir)]; ok && w != "" {
		return w
	}
	return activeGoWork
}

func firstMissingLocalReplace(modDir string) string {
	raw, err := os.ReadFile(filepath.Join(modDir, "go.mod"))
	if err != nil {
		return ""
	}
	for _, line := range strings.Split(string(raw), "\n") {
		code, _, _ := strings.Cut(line, "//")
		_, rhs, ok := strings.Cut(code, "=>")
		if !ok {
			continue
		}
		fields := strings.Fields(rhs)
		if len(fields) > 0 && strings.HasPrefix(fields[0], ".") {
			target := strings.Trim(fields[0], "\"`")
			if _, err := os.Stat(filepath.Join(modDir, filepath.FromSlash(target))); err != nil {
				return target
			}
		}
	}
	return ""
}

func hasMissingLocalReplace(modDir string) bool {
	return firstMissingLocalReplace(modDir) != ""
}
