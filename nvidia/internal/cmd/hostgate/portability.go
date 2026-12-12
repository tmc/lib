package main

import (
	"bufio"
	"bytes"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
)

type portabilityRule struct {
	id         string
	hardBanned bool
	needle     string // fast substring pre-filter; if non-empty and absent, skip regex
	re         *regexp.Regexp
	fileCheck  func(content string) bool // optional whole-file predicate (must return true to flag)
}

var portabilityRules = []portabilityRule{
	// Hard-banned (zero allowlist outside cuda/lock/reference/ and hostgate/).
	// Site-specific private hostnames or paths belong in an untracked local
	// banlist ($HOSTGATE_BANNED_FILE, .git/info/portability-banned.txt, or
	// ~/.config/hostgate/banned.txt), not in the public repository.
	{id: "test-gb10-native", hardBanned: true, needle: "TEST_GB10_NATIVE", re: regexp.MustCompile(`\bTEST_GB10_NATIVE\b`)},

	// Shrinking ratchet rules (governed by portability_allowlist.txt).
	{id: "arch-sm121a", needle: "-arch=sm_121a", re: regexp.MustCompile(`-arch=sm_121a`)},
	{id: "with-arch-12-1", needle: "WithArch(12,", re: regexp.MustCompile(`WithArch\(12,\s*1\)`)},
	{id: "with-physical-sm121a", needle: `WithPhysicalArchTarget("sm_121a")`, re: regexp.MustCompile(`WithPhysicalArchTarget\("sm_121a"\)`)},
	{id: "default-sm121a", needle: `"sm_121a"`, re: regexp.MustCompile(`(?:flag\.String\([^)\n]*"sm_121a"|(?i:default)[^\n]*"sm_121a"|\b(?:arch|target|sm)\s*:?=\s*"sm_121a")`)},
	{id: "default-gb10", needle: `"NVIDIA GB10"`, re: regexp.MustCompile(`"NVIDIA GB10"`)},
	{id: "not-eq-sm121", needle: `"sm_121`, re: regexp.MustCompile(`!=\s*"sm_121`)},
	{id: "cuda-versioned-path", needle: "/usr/local/cuda-1", re: regexp.MustCompile(`/usr/local/cuda-1[23]\.[0-9]`)},
	{
		id:     "bare-sbsa-linux",
		needle: "sbsa-linux",
		re:     regexp.MustCompile(`sbsa-linux`),
		fileCheck: func(content string) bool {
			return !strings.Contains(content, "x86_64-linux")
		},
	},
}

type portabilityHit struct {
	rel  string
	line int
	rule string
	text string
}

func loadPortabilityAllowlist(path string) (map[string]bool, error) {
	allow := make(map[string]bool)
	f, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return allow, nil
		}
		return nil, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line, _, _ := strings.Cut(sc.Text(), "#")
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		// Key: "<relpath> <ruleID>"
		allow[fields[0]+" "+fields[1]] = true
	}
	return allow, sc.Err()
}

func isPortabilityExemptPath(rel string) bool {
	return strings.HasPrefix(rel, "nvidia/x/cuda/lock/reference/") ||
		strings.HasPrefix(rel, "nvidia/internal/cmd/hostgate/")
}

func isTextFileExt(name string) bool {
	switch strings.ToLower(filepath.Ext(name)) {
	case ".go", ".sh", ".bash", ".md", ".txt", ".c", ".h", ".cu", ".cuh", ".ptx", ".yml", ".yaml", ".json", ".py", ".mk":
		return true
	}
	base := filepath.Base(name)
	return base == "Makefile" || base == "Dockerfile"
}

func resolveGitCommonDir(root string) string {
	gitPath := filepath.Join(root, ".git")
	info, err := os.Stat(gitPath)
	if err != nil {
		return ""
	}
	if info.IsDir() {
		return gitPath
	}
	// Linked git worktrees store "gitdir: <path>" in .git and optionally
	// a "commondir" file inside that gitdir pointing to the shared .git dir.
	raw, err := os.ReadFile(gitPath)
	if err != nil {
		return ""
	}
	line, _, _ := strings.Cut(string(raw), "\n")
	rest, ok := strings.CutPrefix(strings.TrimSpace(line), "gitdir:")
	if !ok {
		return ""
	}
	gitDir := strings.TrimSpace(rest)
	if gitDir == "" {
		return ""
	}
	if !filepath.IsAbs(gitDir) {
		gitDir = filepath.Join(root, gitDir)
	}
	if commonRaw, err := os.ReadFile(filepath.Join(gitDir, "commondir")); err == nil {
		common := strings.TrimSpace(string(commonRaw))
		if common != "" {
			if !filepath.IsAbs(common) {
				common = filepath.Join(gitDir, common)
			}
			return filepath.Clean(common)
		}
	}
	return filepath.Clean(gitDir)
}

func loadLocalBannedRules(root string) ([]portabilityRule, error) {
	var paths []string
	if envPath, ok := os.LookupEnv("HOSTGATE_BANNED_FILE"); ok {
		if envPath != "" {
			paths = append(paths, envPath)
		}
	} else {
		if commonDir := resolveGitCommonDir(root); commonDir != "" {
			paths = append(paths, filepath.Join(commonDir, "info", "portability-banned.txt"))
		}
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			paths = append(paths, filepath.Join(home, ".config", "hostgate", "banned.txt"))
		}
	}
	var rules []portabilityRule
	for _, path := range paths {
		f, err := os.Open(path)
		if err != nil {
			if os.IsNotExist(err) {
				continue
			}
			return nil, err
		}
		sc := bufio.NewScanner(f)
		lineNo := 0
		for sc.Scan() {
			lineNo++
			line := strings.TrimSpace(sc.Text())
			if line == "" || strings.HasPrefix(line, "#") {
				continue
			}
			id, pattern, ok := strings.Cut(line, " ")
			if !ok {
				id, pattern, ok = strings.Cut(line, "\t")
			}
			pattern = strings.TrimSpace(pattern)
			if !ok || id == "" || pattern == "" {
				f.Close()
				return nil, fmt.Errorf("%s:%d: want '<id> <regex>'", path, lineNo)
			}
			re, err := regexp.Compile(pattern)
			if err != nil {
				f.Close()
				return nil, fmt.Errorf("%s:%d: compile %q: %w", path, lineNo, pattern, err)
			}
			rules = append(rules, portabilityRule{
				id:         id,
				hardBanned: true,
				re:         re,
			})
		}
		if err := sc.Err(); err != nil {
			f.Close()
			return nil, err
		}
		f.Close()
	}
	return rules, nil
}

func hardBannedRuleSet(rules []portabilityRule) map[string]bool {
	m := make(map[string]bool)
	for _, r := range rules {
		if r.hardBanned {
			m[r.id] = true
		}
	}
	return m
}

func scanPortability(root string, allow map[string]bool, extraRules ...portabilityRule) (scanned int, allowlisted int, violations []portabilityHit, err error) {
	rules := make([]portabilityRule, 0, len(portabilityRules)+len(extraRules))
	rules = append(rules, portabilityRules...)
	rules = append(rules, extraRules...)
	scannedRoots := make(map[string]bool, 2)
	var files []string
	for _, sub := range []string{"nvidia", "examples"} {
		dir := filepath.Join(root, sub)
		if info, statErr := os.Stat(dir); statErr != nil || !info.IsDir() {
			continue
		}
		walkErr := filepath.WalkDir(dir, func(path string, d fs.DirEntry, wErr error) error {
			if wErr != nil {
				return wErr
			}
			if d.IsDir() {
				name := d.Name()
				if name == "testdata" || name == ".git" || name == "vendor" {
					return filepath.SkipDir
				}
				return nil
			}
			if !isTextFileExt(d.Name()) {
				return nil
			}
			files = append(files, path)
			return nil
		})
		if walkErr != nil {
			return 0, 0, nil, walkErr
		}
		scannedRoots[sub] = true
	}

	workers := min(max(runtime.NumCPU()*2, 4), 16)
	ch := make(chan string, 256)
	var (
		mu       sync.Mutex
		firstErr error
		scannedN atomic.Int64
		allowN   atomic.Int64
		matched  = make(map[string]bool)
		wg       sync.WaitGroup
	)
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			localMatched := make(map[string]bool)
			for path := range ch {
				rel, rErr := filepath.Rel(root, path)
				if rErr != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = rErr
					}
					mu.Unlock()
					continue
				}
				rel = filepath.ToSlash(rel)
				if isPortabilityExemptPath(rel) {
					continue
				}
				raw, readErr := os.ReadFile(path)
				if readErr != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = readErr
					}
					mu.Unlock()
					continue
				}
				if bytes.IndexByte(raw, 0) >= 0 {
					continue
				}
				scannedN.Add(1)
				content := string(raw)
				var lines []string
				var localHits []portabilityHit
				for _, rule := range rules {
					if rule.needle != "" && !strings.Contains(content, rule.needle) {
						continue
					}
					if rule.fileCheck != nil && !rule.fileCheck(content) {
						continue
					}
					if !rule.re.MatchString(content) {
						continue
					}
					key := rel + " " + rule.id
					if !rule.hardBanned && allow[key] {
						allowN.Add(1)
						localMatched[key] = true
						continue
					}
					if lines == nil {
						lines = strings.Split(content, "\n")
					}
					for i, l := range lines {
						if rule.re.MatchString(l) {
							localHits = append(localHits, portabilityHit{
								rel:  rel,
								line: i + 1,
								rule: rule.id,
								text: strings.TrimSpace(l),
							})
							break
						}
					}
				}
				if len(localHits) > 0 {
					mu.Lock()
					violations = append(violations, localHits...)
					mu.Unlock()
				}
			}
			if len(localMatched) > 0 {
				mu.Lock()
				for k := range localMatched {
					matched[k] = true
				}
				mu.Unlock()
			}
		}()
	}
	for _, f := range files {
		ch <- f
	}
	close(ch)
	wg.Wait()
	if firstErr != nil {
		return int(scannedN.Load()), int(allowN.Load()), nil, firstErr
	}
	hardBanned := hardBannedRuleSet(rules)
	for key := range allow {
		rel, ruleID, ok := strings.Cut(key, " ")
		if !ok {
			continue
		}
		if hardBanned[ruleID] {
			violations = append(violations, portabilityHit{
				rel:  rel,
				rule: "hard-banned-allowlist",
				text: fmt.Sprintf("hard-banned rule %s cannot be allowlisted", ruleID),
			})
			continue
		}
		top, _, _ := strings.Cut(rel, "/")
		if scannedRoots[top] && !matched[key] {
			violations = append(violations, portabilityHit{
				rel:  rel,
				rule: "stale-allowlist",
				text: fmt.Sprintf("stale allowlist entry for rule %s", ruleID),
			})
		}
	}
	sort.Slice(violations, func(i, j int) bool {
		if violations[i].rel != violations[j].rel {
			return violations[i].rel < violations[j].rel
		}
		if violations[i].line != violations[j].line {
			return violations[i].line < violations[j].line
		}
		if violations[i].rule != violations[j].rule {
			return violations[i].rule < violations[j].rule
		}
		return violations[i].text < violations[j].text
	})
	return int(scannedN.Load()), int(allowN.Load()), violations, nil
}

func runPortability(root string) checkResult {
	allowPath := filepath.Join(root, "nvidia", "internal", "cmd", "hostgate", "portability_allowlist.txt")
	allow, err := loadPortabilityAllowlist(allowPath)
	if err != nil {
		return checkResult{
			OK:     false,
			Status: "FAIL",
			Failed: 1,
			Detail: fmt.Sprintf("load portability allowlist: %v", err),
		}
	}
	extraRules, err := loadLocalBannedRules(root)
	if err != nil {
		return checkResult{
			OK:     false,
			Status: "FAIL",
			Failed: 1,
			Detail: fmt.Sprintf("load local banned rules: %v", err),
		}
	}
	scanned, allowlisted, violations, err := scanPortability(root, allow, extraRules...)
	if err != nil {
		return checkResult{
			OK:     false,
			Status: "FAIL",
			Failed: 1,
			Detail: fmt.Sprintf("scan portability: %v", err),
		}
	}
	if scanned == 0 {
		return checkResult{
			OK:     false,
			Status: "FAIL",
			Failed: 1,
			Detail: "portability scanned 0 files",
		}
	}
	if len(violations) > 0 {
		var out strings.Builder
		for _, v := range violations {
			if v.line > 0 {
				fmt.Fprintf(&out, "%s:%d [%s] %s\n", v.rel, v.line, v.rule, v.text)
			} else {
				fmt.Fprintf(&out, "%s [%s] %s\n", v.rel, v.rule, v.text)
			}
		}
		return checkResult{
			OK:     false,
			Status: "FAIL",
			Failed: len(violations),
			Detail: fmt.Sprintf("%d portability violation(s) across %d files (%d allowlisted)", len(violations), scanned, allowlisted),
			Output: strings.TrimRight(out.String(), "\n"),
		}
	}
	return checkResult{
		OK:     true,
		Status: "PASS",
		Passed: 1,
		Detail: fmt.Sprintf("%d files scanned, 0 violations (%d allowlisted)", scanned, allowlisted),
	}
}
