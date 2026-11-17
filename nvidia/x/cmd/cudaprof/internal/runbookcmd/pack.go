package runbookcmd

import (
	"bytes"
	"debug/elf"
	"debug/macho"
	"fmt"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

type packConfig struct {
	plan       string
	out        string
	module     string
	platforms  []string
	allowDirty bool
	now        time.Time
}

// pack builds a bundle and returns its directory.
func pack(c packConfig) (string, error) {
	var p Plan
	if err := readJSON(c.plan, &p); err != nil {
		return "", fmt.Errorf("read plan: %w", err)
	}
	if err := checkSteps(p.Steps); err != nil {
		return "", fmt.Errorf("plan: %w", err)
	}
	if p.GPUCheck != nil {
		if err := p.GPUCheck.check(true); err != nil {
			return "", fmt.Errorf("plan: gpu check: %w", err)
		}
	}
	if !slices.Contains(p.Binaries, "./cudaprof/internal/runbookcmd/runbook") {
		p.Binaries = append([]string{"./cudaprof/internal/runbookcmd/runbook"}, p.Binaries...)
	}
	slices.Sort(c.platforms)
	c.platforms = slices.Compact(c.platforms)
	commit, dirty, err := gitState(c.module)
	if err != nil {
		return "", err
	}
	if dirty && !c.allowDirty {
		return "", fmt.Errorf("module %s has uncommitted changes; commit them or use -allow-dirty", c.module)
	}
	short := commit[:12]
	if dirty {
		short += "-dirty"
	}
	out, err := filepath.Abs(c.out)
	if err != nil {
		return "", err
	}
	dir := filepath.Join(out, fmt.Sprintf("bundle-%s-%s", short, c.now.UTC().Format("20060102")))
	if _, err := os.Stat(dir); err == nil {
		return "", fmt.Errorf("%s exists", dir)
	}
	for _, d := range []string{"steps", "bin"} {
		if err := os.MkdirAll(filepath.Join(dir, d), 0o755); err != nil {
			return "", err
		}
	}
	info := BundleInfo{
		Name:      p.Name,
		Commit:    commit,
		Dirty:     dirty,
		Created:   c.now.UTC().Format(time.RFC3339),
		Platforms: c.platforms,
		GPUCheck:  p.GPUCheck,
		MinFree:   p.MinFreeBytes,
	}
	for _, plat := range c.platforms {
		goos, goarch, ok := strings.Cut(plat, "/")
		if !ok {
			return "", fmt.Errorf("platform %q: want os/arch", plat)
		}
		for _, pkg := range p.Binaries {
			rel := path.Join("bin", goos+"-"+goarch, path.Base(pkg))
			out := filepath.Join(dir, filepath.FromSlash(rel))
			cmd := exec.Command("go", "build", "-trimpath", "-o", out, pkg)
			cmd.Dir = c.module
			cmd.Env = append(os.Environ(), "CGO_ENABLED=0", "GOOS="+goos, "GOARCH="+goarch)
			if msg, err := cmd.CombinedOutput(); err != nil {
				return "", fmt.Errorf("build %s for %s: %w\n%s", pkg, plat, err, msg)
			}
			b, err := inspectBinary(out)
			if err != nil {
				return "", fmt.Errorf("inspect %s: %w", rel, err)
			}
			b.Path = rel
			if err := b.checkLinkage(); err != nil {
				return "", err
			}
			info.Binaries = append(info.Binaries, b)
		}
	}
	base := filepath.Dir(c.plan)
	for dst, src := range p.Files {
		clean := path.Clean(dst)
		if path.IsAbs(clean) || strings.HasPrefix(clean, "..") || isReserved(clean) {
			return "", fmt.Errorf("file %q: bad bundle path", dst)
		}
		data, err := os.ReadFile(filepath.Join(base, src))
		if err != nil {
			return "", fmt.Errorf("copy file: %w", err)
		}
		out := filepath.Join(dir, filepath.FromSlash(clean))
		if err := os.MkdirAll(filepath.Dir(out), 0o755); err != nil {
			return "", err
		}
		if err := os.WriteFile(out, data, 0o644); err != nil {
			return "", err
		}
	}
	if p.Weights != "" {
		var w WeightsManifest
		if err := readJSON(filepath.Join(base, p.Weights), &w); err != nil {
			return "", fmt.Errorf("read weights manifest: %w", err)
		}
		if err := w.check(); err != nil {
			return "", err
		}
		if err := writeJSON(filepath.Join(dir, "weights.json"), w); err != nil {
			return "", err
		}
		info.Weights = true
	}
	for _, s := range p.Steps {
		info.Steps = append(info.Steps, s.Name)
		if err := writeJSON(filepath.Join(dir, "steps", s.Name+".json"), s); err != nil {
			return "", err
		}
	}
	if err := writeJSON(filepath.Join(dir, "bundle.json"), info); err != nil {
		return "", err
	}
	if err := os.WriteFile(filepath.Join(dir, "run.sh"), []byte(runSh), 0o755); err != nil {
		return "", err
	}
	if err := os.WriteFile(filepath.Join(dir, "README.txt"), readme(&p, &info), 0o644); err != nil {
		return "", err
	}
	if err := writeManifest(dir); err != nil {
		return "", err
	}
	return dir, nil
}

func isReserved(p string) bool {
	switch p {
	case manifestName, "bundle.json", "run.sh", "README.txt", "weights.json":
		return true
	}
	return strings.HasPrefix(p, "steps/") || strings.HasPrefix(p, "bin/")
}

// gitState returns the HEAD commit of the repository holding dir and
// whether dir has changes or untracked files.
func gitState(dir string) (commit string, dirty bool, err error) {
	out, err := exec.Command("git", "-C", dir, "rev-parse", "HEAD").Output()
	if err != nil {
		return "", false, fmt.Errorf("git rev-parse: %w", err)
	}
	commit = strings.TrimSpace(string(out))
	out, err = exec.Command("git", "-C", dir, "status", "--porcelain", "--", ".").Output()
	if err != nil {
		return "", false, fmt.Errorf("git status: %w", err)
	}
	return commit, len(bytes.TrimSpace(out)) > 0, nil
}

// inspectBinary reports the format, architecture and dynamic dependencies
// of an executable.
func inspectBinary(file string) (Binary, error) {
	if f, err := elf.Open(file); err == nil {
		defer f.Close()
		b := Binary{Format: "elf", Arch: f.Machine.String()}
		for _, p := range f.Progs {
			if p.Type == elf.PT_INTERP {
				data := make([]byte, p.Filesz)
				if _, err := p.ReadAt(data, 0); err != nil {
					return b, err
				}
				b.Interp = strings.TrimRight(string(data), "\x00")
			}
		}
		b.Needed, _ = f.DynString(elf.DT_NEEDED)
		return b, nil
	}
	f, err := macho.Open(file)
	if err != nil {
		return Binary{}, fmt.Errorf("neither elf nor mach-o: %w", err)
	}
	defer f.Close()
	b := Binary{Format: "macho", Arch: f.Cpu.String()}
	b.Needed, _ = f.ImportedLibraries()
	return b, nil
}

// systemLibs are the glibc libraries a CGO_ENABLED=0 binary that uses
// purego links against, to dlopen the site's libcuda and NVML.
var systemLibs = []string{"libc.so.6", "libdl.so.2", "libpthread.so.0", "libm.so.6"}

// checkLinkage reports whether a linux binary needs anything but the
// system C library. The supervisor itself must need nothing.
func (b *Binary) checkLinkage() error {
	if b.Format != "elf" {
		if strings.HasPrefix(b.Path, "bin/linux-") {
			return fmt.Errorf("%s: not an elf binary", b.Path)
		}
		return nil
	}
	if path.Base(b.Path) == "runbook" && (b.Interp != "" || len(b.Needed) > 0) {
		return fmt.Errorf("%s: supervisor is dynamically linked (interp %q, needed %q)", b.Path, b.Interp, b.Needed)
	}
	for _, lib := range b.Needed {
		if !slices.Contains(systemLibs, lib) {
			return fmt.Errorf("%s: needs %s, not a system library", b.Path, lib)
		}
	}
	return nil
}

func readme(p *Plan, info *BundleInfo) []byte {
	var b bytes.Buffer
	fmt.Fprintf(&b, "Bundle %s\ncommit %s (dirty %v), built %s\n\n", p.Name, info.Commit, info.Dirty, info.Created)
	if p.Readme != "" {
		fmt.Fprintf(&b, "%s\n\n", strings.TrimSpace(p.Readme))
	}
	fmt.Fprintf(&b, "Run it with:\n\n    sh run.sh --results <dir>\n\n")
	fmt.Fprintf(&b, "<dir> must not exist yet; keep it and this bundle outside any confidential tree.\n")
	fmt.Fprintf(&b, "run.sh checks MANIFEST.sha256 and refuses to start if any file differs.\n")
	fmt.Fprintf(&b, "Supply site-specific values at run time through the environment, never in the bundle:\n")
	fmt.Fprintf(&b, "    RUNBOOK_LAUNCHER   multi-tray launcher template, if a step uses ${RUNBOOK_LAUNCHER}\n")
	if info.Weights {
		fmt.Fprintf(&b, "    RUNBOOK_WEIGHTS    checkpoint directory; preflight hashes it against weights.json\n")
	}
	fmt.Fprintf(&b, "    RUNBOOK_DENY       file of terms (one per line) that must not appear in the results\n")
	fmt.Fprintf(&b, "    RUNBOOK_LABEL      host type written into results/bundle.json, e.g. \"dry-run gb10\"\n\n")
	var total time.Duration
	fmt.Fprintf(&b, "Steps (each killed at its time limit):\n\n")
	for _, s := range p.Steps {
		total += s.timeout()
		var outs []string
		for _, o := range s.Outputs {
			outs = append(outs, o.Path)
		}
		fmt.Fprintf(&b, "    %-24s %8s  gpus %d  writes %s\n", s.Name, s.Timeout, s.GPUs, strings.Join(outs, ", "))
	}
	fmt.Fprintf(&b, "\nAt most %s in total, plus manifest and weights hashing.\n\n", total)
	fmt.Fprintf(&b, "It writes only under <dir>: one directory per step, summary.json and, after\n")
	fmt.Fprintf(&b, "redaction, redaction.json. Redaction replaces hostnames, addresses, UUIDs,\n")
	fmt.Fprintf(&b, "serials, usernames and paths with keyed hashes and fails on any term in\n")
	fmt.Fprintf(&b, "RUNBOOK_DENY. Review redaction.json and the results before copying them out.\n\n")
	fmt.Fprintf(&b, "To stop it, press Ctrl-C (or send SIGTERM): the current step is killed,\n")
	fmt.Fprintf(&b, "later steps are recorded as NOT_RUN, and redaction still runs.\n")
	return b.Bytes()
}

const runSh = `#!/bin/sh
# Generated by runbook pack. Usage: sh run.sh --results <dir>
set -u
if [ "${1:-}" != "--results" ] || [ -z "${2:-}" ]; then
	echo "usage: sh run.sh --results <dir>" >&2
	exit 2
fi
case $2 in
/*) results=$2 ;;
*) results=$(pwd)/$2 ;;
esac
cd "$(dirname "$0")" || exit 1
if command -v sha256sum >/dev/null 2>&1; then
	sha256sum -c --quiet MANIFEST.sha256 || { echo "run.sh: manifest check failed; not starting" >&2; exit 1; }
elif command -v shasum >/dev/null 2>&1; then
	shasum -a 256 -c --quiet MANIFEST.sha256 || { echo "run.sh: manifest check failed; not starting" >&2; exit 1; }
else
	echo "run.sh: no sha256sum or shasum; not starting" >&2
	exit 1
fi
case "$(uname -s)" in
Linux) os=linux ;;
Darwin) os=darwin ;;
*) echo "run.sh: unsupported OS $(uname -s)" >&2; exit 1 ;;
esac
case "$(uname -m)" in
aarch64 | arm64) arch=arm64 ;;
x86_64 | amd64) arch=amd64 ;;
*) echo "run.sh: unsupported machine $(uname -m)" >&2; exit 1 ;;
esac
bin="bin/$os-$arch/runbook"
if [ ! -x "$bin" ]; then
	echo "run.sh: this bundle has no $os-$arch build" >&2
	exit 1
fi
"$bin" run -bundle . -results "$results" -label "${RUNBOOK_LABEL:-}" || exit 1
if [ -n "${RUNBOOK_DENY:-}" ]; then
	exec "$bin" redact -bundle . -results "$results" -deny "$RUNBOOK_DENY"
fi
exec "$bin" redact -bundle . -results "$results"
`
