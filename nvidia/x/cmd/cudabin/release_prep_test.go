package main_test

import (
	"archive/zip"
	"bytes"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"

	"golang.org/x/mod/module"
	modzip "golang.org/x/mod/zip"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
)

type localModFile struct {
	slashPath string
	diskPath  string
	info      os.FileInfo
}

func (f localModFile) Path() string                 { return f.slashPath }
func (f localModFile) Lstat() (os.FileInfo, error)  { return f.info, nil }
func (f localModFile) Open() (io.ReadCloser, error) { return os.Open(f.diskPath) }

// TestReleaseReadinessAndProxyConsumer verifies release-prep invariants
// and that a library consumer and cudaprof build from release-shaped module
// archives served by a local file:// GOPROXY. The archives omit the
// generated SASS ISA decoder tables (isa_sm*.gen.go, tracked on the private
// trunk only) and CuTeDSL compiled outputs; the consumer must see
// sass.ErrNoISATables.
func TestReleaseReadinessAndProxyConsumer(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping release archive and proxy consumer test in -short mode")
	}

	repoRoot, err := cmdwork.Path("../../../..")
	if err != nil {
		t.Fatal(err)
	}

	// 1. Repository license check.
	lic, err := os.ReadFile(filepath.Join(repoRoot, "LICENSE"))
	if err != nil {
		t.Fatalf("read root LICENSE: %v", err)
	}
	if !bytes.Contains(lic, []byte("Apache License")) || !bytes.Contains(lic, []byte("Version 2.0")) {
		t.Fatal("root LICENSE does not contain Apache License Version 2.0")
	}

	// 2. Zero relative replace directives and zero v0.0.0 placeholder versions in
	// release-candidate go.mod files.
	for _, relMod := range []string{
		"nvidia/go.mod",
		"nvidia/x/cmd/cudaeval/go.mod",
		"nvidia/x/cmd/cudahotswapmcp/go.mod",
		"nvidia/x/cmd/cudalspmcp/go.mod",
	} {
		data, err := os.ReadFile(filepath.Join(repoRoot, filepath.FromSlash(relMod)))
		if err != nil {
			t.Fatalf("read %s: %v", relMod, err)
		}
		for lineno, rawLine := range strings.Split(string(data), "\n") {
			line, _, _ := strings.Cut(rawLine, "//")
			line = strings.TrimSpace(line)
			if strings.HasPrefix(line, "replace ") || line == "replace (" || strings.Contains(line, "=>") {
				t.Errorf("%s:%d still contains a replace directive: %s", relMod, lineno+1, strings.TrimSpace(rawLine))
			}
			fields := strings.Fields(line)
			for _, f := range fields {
				if f == "v0.0.0" || strings.Contains(f, "00010101000000-000000000000") {
					t.Errorf("%s:%d still contains placeholder version %s", relMod, lineno+1, f)
				}
			}
		}
	}

	// 3. Verify CuTeDSL compiled cubins/sass are absent from the tree.
	nvidiaRoot := filepath.Join(repoRoot, "nvidia")
	secretRE := regexp.MustCompile(`(AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA|OPENSSH|EC) PRIVATE KEY-----|ghp_[A-Za-z0-9]{36}|hf_[A-Za-z0-9]{34})`)
	err = filepath.WalkDir(nvidiaRoot, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if strings.HasPrefix(d.Name(), ".") {
				return filepath.SkipDir
			}
			return nil
		}
		low := strings.ToLower(d.Name())
		if strings.HasPrefix(low, "cutedsl_") && (strings.Contains(low, ".cubin") || strings.HasSuffix(low, ".sass")) {
			rel, _ := filepath.Rel(repoRoot, p)
			t.Errorf("held-back CuTeDSL compiled fixture present in tree: %s", rel)
		}
		if info, iErr := d.Info(); iErr == nil && info.Size() <= 2<<20 && !strings.Contains(low, "redact") {
			if raw, rErr := os.ReadFile(p); rErr == nil && mightContainSecretPrefix(raw) {
				if m := secretRE.Find(raw); m != nil {
					rel, _ := filepath.Rel(repoRoot, p)
					t.Errorf("secret-like token %q found in %s", string(m), rel)
				}
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}

	localGenFiles, _ := filepath.Glob(filepath.Join(nvidiaRoot, "x", "isa", "sass", "isa_sm*.gen.go"))
	if len(localGenFiles) == 0 {
		listCmd := exec.Command("go", "list", "-C", nvidiaRoot, "-f", "{{.GoFiles}}", "./x/isa/sass")
		listCmd.Env = cmdwork.Env(t, os.Environ())
		listOut, err := listCmd.CombinedOutput()
		if err != nil {
			t.Fatalf("go list ./x/isa/sass: %v\n%s", err, listOut)
		}
		if strings.Contains(string(listOut), "isa_sm") {
			t.Fatalf("go list ./x/isa/sass unexpectedly includes isa_sm*.gen.go: %s", strings.TrimSpace(string(listOut)))
		}
	}

	// 4. Assemble release-shaped v0.1.0 module archives (excluding isa_sm*.gen.go and
	// cutedsl_* compiled outputs) in a local file:// GOPROXY and verify a fresh external
	// consumer module builds cleanly with GOWORK=off. When the tables are on
	// disk, as on the private trunk, the zip audit below checks that the
	// archive drops them.
	proxyDir := filepath.Join(t.TempDir(), "proxy")
	modulesToPack := []struct {
		modPath string
		relDir  string
	}{
		{"github.com/tmc/lib/ebpfhost", "ebpfhost"},
		{"github.com/tmc/lib/egraphcore", "egraphcore"},
		{"github.com/tmc/lib/gguf", "gguf"},
		{"github.com/tmc/lib/nvidia", "nvidia"},
	}

	var packWG sync.WaitGroup
	packErrs := make([]error, len(modulesToPack))
	for i, mp := range modulesToPack {
		packWG.Add(1)
		go func(i int, mp struct{ modPath, relDir string }) {
			defer packWG.Done()
			modRoot := filepath.Join(repoRoot, filepath.FromSlash(mp.relDir))
			files, err := collectReleaseModuleFiles(repoRoot, modRoot)
			if err != nil {
				packErrs[i] = fmt.Errorf("collect files for %s: %w", mp.modPath, err)
				return
			}
			vDir := filepath.Join(proxyDir, filepath.FromSlash(mp.modPath), "@v")
			if err := os.MkdirAll(vDir, 0o755); err != nil {
				packErrs[i] = err
				return
			}
			zipPath := filepath.Join(vDir, "v0.1.0.zip")
			zf, err := os.Create(zipPath)
			if err != nil {
				packErrs[i] = err
				return
			}
			ver := module.Version{Path: mp.modPath, Version: "v0.1.0"}
			createErr := modzip.Create(zf, ver, files)
			closeErr := zf.Close()
			if createErr != nil {
				packErrs[i] = fmt.Errorf("modzip.Create(%s): %w", mp.modPath, createErr)
				return
			}
			if closeErr != nil {
				packErrs[i] = closeErr
				return
			}
			modBytes, err := os.ReadFile(filepath.Join(modRoot, "go.mod"))
			if err != nil {
				packErrs[i] = err
				return
			}
			if err := os.WriteFile(filepath.Join(vDir, "v0.1.0.mod"), modBytes, 0o644); err != nil {
				packErrs[i] = err
				return
			}
			if err := os.WriteFile(filepath.Join(vDir, "v0.1.0.info"), []byte(`{"Version":"v0.1.0","Time":"2026-11-17T00:00:00Z"}`), 0o644); err != nil {
				packErrs[i] = err
				return
			}
			if err := os.WriteFile(filepath.Join(vDir, "list"), []byte("v0.1.0\n"), 0o644); err != nil {
				packErrs[i] = err
				return
			}

			// Audit zip entries for held-back files and compiled binaries.
			zr, err := zip.OpenReader(zipPath)
			if err != nil {
				packErrs[i] = err
				return
			}
			defer zr.Close()
			if mp.relDir == "nvidia" {
				prefix := ver.Path + "@" + ver.Version + "/x/cmd/"
				if _, err := fs.Stat(zr, prefix+"cudaprof/main.go"); err != nil {
					packErrs[i] = fmt.Errorf("cudaprof missing from nvidia zip: %w", err)
					return
				}
				for _, name := range []string{"cudaeval", "cudahotswapmcp", "cudalspmcp"} {
					if _, err := fs.Stat(zr, prefix+name); !os.IsNotExist(err) {
						packErrs[i] = fmt.Errorf("nvidia zip: stat %s: %v, want not found", name, err)
						return
					}
				}
			}
			for _, entry := range zr.File {
				base := strings.ToLower(path.Base(entry.Name))
				if strings.HasPrefix(base, "isa_sm") && strings.HasSuffix(base, ".gen.go") {
					packErrs[i] = fmt.Errorf("%s zip contains held-back ISA table %s", mp.modPath, entry.Name)
					return
				}
				if strings.HasPrefix(base, "cutedsl_") && (strings.Contains(base, ".cubin") || strings.HasSuffix(base, ".sass")) {
					packErrs[i] = fmt.Errorf("%s zip contains held-back CuTeDSL output %s", mp.modPath, entry.Name)
					return
				}
			}
		}(i, mp)
	}
	packWG.Wait()
	for _, err := range packErrs {
		if err != nil {
			t.Fatal(err)
		}
	}

	// Determine local module cache download URL so third-party deps (purego, x/sys, etc.)
	// resolve offline alongside proxyDir.
	modCacheOut, err := exec.Command("go", "env", "GOMODCACHE").Output()
	if err != nil {
		t.Fatalf("go env GOMODCACHE: %v", err)
	}
	modCache := strings.TrimSpace(string(modCacheOut))
	proxyURL := "file://" + filepath.ToSlash(proxyDir)
	cacheDownload := filepath.Join(modCache, "cache", "download")
	if st, err := os.Stat(cacheDownload); err == nil && st.IsDir() {
		proxyURL += ",file://" + filepath.ToSlash(cacheDownload)
	}

	consumerDir := filepath.Join(t.TempDir(), "consumer")
	if err := os.MkdirAll(consumerDir, 0o755); err != nil {
		t.Fatal(err)
	}
	consumerGoMod := `module example.com/cubinconsumer

go 1.27.0

require github.com/tmc/lib/nvidia v0.1.0
`
	consumerMain := `package main

import (
	"bytes"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func main() {
	_, _ = elfinspect.Arch(bytes.NewReader(nil))
	if _, err := sass.Decode("sm_121a", [16]byte{}); !errors.Is(err, sass.ErrNoISATables) || !errors.Is(err, cuda.ErrUnsupported) {
		panic(fmt.Sprintf("Decode err = %v, want wrapping sass.ErrNoISATables and cuda.ErrUnsupported", err))
	}
	d, err := sass.ParseString("\t.target sm_121a\n\t.section .text.k,\"ax\",@progbits\nk:\n\t/*0000*/ EXIT ;\n")
	if err != nil || len(d.Functions) != 1 {
		panic(fmt.Sprintf("parse failed: %v", err))
	}
	res := sass.CompareEquiv(d.Functions[0], d.Functions[0])
	fmt.Println(res.Verdict)
}
`
	if err := os.WriteFile(filepath.Join(consumerDir, "go.mod"), []byte(consumerGoMod), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(consumerDir, "main.go"), []byte(consumerMain), 0o644); err != nil {
		t.Fatal(err)
	}

	consumerModCache := filepath.Join(t.TempDir(), "modcache")
	consumerEnv := []string{
		"PATH=" + os.Getenv("PATH"),
		"HOME=" + os.Getenv("HOME"),
		"GOCACHE=" + os.Getenv("GOCACHE"),
		"TMPDIR=" + os.TempDir(),
		"GOENV=off",
		"GOFLAGS=-modcacherw",
		"GOWORK=off",
		"GOPRIVATE=",
		"GONOPROXY=",
		"GONOSUMDB=*",
		"GOPROXY=" + proxyURL,
		"GOSUMDB=off",
		"GOMODCACHE=" + consumerModCache,
		"CGO_ENABLED=0",
	}
	if os.Getenv("GOCACHE") == "" {
		goCacheOut, _ := exec.Command("go", "env", "GOCACHE").Output()
		consumerEnv[2] = "GOCACHE=" + strings.TrimSpace(string(goCacheOut))
	}

	tidyCmd := exec.Command("go", "mod", "tidy")
	tidyCmd.Dir = consumerDir
	tidyCmd.Env = consumerEnv
	if out, err := tidyCmd.CombinedOutput(); err != nil {
		t.Fatalf("external consumer GOWORK=off go mod tidy failed: %v\n%s", err, out)
	}

	// Verify external consumer builds cleanly with plain go build . against the
	// release-shaped module zip and observes sass.ErrNoISATables.
	consumerBin := filepath.Join(consumerDir, "consumer")
	buildCmd := exec.Command("go", "build", "-o", consumerBin, ".")
	buildCmd.Dir = consumerDir
	buildCmd.Env = consumerEnv
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("external consumer GOWORK=off go build . failed: %v\n%s", err, out)
	}
	runOut, err := exec.Command(consumerBin).CombinedOutput()
	if err != nil || strings.TrimSpace(string(runOut)) != "equal" {
		t.Fatalf("external consumer run: err=%v out=%q, want %q", err, string(runOut), "equal")
	}

	// The profiler must install from the same version as the library.
	install := exec.Command("go", "install", "github.com/tmc/lib/nvidia/x/cmd/cudaprof@v0.1.0")
	install.Dir = consumerDir
	install.Env = append(consumerEnv, "GOBIN="+consumerDir)
	if out, err := install.CombinedOutput(); err != nil {
		t.Fatalf("install cudaprof from release archive: %v\n%s", err, out)
	}
}

func mightContainSecretPrefix(raw []byte) bool {
	return bytes.Contains(raw, []byte("AKIA")) ||
		bytes.Contains(raw, []byte("PRIVATE KEY-----")) ||
		bytes.Contains(raw, []byte("ghp_")) ||
		bytes.Contains(raw, []byte("hf_"))
}

func collectReleaseModuleFiles(repoRoot, modRoot string) ([]modzip.File, error) {
	var files []modzip.File
	// Include root LICENSE if module dir has none of its own, matching the go command.
	if _, err := os.Stat(filepath.Join(modRoot, "LICENSE")); os.IsNotExist(err) {
		licPath := filepath.Join(repoRoot, "LICENSE")
		if info, err := os.Lstat(licPath); err == nil {
			files = append(files, localModFile{slashPath: "LICENSE", diskPath: licPath, info: info})
		}
	}
	err := filepath.WalkDir(modRoot, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if p == modRoot {
			return nil
		}
		relToMod, err := filepath.Rel(modRoot, p)
		if err != nil {
			return err
		}
		slashRel := filepath.ToSlash(relToMod)
		if d.IsDir() {
			if strings.HasPrefix(d.Name(), ".") || d.Name() == "__pycache__" || strings.HasSuffix(d.Name(), ".egg-info") {
				return filepath.SkipDir
			}
			if _, gErr := os.Stat(filepath.Join(p, "go.mod")); gErr == nil {
				return filepath.SkipDir
			}
			return nil
		}
		if d.Type()&os.ModeSymlink != 0 {
			return nil
		}
		base := d.Name()
		if strings.HasPrefix(base, ".") || strings.HasSuffix(base, ".pyc") {
			return nil
		}
		// Hold back isa_sm*.gen.go and cutedsl_* compiled outputs from release archives.
		if strings.HasPrefix(base, "isa_sm") && strings.HasSuffix(base, ".gen.go") {
			return nil
		}
		low := strings.ToLower(base)
		if strings.HasPrefix(low, "cutedsl_") && (strings.Contains(low, ".cubin") || strings.HasSuffix(low, ".sass")) {
			return nil
		}
		info, err := d.Info()
		if err != nil {
			return fmt.Errorf("stat %s: %w", p, err)
		}
		files = append(files, localModFile{
			slashPath: slashRel,
			diskPath:  p,
			info:      info,
		})
		return nil
	})
	return files, err
}
