package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestInventory(t *testing.T) {
	root := t.TempDir()
	for _, name := range []string{"internal", "testdata", "cmd", "empty"} {
		if err := os.Mkdir(filepath.Join(root, name), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "cmd", "main.go"), []byte("// Command demo.\npackage main\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(root, "example")
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "example.go"), []byte("package example\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	source := "// Package example handles left | right\n// across wrapped lines. More details.\npackage example\n"
	if err := os.WriteFile(filepath.Join(dir, "doc.go"), []byte(source), 0o644); err != nil {
		t.Fatal(err)
	}
	subDir := filepath.Join(dir, "subpkg")
	if err := os.Mkdir(subDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(subDir, "subpkg.go"), []byte("// Package subpkg documents nested subtrees.\npackage subpkg\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := run(root, false); err != nil {
		t.Fatal(err)
	}
	if err := run(root, true); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(root, "README.md")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	text := string(data)
	if !strings.Contains(text, "[example](example/) | Package example handles left \\| right across wrapped lines.") || strings.Contains(text, "More details") {
		t.Fatalf("unexpected inventory:\n%s", data)
	}
	if !strings.Contains(text, "[example/subpkg](example/subpkg/) | Package subpkg documents nested subtrees.") {
		t.Fatalf("missing nested subpackage in inventory:\n%s", data)
	}
	if strings.Contains(text, "[cmd]") {
		t.Fatalf("cmd should be excluded from library inventory:\n%s", data)
	}
	if err := os.WriteFile(path, append(data, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := run(root, true); err == nil {
		t.Fatal("check accepted stale output")
	}
	if err := os.Remove(filepath.Join(dir, "doc.go")); err != nil {
		t.Fatal(err)
	}
	if err := run(root, false); err == nil {
		t.Fatal("accepted undocumented package")
	}
}

func TestTopologyChecks(t *testing.T) {
	writeFile := func(t *testing.T, path, content string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	const xBanner = "//\n// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.\n"

	makeCleanFixture := func(t *testing.T) (string, topologyConfig) {
		t.Helper()
		repo := t.TempDir()
		writeFile(t, filepath.Join(repo, "nvidia", "go.mod"), "module github.com/tmc/lib/nvidia\n\ngo 1.27.0\n\nrequire (\n\tgithub.com/ebitengine/purego v0.11.1\n\tgolang.org/x/sys v0.48.0\n)\n")
		writeFile(t, filepath.Join(repo, "nvidia", "driver", "driver.go"), "package driver\n\nimport _ \"github.com/tmc/lib/nvidia/internal/ffi\"\n")
		writeFile(t, filepath.Join(repo, "nvidia", "internal", "ffi", "ffi.go"), "package ffi\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "cuda", "doc.go"), "// Package cuda manages contexts.\n"+xBanner+"package cuda\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "cmd", "go.mod"), "module github.com/tmc/lib/nvidia/x/cmd\n\ngo 1.27.0\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "cmd", "cudaprof", "main.go"), "package main\n\nfunc main() {}\n")
		writeFile(t, filepath.Join(repo, "examples", "go.mod"), "module github.com/tmc/lib/examples\n\ngo 1.27.0\n")
		writeFile(t, filepath.Join(repo, "examples", "nvidia", "demo", "main.go"), "package main\n\nimport _ \"github.com/tmc/lib/nvidia/x/cuda\"\n\nfunc main() {}\n")
		cfg := topologyConfig{
			allowedTopDirs:  allowedTopDirs,
			allowedRequires: allowedDirectRequires,
			bannedRequires:  bannedNvidiaRequires,
		}
		return repo, cfg
	}

	t.Run("clean", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		if err := checkTopology(repo, cfg); err != nil {
			t.Fatalf("clean fixture failed: %v", err)
		}
	})

	t.Run("unauthorized_x_dir", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "x", "rogue", "doc.go"), "// Package rogue.\npackage rogue\n")
		err := checkTopology(repo, cfg)
		if err == nil || !strings.Contains(err.Error(), "nvidia/x/rogue") {
			t.Fatalf("checkTopology = %v, want unauthorized dir error", err)
		}
	})

	t.Run("duplicate_basename", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "x", "host", "cuda", "doc.go"), "// Package cuda collides.\n"+xBanner+"package cuda\n")
		err := checkTopology(repo, cfg)
		if err == nil || !strings.Contains(err.Error(), `duplicate package basename "cuda"`) {
			t.Fatalf("checkTopology = %v, want duplicate basename error", err)
		}
	})

	t.Run("tier1_generated_root_binding_allowed", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "cublaslt", "funcs.gen.go"), "// Code generated by cublaslt-gen. DO NOT EDIT.\npackage cublaslt\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "cuda", "cublaslt", "doc.go"), "// Package cublaslt wraps cuBLASLt matmul planning.\n"+xBanner+"package cublaslt\n")
		if err := checkTopology(repo, cfg); err != nil {
			t.Fatalf("tier1 generated root binding collided with x/cuda/cublaslt: %v", err)
		}
	})

	t.Run("tier1_plus_two_wrappers_rejected", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "cublaslt", "funcs.gen.go"), "// Code generated by cublaslt-gen. DO NOT EDIT.\npackage cublaslt\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "cuda", "cublaslt", "doc.go"), "// Package cublaslt wraps cuBLASLt matmul planning.\n"+xBanner+"package cublaslt\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "nn", "cublaslt", "doc.go"), "// Package cublaslt second wrapper.\n"+xBanner+"package cublaslt\n")
		err := checkTopology(repo, cfg)
		if err == nil || !strings.Contains(err.Error(), `duplicate package basename "cublaslt"`) {
			t.Fatalf("checkTopology = %v, want duplicate basename error when two x wrappers share tier1 basename", err)
		}
	})

	t.Run("non_generated_root_pkg_still_collides", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "cublaslt", "cublaslt.go"), "package cublaslt\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "cuda", "cublaslt", "doc.go"), "// Package cublaslt wraps cuBLASLt.\n"+xBanner+"package cublaslt\n")
		err := checkTopology(repo, cfg)
		if err == nil || !strings.Contains(err.Error(), `duplicate package basename "cublaslt"`) {
			t.Fatalf("checkTopology = %v, want duplicate basename error for non-generated root package", err)
		}
	})

	t.Run("examples_internal_import", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "examples", "nvidia", "bad", "main.go"), "package main\n\nimport _ \"github.com/tmc/lib/nvidia/internal/ffi\"\n")
		err := checkTopology(repo, cfg)
		if err == nil || !strings.Contains(err.Error(), "imports internal package") {
			t.Fatalf("checkTopology = %v, want examples internal import error", err)
		}
	})

	t.Run("dead_internal_package", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "internal", "unused", "unused.go"), "package unused\n")
		err := checkTopology(repo, cfg)
		if err == nil || !strings.Contains(err.Error(), "github.com/tmc/lib/nvidia/internal/unused") {
			t.Fatalf("checkTopology = %v, want 0-importer internal error", err)
		}
	})

	t.Run("disallowed_go_mod_require", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "go.mod"), "module github.com/tmc/lib/nvidia\n\ngo 1.27.0\n\nrequire (\n\tgithub.com/ebitengine/purego v0.11.1\n\trsc.io/script v0.0.2\n)\n")
		err := checkTopology(repo, cfg)
		if err == nil || !strings.Contains(err.Error(), "rsc.io/script") {
			t.Fatalf("checkTopology = %v, want banned dependency error", err)
		}
	})

	t.Run("allowed_spec_cross_domain_graph_pair", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "x", "cuda", "graph", "doc.go"), "// Package graph wraps CUDA graphs.\n"+xBanner+"package graph\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "ir", "graph", "doc.go"), "// Package graph defines the IR graph.\n"+xBanner+"package graph\n")
		if err := checkTopology(repo, cfg); err != nil {
			t.Fatalf("expected [cuda/graph, ir/graph] pair to be allowed, got: %v", err)
		}
	})

	t.Run("missing_compatibility_exemption", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "x", "host", "missingbanner", "doc.go"), "// Package missingbanner forgets the exemption.\npackage missingbanner\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "host", "internal", "priv", "doc.go"), "// Package priv is internal and exempt from the banner.\npackage priv\n")
		err := checkTopology(repo, cfg)
		if err == nil || !strings.Contains(err.Error(), "host/missingbanner") || !strings.Contains(err.Error(), compatibilityExemptionPhrase) {
			t.Fatalf("checkTopology = %v, want missing compatibility exemption error for host/missingbanner", err)
		}
		if strings.Contains(err.Error(), "priv") {
			t.Fatalf("checkTopology flagged internal package: %v", err)
		}
	})
}

func TestSnapshot(t *testing.T) {
	if err := run("../../../x", true); err != nil {
		t.Fatal(err)
	}
}
