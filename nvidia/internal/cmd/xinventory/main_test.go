package main

import (
	"fmt"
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
	const xBanner = "//\n// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.\n"

	makeCleanFixture := func(t *testing.T) (string, topologyConfig) {
		t.Helper()
		repo := t.TempDir()
		writeFile(t, filepath.Join(repo, "nvidia", "go.mod"), "module github.com/tmc/lib/nvidia\n\ngo 1.27.0\n\nrequire (\n\tgithub.com/ebitengine/purego v0.11.1\n\tgolang.org/x/sys v0.48.0\n)\n")
		writeFile(t, filepath.Join(repo, "nvidia", "driver", "driver.go"), "package driver\n\nimport _ \"github.com/tmc/lib/nvidia/internal/ffi\"\n")
		writeFile(t, filepath.Join(repo, "nvidia", "internal", "ffi", "ffi.go"), "package ffi\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "cuda", "doc.go"), "// Package cuda manages contexts.\n"+xBanner+"package cuda\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "cmd", "cudaprof", "main.go"), "package main\n\nfunc main() {}\n")
		writeFile(t, filepath.Join(repo, "examples", "go.mod"), "module github.com/tmc/lib/examples\n\ngo 1.27.0\n")
		writeFile(t, filepath.Join(repo, "examples", "nvidia", "demo", "main.go"), "package main\n\nimport _ \"github.com/tmc/lib/nvidia/x/cuda\"\n\nfunc main() {}\n")
		cfg := topologyConfig{
			allowedTopDirs:  allowedTopDirs,
			allowedRequires: allowedDirectRequires,
			commandRequires: commandOnlyRequires,
		}
		return repo, cfg
	}

	t.Run("clean", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		if err := checkTopology(filepath.Join(repo, "nvidia"), cfg); err != nil {
			t.Fatalf("clean fixture failed: %v", err)
		}
	})

	t.Run("versioned_module", func(t *testing.T) {
		repo, _ := makeCleanFixture(t)
		dir := filepath.Join(repo, "nvidia@v0.1.5")
		if err := os.Rename(filepath.Join(repo, "nvidia"), dir); err != nil {
			t.Fatal(err)
		}
		root := filepath.Join(dir, "x")
		if err := run(root, false); err != nil {
			t.Fatal(err)
		}
		if err := run(root, true); err != nil {
			t.Fatal(err)
		}
	})

	t.Run("linked_module", func(t *testing.T) {
		repo, _ := makeCleanFixture(t)
		link := filepath.Join(t.TempDir(), "link")
		if err := os.Symlink(filepath.Join(repo, "nvidia"), link); err != nil {
			t.Skip(err)
		}
		root := filepath.Join(link, "x")
		if err := run(root, false); err != nil {
			t.Fatal(err)
		}
		// Examples are siblings of the module in the checkout.
		writeFile(t, filepath.Join(repo, "examples", "bad.go"), "package bad\nimport _ \"github.com/tmc/lib/nvidia/internal/ffi\"\n")
		if err := run(root, true); err == nil || !strings.Contains(err.Error(), "imports internal package") {
			t.Fatalf("run = %v, want examples internal import error", err)
		}
	})

	t.Run("unauthorized_x_dir", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "x", "rogue", "doc.go"), "// Package rogue.\npackage rogue\n")
		err := checkTopology(filepath.Join(repo, "nvidia"), cfg)
		if err == nil || !strings.Contains(err.Error(), "nvidia/x/rogue") {
			t.Fatalf("checkTopology = %v, want unauthorized dir error", err)
		}
	})

	t.Run("duplicate_basename", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "x", "host", "cuda", "doc.go"), "// Package cuda collides.\n"+xBanner+"package cuda\n")
		err := checkTopology(filepath.Join(repo, "nvidia"), cfg)
		if err == nil || !strings.Contains(err.Error(), `duplicate package basename "cuda"`) {
			t.Fatalf("checkTopology = %v, want duplicate basename error", err)
		}
	})

	t.Run("tier1_generated_root_binding_allowed", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "cublaslt", "funcs.gen.go"), "// Code generated by cublaslt-gen. DO NOT EDIT.\npackage cublaslt\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "cuda", "cublaslt", "doc.go"), "// Package cublaslt wraps cuBLASLt matmul planning.\n"+xBanner+"package cublaslt\n")
		if err := checkTopology(filepath.Join(repo, "nvidia"), cfg); err != nil {
			t.Fatalf("tier1 generated root binding collided with x/cuda/cublaslt: %v", err)
		}
	})

	t.Run("tier1_plus_two_wrappers_rejected", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "cublaslt", "funcs.gen.go"), "// Code generated by cublaslt-gen. DO NOT EDIT.\npackage cublaslt\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "cuda", "cublaslt", "doc.go"), "// Package cublaslt wraps cuBLASLt matmul planning.\n"+xBanner+"package cublaslt\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "nn", "cublaslt", "doc.go"), "// Package cublaslt second wrapper.\n"+xBanner+"package cublaslt\n")
		err := checkTopology(filepath.Join(repo, "nvidia"), cfg)
		if err == nil || !strings.Contains(err.Error(), `duplicate package basename "cublaslt"`) {
			t.Fatalf("checkTopology = %v, want duplicate basename error when two x wrappers share tier1 basename", err)
		}
	})

	t.Run("non_generated_root_pkg_still_collides", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "cublaslt", "cublaslt.go"), "package cublaslt\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "cuda", "cublaslt", "doc.go"), "// Package cublaslt wraps cuBLASLt.\n"+xBanner+"package cublaslt\n")
		err := checkTopology(filepath.Join(repo, "nvidia"), cfg)
		if err == nil || !strings.Contains(err.Error(), `duplicate package basename "cublaslt"`) {
			t.Fatalf("checkTopology = %v, want duplicate basename error for non-generated root package", err)
		}
	})

	t.Run("examples_internal_import", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "examples", "nvidia", "bad", "main.go"), "package main\n\nimport _ \"github.com/tmc/lib/nvidia/internal/ffi\"\n")
		err := checkTopology(filepath.Join(repo, "nvidia"), cfg)
		if err == nil || !strings.Contains(err.Error(), "imports internal package") {
			t.Fatalf("checkTopology = %v, want examples internal import error", err)
		}
	})

	t.Run("dead_internal_package", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "internal", "unused", "unused.go"), "package unused\n")
		err := checkTopology(filepath.Join(repo, "nvidia"), cfg)
		if err == nil || !strings.Contains(err.Error(), "github.com/tmc/lib/nvidia/internal/unused") {
			t.Fatalf("checkTopology = %v, want 0-importer internal error", err)
		}
	})

	t.Run("disallowed_go_mod_require", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "go.mod"), "module github.com/tmc/lib/nvidia\n\ngo 1.27.0\n\nrequire example.com/other v1.0.0\n")
		err := checkTopology(filepath.Join(repo, "nvidia"), cfg)
		if err == nil || !strings.Contains(err.Error(), "example.com/other") {
			t.Fatalf("checkTopology = %v, want dependency outside allowlist", err)
		}
	})

	t.Run("command_dependency", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		dir := filepath.Join(repo, "nvidia")
		writeFile(t, filepath.Join(dir, "go.mod"), "module github.com/tmc/lib/nvidia\n\ngo 1.27.0\n\nrequire rsc.io/script v0.0.2\n")
		writeFile(t, filepath.Join(dir, "x", "cmd", "cudaprof", "main_test.go"), "package main\n\nimport _ \"rsc.io/script\"\n")
		if err := checkTopology(dir, cfg); err != nil {
			t.Fatalf("command import: %v", err)
		}
		for _, name := range []string{"extra.go", "extra_windows_test.go"} {
			file := filepath.Join(dir, "driver", name)
			writeFile(t, file, "package driver\n\nimport _ \"rsc.io/script\"\n")
			if err := checkTopology(dir, cfg); err == nil || !strings.Contains(err.Error(), "rsc.io/script outside x/cmd") {
				t.Errorf("%s: got %v, want command dependency error", name, err)
			}
			if err := os.Remove(file); err != nil {
				t.Fatal(err)
			}
		}
	})

	withIndirect := func(t *testing.T, repo, req string) {
		writeFile(t, filepath.Join(repo, "nvidia", "go.mod"), fmt.Sprintf("module github.com/tmc/lib/nvidia\n\ngo 1.27.0\n\nrequire (\n\tgithub.com/ebitengine/purego v0.11.1\n\tgolang.org/x/sys v0.48.0\n)\n\nrequire %s // indirect\n", req))
	}

	t.Run("imported_require_marked_indirect", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		withIndirect(t, repo, "github.com/expr-lang/expr v1.18.2")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "rules", "rules.go"), "// Package rules evaluates rules.\n"+xBanner+"package rules\n\nimport _ \"github.com/expr-lang/expr/ast\"\n")
		err := checkTopology(filepath.Join(repo, "nvidia"), cfg)
		if err == nil || !strings.Contains(err.Error(), "github.com/expr-lang/expr") {
			t.Fatalf("checkTopology = %v, want an error for the imported require", err)
		}
	})

	t.Run("imported_require_marked_indirect_in_external_test", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		withIndirect(t, repo, "github.com/expr-lang/expr v1.18.2")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "rules", "rules.go"), "// Package rules evaluates rules.\n"+xBanner+"package rules\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "rules", "rules_test.go"), "package rules_test\n\nimport _ \"github.com/expr-lang/expr\"\n")
		err := checkTopology(filepath.Join(repo, "nvidia"), cfg)
		if err == nil || !strings.Contains(err.Error(), "github.com/expr-lang/expr") {
			t.Fatalf("checkTopology = %v, want an error for the require a test imports", err)
		}
	})

	t.Run("indirect_require_not_imported", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		withIndirect(t, repo, "github.com/expr-lang/expr v1.18.2")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "cmd", "tool", "go.mod"), "module github.com/tmc/lib/nvidia/x/cmd/tool\n\ngo 1.27.0\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "cmd", "tool", "main.go"), "package main\n\nimport _ \"github.com/expr-lang/expr\"\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "rules", "testdata", "x.go"), "package x\n\nimport _ \"github.com/expr-lang/expr\"\n")
		if err := checkTopology(filepath.Join(repo, "nvidia"), cfg); err != nil {
			t.Fatalf("checkTopology = %v; an indirect require imported only by another module or testdata is allowed", err)
		}
	})

	// go mod tidy reads files no single build configuration includes, so
	// an import in one makes its module direct.
	for _, tt := range []struct{ name, file, header string }{
		{"mixed_polarity_tags", "rules_native.go", "//go:build native && !cupti_physical\n\n"},
		{"mixed_polarity_tags_reversed", "rules_physical.go", "//go:build cupti_physical && !native\n\n"},
		{"windows_only_file", "rules_windows.go", ""},
		{"not_ignore_tag", "rules_gen.go", "//go:build !ignore && cupti_physical\n\n"},
		{"freebsd_only_test", "rules_freebsd_test.go", ""},
	} {
		t.Run("imported_require_marked_indirect_in_"+tt.name, func(t *testing.T) {
			repo, cfg := makeCleanFixture(t)
			withIndirect(t, repo, "github.com/expr-lang/expr v1.18.2")
			writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "rules", "rules.go"), "// Package rules evaluates rules.\n"+xBanner+"package rules\n")
			writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "rules", tt.file), tt.header+"package rules\n\nimport _ \"github.com/expr-lang/expr\"\n")
			err := checkTopology(filepath.Join(repo, "nvidia"), cfg)
			if err == nil || !strings.Contains(err.Error(), "github.com/expr-lang/expr") {
				t.Fatalf("checkTopology = %v, want an error for the require %s imports", err, tt.file)
			}
		})
	}

	// go list returns no package for a directory whose files every listed
	// configuration excludes, but tidy reads them.
	for _, tt := range []struct{ name, file, header string }{
		{"windows_only_package", "only_windows.go", ""},
		{"mixed_polarity_package", "only.go", "//go:build native && !cupti_physical\n\n"},
	} {
		t.Run("imported_require_marked_indirect_in_"+tt.name, func(t *testing.T) {
			repo, cfg := makeCleanFixture(t)
			withIndirect(t, repo, "github.com/expr-lang/expr v1.18.2")
			writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "only", tt.file), tt.header+"// Package only is built on one system.\n"+xBanner+"package only\n\nimport _ \"github.com/expr-lang/expr\"\n")
			err := checkTopology(filepath.Join(repo, "nvidia"), cfg)
			if err == nil || !strings.Contains(err.Error(), "github.com/expr-lang/expr") {
				t.Fatalf("checkTopology = %v, want an error for the require %s imports", err, tt.file)
			}
		})
	}

	t.Run("malformed_build_line", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "rules", "rules.go"), "// Package rules evaluates rules.\n"+xBanner+"package rules\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "rules", "badtag.go"), "//go:build linux &&\n\npackage rules\n")
		err := checkTopology(filepath.Join(repo, "nvidia"), cfg)
		if err == nil || !strings.Contains(err.Error(), "badtag.go") {
			t.Fatalf("checkTopology = %v, want an error naming badtag.go", err)
		}
	})

	// A required module whose path is a prefix of the main module's is not
	// imported by the main module's own packages.
	t.Run("indirect_require_prefix_of_main_module", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		withIndirect(t, repo, "github.com/tmc/lib v0.1.0")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "rules", "rules.go"), "// Package rules evaluates rules.\n"+xBanner+"package rules\n\nimport _ \"github.com/tmc/lib/nvidia/x/obs/other\"\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "other", "other.go"), "// Package other is imported.\n"+xBanner+"package other\n")
		if err := checkTopology(filepath.Join(repo, "nvidia"), cfg); err != nil {
			t.Fatalf("checkTopology = %v; an import of the main module is not one of github.com/tmc/lib", err)
		}
	})

	// Files go mod tidy ignores do not make a require direct.
	t.Run("indirect_require_imported_by_ignored_files", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		withIndirect(t, repo, "github.com/expr-lang/expr v1.18.2")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "rules", "rules.go"), "// Package rules evaluates rules.\n"+xBanner+"package rules\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "rules", "gen.go"), "//go:build ignore\n\npackage main\n\nimport _ \"github.com/expr-lang/expr\"\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "rules", "_old.go"), "package rules\n\nimport _ \"github.com/expr-lang/expr\"\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "rules", ".hidden.go"), "package rules\n\nimport _ \"github.com/expr-lang/expr\"\n")
		if err := checkTopology(filepath.Join(repo, "nvidia"), cfg); err != nil {
			t.Fatalf("checkTopology = %v; files go mod tidy ignores do not import", err)
		}
	})

	t.Run("unparsable_file", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "rules", "rules.go"), "// Package rules evaluates rules.\n"+xBanner+"package rules\n")
		// go list and go mod tidy read only a file's header, so only a broken
		// header makes the imports unknowable.
		writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "rules", "broken.go"), "package rules\n\nimport \"fmt\n")
		err := checkTopology(filepath.Join(repo, "nvidia"), cfg)
		if err == nil || !strings.Contains(err.Error(), "broken.go:3") {
			t.Fatalf("checkTopology = %v, want an error naming broken.go:3", err)
		}
	})

	t.Run("allowed_spec_cross_domain_graph_pair", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "x", "cuda", "graph", "doc.go"), "// Package graph wraps CUDA graphs.\n"+xBanner+"package graph\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "ir", "graph", "doc.go"), "// Package graph defines the IR graph.\n"+xBanner+"package graph\n")
		if err := checkTopology(filepath.Join(repo, "nvidia"), cfg); err != nil {
			t.Fatalf("expected [cuda/graph, ir/graph] pair to be allowed, got: %v", err)
		}
	})

	t.Run("allowed_spec_cross_domain_parity_pair", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "x", "nn", "parity", "doc.go"), "// Package parity compares tensor and router dumps.\n"+xBanner+"package parity\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "obs", "cudaprof", "parity", "doc.go"), "// Package parity renders parity-mode profile verdicts.\n"+xBanner+"package parity\n")
		if err := checkTopology(filepath.Join(repo, "nvidia"), cfg); err != nil {
			t.Fatalf("expected [nn/parity, obs/cudaprof/parity] pair to be allowed, got: %v", err)
		}
	})

	t.Run("missing_compatibility_exemption", func(t *testing.T) {
		repo, cfg := makeCleanFixture(t)
		writeFile(t, filepath.Join(repo, "nvidia", "x", "host", "missingbanner", "doc.go"), "// Package missingbanner forgets the exemption.\npackage missingbanner\n")
		writeFile(t, filepath.Join(repo, "nvidia", "x", "host", "internal", "priv", "doc.go"), "// Package priv is internal and exempt from the banner.\npackage priv\n")
		err := checkTopology(filepath.Join(repo, "nvidia"), cfg)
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

// Like ./..., the pattern go mod tidy loads, directModules reads no
// package inside a vendor directory, at the module root or below it. A
// package whose own directory is named vendor is not inside one, and
// counts.
func TestDirectModulesVendor(t *testing.T) {
	const expr = "github.com/expr-lang/expr"
	for _, tt := range []struct {
		name, file string
		want       bool
	}{
		{"vendored_at_root", "vendor/github.com/foo/bar/bar.go", false},
		{"vendored_below_root", "ok/vendor/github.com/foo/bar/bar.go", false},
		{"package_named_vendor", "ok/vendor/vendor.go", true},
		{"windows_only_package_named_vendor", "ok/vendor/vendor_windows.go", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			writeFile(t, filepath.Join(dir, "go.mod"), "module example.com/m\n\ngo 1.27.0\n\nrequire "+expr+" v1.18.2 // indirect\n")
			writeFile(t, filepath.Join(dir, "vendor", "modules.txt"), "# "+expr+" v1.18.2\n## explicit; go 1.18\n")
			writeFile(t, filepath.Join(dir, "ok", "ok.go"), "package ok\n")
			writeFile(t, filepath.Join(dir, tt.file), "package bar\n\nimport _ \""+expr+"\"\n")
			direct, err := directModules(dir, []string{expr}, nil)
			if err != nil {
				t.Fatal(err)
			}
			if _, got := direct[expr]; got != tt.want {
				t.Fatalf("directModules = %v, want %s direct %v", direct, expr, tt.want)
			}
		})
	}
}

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// go list honors PWD when it names the working directory. A symlink in
// that name must not move packages across the x/cmd boundary.
func TestDirectModulesSymlink(t *testing.T) {
	const dep = "example.com/cli"
	dir := t.TempDir()
	link := filepath.Join(t.TempDir(), "link")
	if err := os.Symlink(dir, link); err != nil {
		t.Skip(err)
	}
	t.Setenv("PWD", link)
	writeFile(t, filepath.Join(dir, "go.mod"), "module example.com/m\n\ngo 1.27.0\n\nrequire "+dep+" v1.0.0\n")
	writeFile(t, filepath.Join(dir, "x/cmd/tool/main.go"), "package main\nimport _ \""+dep+"\"\n")
	requires := []string{dep}
	commandOnly := map[string]bool{dep: true}
	direct, err := directModules(link, requires, commandOnly)
	if err != nil {
		t.Fatal(err)
	}
	if direct[dep] != dep {
		t.Fatalf("directModules = %v, want %s", direct, dep)
	}
	writeFile(t, filepath.Join(dir, "x/library/library.go"), "package library\nimport _ \""+dep+"\"\n")
	if _, err := directModules(link, requires, commandOnly); err == nil || !strings.Contains(err.Error(), "outside x/cmd") {
		t.Fatalf("library import: got %v, want boundary error", err)
	}
}
