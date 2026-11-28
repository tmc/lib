package graph

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// modelirPath is the module the nvidia module must not depend on. Model
// records come from modelir through an adapter in the examples module.
const modelirPath = "github.com/tmc/modelir"

// TestNvidiaDoesNotRequireModelir fails if nvidia/go.mod requires or
// replaces modelir, directly or as an indirect requirement.
func TestNvidiaDoesNotRequireModelir(t *testing.T) {
	gomod := filepath.Join("..", "..", "..", "go.mod")
	data, err := os.ReadFile(gomod)
	if err != nil {
		t.Fatal(err)
	}
	if goModPath(data) != "github.com/tmc/lib/nvidia" {
		t.Fatalf("%s is not the nvidia module's go.mod", gomod)
	}
	if bad := modelirRequirements(t, gomod); len(bad) > 0 {
		t.Errorf("%s depends on %s: %s", gomod, modelirPath, strings.Join(bad, "; "))
	}
}

// TestModelirRequirementsDetects is the planted-defect control for
// [TestNvidiaDoesNotRequireModelir]: each go.mod below depends on modelir
// and must be caught.
func TestModelirRequirementsDetects(t *testing.T) {
	for _, gomod := range []string{
		"module m\n\ngo 1.24\n\nrequire github.com/tmc/modelir v0.3.0\n",
		"module m\n\ngo 1.24\n\nrequire (\n\tgolang.org/x/sys v0.1.0\n\tgithub.com/tmc/modelir v0.3.0 // indirect\n)\n",
		"module m\n\ngo 1.24\n\nreplace github.com/tmc/modelir => ../modelir\n",
	} {
		path := filepath.Join(t.TempDir(), "go.mod")
		if err := os.WriteFile(path, []byte(gomod), 0o666); err != nil {
			t.Fatal(err)
		}
		if bad := modelirRequirements(t, path); len(bad) == 0 {
			t.Errorf("modelirRequirements missed the dependency in:\n%s", gomod)
		}
	}
}

// modelirRequirements returns the require and replace directives of the
// go.mod file at path that name modelir, as go mod edit parses them.
func modelirRequirements(t *testing.T, path string) []string {
	t.Helper()
	cmd := exec.Command("go", "mod", "edit", "-json", path)
	cmd.Env = append(os.Environ(), "GOWORK=off", "GOFLAGS=")
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("go mod edit -json %s: %v", path, err)
	}
	type module struct{ Path, Version string }
	var f struct {
		Require []module
		Replace []struct{ Old, New module }
	}
	if err := json.Unmarshal(out, &f); err != nil {
		t.Fatal(err)
	}
	var bad []string
	for _, r := range f.Require {
		if r.Path == modelirPath {
			bad = append(bad, "require "+r.Path+" "+r.Version)
		}
	}
	for _, r := range f.Replace {
		if r.Old.Path == modelirPath || r.New.Path == modelirPath {
			bad = append(bad, "replace "+r.Old.Path+" => "+r.New.Path)
		}
	}
	return bad
}

// goModPath returns the module path declared in the go.mod file data,
// or "" if it declares none. Comments may precede the module directive.
func goModPath(data []byte) string {
	for _, line := range strings.Split(string(data), "\n") {
		if rest, ok := strings.CutPrefix(strings.TrimSpace(line), "module "); ok {
			if f := strings.Fields(rest); len(f) > 0 {
				return f[0]
			}
		}
	}
	return ""
}
