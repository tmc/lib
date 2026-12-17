package scoredartifact

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/scoredwire"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

func TestBuildFixedSource(t *testing.T) {
	for _, tt := range []struct {
		name string
		want string
	}{
		{"good", ""},
		{"mutated", "embedded arithmetic source changed"},
		{"symlink", "not a nonempty regular build output"},
		{"bad patch", "verify Route A patch"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("LD_PRELOAD", "/ambient/other.so")
			t.Setenv("NVCC_PREPEND_FLAGS", "-include /ambient/other.cuh")
			t.Setenv("GOWORK", "/ambient/go.work")
			cfg := Config{Go: "/trusted/bin/go", CC: "/trusted/bin/cc", CXX: "/trusted/bin/c++",
				NVCC: "/trusted/cuda/bin/nvcc", NVBit: "/trusted/nvbit", GoCache: "/cache/go", GoModCache: "/cache/mod"}
			var calls []string
			var sealed []string
			var privateDir string
			run := func(_ context.Context, env []string, dir string, step buildCommand) error {
				privateDir = dir
				calls = append(calls, step.name)
				if !slices.Equal(env, buildEnv(cfg, dir)) || slices.ContainsFunc(env, func(v string) bool {
					return strings.HasPrefix(v, "LD_") || strings.HasPrefix(v, "NVCC_") || strings.Contains(v, "/ambient/")
				}) {
					t.Fatalf("unexpected builder environment %q", env)
				}
				info, err := os.Stat(dir)
				if err != nil || info.Mode().Perm() != 0o700 {
					t.Fatalf("build directory lacks private permissions: %v, %v", info, err)
				}
				switch step.name {
				case "fixture":
					src := step.args[len(step.args)-1]
					raw, err := os.ReadFile(src)
					if err != nil || string(raw) != scoredwire.FixtureSource || filepath.Dir(src) != dir {
						t.Fatalf("wrong fixture source %q: %v", src, err)
					}
					if tt.name == "mutated" {
						if err := os.Chmod(src, 0o600); err != nil {
							t.Fatal(err)
						}
						if err := os.WriteFile(src, []byte("mutated"), 0o600); err != nil {
							t.Fatal(err)
						}
					}
					path := filepath.Join(dir, "fixture.cubin")
					if tt.name == "symlink" {
						return os.Symlink(src, path)
					}
					return os.WriteFile(path, []byte("fixture"), 0o600)
				case "Route A patch":
					src := step.args[len(step.args)-1]
					raw, err := os.ReadFile(src)
					if err != nil || string(raw) != sanpatch.BoundsPatchSource || filepath.Dir(src) != dir {
						t.Fatalf("wrong patch source %q: %v", src, err)
					}
					return os.WriteFile(filepath.Join(dir, "route-a.cubin"), []byte("patch"), 0o600)
				case "NVBit":
					if step.program != "/bin/bash" || !slices.Contains(step.args, cfg.NVBit) ||
						!slices.Contains(step.args, cfg.NVCC) || !slices.Contains(step.args, cfg.CXX) {
						t.Fatalf("NVBit command lacks explicit toolchain: %+v", step)
					}
					return os.WriteFile(filepath.Join(dir, "libnvbit_bb_cov.so"), []byte("nvbit"), 0o600)
				case "Go harness":
					work, err := os.ReadFile(filepath.Join(dir, "go.work"))
					if err != nil {
						t.Fatal(err)
					}
					if !strings.Contains(string(work), `use "/trusted/tree/nvidia"`) ||
						strings.Contains(string(work), "replace github.com/tmc/lib/nvidia ") {
						t.Fatalf("unexpected harness workspace:\n%s", work)
					}
				case "C++ harness":
					if step.program != cfg.CXX {
						t.Fatalf("wrong host linker %q", step.program)
					}
					return os.WriteFile(filepath.Join(dir, "calibrate"), []byte("harness"), 0o600)
				}
				return nil
			}
			checkPatch := func(raw []byte) error {
				if tt.name == "bad patch" || string(raw) != "patch" {
					return fmt.Errorf("invalid patch")
				}
				return nil
			}
			sealImage := func(name string, raw []byte) (*os.File, error) {
				sealed = append(sealed, string(raw))
				return os.OpenFile(filepath.Join(t.TempDir(), name), os.O_CREATE|os.O_RDWR, 0o600)
			}
			set, err := build(t.Context(), cfg, "/trusted/tree/nvidia/x/cmd/internal/kernelfuzz/nvbitcov", run, checkPatch, sealImage)
			if _, err := os.Stat(privateDir); !os.IsNotExist(err) {
				t.Errorf("private build directory remains: %v", err)
			}
			if tt.want != "" {
				if set != nil || err == nil || !strings.Contains(err.Error(), tt.want) {
					t.Fatalf("build = %v, %v, want failure containing %q", set, err, tt.want)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			defer set.Close()
			if !slices.Equal(calls, []string{"fixture", "Route A patch", "NVBit", "Go harness", "C++ harness"}) ||
				!slices.Equal(sealed, []string{"harness", "fixture", "patch", "nvbit"}) {
				t.Fatalf("build steps %v, sealed images %v", calls, sealed)
			}
			pins := set.Pins()
			if pins.HarnessSHA256 != digest([]byte("harness")) || pins.FixtureSHA256 != digest([]byte("fixture")) || pins.PatchSHA256 != digest([]byte("patch")) ||
				pins.NVBitSHA256 != digest([]byte("nvbit")) || len(pins.ToolsSHA256) != 64 {
				t.Fatalf("pins do not bind sealed images: %+v", pins)
			}
		})
	}
}

func TestRejectRelativeToolchain(t *testing.T) {
	if _, err := checkConfig(Config{Go: "go"}); err == nil {
		t.Fatal("relative compiler accepted")
	}
}
