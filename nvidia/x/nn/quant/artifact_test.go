package quant

import (
	"bytes"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

type normArtifactFunc func(string, kernel.Schema, string) (*kernel.Artifact, error)

func (f normArtifactFunc) ToArtifact(entry string, schema kernel.Schema, target string) (*kernel.Artifact, error) {
	return f(entry, schema, target)
}

func TestNormQuantArtifactCompilation(t *testing.T) {
	normQuantHeaderFixture(t)
	for _, wantTarget := range []string{"sm_90", "sm_100a", "sm_121a"} {
		t.Run(wantTarget, func(t *testing.T) {
			var compiledFlags []string
			var result *kernel.Artifact
			a, err := normQuantArtifact(wantTarget, func(src string, opts ...nvrtc.Option) (normQuantModule, error) {
				if src != RMSNormQ8_1Source() {
					t.Fatal("compiler received different source")
				}
				var err error
				compiledFlags, err = nvrtc.CompileFlags(opts...)
				if err != nil {
					t.Fatal(err)
				}
				for _, flag := range []string{"--gpu-architecture=" + wantTarget, "-std=c++17"} {
					if !slices.Contains(compiledFlags, flag) {
						t.Fatalf("missing %s in %v", flag, compiledFlags)
					}
				}
				if slices.Contains(compiledFlags, "--use_fast_math") {
					t.Fatal("unqualified numerical mode")
				}
				return normArtifactFunc(func(entry string, schema kernel.Schema, target string) (*kernel.Artifact, error) {
					if entry != "rms_quant_q8_1" || target != wantTarget || schema.TotalParamBytes != 40 {
						t.Fatalf("wrong kernel contract: %s %s %+v", entry, target, schema)
					}
					wantNames := []string{"in", "weight", "out", "rows", "cols", "eps", "weighted"}
					wantTypes := []string{"ptr", "ptr", "ptr", "u32", "u32", "f32", "u32"}
					if len(schema.Params) != len(wantNames) {
						t.Fatal("wrong parameter count")
					}
					for i, p := range schema.Params {
						if p.Name != wantNames[i] || p.Type != wantTypes[i] || p.IsPointer != (i < 3) {
							t.Fatalf("parameter %d: %+v", i, p)
						}
					}
					// Synthetic ELF tests transport only, not valid device code.
					var err error
					result, err = kernel.NewArtifact(kernel.KindCUBIN, artifactELFFixture(), entry, schema, target,
						kernel.WithResources(kernel.ResourceRequirements{AllocatedRegisters: 24}), kernel.WithToolchain("compiler fixture"))
					if err != nil {
						return nil, err
					}
					return result, nil
				}), nil
			})
			if err != nil {
				t.Fatal(err)
			}
			if a == result || *a == *result || a.Digest() != result.Digest() || len(result.CompilerOptions()) != 0 || a.Kind() != kernel.KindCUBIN || a.Resources().AllocatedRegisters != 24 ||
				a.Toolchain() != "compiler fixture" || !reflect.DeepEqual(a.CompilerOptions(), compiledFlags) || bytes.Equal(a.Bytes(), []byte(RMSNormQ8_1Source())) {
				t.Fatalf("lost compiled artifact metadata: %+v", a)
			}
		})
	}
}

func TestNormQuantArtifactErrors(t *testing.T) {
	normQuantHeaderFixture(t)
	for _, target := range []string{"", "compute_121a", "sm_bad", "sm_121a\x00"} {
		if _, err := normQuantArtifact(target, func(string, ...nvrtc.Option) (normQuantModule, error) {
			t.Fatal("compiled invalid target")
			return nil, nil
		}); err == nil {
			t.Fatalf("accepted %q", target)
		}
	}
	failure := errors.New("compiler failed")
	for _, stage := range []string{"compile", "adapter", "empty"} {
		t.Run(stage, func(t *testing.T) {
			a, err := normQuantArtifact("sm_100a", func(string, ...nvrtc.Option) (normQuantModule, error) {
				if stage == "compile" {
					return nil, failure
				}
				if stage == "empty" {
					return nil, nil
				}
				return normArtifactFunc(func(string, kernel.Schema, string) (*kernel.Artifact, error) {
					return nil, failure
				}), nil
			})
			if a != nil || err == nil || (stage != "empty" && !errors.Is(err, failure)) {
				t.Fatalf("artifact=%v error=%v", a, err)
			}
		})
	}
}

func TestUnfusedNormArtifacts(t *testing.T) {
	normQuantHeaderFixture(t)
	entries := []string{"rms_f32", "quant_q8_1"}
	var calls []string
	a, err := normQuantArtifacts("sm_121a", RMSNormQ8_1UnfusedSource(), entries,
		func(source string, opts ...nvrtc.Option) (normQuantModule, error) {
			if source != RMSNormQ8_1UnfusedSource() {
				t.Fatal("wrong unfused source")
			}
			return normArtifactFunc(func(entry string, schema kernel.Schema, target string) (*kernel.Artifact, error) {
				calls = append(calls, entry)
				if schema.TotalParamBytes != 40 || len(schema.Params) != 7 {
					t.Fatalf("incorrect ABI: %+v", schema)
				}
				return kernel.NewArtifact(kernel.KindCUBIN, artifactELFFixture(), entry, schema, target, kernel.WithResources(kernel.ResourceRequirements{AllocatedRegisters: uint32(len(calls) * 8)}))
			}), nil
		})
	if err != nil || !slices.Equal(calls, entries) || len(a) != 2 {
		t.Fatalf("artifacts=%v calls=%v err=%v", a, calls, err)
	}
	for i := range a {
		if a[i].EntryPoint() != entries[i] || a[i].Resources().AllocatedRegisters != uint32((i+1)*8) || len(a[i].CompilerOptions()) == 0 {
			t.Fatalf("lost entry metadata: %+v", a[i])
		}
	}
}

// The mocked compiler never reads headers. This fixture makes option resolution
// independent of the host's toolkit installation; it is not a CUDA header set.
func normQuantHeaderFixture(t *testing.T) {
	t.Helper()
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "include"), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "include", "cuda.h"), nil, 0600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("CUDA_HOME", dir)
}

func TestNormQuantCompile(t *testing.T) {
	if os.Getenv("CUDAQUANT_COMPILE") != "1" {
		t.Skip("set CUDAQUANT_COMPILE=1 and CUDAQUANT_TARGET for NVRTC compilation")
	}
	a, err := RMSNormQ8_1Artifact(os.Getenv("CUDAQUANT_TARGET"))
	if err != nil {
		t.Fatal(err)
	}
	unfused, err := RMSNormQ8_1UnfusedArtifacts(os.Getenv("CUDAQUANT_TARGET"))
	if err != nil {
		t.Fatal(err)
	}
	for _, a := range []*kernel.Artifact{a, unfused[0], unfused[1]} {
		if a.Kind() != kernel.KindCUBIN {
			t.Fatalf("compiled kind=%v", a.Kind())
		}
		info, err := kernel.ParseCUBIN(a.Bytes())
		if err != nil {
			t.Fatalf("invalid compiled CUBIN: %v", err)
		}
		if !slices.Contains(info.Symbols, a.EntryPoint()) {
			t.Fatalf("compiled entry %q missing from %v", a.EntryPoint(), info.Symbols)
		}
		t.Logf("target=%s entry=%s digest=%s resources=%+v flags=%v", a.Target(), a.EntryPoint(), a.Digest(), a.Resources(), a.CompilerOptions())
	}
}

// artifactELFFixture is a parser-only CUDA ELF header, not executable device code.
func artifactELFFixture() []byte {
	image := make([]byte, 64)
	copy(image, []byte{0x7f, 'E', 'L', 'F', 2, 1, 1, 0x33, 7})
	binary.LittleEndian.PutUint16(image[16:], 2)
	binary.LittleEndian.PutUint16(image[18:], 190)
	binary.LittleEndian.PutUint32(image[20:], 1)
	binary.LittleEndian.PutUint16(image[52:], 64)
	return image
}
