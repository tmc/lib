//go:build darwin || linux

package hotswap

import (
	"debug/elf"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/tile/layout"
	"golang.org/x/sys/unix"
)

func TestLoadAOTPack(t *testing.T) {
	for _, tc := range []struct {
		name   string
		mutate func(t *testing.T, dir string)
		want   string
	}{
		{name: "valid"},
		{"bare plan receipt digest", func(t *testing.T, d string) {
			const name = "receipts/example.kernelreceipt.json"
			raw, err := os.ReadFile(filepath.Join(d, name))
			if err != nil {
				t.Fatal(err)
			}
			packTestWrite(t, d, name, []byte(strings.Replace(string(raw), `"plan_sha256":"sha256:`, `"plan_sha256":"`, 1)))
		}, "source receipt disagrees"},
		{"unknown plan schema", func(t *testing.T, d string) {
			p := filepath.Join(d, "plan.json")
			raw, err := os.ReadFile(p)
			if err != nil {
				t.Fatal(err)
			}
			packTestWrite(t, d, "plan.json", []byte(strings.ReplaceAll(string(raw), `"schema_version":2`, `"schema_version":3`)))
		}, "unsupported AOT plan schema"},
		{"source", func(t *testing.T, d string) { packTestWrite(t, d, "tileir/example.tileir", []byte("changed")) }, "source digest"},
		{"binary", func(t *testing.T, d string) { packTestWrite(t, d, "cubin/example.cubin", []byte("changed")) }, "runtime receipt disagrees"},
		{"receipt", func(t *testing.T, d string) {
			name := "receipts/example.kernelreceipt.json"
			raw, err := os.ReadFile(filepath.Join(d, name))
			if err != nil {
				t.Fatal(err)
			}
			packTestWrite(t, d, name, append(raw, '\n'))
		}, "runtime receipt disagrees"},
		{"traversal", func(t *testing.T, d string) {
			p := filepath.Join(d, "plan.json")
			raw, err := os.ReadFile(p)
			if err != nil {
				t.Fatal(err)
			}
			packTestWrite(t, d, "plan.json", []byte(strings.ReplaceAll(string(raw), "receipts/example", "../example")))
		}, "invalid AOT variant"},
		{"cubin missing", func(t *testing.T, d string) {
			if err := os.Remove(filepath.Join(d, "cubin/example.cubin")); err != nil {
				t.Fatal(err)
			}
		}, "open AOT file"},
		{"symlink directory", func(t *testing.T, d string) {
			if err := os.Rename(filepath.Join(d, "cubin"), filepath.Join(d, "redirected")); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink("redirected", filepath.Join(d, "cubin")); err != nil {
				t.Fatal(err)
			}
		}, "open AOT file"},
		{"fifo", func(t *testing.T, d string) {
			p := filepath.Join(d, "cubin/example.cubin")
			if err := os.Remove(p); err != nil {
				t.Fatal(err)
			}
			if err := unix.Mkfifo(p, 0600); err != nil {
				t.Fatal(err)
			}
		}, "regular file"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := packFixture(t)
			if tc.mutate != nil {
				tc.mutate(t, d)
			}
			p, err := LoadAOTPack(d)
			if tc.want != "" {
				if p != nil || err == nil || !strings.Contains(err.Error(), tc.want) {
					t.Fatalf("want refusal containing %q, got %v, %v", tc.want, p, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if len(p.Entries) != 1 || p.Entries[0].Entry != "example" || p.Entries[0].Kind != "tileir" || p.Entries[0].ExactTarget {
				t.Fatalf("wrong pack entries: %+v", p)
			}
		})
	}
}

func TestLoadAOTPackSync(t *testing.T) {
	d := packFixture(t)
	const filename = "ptx/example.ptx"
	contents := []byte(".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry other() { ret; }\n.visible .entry example() { ret; }\n")
	packTestWrite(t, d, filename, contents)
	in := AOTSyncInput{"example", "tileir", filename, receipt.DigestBytes(contents)}
	calls := 0
	check := func(k *ptx.Kernel, launch layout.SyncLaunch) error {
		calls++
		if k.Name != "example" || launch.Block != [3]int{32, 1, 1} || launch.Grid != [3]int{1, 1, 1} {
			t.Fatalf("wrong sync input: %s %+v", k.Name, launch)
		}
		return nil
	}
	if _, err := LoadAOTPackWithSync(d, []AOTSyncInput{in}, check); err != nil || calls != 1 {
		t.Fatalf("valid sync hook calls=%d: %v", calls, err)
	}
	decl := []byte(".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry other() { ret; }\n")
	packTestWrite(t, d, filename, decl)
	if _, err := LoadAOTPackWithSync(d, []AOTSyncInput{in}, check); err == nil || !strings.Contains(err.Error(), "digest mismatch") {
		t.Fatalf("wrong pinned PTX accepted: %v", err)
	}
	in.SHA256 = receipt.DigestBytes(decl)
	if _, err := LoadAOTPackWithSync(d, []AOTSyncInput{in}, check); err == nil || !strings.Contains(err.Error(), "missing AOT sync entry") {
		t.Fatalf("wrong entry PTX accepted: %v", err)
	}
}

func packTestWrite(t *testing.T, dir, name string, data []byte) {
	t.Helper()
	file := filepath.Join(dir, name)
	if err := os.MkdirAll(filepath.Dir(file), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, data, 0600); err != nil {
		t.Fatal(err)
	}
}

func packFixture(t *testing.T) string {
	t.Helper()
	d := t.TempDir()
	source := []byte("extern \"C\" __global__ void example() {}\n")
	cubin := packTestCubin()
	sum := receipt.DigestBytes(source)
	a := packArtifact{"tileir/example.tileir", "tileir", "example", sum, len(source)}
	l := packLaunch{Entry: "example", Grid: &[3]int{1, 1, 1}, Block: &[3]int{32, 1, 1}}
	v := packVariant{Name: "example", Receipt: "receipts/example.kernelreceipt.json", Launch: l, TileIR: a.Path, TileIRSHA: sum}
	marshal := func(v any) []byte {
		t.Helper()
		data, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	p := marshal(map[string]any{"schema_version": 2, "device": map[string]string{"target": "sm_90"}, "variants": []packVariant{v}, "artifacts": []packArtifact{a}})
	sr := marshal(packSourceReceipt{"kernelreceipt/aot-source/v1", "sm_90", receipt.DigestBytes(p), "example", []packArtifact{a}, l, nil})
	kernel := receipt.KernelArtifact{Kernel: l.Entry, SourceHint: "example.tileir", SHA256: receipt.DigestBytes(cubin),
		Launch: receipt.LaunchContract{Grid: receipt.GridRule{Mode: receipt.GridFixed, Dims: [3]uint32{1, 1, 1}}, Block: [3]uint32{32, 1, 1}}}
	r := receipt.Receipt{Format: receipt.FormatVersion, CreatedAt: "2026-11-27T00:00:00Z", Scope: receipt.ScopeIsolatedKernel, Verdict: receipt.Fail,
		Baseline: kernel, Candidate: kernel, Checks: []receipt.Check{{Name: "aot-compile", DefinitionDigest: receipt.DigestBytes(sr),
			Tool: "nvcc", ToolSHA256: receipt.DigestBytes([]byte("nvcc")), Verdict: receipt.Pass}},
		Extensions: receipt.Extensions{NVIDIA: &receipt.NVIDIAExtension{SMTarget: "sm_90", ToolkitVersion: "13.2"}}}
	runtime, err := r.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	for name, data := range map[string][]byte{"plan.json": p, a.Path: source, v.Receipt: sr, "cubin/example.cubin": cubin, "receipts/example.runtime.kernelreceipt.json": runtime} {
		packTestWrite(t, d, name, data)
	}
	return d
}

// packTestCubin is a structural ELF fixture with no executable GPU instructions.
func packTestCubin() []byte {
	b := make([]byte, 512)
	copy(b, "\x7fELF\x02\x01\x01\x33\x07")
	p16 := func(i int, v uint16) { binary.LittleEndian.PutUint16(b[i:], v) }
	p32 := func(i int, v uint32) { binary.LittleEndian.PutUint32(b[i:], v) }
	p64 := func(i int, v uint64) { binary.LittleEndian.PutUint64(b[i:], v) }
	p16(16, uint16(elf.ET_EXEC))
	p16(18, uint16(elf.EM_CUDA))
	p32(20, 1)
	p64(40, 256)
	p32(48, 90)
	p16(52, 64)
	p16(58, 64)
	p16(60, 3)
	p16(62, 1)
	const names = "\x00.shstrtab\x00.text.example\x00"
	copy(b[64:], names)
	p32(320, 1)
	p32(324, uint32(elf.SHT_STRTAB))
	p64(344, 64)
	p64(352, uint64(len(names)))
	p32(384, 11)
	p32(388, uint32(elf.SHT_PROGBITS))
	p64(392, uint64(elf.SHF_EXECINSTR))
	p64(408, 128)
	p64(416, 4)
	return b
}
