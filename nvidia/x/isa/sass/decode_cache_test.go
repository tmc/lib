package sass

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestLazyBinaryISACacheDecode(t *testing.T) {
	// Verify CUDA_SASS_ISA_DIR=off disables cache loading cleanly.
	t.Setenv("CUDA_SASS_ISA_DIR", "off")
	if !hasAnyNativeISATable() {
		if _, err := Decode("sm_121a", [16]byte{}); !errors.Is(err, ErrNoISATables) {
			t.Fatalf("with CUDA_SASS_ISA_DIR=off, Decode err = %v, want ErrNoISATables", err)
		}
	}

	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	sassgenCache := filepath.Join(home, "go", "src", "github.com", "tmc", "sassgen", "cache", "13.5")
	if _, err := os.Stat(filepath.Join(sassgenCache, "manifest.json")); err != nil {
		t.Skip("local sassgen cache unavailable")
	}

	tmp := t.TempDir()
	cmd := exec.Command("go", "run", "./internal/gensasstables", "-cache", sassgenCache, "-out", tmp, "-targets", "SM120", "-format", "bin")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("gensasstables -format=bin failed: %v\n%s", err, out)
	}
	binPath := filepath.Join(tmp, "isa_sm120.bin")
	if _, err := os.Stat(binPath); err != nil {
		t.Fatalf("missing generated bin table: %v", err)
	}

	t.Setenv("CUDA_SASS_ISA_DIR", tmp)
	cb := mustReadCubinHex(t, "testdata/roundtrip/sm121a-roundtrip.cubin.hex")
	d, err := DecodeCUBIN(cb)
	if err != nil {
		t.Fatalf("DecodeCUBIN with CUDA_SASS_ISA_DIR=%s failed: %v", tmp, err)
	}
	if len(d.Functions) == 0 || len(d.Functions[0].Instructions) == 0 {
		t.Fatalf("DecodeCUBIN returned empty disassembly")
	}

	// Switching back to off must disable cached decode when compiled tables are absent.
	t.Setenv("CUDA_SASS_ISA_DIR", "off")
	if !hasAnyNativeISATable() {
		if _, err := DecodeCUBIN(cb); !errors.Is(err, ErrNoISATables) {
			t.Fatalf("DecodeCUBIN with CUDA_SASS_ISA_DIR=off err = %v, want ErrNoISATables", err)
		}
	}
}
