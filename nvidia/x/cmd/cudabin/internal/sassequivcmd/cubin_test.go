package sassequivcmd

import (
	"bytes"
	"debug/elf"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
	"github.com/tmc/lib/nvidia/x/cuda"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestRunNativeCubinToolkitFree(t *testing.T) {
	origPath := os.Getenv("PATH")
	dir := t.TempDir()
	fakeBin := filepath.Join(dir, "bin")
	if err := os.MkdirAll(fakeBin, 0o755); err != nil {
		t.Fatal(err)
	}
	sentinelLog := filepath.Join(dir, "nvdisasm-called")
	fakeNVDisasm := "#!/bin/sh\necho called > \"" + sentinelLog + "\"\nexit 99\n"
	if err := os.WriteFile(filepath.Join(fakeBin, "nvdisasm"), []byte(fakeNVDisasm), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", fakeBin)
	t.Setenv("CUDA_HOME", dir)
	t.Setenv("CUDA_PATH", dir)

	rtHexPath := filepath.Join("..", "..", "..", "..", "isa", "sass", "testdata", "roundtrip", "sm121a-roundtrip.cubin.hex")
	rtSassPath := filepath.Join("..", "..", "..", "..", "isa", "sass", "testdata", "roundtrip", "sm121a-roundtrip.sass")
	hexBytes, err := os.ReadFile(rtHexPath)
	if err != nil {
		t.Fatal(err)
	}
	rawCubin, err := hex.DecodeString(strings.Join(strings.Fields(string(hexBytes)), ""))
	if err != nil {
		t.Fatal(err)
	}
	rawCubinPath := filepath.Join(dir, "sm121a-roundtrip.cubin")
	if err := os.WriteFile(rawCubinPath, rawCubin, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := sass.DecodeCUBIN(rawCubin); errors.Is(err, sass.ErrNoISATables) {
		if cmdwork.ISATablesTracked(t) {
			t.Fatalf("ISA tables are tracked in this checkout but not linked: %v", err)
		}
		// Without ISA tables (a release archive), copy sidecar .sass beside raw
		// .cubin to verify sidecar-backed CUBIN equivalence still works toolkit-free.
		sassCopy, sErr := os.ReadFile(rtSassPath)
		if sErr != nil {
			t.Fatal(sErr)
		}
		if sErr := os.WriteFile(filepath.Join(dir, "sm121a-roundtrip.sass"), sassCopy, 0o644); sErr != nil {
			t.Fatal(sErr)
		}
	}

	// Native SM121a .cubin.hex and raw .cubin compare Equal against .sass
	// without invoking nvdisasm.
	if code := Run([]string{rtHexPath, rtSassPath}); code != 0 {
		t.Fatalf("Run(.cubin.hex, .sass) = %d, want 0", code)
	}
	if code := Run([]string{"-json", rawCubinPath, rtSassPath}); code != 0 {
		t.Fatalf("Run(-json, .cubin, .sass) = %d, want 0", code)
	}
	upperCubinPath := filepath.Join(dir, "UPPER.CUBIN")
	if err := os.WriteFile(upperCubinPath, rawCubin, 0o644); err != nil {
		t.Fatal(err)
	}
	sassCopyForUpper, err := os.ReadFile(rtSassPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "UPPER.sass"), sassCopyForUpper, 0o644); err != nil {
		t.Fatal(err)
	}
	if code := Run([]string{upperCubinPath, rtSassPath}); code != 0 {
		t.Fatalf("Run(UPPER.CUBIN, .sass) = %d, want 0", code)
	}
	if _, err := os.Stat(sentinelLog); err == nil {
		t.Fatal("nvdisasm sentinel was invoked for native sm_121a CUBIN")
	}

	// Mutating astride scale in intmix returns 3 (Unknown), while mutating FADD
	// to FMUL in addk returns 1 (Different).
	sassBytes, err := os.ReadFile(rtSassPath)
	if err != nil {
		t.Fatal(err)
	}
	unkSass := strings.Replace(string(sassBytes), "IMAD.WIDE.U32 R2, R7, 0x4, R2", "IMAD.WIDE.U32 R2, R7, 0x8, R2", 1)
	if unkSass == string(sassBytes) {
		t.Fatal("expected IMAD.WIDE.U32 instruction in sm121a-roundtrip.sass")
	}
	unkSassPath := filepath.Join(dir, "unknown.sass")
	if err := os.WriteFile(unkSassPath, []byte(unkSass), 0o644); err != nil {
		t.Fatal(err)
	}
	if code := Run([]string{rawCubinPath, unkSassPath}); code != 3 {
		t.Fatalf("Run(.cubin, unknown.sass) = %d, want 3", code)
	}

	diffSass := strings.Replace(string(sassBytes), "FADD R9, R2, R5", "FMUL R9, R2, R5", 1)
	if diffSass == string(sassBytes) {
		t.Fatal("expected FADD R9, R2, R5 instruction in sm121a-roundtrip.sass")
	}
	diffSassPath := filepath.Join(dir, "diff.sass")
	if err := os.WriteFile(diffSassPath, []byte(diffSass), 0o644); err != nil {
		t.Fatal(err)
	}
	if code := Run([]string{rawCubinPath, diffSassPath}); code != 1 {
		t.Fatalf("Run(.cubin, diff.sass) = %d, want 1", code)
	}

	// Unsupported pre-SM90 CUBIN falls back to nvdisasm and surfaces cuda.ErrUnsupported
	// when nvdisasm fails.
	sm75HexPath := filepath.Join("..", "..", "..", "..", "isa", "sass", "testdata", "tkinfo-nvasm-13.0-sm75.cubin.hex")
	if _, err := parse(sm75HexPath); !errors.Is(err, cuda.ErrUnsupported) {
		t.Fatalf("parse(sm_75) err = %v, want errors.Is(_, cuda.ErrUnsupported)", err)
	}
	if code := Run([]string{sm75HexPath, sm75HexPath}); code != 1 {
		t.Fatalf("Run(sm_75, sm_75) = %d, want 1", code)
	}

	// Standalone .cubin without sidecar falls back to nvdisasm -hex when ISA tables are absent.
	if runtime.GOOS != "windows" {
		standalonePath := filepath.Join(dir, "standalone.cubin")
		if err := os.WriteFile(standalonePath, rawCubin, 0o644); err != nil {
			t.Fatal(err)
		}
		sassFixture := filepath.Join(dir, "fixture_no_sidecar.txt")
		if err := os.WriteFile(sassFixture, sassBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		realFake := "#!/bin/sh\ncase \"$1\" in --version|--help|-V|-h) exit 1;; esac\n" +
			"hex=0\nfor a in \"$@\"; do case \"$a\" in --print-instruction-encoding|-hex) hex=1;; esac; done\n" +
			"if [ \"$hex\" = 1 ]; then cat '" + sassFixture + "'; else sed -E 's#/\\* 0x[0-9a-fA-F]+ \\*/##g' '" + sassFixture + "'; fi\n"
		if err := os.WriteFile(filepath.Join(fakeBin, "nvdisasm"), []byte(realFake), 0o755); err != nil {
			t.Fatal(err)
		}
		t.Setenv("PATH", fakeBin+string(os.PathListSeparator)+origPath)
		if code := Run([]string{standalonePath, rtSassPath}); code != 0 {
			t.Fatalf("Run(standalone.cubin, .sass) = %d, want 0", code)
		}
	}
}

// TestParseCubinChecksSidecar flips one bit of a cubin's text and wants
// the sidecar listing beside it rejected, with or without ISA tables: with
// tables the cubin decodes natively, but a listing that does not describe
// it is still an error the caller has to see.
func TestParseCubinChecksSidecar(t *testing.T) {
	dir := t.TempDir()
	rt := filepath.Join("..", "..", "..", "..", "isa", "sass", "testdata", "roundtrip")
	hexBytes, err := os.ReadFile(filepath.Join(rt, "sm121a-roundtrip.cubin.hex"))
	if err != nil {
		t.Fatal(err)
	}
	raw, err := hex.DecodeString(strings.Join(strings.Fields(string(hexBytes)), ""))
	if err != nil {
		t.Fatal(err)
	}
	listing, err := os.ReadFile(filepath.Join(rt, "sm121a-roundtrip.sass"))
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "k.cubin")
	if err := os.WriteFile(filepath.Join(dir, "k.sass"), listing, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := parse(path); err != nil {
		t.Fatalf("parse(matching sidecar): %v", err)
	}
	ef, err := elfinspect.OpenCubin(bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	var text *elf.Section
	for _, s := range ef.Sections {
		if strings.HasPrefix(s.Name, ".text.") {
			text = s
			break
		}
	}
	if text == nil {
		t.Fatal("no .text section")
	}
	raw[text.Offset+text.Size-16] ^= 1 // the last instruction: padding, which no verdict reads
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := parse(path); err == nil || !strings.Contains(err.Error(), "does not match") {
		t.Fatalf("parse(corrupt cubin) err = %v, want sidecar mismatch", err)
	}
}
