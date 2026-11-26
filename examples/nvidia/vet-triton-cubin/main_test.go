package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

func TestVetTritonCubinExample(t *testing.T) {
	// 1. Default clean run succeeds on a CPU-only machine with no CUDA toolkit.
	var stdout, stderr bytes.Buffer
	if code := runMain([]string{"-json"}, &stdout, &stderr); code != 0 {
		t.Fatalf("clean run code = %d, want 0; stderr=%s", code, stderr.String())
	}
	var v Verdict
	if err := json.Unmarshal(stdout.Bytes(), &v); err != nil {
		t.Fatalf("unmarshal verdict: %v\n%s", err, stdout.String())
	}
	if !v.LaunchOK || !v.EncodingsVerified || !v.ContractComplete {
		t.Fatalf("unexpected verdict flags: %+v", v)
	}
	if v.Kernel != "add_kernel" || v.Target != "sm_121a" || v.Registers != 22 || v.ParamBytes != 48 || v.ParamCount != 6 {
		t.Fatalf("unexpected kernel metadata: %+v", v)
	}
	if !strings.Contains(v.MisalignedControl, "LDG.E.128 at add_kernel+0x120") {
		t.Fatalf("misaligned_control = %q, want LDG.E.128 at add_kernel+0x120", v.MisalignedControl)
	}
	// Parity compares the .sass listing with a native decode, which needs
	// the generated ISA tables.
	defaultCubin, _, err := resolvePaths("", "")
	if err != nil {
		t.Fatal(err)
	}
	defaultRaw, err := readCubin(defaultCubin)
	if err != nil {
		t.Fatal(err)
	}
	wantParity := kernelcheck.NoSASSReference
	if _, err := sass.DecodeCUBINFunction(defaultRaw, v.Kernel); err == nil {
		wantParity = "equal"
	}
	if v.SASSParity != wantParity {
		t.Fatalf("sass_parity = %q, want %q", v.SASSParity, wantParity)
	}
	if !strings.HasPrefix(v.DeviceParity, "hardware-pending") {
		t.Fatalf("device_parity = %q, want hardware-pending on host run", v.DeviceParity)
	}

	// 2. Negative control: a 4-byte slice offset into param 0 fails with exit 1.
	stdout.Reset()
	stderr.Reset()
	if code := runMain([]string{"-offset", "4"}, &stdout, &stderr); code != 1 {
		t.Fatalf("misaligned run code = %d, want 1\nstdout:\n%s", code, stdout.String())
	}
	if !strings.Contains(stdout.String(), "verdict:            FAIL") || !strings.Contains(stdout.String(), "LDG.E.128 at add_kernel+0x120") {
		t.Fatalf("misaligned output missing diagnostic:\n%s", stdout.String())
	}

	// 3. Negative control: corrupting a byte of .text.add_kernel is refused (exit 2).
	cubinPath, sassPath, err := resolvePaths("", "")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := readCubin(cubinPath)
	if err != nil {
		t.Fatal(err)
	}
	idx := bytes.Index(raw, []byte{0x18, 0x79})
	if idx < 0 {
		idx = len(raw) / 2
	}
	raw[idx] ^= 0xff
	corruptCubin := filepath.Join(t.TempDir(), "corrupt.cubin")
	if err := os.WriteFile(corruptCubin, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	stdout.Reset()
	stderr.Reset()
	if code := runMain([]string{"-cubin", corruptCubin, "-sass", sassPath}, &stdout, &stderr); code != 2 {
		t.Fatalf("corrupt cubin code = %d, want 2 (stderr=%s)", code, stderr.String())
	}

	// 4. Standalone .cubin with no .sass sidecar falls back to nvdisasm -hex
	// (--print-instruction-encoding) when local ISA tables are absent.
	if runtime.GOOS != "windows" {
		cleanRaw, err := readCubin(cubinPath)
		if err != nil {
			t.Fatal(err)
		}
		noSidecarDir := t.TempDir()
		standaloneCubin := filepath.Join(noSidecarDir, "standalone.cubin")
		if err := os.WriteFile(standaloneCubin, cleanRaw, 0o600); err != nil {
			t.Fatal(err)
		}
		fakeBin := filepath.Join(noSidecarDir, "bin")
		if err := os.MkdirAll(fakeBin, 0o755); err != nil {
			t.Fatal(err)
		}
		sassText, err := os.ReadFile(sassPath)
		if err != nil {
			t.Fatal(err)
		}
		sassFixture := filepath.Join(noSidecarDir, "fixture.sass")
		if err := os.WriteFile(sassFixture, sassText, 0o600); err != nil {
			t.Fatal(err)
		}
		// Realistic fake nvdisasm: emits encoding hex comments only when
		// --print-instruction-encoding (or -hex) is requested.
		script := "#!/bin/sh\ncase \"$1\" in --version|--help|-V|-h) exit 1;; esac\n" +
			"hex=0\nfor a in \"$@\"; do case \"$a\" in --print-instruction-encoding|-hex) hex=1;; esac; done\n" +
			"if [ \"$hex\" = 1 ]; then cat '" + sassFixture + "'; else sed -E 's#/\\* 0x[0-9a-fA-F]+ \\*/##g' '" + sassFixture + "'; fi\n"
		if err := os.WriteFile(filepath.Join(fakeBin, "nvdisasm"), []byte(script), 0o755); err != nil {
			t.Fatal(err)
		}
		t.Setenv("PATH", fakeBin+string(os.PathListSeparator)+os.Getenv("PATH"))

		stdout.Reset()
		stderr.Reset()
		if code := runMain([]string{"-json", "-cubin", standaloneCubin}, &stdout, &stderr); code != 0 {
			t.Fatalf("standalone cubin nvdisasm fallback code = %d, want 0; stderr=%s", code, stderr.String())
		}
		var sv Verdict
		if err := json.Unmarshal(stdout.Bytes(), &sv); err != nil {
			t.Fatalf("unmarshal standalone verdict: %v", err)
		}
		if !sv.LaunchOK || !sv.EncodingsVerified || !sv.ContractComplete {
			t.Fatalf("standalone verdict flags = %+v", sv)
		}
	}
}
