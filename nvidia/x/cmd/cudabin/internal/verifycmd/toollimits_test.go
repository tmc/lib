package verifycmd

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestVerifyToolLimits(t *testing.T) {
	dir := t.TempDir()
	copyFixture := func(src string) string {
		b, err := os.ReadFile(src)
		if err != nil {
			t.Fatal(err)
		}
		dst := filepath.Join(dir, filepath.Base(src))
		if err := os.WriteFile(dst, b, 0o600); err != nil {
			t.Fatal(err)
		}
		return dst
	}
	basePath := copyFixture("../../../testdata/thirdparty/triton_add_scalar.cubin.hex")
	candPath := copyFixture("../../../testdata/thirdparty/triton_add_vec4.cubin.hex")
	sidecars := []string{
		copyFixture("../../../testdata/thirdparty/triton_add_scalar.sass"),
		copyFixture("../../../testdata/thirdparty/triton_add_vec4.sass"),
	}
	raw, err := buildValidTritonReceipt(t, basePath, candPath).MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	// Without the .sass sidecars, verify must disassemble the cubins itself.
	for _, p := range sidecars {
		if err := os.Remove(p); err != nil {
			t.Fatal(err)
		}
	}
	path := filepath.Join(dir, "clean.receipt.json")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}

	for _, args := range [][]string{
		{"-tool-output-bytes", "-1"},
		{"-tool-timeout", "-1s"},
	} {
		var out, errBuf bytes.Buffer
		if code := run(append(args, "-static", path), &out, &errBuf); code != 2 || !strings.Contains(errBuf.String(), "must not be negative") {
			t.Errorf("verify %v: exit %d, stderr %q; want 2 and a negative-limit error", args, code, errBuf.String())
		}
	}

	if _, err := exec.LookPath("nvdisasm"); err != nil {
		t.Skip("nvdisasm not in PATH")
	}
	var out, errBuf bytes.Buffer
	if code := run([]string{"-static", path}, &out, &errBuf); code != 0 {
		t.Fatalf("verify -static: exit %d\nstdout:\n%s\nstderr:\n%s", code, out.String(), errBuf.String())
	}
	if strings.Contains(out.String(), "tool limits:") {
		t.Errorf("default verify prints tool limits:\n%s", out.String())
	}

	out.Reset()
	errBuf.Reset()
	if code := run([]string{"-static", "-tool-output-bytes", "1", path}, &out, &errBuf); code != 2 || !strings.Contains(errBuf.String(), "output budget") {
		t.Errorf("verify -tool-output-bytes 1: exit %d, stderr %q; want 2 naming the output budget", code, errBuf.String())
	}

	out.Reset()
	errBuf.Reset()
	if code := run([]string{"-static", "-tool-output-bytes", "1073741824", "-tool-timeout", "5m", path}, &out, &errBuf); code != 0 {
		t.Fatalf("verify with raised limits: exit %d\nstderr:\n%s", code, errBuf.String())
	}
	if want := "tool limits: output_bytes=1073741824 timeout=5m0s (0 = default)"; !strings.Contains(out.String(), want) {
		t.Errorf("verify with raised limits does not print %q:\n%s", want, out.String())
	}
}
