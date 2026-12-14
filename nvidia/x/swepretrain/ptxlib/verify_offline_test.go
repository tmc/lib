package ptxlib_test

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/swepretrain/ptxlib"
)

// TestOfflineSM121SASSVerification compiles [ptxlib.VerificationHarnessSource]
// with nvcc -ptx -> ptxas -arch=<target> -> nvdisasm (CPU-only, no GPU or
// gpu-lock needed) and verifies every snippet emits its expected sm_121a SASS
// opcode with zero CALL.REL.NOINC slowpaths.
//
// Enable with:
//
//	PTXLIB_VERIFY_OFFLINE=1 go test -v -run TestOfflineSM121SASSVerification
//
// When running from a non-CUDA host, point to a remote CUDA 13.4 host via:
//
//	PTXLIB_VERIFY_OFFLINE=1 PTXLIB_VERIFY_SSH=dgx go test -v -run TestOfflineSM121SASSVerification
func TestOfflineSM121SASSVerification(t *testing.T) {
	if os.Getenv("PTXLIB_VERIFY_OFFLINE") != "1" {
		t.Skip("set PTXLIB_VERIFY_OFFLINE=1 to run offline sm_121a ptxas/nvdisasm verification")
	}

	src := ptxlib.VerificationHarnessSource()
	preset := ptxlib.FastMathPreset(ptxlib.DefaultArch)
	if err := preset.Validate(); err != nil {
		t.Fatalf("preset validate: %v", err)
	}

	var disasm string
	var err error
	if sshHost := os.Getenv("PTXLIB_VERIFY_SSH"); sshHost != "" {
		disasm, err = compileAndDisasmSSH(t, sshHost, src, preset)
	} else {
		disasm, err = compileAndDisasmLocal(t, src, preset)
	}
	if err != nil {
		t.Fatalf("offline sm_121a compile/disasm failed: %v", err)
	}

	if err := ptxlib.VerifySASS(disasm, ptxlib.AllSnippets()...); err != nil {
		t.Fatalf("VerifySASS failed: %v", err)
	}

	for _, s := range ptxlib.AllSnippets() {
		t.Logf("verified %s: want=%v forbid=%v", s.Name, s.WantOpcodes, s.ForbidOpcodes)
	}
}

func compileAndDisasmLocal(t *testing.T, src string, preset ptxlib.Preset) (string, error) {
	t.Helper()
	nvcc := findCUDATool("nvcc")
	ptxas := findCUDATool("ptxas")
	nvdisasm := findCUDATool("nvdisasm")

	dir := t.TempDir()
	cuPath := filepath.Join(dir, "probe.cu")
	ptxPath := filepath.Join(dir, "probe.ptx")
	cubinPath := filepath.Join(dir, "probe.cubin")
	if err := os.WriteFile(cuPath, []byte(src), 0o600); err != nil {
		return "", err
	}

	nvccArgs := append([]string{"-ptx"}, preset.NVCCFlags()...)
	nvccArgs = append(nvccArgs, "-o", ptxPath, cuPath)
	if out, err := exec.Command(nvcc, nvccArgs...).CombinedOutput(); err != nil {
		return "", &toolErr{tool: "nvcc", err: err, output: string(out)}
	}

	ptxasArgs := []string{"-arch=" + preset.Arch, "-v", "-o", cubinPath, ptxPath}
	if out, err := exec.Command(ptxas, ptxasArgs...).CombinedOutput(); err != nil {
		return "", &toolErr{tool: "ptxas", err: err, output: string(out)}
	}

	out, err := exec.Command(nvdisasm, cubinPath).CombinedOutput()
	if err != nil {
		return "", &toolErr{tool: "nvdisasm", err: err, output: string(out)}
	}
	return string(out), nil
}

func compileAndDisasmSSH(t *testing.T, host, src string, preset ptxlib.Preset) (string, error) {
	t.Helper()
	nvccFlags := strings.Join(preset.NVCCFlags(), " ")
	remoteScript := `set -euo pipefail
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
cat > "$d/probe.cu"
run_scoped() {
  if command -v systemd-run >/dev/null 2>&1; then
    systemd-run --user --scope -p MemoryMax=48G -- "$@"
  else
    "$@"
  fi
}
run_scoped /usr/local/cuda/bin/nvcc -ptx ` + nvccFlags + ` -o "$d/probe.ptx" "$d/probe.cu"
run_scoped /usr/local/cuda/bin/ptxas -arch=` + preset.Arch + ` -v -o "$d/probe.cubin" "$d/probe.ptx" >&2
run_scoped /usr/local/cuda/bin/nvdisasm "$d/probe.cubin"
`
	cmd := exec.Command("ssh", host, "bash", "-c", remoteScript)
	cmd.Stdin = strings.NewReader(src)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return "", &toolErr{tool: "ssh " + host, err: err, output: stderr.String()}
	}
	t.Logf("ptxas stderr (%s):\n%s", host, strings.TrimSpace(stderr.String()))
	return stdout.String(), nil
}

func findCUDATool(name string) string {
	cudaPath := filepath.Join("/usr/local/cuda/bin", name)
	if _, err := os.Stat(cudaPath); err == nil {
		return cudaPath
	}
	return name
}

type toolErr struct {
	tool   string
	err    error
	output string
}

func (e *toolErr) Error() string {
	return e.tool + ": " + e.err.Error() + "\n" + e.output
}
