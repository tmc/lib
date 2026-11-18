package cudapmpred

import (
	"context"
	"encoding/binary"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// FindNvdisasm locates the nvdisasm toolchain executable.
func FindNvdisasm() (string, error) {
	for _, cand := range []string{
		"nvdisasm",
		"/usr/local/cuda-13.5/bin/nvdisasm",
		"/usr/local/cuda/bin/nvdisasm",
	} {
		if path, err := exec.LookPath(cand); err == nil {
			return path, nil
		}
	}
	return "", fmt.Errorf("nvdisasm toolchain binary not found on host")
}

// VerifyEncodingNvdisasm verifies that enc disassembles into a valid sm_120 instruction
// using host nvdisasm -b SM120 -hex prior to GPU launch.
func VerifyEncodingNvdisasm(enc sass.Encoding) (string, error) {
	nvdisasm, err := FindNvdisasm()
	if err != nil {
		return "", err
	}
	return verifyNvdisasmLocal(nvdisasm, enc)
}

func verifyNvdisasmLocal(nvdisasmPath string, enc sass.Encoding) (string, error) {
	tmpFile, err := os.CreateTemp("", "nvdisasm-*.bin")
	if err != nil {
		return "", fmt.Errorf("create temp bin: %w", err)
	}
	filePath := tmpFile.Name()
	defer os.Remove(filePath)

	raw := make([]byte, 16)
	binary.LittleEndian.PutUint64(raw[0:8], enc.Lo)
	binary.LittleEndian.PutUint64(raw[8:16], enc.Hi)
	if _, err := tmpFile.Write(raw); err != nil {
		tmpFile.Close()
		return "", fmt.Errorf("write temp bin: %w", err)
	}
	if err := tmpFile.Close(); err != nil {
		return "", fmt.Errorf("close temp bin: %w", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, nvdisasmPath, "-b", "SM120", "-hex", filePath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("nvdisasm -b SM120 -hex failed: %w\noutput:\n%s", err, string(out))
	}
	text := string(out)
	for _, line := range strings.Split(text, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "/*0000*/") {
			return trimmed, nil
		}
	}
	return strings.TrimSpace(text), nil
}
