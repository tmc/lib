//go:build linux && !tpu

package qwen35

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

// This check uses NVRTC, ptxas and cudavet without opening a CUDA device.
func TestSelfOptCompile(t *testing.T) {
	if os.Getenv("QWEN35_SELFOPT_COMPILE") != "1" {
		t.Skip("set QWEN35_SELFOPT_COMPILE=1 with CUDA compiler tools")
	}
	arch := os.Getenv("QWEN35_SELFOPT_ARCH")
	if arch == "" {
		if detected, err := cudatest.DeviceArch(); err == nil && detected != "" {
			arch = detected
		} else {
			arch = "sm_90a"
		}
	}
	preamble, incumbent, err := selfOptIncumbentSource()
	if err != nil {
		t.Fatal(err)
	}
	candidates, err := selfOptCandidates()
	if err != nil {
		t.Fatal(err)
	}
	variants := append([]selfOptCandidate{{name: "incumbent", source: preamble + incumbent, rowsPerBlock: 4}}, candidates...)
	seen := make(map[[32]byte]string)
	for _, c := range variants {
		t.Run(c.name, func(t *testing.T) {
			ptx, err := compileSelfOptPTX(t.Context(), c.source, arch)
			if err != nil {
				t.Fatal(err)
			}
			for _, shape := range [][2]int{{129, 2176}, {17408, 5120}} {
				rows, cols := shape[0], shape[1]
				grid := (rows-1)/c.rowsPerBlock + 1
				proof, err := verifyProjectionPTX(ptx, selfOptKernel, grid, 128, 4, []int{rows, cols, cols / 128})
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("%dx%d grid %d: %+v", rows, cols, grid, proof)
			}
			cubin, resources, err := assembleSelfOptPTX(t.Context(), ptx, arch)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("ptxas: %s", resources)
			receipt, err := (hotswap.ExecCubinVetter{}).VetCubin(t.Context(), cubin, nil)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("cudavet: sm=%d sha256=%s", receipt.SM, receipt.SHA256)
			image, err := elf.NewFile(bytes.NewReader(cubin))
			if err != nil {
				t.Fatal(err)
			}
			entry := image.Section(".text." + selfOptKernel)
			if entry == nil {
				t.Fatal("missing cubin text section")
			}
			code, err := entry.Data()
			if err != nil {
				t.Fatal(err)
			}
			if len(code) == 0 {
				t.Fatal("empty cubin text section")
			}
			digest := sha256.Sum256(code)
			t.Logf("entry text: %d bytes sha256=%x", len(code), digest)
			if previous, exists := seen[digest]; exists {
				t.Fatalf("entry text is identical to %s", previous)
			}
			seen[digest] = c.name
		})
	}
}
