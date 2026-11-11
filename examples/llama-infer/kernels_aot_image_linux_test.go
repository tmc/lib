//go:build llamaaot && !tpu

package main

import (
	"bytes"
	"debug/elf"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaprecompiled"
	"github.com/tmc/lib/nvidia/x/elfinspect"
	"github.com/tmc/lib/nvidia/x/nvfatbinx"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// TestAOTImageMatchesNVRTC compiles each kernel module with the NVRTC path
// on GPU 0 and checks that the image's machine code for the device has the
// same kernels with byte-identical code, register and shared-memory
// metadata. Only line tables and notes may differ,
// since the image names its source serve.cu rather than llama_serve.cu.
// It needs a llamaaot build with generated images, a device and NVRTC:
//
//	go generate -run cudaprecompile && LLAMA_AOT_TEST=1 go test -tags llamaaot -run TestAOTImageMatchesNVRTC
func TestAOTImageMatchesNVRTC(t *testing.T) {
	if os.Getenv("LLAMA_AOT_TEST") != "1" {
		t.Skip("LLAMA_AOT_TEST=1 requires generated images, a GPU and NVRTC")
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	target := nvrtcx.NativeTarget(major, minor)
	tests := []struct {
		name    string
		aot     *cudaprecompiled.Module
		compile func() (*nvrtcx.CompiledModule, error)
	}{
		{"serve", serveImage(true), func() (*nvrtcx.CompiledModule, error) { return compileServeKernels(dev, true) }},
		{"serve IKET", serveImage(false), func() (*nvrtcx.CompiledModule, error) { return compileServeKernels(dev, false) }},
		{"forward", forwardAOT, func() (*nvrtcx.CompiledModule, error) {
			return nvrtcx.Compile(ForwardKernelsCUDA, forwardKernelOptions(nvrtcx.WithDeviceArch(dev))...)
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mod, err := tt.aot.LoadImage(dev)
			if err != nil {
				t.Fatalf("LoadImage on %s: %v", target, err)
			}
			mod.Close()
			t.Logf("image built by %s", tt.aot.Compiler)
			image := imageCubin(t, tt.aot.Image, strings.TrimPrefix(target, "sm_"))
			cm, err := tt.compile()
			if err != nil {
				t.Fatal(err)
			}
			if len(cm.CUBIN()) == 0 {
				t.Fatal("NVRTC path produced no cubin")
			}
			want, got := kernelText(t, cm.CUBIN()), kernelText(t, image)
			if !slices.Equal(sortedKeys(want), sortedKeys(got)) {
				t.Fatalf("kernels differ:\nNVRTC %q\nimage %q", sortedKeys(want), sortedKeys(got))
			}
			for name, code := range want {
				if !bytes.Equal(code, got[name]) {
					t.Errorf("%s: machine code differs (%d bytes from NVRTC, %d from the image)", name, len(code), len(got[name]))
				}
			}
			t.Logf("%s: %d kernel sections (code, info, shared, constant) byte-identical on %s", tt.name, len(want), target)
		})
	}
}

func imageCubin(t *testing.T, image []byte, arch string) []byte {
	t.Helper()
	entries, err := nvfatbinx.Inspect(image)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if e.Kind == nvfatbinx.CUBIN && e.Arch == arch {
			if e.Compressed {
				t.Fatalf("sm_%s cubin is compressed; compare with cuobjdump -sass instead", arch)
			}
			return e.Data
		}
	}
	t.Fatalf("image has no sm_%s cubin", arch)
	return nil
}

// kernelText returns, by section name, each kernel's machine code
// (.text.*) and the metadata that sets its occupancy: registers, barriers
// and parameters (.nv.info.*), static shared memory (.nv.shared.*) and
// constant bank 0 (.nv.constant0.*).
func kernelText(t *testing.T, cubin []byte) map[string][]byte {
	t.Helper()
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		t.Fatal(err)
	}
	text := make(map[string][]byte)
	var kernels int
	for _, s := range f.Sections {
		if !strings.HasPrefix(s.Name, ".text.") && !strings.HasPrefix(s.Name, ".nv.info.") &&
			!strings.HasPrefix(s.Name, ".nv.shared.") && !strings.HasPrefix(s.Name, ".nv.constant0.") {
			continue
		}
		if strings.HasPrefix(s.Name, ".text.") {
			kernels++
		}
		var data []byte
		if s.Type != elf.SHT_NOBITS {
			if data, err = s.Data(); err != nil {
				t.Fatal(err)
			}
		}
		// A NOBITS section (shared memory) has only a size.
		text[s.Name] = append(data, []byte(fmt.Sprintf("size=%d", s.Size))...)
	}
	if kernels == 0 {
		t.Fatal("cubin has no kernel text")
	}
	return text
}

func sortedKeys(m map[string][]byte) []string {
	var keys []string
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}
