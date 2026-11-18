//go:build native

package kernelhub

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

// TestActivationNative fetches kernels-community/activation version 1 from
// the hub, takes the device's cubin out of its extension module, launches
// its kernels from Go with the grid and block its C++ wrapper uses, and
// requires the outputs to equal, bit for bit, those PyTorch produced
// through the same module. The reference comes from testdata/torchref.py,
// in the directory KERNELHUB_TORCH_REF:
//
//	python3 testdata/torchref.py $ref
//	KERNELHUB_TORCH_REF=$ref gpu-lock go test -tags native -run ActivationNative .
//
// Python and Go share only files: the test does not call Python.
func TestActivationNative(t *testing.T) {
	refDir := os.Getenv("KERNELHUB_TORCH_REF")
	if refDir == "" {
		t.Skip("KERNELHUB_TORCH_REF not set")
	}
	dev := cudatest.RequireDevice(t)
	var ref struct {
		Repo         string `json:"repo"`
		Version      int    `json:"version"`
		Variant      string `json:"variant"`
		ModuleSHA256 string `json:"module_sha256"`
		Tokens, D    int
		Cases        []struct{ Op, Kernel string }
	}
	b, err := os.ReadFile(filepath.Join(refDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &ref); err != nil {
		t.Fatal(err)
	}

	c := &Client{CacheDir: os.Getenv("KERNELHUB_CACHE")}
	if c.CacheDir == "" {
		c.CacheDir = t.TempDir()
	}
	f, err := c.Fetch(context.Background(), ref.Repo, ref.Version, ref.Variant)
	if err != nil {
		t.Fatal(err)
	}
	modPath, err := f.Module()
	if err != nil {
		t.Fatal(err)
	}
	module, err := os.ReadFile(modPath)
	if err != nil {
		t.Fatal(err)
	}
	if sum := sha256.Sum256(module); hex.EncodeToString(sum[:]) != ref.ModuleSHA256 {
		t.Fatalf("hub module %s differs from the one PyTorch loaded", filepath.Base(modPath))
	}
	imgs, err := Images(module)
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	img, ok := Select(imgs, major*10+minor)
	if !ok {
		t.Fatalf("no cubin for sm_%d%d", major, minor)
	}
	ks, err := Kernels(img.Data)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := cuda.LoadModule(dev, img.Data)
	if err != nil {
		t.Fatal(err)
	}
	defer mod.Close()
	t.Logf("%s v%d %s at %.12s: sm_%d cubin, %d kernels", ref.Repo, ref.Version, ref.Variant, f.Commit, img.SM, len(ks))

	read := func(name string) []float32 {
		b, err := os.ReadFile(filepath.Join(refDir, name))
		if err != nil {
			t.Fatal(err)
		}
		v := make([]float32, len(b)/4)
		for i := range v {
			v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
		}
		return v
	}
	for _, tc := range ref.Cases {
		var name string
		for _, k := range ks {
			if strings.Contains(k.Demangled, " "+tc.Kernel) {
				name = k.Name
			}
		}
		if name == "" {
			t.Errorf("%s: no kernel %s in the cubin", tc.Op, tc.Kernel)
			continue
		}
		fn, err := mod.Function(name)
		if err != nil {
			t.Fatal(err)
		}
		in, want := read(tc.Op+".in"), read(tc.Op+".out")
		din, err := cuda.Alloc[float32](dev, len(in))
		if err != nil {
			t.Fatal(err)
		}
		dout, err := cuda.Alloc[float32](dev, len(want))
		if err != nil {
			t.Fatal(err)
		}
		if err := din.CopyFromHost(in); err != nil {
			t.Fatal(err)
		}
		// launch is LAUNCH_ACTIVATION_KERNEL and LAUNCH_ACTIVATION_GATE_KERNEL
		// in activation_kernels.cu: one block per token, min(d, 1024) threads.
		launch := func(d int) []float32 {
			err := dev.WithContext(func() error {
				return cuda.RawKernel(fn.Raw()).Grid(uint32(ref.Tokens), 1, 1).Block(uint32(min(d, 1024)), 1, 1).
					Launch(dout, din, int32(d))
			})
			if err != nil {
				t.Fatal(err)
			}
			got := make([]float32, len(want))
			if err := dout.CopyToHost(got); err != nil {
				t.Fatal(err)
			}
			return got
		}
		mismatch := func(got []float32) int {
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					return i
				}
			}
			return -1
		}
		// A wrong d must be caught: the comparison is not vacuous.
		if mismatch(launch(ref.D-1)) < 0 {
			t.Errorf("%s: launch with d-1 matched the reference", tc.Op)
		}
		if i := mismatch(launch(ref.D)); i >= 0 {
			t.Errorf("%s: out[%d] = %#x, PyTorch %#x", tc.Op, i, math.Float32bits(launch(ref.D)[i]), math.Float32bits(want[i]))
			continue
		}
		t.Logf("%s: %d values bit-identical to PyTorch (%s)", tc.Op, len(want), strings.TrimSuffix(tc.Kernel, "("))
	}
}
