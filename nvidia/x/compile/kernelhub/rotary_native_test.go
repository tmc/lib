//go:build native

package kernelhub

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

// TestRotaryNative fetches kernels-community/rotary version 2 from the hub,
// extracts the device's cubin from its extension module, launches
// unrolled_elementwise_kernel_for_multi_outputs from Go with the grid and
// block PyTorch's TensorIterator launcher uses, and requires the outputs to
// equal, bit for bit, those PyTorch produced through the same module.
func TestRotaryNative(t *testing.T) {
	refDir := resolveRefDir(t, "KERNELHUB_TORCH_REF_ROTARY", "rotary", "kernels-community/rotary")
	dev := cudatest.RequireDevice(t)

	var ref struct {
		Repo         string `json:"repo"`
		Version      int    `json:"version"`
		Variant      string `json:"variant"`
		ModuleSHA256 string `json:"module_sha256"`
		N            int    `json:"n"`
		Cases        []struct {
			Op   string `json:"op"`
			Conj bool   `json:"conj"`
		} `json:"cases"`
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

	findKernel := func(conj bool) string {
		// rotary_cuda.cu:24-44 (provenance commit 5fe9dbb3d45f6f2652958c1f70e5381891fa7aa0):
		// if (!conj) is the first lambda (UlvE_), else (conj) is the second (UlvE0_).
		// Inside AT_DISPATCH_FLOATING_TYPES_AND2, float is UlvE0_clEvEUlffffE_, and
		// contiguous tensors use TrivialOffsetCalculator<4, uint32_t> and <2, uint32_t>.
		outer := "ENKUlvE_clEv"
		if conj {
			outer = "ENKUlvE0_clEv"
		}
		for _, k := range ks {
			if strings.Contains(k.Name, outer) &&
				strings.Contains(k.Name, "EUlffffE_") &&
				strings.Contains(k.Name, "TrivialOffsetCalculatorILi4EjE") {
				return k.Name
			}
		}
		return ""
	}

	for _, tc := range ref.Cases {
		name := findKernel(tc.Conj)
		if name == "" {
			t.Errorf("%s: no float TrivialOffsetCalculator kernel for conj=%v", tc.Op, tc.Conj)
			continue
		}
		x1 := readFloat32File(t, filepath.Join(refDir, tc.Op+".x1"))
		x2 := readFloat32File(t, filepath.Join(refDir, tc.Op+".x2"))
		cos := readFloat32File(t, filepath.Join(refDir, tc.Op+".cos"))
		sin := readFloat32File(t, filepath.Join(refDir, tc.Op+".sin"))
		want1 := readFloat32File(t, filepath.Join(refDir, tc.Op+".out1"))
		want2 := readFloat32File(t, filepath.Join(refDir, tc.Op+".out2"))

		dx1, err := cuda.Alloc[float32](dev, len(x1))
		if err != nil {
			t.Fatal(err)
		}
		dx2, err := cuda.Alloc[float32](dev, len(x2))
		if err != nil {
			t.Fatal(err)
		}
		dcos, err := cuda.Alloc[float32](dev, len(cos))
		if err != nil {
			t.Fatal(err)
		}
		dsin, err := cuda.Alloc[float32](dev, len(sin))
		if err != nil {
			t.Fatal(err)
		}
		dout1, err := cuda.Alloc[float32](dev, len(want1))
		if err != nil {
			t.Fatal(err)
		}
		dout2, err := cuda.Alloc[float32](dev, len(want2))
		if err != nil {
			t.Fatal(err)
		}
		for _, cp := range []struct {
			dst cuda.Slice[float32]
			src []float32
		}{
			{dx1, x1}, {dx2, x2}, {dcos, cos}, {dsin, sin},
		} {
			if err := cp.dst.CopyFromHost(cp.src); err != nil {
				t.Fatal(err)
			}
		}

		// Launch geometry from rotary/rotary/rotary_cuda.cu:26,36 calling
		// at::native::gpu_kernel_multiple_outputs -> ATen/native/cuda/Loops.cuh:284-286
		// and ATen/native/cuda/thread_constants.h:19-25:
		// num_threads = 128 (C10_WARP_SIZE * 4), block_work_size = 1024 (8 * 128),
		// grid = (N + block_work_size - 1) / block_work_size.
		const (
			numThreads    = 128
			blockWorkSize = 1024
		)
		grid := uint32((ref.N + blockWorkSize - 1) / blockWorkSize)

		// Kernel parameters from EIATTR_KPARAM_INFO:
		// (int N, func_t f, std::array<char*, 6> data, TrivialOffsetCalculator<4, uint> ic, TrivialOffsetCalculator<2, uint> oc)
		// with data = {out1, out2, x1, x2, cos, sin} per rotary_cuda.cu:14-19.
		type ptrArray struct {
			p [6]driver.DevicePtr
		}
		launch := func(conj bool) ([]float32, []float32) {
			kname := findKernel(conj)
			fn, err := mod.Function(kname)
			if err != nil {
				t.Fatal(err)
			}
			ptrs := ptrArray{p: [6]driver.DevicePtr{
				dout1.Ptr(), dout2.Ptr(), dx1.Ptr(), dx2.Ptr(), dcos.Ptr(), dsin.Ptr(),
			}}
			err = dev.WithContext(func() error {
				return cuda.RawKernel(fn.Raw()).Grid(grid, 1, 1).Block(numThreads, 1, 1).
					Launch(int32(ref.N), uint8(0), ptrs, uint8(0), uint8(0))
			})
			if err != nil {
				t.Fatal(err)
			}
			got1 := make([]float32, len(want1))
			got2 := make([]float32, len(want2))
			if err := dout1.CopyToHost(got1); err != nil {
				t.Fatal(err)
			}
			if err := dout2.CopyToHost(got2); err != nil {
				t.Fatal(err)
			}
			return got1, got2
		}

		mismatch := func(got1, got2 []float32) (int, int) {
			for i := range want1 {
				if math.Float32bits(got1[i]) != math.Float32bits(want1[i]) {
					return 1, i
				}
				if math.Float32bits(got2[i]) != math.Float32bits(want2[i]) {
					return 2, i
				}
			}
			return 0, -1
		}

		// Negative control: flipping conj must not match PyTorch's output.
		neg1, neg2 := launch(!tc.Conj)
		if which, _ := mismatch(neg1, neg2); which == 0 {
			t.Errorf("%s: launch with flipped conj=%v matched the reference", tc.Op, !tc.Conj)
		}

		got1, got2 := launch(tc.Conj)
		if which, i := mismatch(got1, got2); which != 0 {
			if which == 1 {
				t.Errorf("%s: out1[%d] = %#x, PyTorch %#x", tc.Op, i, math.Float32bits(got1[i]), math.Float32bits(want1[i]))
			} else {
				t.Errorf("%s: out2[%d] = %#x, PyTorch %#x", tc.Op, i, math.Float32bits(got2[i]), math.Float32bits(want2[i]))
			}
			continue
		}
		t.Logf("%s: 2x%d values bit-identical to PyTorch (conj=%v)", tc.Op, ref.N, tc.Conj)
	}
}

// TestRotaryCubinVariantsNative checks whether the sm_121 cubin bytes are
// identical across torch212, torch213, and torch215 built with cu130.
func TestRotaryCubinVariantsNative(t *testing.T) {
	checkCubinVariantsIdentical(t, "kernels-community/rotary", 2, []string{
		"torch212-cu130-aarch64-linux",
		"torch213-cu130-aarch64-linux",
		"torch215-cu130-aarch64-linux",
	})
}
