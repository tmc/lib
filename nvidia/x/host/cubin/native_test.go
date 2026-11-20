package cubin_test

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/cubin"
)

// nativeSource has kernels with one signature and code of different
// lengths, so one kernel's code can stand in for another's.
const nativeSource = `
extern "C" __global__ void add_one(unsigned *out, int n) {
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) out[i] += 1u;
}
extern "C" __global__ void add_seven(unsigned *out, int n) {
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n) return;
	out[i] += 7u;
}
extern "C" __global__ void collatz(unsigned *out, int n) {
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n) return;
	unsigned x = out[i], steps = 0;
	while (x != 1u && steps < 1000u) {
		x = (x & 1u) ? 3u * x + 1u : x >> 1;
		steps++;
	}
	out[i] = steps;
}
`

// TestNative patches cubins and runs them on the GPU. It needs
// CUBIN_NATIVE=1 and an inherited gpu-lock; CUBIN_CUDAVET names a
// cudavet binary to vet each patched cubin with.
func TestNative(t *testing.T) {
	if os.Getenv("CUBIN_NATIVE") != "1" {
		t.Skip("set CUBIN_NATIVE=1 under gpu-lock to run on the GPU")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("CUBIN_NATIVE=1 but %v: run under gpu-lock", err)
	}
	nvcc, ver := cudatest.NVCC(t)
	t.Logf("nvcc %s %v", nvcc, ver)
	dir := t.TempDir()
	cu := filepath.Join(dir, "k.cu")
	if err := os.WriteFile(cu, []byte(nativeSource), 0o644); err != nil {
		t.Fatal(err)
	}
	build := func(name string, flags ...string) []byte {
		out := filepath.Join(dir, name)
		ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
		defer cancel()
		args := append([]string{"-arch=sm_121a", "-cubin", "-o", out}, flags...)
		if b, err := exec.CommandContext(ctx, nvcc, append(args, cu)...).CombinedOutput(); err != nil {
			t.Fatalf("nvcc: %v\n%s", err, b)
		}
		b, err := os.ReadFile(out)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	const n = 64
	buf, err := cuda.Alloc[uint32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Close()
	input := make([]uint32, n)
	for i := range input {
		input[i] = uint32(i + 3)
	}

	// run launches kernel from image over the input with block threads
	// per block, returning the output or the launch error.
	run := func(image []byte, kernel string, block int, check func(driver.Module, driver.Function) error) ([]uint32, error) {
		if err := buf.CopyFromHost(input); err != nil {
			t.Fatal(err)
		}
		err := dev.WithContext(func() error {
			mod, err := driver.ModuleLoadData(image)
			if err != nil {
				return err
			}
			defer mod.Close()
			fn, err := mod.Function(kernel)
			if err != nil {
				return err
			}
			if check != nil {
				if err := check(mod, fn); err != nil {
					return err
				}
			}
			ptr, cnt := buf.Ptr(), int32(n)
			if err := fn.LaunchKernel(driver.Dims(uint32(n/block), 1, 1), driver.Dims(uint32(block), 1, 1), 0, 0,
				[]unsafe.Pointer{unsafe.Pointer(&ptr), unsafe.Pointer(&cnt)}); err != nil {
				return err
			}
			return driver.CtxSynchronize()
		})
		if err != nil {
			return nil, err
		}
		got := make([]uint32, n)
		if err := buf.CopyToHost(got); err != nil {
			t.Fatal(err)
		}
		return got, nil
	}
	want := func(kernel string) []uint32 {
		out := slices.Clone(input)
		for i, x := range out {
			switch kernel {
			case "add_one":
				out[i] = x + 1
			case "add_seven":
				out[i] = x + 7
			case "collatz":
				steps := uint32(0)
				for x != 1 && steps < 1000 {
					if x&1 != 0 {
						x = 3*x + 1
					} else {
						x >>= 1
					}
					steps++
				}
				out[i] = steps
			}
		}
		return out
	}
	// vet runs cudavet's cubin checks on image. A patched image must
	// pass them and have its encodings verified exactly when the
	// unpatched one does, so that a skipped check cannot pass.
	baseVerified := false
	vet := func(t *testing.T, image []byte) bool {
		t.Helper()
		bin := os.Getenv("CUBIN_CUDAVET")
		if bin == "" {
			return false
		}
		p := filepath.Join(t.TempDir(), "patched.cubin")
		if err := os.WriteFile(p, image, 0o644); err != nil {
			t.Fatal(err)
		}
		out, err := exec.Command(bin, "cubin", "-json", p).Output()
		var rep struct {
			EncodingsVerified bool `json:"encodings_verified"`
			OK                bool `json:"ok"`
			Kernels           []struct {
				Name        string   `json:"name"`
				OK          bool     `json:"ok"`
				Diagnostics []string `json:"diagnostics"`
			} `json:"kernels"`
		}
		if jerr := json.Unmarshal(out, &rep); jerr != nil {
			t.Fatalf("cudavet cubin: %v %v\n%s", err, jerr, out)
		}
		if !rep.OK {
			t.Errorf("cudavet cubin: %+v", rep.Kernels)
		}
		return rep.EncodingsVerified
	}
	patch := func(t *testing.T, base []byte, edit func(*cubin.File) error) []byte {
		t.Helper()
		f, err := cubin.Parse(base)
		if err != nil {
			t.Fatal(err)
		}
		f.StripCapmerc()
		if err := edit(f); err != nil {
			t.Fatal(err)
		}
		b, err := f.Bytes()
		if err != nil {
			t.Fatal(err)
		}
		if _, err := cubin.Parse(b); err != nil {
			t.Fatalf("re-parse: %v", err)
		}
		if vet(t, b) != baseVerified {
			t.Errorf("cudavet encodings_verified = %v, unpatched %v", !baseVerified, baseVerified)
		}
		return b
	}
	transplant := func(dst, src string) func(*cubin.File) error {
		return func(f *cubin.File) error {
			tx, err := f.Text(src)
			if err != nil {
				return err
			}
			return f.ReplaceText(dst, tx)
		}
	}

	for _, variant := range []struct {
		name  string
		flags []string
	}{{"O3", nil}, {"lineinfo", []string{"-lineinfo"}}} {
		base := build(variant.name+".cubin", variant.flags...)
		baseVerified = vet(t, base)
		t.Logf("%s: cudavet encodings_verified=%v", variant.name, baseVerified)
		t.Run(variant.name, func(t *testing.T) {
			for _, k := range []string{"add_one", "add_seven", "collatz"} {
				got, err := run(base, k, 32, nil)
				if err != nil || !slices.Equal(got, want(k)) {
					t.Fatalf("unpatched %s: %v, %v", k, err, got)
				}
			}
			sizes := map[string]int{}
			f, _ := cubin.Parse(base)
			for _, k := range []string{"add_one", "add_seven", "collatz"} {
				tx, _ := f.Text(k)
				sizes[k] = len(tx.Code)
			}
			t.Logf("code sizes %v", sizes)

			for _, tt := range []struct{ dst, src string }{
				{"add_one", "collatz"},   // grow
				{"collatz", "add_seven"}, // shrink
				{"add_seven", "add_one"},
			} {
				t.Run(tt.dst+"<-"+tt.src, func(t *testing.T) {
					img := patch(t, base, transplant(tt.dst, tt.src))
					got, err := run(img, tt.dst, 32, nil)
					if err != nil {
						t.Fatal(err)
					}
					if !slices.Equal(got, want(tt.src)) {
						t.Fatalf("%s now computes %v, want %s's %v", tt.dst, got[:8], tt.src, want(tt.src)[:8])
					}
					// The kernels after it in the file still run.
					for _, k := range []string{"add_one", "add_seven", "collatz"} {
						if k == tt.dst {
							continue
						}
						if got, err := run(img, k, 32, nil); err != nil || !slices.Equal(got, want(k)) {
							t.Errorf("untouched %s: %v", k, err)
						}
					}
				})
			}

			t.Run("reqntid", func(t *testing.T) {
				img := patch(t, base, func(f *cubin.File) error {
					return f.SetKernelAttr("add_one", cubin.SVal(cubin.AttrReqNTID, 32, 1, 1))
				})
				if _, err := run(img, "add_one", 32, nil); err != nil {
					t.Fatalf("launch with the required shape: %v", err)
				}
				if _, err := run(img, "add_one", 64, nil); err == nil {
					t.Fatal("launch with 64 threads succeeded under REQNTID 32")
				} else {
					t.Logf("64-thread launch refused: %v", err)
				}
				if _, err := run(base, "add_one", 64, nil); err != nil {
					t.Fatalf("unpatched 64-thread launch: %v", err)
				}
			})

			t.Run("max-threads", func(t *testing.T) {
				img := patch(t, base, func(f *cubin.File) error {
					return f.SetKernelAttr("add_one", cubin.SVal(cubin.AttrMaxThreads, 32, 1, 1))
				})
				check := func(_ driver.Module, fn driver.Function) error {
					v, err := fn.Attribute(driver.FuncAttributeMaxThreadsPerBlock)
					if err == nil && v != 32 {
						t.Errorf("max threads per block = %d, want 32", v)
					}
					return err
				}
				if _, err := run(img, "add_one", 32, check); err != nil {
					t.Fatal(err)
				}
				if _, err := run(img, "add_one", 64, nil); err == nil {
					t.Fatal("launch with 64 threads succeeded under MAX_THREADS 32")
				}
			})

			t.Run("regcount", func(t *testing.T) {
				img := patch(t, base, func(f *cubin.File) error {
					return f.SetModuleAttr("add_one", cubin.AttrRegCount, 64)
				})
				check := func(_ driver.Module, fn driver.Function) error {
					v, err := fn.Attribute(driver.FuncAttributeNumRegs)
					if err == nil && v != 64 {
						t.Errorf("registers = %d, want 64", v)
					}
					return err
				}
				if got, err := run(img, "add_one", 32, check); err != nil || !slices.Equal(got, want("add_one")) {
					t.Fatalf("%v %v", err, got)
				}
			})

			t.Run("rename", func(t *testing.T) {
				img := patch(t, base, func(f *cubin.File) error { return f.RenameKernel("add_one", "renamed_add") })
				if got, err := run(img, "renamed_add", 32, nil); err != nil || !slices.Equal(got, want("add_one")) {
					t.Fatalf("renamed kernel: %v", err)
				}
				if _, err := run(img, "add_one", 32, nil); err == nil {
					t.Fatal("old name still resolves")
				}
			})

			t.Run("global", func(t *testing.T) {
				cfg := []byte("cubin-patch-test")
				img := patch(t, base, func(f *cubin.File) error {
					i := f.AddSection(&cubin.Section{Name: ".nv.global.init", Type: elf.SHT_PROGBITS, Flags: elf.SHF_ALLOC | elf.SHF_WRITE, Align: 8, Data: cfg})
					if _, err := f.AddSymbol(cubin.Symbol{Name: "patch_cfg", Info: elf.ST_INFO(elf.STB_GLOBAL, elf.STT_OBJECT), Shndx: elf.SectionIndex(i), Size: uint64(len(cfg))}); err != nil {
						return err
					}
					_, err := f.AddSegment(elf.PT_LOAD, elf.PF_R|elf.PF_W, i)
					return err
				})
				check := func(mod driver.Module, _ driver.Function) error {
					ptr, size, err := mod.Global("patch_cfg")
					if err != nil {
						return err
					}
					got := make([]byte, size)
					if err := ptr.CopyToHostPtr(unsafe.Pointer(&got[0]), size); err != nil {
						return err
					}
					if !bytes.Equal(got, cfg) {
						t.Errorf("global holds %q, want %q", got, cfg)
					}
					return nil
				}
				if _, err := run(img, "add_one", 32, check); err != nil {
					t.Fatal(err)
				}
			})
		})
	}
}
