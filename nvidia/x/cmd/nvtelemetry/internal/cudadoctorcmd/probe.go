package cudadoctorcmd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/internal/libclang"
	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func probeMain(name, arch string, out, errout io.Writer) int {
	c := check{Name: name, Status: "pass"}
	var err error
	switch name {
	case "libclang":
		c.Remedy = "Install matching libclang and CUDA resource headers, set CUDABIND_LIBCLANG, and select a compatible toolkit with CUDA_PATH."
		var lib *libclang.Library
		lib, err = libclang.Open(os.Getenv("CUDABIND_LIBCLANG"))
		if err == nil {
			c.Path, c.Version = lib.Path(), lib.Version()
			res := lib.ResourceDir()
			if _, err = os.Stat(filepath.Join(res, "include", "__clang_cuda_runtime_wrapper.h")); err == nil {
				gpuArch := "--cuda-gpu-arch=" + strings.Replace(arch, "compute_", "sm_", 1)
				args := []string{"-x", "cuda", "--cuda-device-only", "-nocudalib", "-Wno-unknown-cuda-version", "-resource-dir", res, gpuArch}
				if p := os.Getenv("CUDA_PATH"); p != "" {
					args = append(args, "--cuda-path="+p)
				}
				args = append(args, lib.DeviceParseArgs()...)
				var tu *libclang.TranslationUnit
				tu, err = lib.Parse("cudadoctor.cu", args, libclang.UnsavedFile{Name: "cudadoctor.cu", Contents: `extern "C" __global__ void doctor(float *out, int n) {}`})
				if err != nil {
					// Clang 18, for one, has no sm_121: the parse fails with no diagnostic.
					err = fmt.Errorf("%w (an older libclang may not know %s)", err, gpuArch)
				} else {
					defer tu.Close()
					for _, d := range tu.Diagnostics() {
						if d.Severity >= libclang.Error {
							err = errors.Join(err, errors.New(d.Text))
						}
					}
				}
				c.Detail = "parsed a CUDA kernel in device mode; resource headers: " + res
			}
		}
	case "nvrtc", "tileir":
		err = rawnvrtc.Load("")
		c.Path = rawnvrtc.Path()
		if err == nil {
			var major, minor int32
			major, minor, err = rawnvrtc.Version()
			c.Version = fmt.Sprintf("%d.%d", major, minor)
		}
		if err == nil {
			describeLibrary(&c, "NVRTC_LIB_PATH", c.Path)
		}
		c.Detail = "NVRTC loaded and version queried; no compilation performed"
		c.Remedy = nvrtcRemedy()
		if err == nil && name == "tileir" {
			if !rawnvrtc.HasGetTileIR() || !rawnvrtc.HasGetTileIRSize() {
				err = fmt.Errorf("loaded NVRTC lacks TileIR extraction entry points")
			}
			c.Detail = "TileIR extraction symbols present; Tile C++ headers, compilation, and execution are not validated"
			c.Remedy = "Select a TileIR-capable NVRTC and provide the Tile C++ headers for your compiler workflow."
		}
	case "driver":
		err = driver.Load("")
		c.Path = driver.Path()
		if err == nil {
			describeLibrary(&c, "CUDA_LIB_PATH", c.Path)
			var v int
			if v, err = driver.DriverGetVersion(); err == nil {
				c.Version = fmt.Sprintf("%d.%d", v/1000, v%1000/10)
			}
		}
		c.Detail = "driver library loaded and its CUDA version queried; no device/context initialization or execution probe"
		c.Remedy = driverRemedy()
	case "identity":
		err = identityProbe(&c, arch)
	case "cupti":
		err = cupti.Load("")
		c.Path = cupti.Path()
		if err == nil {
			var v uint32
			v, err = cupti.GetVersion()
			c.Version = fmt.Sprint(v)
		}
		c.Detail = "CUPTI loaded; profiling permission, device support, and capture completeness are not validated"
		c.Remedy = "Install CUPTI or set CUPTI_LIB_PATH; successful loading alone does not establish profiling permissions."
	case "smoke-compile", "smoke-load", "smoke-run":
		err = smokeTest(strings.TrimPrefix(name, "smoke-"), arch)
		c.Detail = map[string]string{"smoke-compile": "compiled a fresh PTX kernel (cache disabled)", "smoke-load": "compiled and loaded a PTX kernel on device 0", "smoke-run": "compiled, loaded, launched, synchronized and checked device output equals 42"}[name]
		c.Remedy = "Check the compiler target and selected driver; use the failing stage's diagnostic below."
	default:
		fmt.Fprintln(errout, "unknown probe", name)
		return 2
	}
	if err != nil {
		c.Status = "fail"
		c.Detail = err.Error()
	} else if c.Status == "pass" {
		c.Remedy = ""
	}
	if c.Path != "" && !strings.Contains(c.Path, "/") {
		c.Detail += "; library path is the loader request, resolved by the system dynamic linker"
	}
	if os.Getenv("CODEGEN_SKIP_BINDINGS") != "" {
		c.Status = "fail"
		c.Detail = "CODEGEN_SKIP_BINDINGS disables bindings; readiness cannot be established"
		c.Remedy = "Unset CODEGEN_SKIP_BINDINGS."
	}
	if err := json.NewEncoder(out).Encode(c); err != nil {
		fmt.Fprintln(errout, err)
		return 1
	}
	return 0
}

// smokeSource is the kernel the smoke test compiles, loads and runs.
const smokeSource = `extern "C" __global__ void doctor(int *out) { out[0] = 42; }`

func smokeTest(stage, arch string) (err error) {
	if !strings.HasPrefix(arch, "compute_") {
		return fmt.Errorf("smoke compilation needs a virtual compute_* target")
	}
	cm, err := nvrtc.Compile(smokeSource, nvrtc.WithFlag("--gpu-architecture="+arch), nvrtc.WithOutput(nvrtc.OutputPTX), nvrtc.WithNoCache())
	if err != nil {
		return fmt.Errorf("compile: %w", err)
	}
	if len(cm.PTX()) == 0 {
		return fmt.Errorf("compile: empty PTX")
	}
	if stage == "compile" {
		return nil
	}
	if err := cuda.Init(); err != nil {
		return fmt.Errorf("initialize device: %w", err)
	}
	devices, err := cuda.Devices()
	if err != nil {
		return err
	}
	if len(devices) == 0 {
		return fmt.Errorf("no CUDA devices")
	}
	for _, dev := range devices {
		defer func() { err = errors.Join(err, dev.Close()) }()
	}
	dev := devices[0]
	var kernels struct {
		Doctor *cuda.Kernel `cuda:"doctor"`
	}
	mod, err := cm.Bind(dev, &kernels)
	if err != nil {
		return fmt.Errorf("load: %w", err)
	}
	defer func() { err = errors.Join(err, mod.Close()) }()
	if stage == "load" {
		return nil
	}
	buf, err := cuda.Alloc[int32](dev, 1)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, buf.Close()) }()
	if err = buf.CopyFromHost([]int32{0}); err != nil {
		return err
	}
	stream := dev.DefaultStream()
	if err = cuda.OwnedKernel(kernels.Doctor).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(buf); err != nil {
		return fmt.Errorf("launch: %w", err)
	}
	if err = stream.Synchronize(context.Background()); err != nil {
		return fmt.Errorf("synchronize: %w", err)
	}
	out := make([]int32, 1)
	if err = buf.CopyToHost(out); err != nil {
		return err
	}
	if out[0] != 42 {
		return fmt.Errorf("output = %d, want 42", out[0])
	}
	return nil
}

// identityProbe reports whether compiled artifacts can be cached: whether
// the loaded NVRTC file can be tied to the process mapping. A compiler whose
// identity is unproven still compiles, so that is a warning.
func identityProbe(c *check, arch string) error {
	if err := rawnvrtc.Load(""); err != nil {
		c.Remedy = nvrtcRemedy()
		return err
	}
	c.Path = rawnvrtc.Path()
	describeLibrary(c, "NVRTC_LIB_PATH", c.Path)
	p, err := nvrtc.Prepare(smokeSource, nvrtc.WithFlag("--gpu-architecture="+arch), nvrtc.WithOutput(nvrtc.OutputPTX))
	if err != nil {
		c.Remedy = identityRemedy(c.File, c.FS)
		return fmt.Errorf("prepare: %w", err)
	}
	id := p.Identity()
	c.Version = fmt.Sprintf("%d.%d", id.Compiler.Major, id.Compiler.Minor)
	if id.Compiler.Qualified {
		c.Cache = "on"
		c.Detail = "loaded NVRTC file is bound to its mapping; compiled-artifact cache on"
		return nil
	}
	c.Status, c.Cache = "warn", "off"
	c.Detail = "compiled-artifact cache off: " + id.Compiler.Reason + "; compilation still works"
	c.Remedy = identityRemedy(c.File, c.FS)
	return nil
}
