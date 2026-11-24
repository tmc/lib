package ncclx

import (
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"

	"github.com/tmc/lib/nvidia/nvjitlink"
	compile_nvjitlink "github.com/tmc/lib/nvidia/x/compile/nvjitlink"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// A Toolchain locates the NCCL device headers and the NCCL device library.
type Toolchain struct {
	// Include is the directory holding nccl.h, nccl_device_wrapper.h
	// and nccl_device/.
	Include string
	// LTOIR is the path of libnccl_device.ltoir. If empty,
	// CompileAndLink links the source alone, and a source that calls
	// the device API fails to link.
	LTOIR string
}

// FindToolchain returns the toolchain of the NCCL development package.
// The device library is the one in the multiarch library directory under
// /usr for GOARCH, or the path in the NCCLDEV_LTOIR environment variable
// when non-empty. The header directory (the one holding
// nccl_device_wrapper.h) is the NCCLDEV_INCLUDE environment variable when
// non-empty; otherwise the first of include and ../include relative to the
// directory of the device library that holds the wrapper header (the layout
// of the pip package), and finally /usr/include. It returns an error
// wrapping [cudaerrors.ErrUnsupported] if either is missing; the error names
// every location searched.
func FindToolchain() (Toolchain, error) {
	return findToolchainIn(runtime.GOOS, runtime.GOARCH, "/usr")
}

func findToolchainIn(goos, goarch, usrRoot string) (Toolchain, error) {
	triplet := map[string]string{"amd64": "x86_64-linux-gnu", "arm64": "aarch64-linux-gnu"}[goarch]
	tc := Toolchain{
		LTOIR: filepath.Join(usrRoot, "lib", triplet, "libnccl_device.ltoir"),
	}
	if override := os.Getenv("NCCLDEV_LTOIR"); override != "" {
		tc.LTOIR = override
	}
	if goos != "linux" || triplet == "" {
		return Toolchain{}, fmt.Errorf("nccldev: no NCCL device library for %s/%s: %w", goos, goarch, cuda.ErrUnsupported)
	}
	if _, err := os.Stat(tc.LTOIR); err != nil {
		return Toolchain{}, fmt.Errorf("nccldev: %w: %w", err, cuda.ErrUnsupported)
	}
	const wrapper = "nccl_device_wrapper.h"
	var searched []string
	if dir := os.Getenv("NCCLDEV_INCLUDE"); dir != "" {
		searched = []string{dir}
	} else {
		libDir := filepath.Dir(tc.LTOIR)
		searched = []string{
			filepath.Join(libDir, "include"),
			filepath.Join(libDir, "..", "include"),
			filepath.Join(usrRoot, "include"),
		}
	}
	for _, dir := range searched {
		if _, err := os.Stat(filepath.Join(dir, wrapper)); err == nil {
			tc.Include = dir
			return tc, nil
		}
	}
	return Toolchain{}, fmt.Errorf("nccldev: %s not found in %s; set NCCLDEV_INCLUDE to the directory holding it: %w",
		wrapper, strings.Join(searched, ", "), cuda.ErrUnsupported)
}

// HeaderName is the name a kernel source includes to use the NCCL device
// API: #include "nccldev.h".
const HeaderName = "nccldev.h"

// GinBackendMaskAll is NCCL_GIN_BACKEND_MASK_ALL (0x3c), enabling all
// compiled-in GIN device backends (PROXY, GDAKI, GPI, EFA_GDA) when
// initializing an ncclGin_C context in device code.
const GinBackendMaskAll = 0x3c

// header is the in-memory nccldev.h. NVRTC rejects functions explicitly
// marked __host__, and nccl.h, which the device headers include, declares
// several; __host__ is defined away while the NCCL headers are read.
//
// NCCL_OS_LINUX is defined so nccl_device/impl/gin__types.h and
// barrier__funcs.h include the GIN session and barrier headers under NVRTC,
// which does not predefine host OS macros.
//
// The headers define some device functions that libnccl_device.ltoir also
// defines, and with the wrapper's default (empty) NCCL_DEVICE_INLINE both
// copies have external linkage and nvJitLink reports them multiply
// defined. Defining __NCCL_DEVICE_LTOIR_LIB__ makes the wrapper spell
// NCCL_DEVICE_INLINE as __device__ __inline_hint__, and __inline_hint__ is
// redefined as GNU extern inline, so the header copies are used for
// inlining and never emitted. Declarations in core.h and gin.h that carry
// NCCL_IR_EXTERN_C have their definitions in libnccl_device.ltoir rather
// than the headers, so readHeaders rewrites their NCCL_DEVICE_INLINE to
// __device__.
//
// In libnccl_device.ltoir, NCCL_IR_EXTERN_C is empty, so the wrapper
// functions have C++ linkage; the declarations here match.
const header = `#pragma once
#ifndef NCCL_OS_LINUX
#define NCCL_OS_LINUX 1
#endif
#undef __host__
#define __host__
#undef __inline_hint__
#define __inline_hint__ inline __attribute__((gnu_inline))
#define __NCCL_DEVICE_LTOIR_LIB__ 1
#include <nccl_device_wrapper.h>
#undef __NCCL_DEVICE_LTOIR_LIB__
#undef __inline_hint__
#define __inline_hint__ __attribute__((nv_inline_hint))
#undef __host__
#define __host__ __location__(host)
` + TableSource

// shims stand in for C library headers NVRTC does not provide. The NCCL
// device headers include them but use only fixed-width integers and type
// traits on the device path.
var shims = map[string]string{
	"stdint.h": `#pragma once
#include <cuda/std/cstdint>
using cuda::std::int8_t; using cuda::std::int16_t; using cuda::std::int32_t; using cuda::std::int64_t;
using cuda::std::uint8_t; using cuda::std::uint16_t; using cuda::std::uint32_t; using cuda::std::uint64_t;
using cuda::std::intptr_t; using cuda::std::uintptr_t;
`,
	"stddef.h":       "#pragma once\n#include <cuda/std/cstddef>\n",
	"limits.h":       "#pragma once\n#include <cuda/std/climits>\n",
	"stdbool.h":      "#pragma once\n",
	"stdlib.h":       "#pragma once\n",
	"cassert":        "#pragma once\n",
	"assert.h":       "#pragma once\n",
	"cuda_runtime.h": "#pragma once\n",
	"type_traits":    "#pragma once\n#include <cuda/std/type_traits>\nnamespace std { using namespace cuda::std; }\n",
	"algorithm": `#pragma once
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__algorithm/max.h>
namespace std { using cuda::std::min; using cuda::std::max; }
`,
}

// options returns the NVRTC options that make the NCCL headers available
// as in-memory headers, so that the compile cache key covers them.
func (tc Toolchain) options() ([]nvrtc.Option, error) {
	headers, err := readHeaders(os.DirFS(tc.Include))
	if err != nil {
		return nil, err
	}
	opts := []nvrtc.Option{nvrtc.WithHeader(HeaderName, header)}
	for name, content := range shims {
		opts = append(opts, nvrtc.WithHeader(name, content))
	}
	for name, content := range headers {
		opts = append(opts, nvrtc.WithHeader(name, content))
	}
	return opts, nil
}

var quoted = regexp.MustCompile(`(?m)^\s*#\s*include\s*"([^"]+)"`)

// readHeaders reads nccl.h, nccl_device_wrapper.h and the nccl_device
// tree from fsys, keyed by path. NVRTC looks up an in-memory header by the
// name an #include spells, not relative to the including header, so each
// quoted include that names a file relative to its includer is added
// under that spelling too. Two spellings that name different files are an
// error.
func readHeaders(fsys fs.FS) (map[string]string, error) {
	names := []string{"nccl.h", "nccl_device_wrapper.h"}
	err := fs.WalkDir(fsys, "nccl_device", func(name string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		switch path.Ext(name) {
		case ".h", ".cuh", ".hpp":
			names = append(names, name)
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("nccldev: read headers: %w", err)
	}
	files := make(map[string]string)
	for _, name := range names {
		data, err := fs.ReadFile(fsys, name)
		if err != nil {
			return nil, fmt.Errorf("nccldev: read headers: %w", err)
		}
		s := strings.ReplaceAll(string(data), "NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE", "NCCL_IR_EXTERN_C __device__")
		if name == "nccl_device/gin.h" {
			// libnccl_device.ltoir is compiled by nvcc on LP64 Linux where
			// glibc's uint64_t is unsigned long ('m' in Itanium C++ ABI
			// mangling), whereas NVRTC's <cuda/std/cstdint> aliases uint64_t
			// to unsigned long long ('y').
			s = strings.ReplaceAll(s, "uint64_t", "unsigned long")
		}
		files[name] = s
	}
	headers := maps.Clone(files)
	alias := make(map[string]string) // spelling -> file
	for _, name := range names {
		for _, m := range quoted.FindAllStringSubmatch(files[name], -1) {
			spelled := m[1]
			target := path.Join(path.Dir(name), spelled)
			if _, ok := files[target]; !ok || target == spelled {
				continue
			}
			if prev, ok := alias[spelled]; ok && prev != target {
				return nil, fmt.Errorf("nccldev: include %q names both %s and %s", spelled, prev, target)
			}
			if _, ok := files[spelled]; ok {
				return nil, fmt.Errorf("nccldev: include %q in %s names %s, not the file of that name", spelled, name, target)
			}
			alias[spelled] = target
			headers[spelled] = files[target]
		}
	}
	return headers, nil
}

// CompileAndLink compiles CUDA source to LTO-IR for arch, a physical
// target such as "sm_121a", and links it with the NCCL device library
// into a CUBIN. The source includes [HeaderName] to call the NCCL device
// API (ncclDevComm_Rank, ncclLsaBarrierSessionInit and the rest of
// nccl_device_wrapper.h) and the window table accessors of [TableSource].
// Further options are passed to NVRTC.
func (tc Toolchain) CompileAndLink(src, arch string, opts ...nvrtc.Option) ([]byte, error) {
	sm, ok := strings.CutPrefix(arch, "sm_")
	if !ok || sm == "" {
		return nil, fmt.Errorf("nccldev: architecture %q is not sm_*", arch)
	}
	hdrs, err := tc.options()
	if err != nil {
		return nil, err
	}
	// The NCCL headers include libcu++ (cuda/atomic), which the
	// toolkit keeps under include/cccl.
	inc := nvrtc.ToolkitIncludeDir()
	if inc == "" {
		return nil, fmt.Errorf("nccldev: no CUDA toolkit include directory: %w", cuda.ErrUnsupported)
	}
	all := append(hdrs,
		nvrtc.WithName("nccldev_kernel.cu"),
		nvrtc.WithFlag("--gpu-architecture=compute_"+sm),
		nvrtc.WithOutput(nvrtc.OutputLTOIR),
		nvrtc.WithStandard("c++17"),
		nvrtc.WithDefaultDevice(),
		nvrtc.WithIncludePaths(inc, filepath.Join(inc, "cccl")),
	)
	cm, err := nvrtc.Compile(src, append(all, opts...)...)
	if err != nil {
		return nil, fmt.Errorf("nccldev: compile: %w", err)
	}
	in, err := compile_nvjitlink.InputFromArtifact("nccldev_kernel.ltoir", cm)
	if err != nil {
		return nil, fmt.Errorf("nccldev: %w", err)
	}
	inputs := []compile_nvjitlink.Input{in}
	if tc.LTOIR != "" {
		lib, err := os.ReadFile(tc.LTOIR)
		if err != nil {
			return nil, fmt.Errorf("nccldev: read device library: %w", err)
		}
		inputs = append(inputs, compile_nvjitlink.Input{Name: filepath.Base(tc.LTOIR), Kind: nvjitlink.InputLtoir, Data: lib})
	}
	res, err := compile_nvjitlink.Link(inputs, "-arch="+arch, "-lto")
	if err != nil {
		return nil, fmt.Errorf("nccldev: %w", err)
	}
	return res.CUBIN, nil
}
