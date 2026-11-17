package lower

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	cudahostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// emuNativeEnv, when "1", makes runProgram run each program on the GPU
// instead of in cudahostemu: the same source, launch and buffers, built
// with nvcc for the local device. A test that compares an emulated kernel
// with a float64 reference then checks the native kernel against the same
// reference. It runs only under gpu-lock.
const emuNativeEnv = "CUDA_EGRAPH_EMU_NATIVE"

// nativeMain is the host side of a native program: it copies each buffer
// from <name>.bin to the device, runs the launch, and writes each buffer
// back to <name>.out.
const nativeMain = `
#include <cstdio>
#include <cstdlib>
#include <vector>
#define eg_emu_launch(grid, block, smem, kernel, ...) kernel<<<grid, block, smem>>>(__VA_ARGS__)
static std::vector<unsigned char> eg_nat_read(const char* name) {
    FILE* f = fopen(name, "rb"); if (!f) { perror(name); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<unsigned char> b(n);
    if (fread(b.data(), 1, n, f) != (size_t)n) exit(2);
    fclose(f);
    return b;
}
static void* eg_nat_dev(const std::vector<unsigned char>& h) {
    void* p;
    if (cudaMalloc(&p, h.size() ? h.size() : 1) != cudaSuccess) exit(3);
    if (cudaMemcpy(p, h.data(), h.size(), cudaMemcpyHostToDevice) != cudaSuccess) exit(3);
    return p;
}
static void eg_nat_write(const char* name, const void* d, std::vector<unsigned char>& h) {
    if (cudaMemcpy(h.data(), d, h.size(), cudaMemcpyDeviceToHost) != cudaSuccess) exit(5);
    FILE* f = fopen(name, "wb");
    if (!f || fwrite(h.data(), 1, h.size(), f) != h.size()) exit(2);
    fclose(f);
}
`

// runProgramNative runs p on the GPU and returns its buffers after the
// launch, as runProgramOnce does for the emulator.
func runProgramNative(t *testing.T, p cudahostemu.Program) (map[string][]byte, error) {
	t.Helper()
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("%s=1 but %v: run under gpu-lock", emuNativeEnv, err)
	}
	if p.Mock {
		return nil, fmt.Errorf("native run: the SGLang mock is host-only")
	}
	nvcc, cudaVer := cudatest.NVCC(t)
	target := hopperNativeArch(t)
	dir := t.TempDir()

	var b strings.Builder
	b.WriteString(Prelude)
	b.WriteString(nativeMain)
	b.WriteString("#line 1 \"source\"\n")
	b.WriteString(p.Source)
	b.WriteString("\n#line 1 \"main\"\nint main() {\n")
	for _, buf := range p.Buffers {
		fmt.Fprintf(&b, "    auto eg_nat_h_%s = eg_nat_read(%q);\n", buf.Name, buf.Name+".bin")
		fmt.Fprintf(&b, "    auto* %s = reinterpret_cast<%s*>(eg_nat_dev(eg_nat_h_%s));\n", buf.Name, buf.CType, buf.Name)
	}
	fmt.Fprintf(&b, "    %s;\n", p.Launch)
	b.WriteString("    cudaError_t err = cudaDeviceSynchronize();\n")
	b.WriteString("    if (err == cudaSuccess) err = cudaGetLastError();\n")
	b.WriteString("    if (err != cudaSuccess) { fprintf(stderr, \"%s\\n\", cudaGetErrorString(err)); return 4; }\n")
	for _, buf := range p.Buffers {
		fmt.Fprintf(&b, "    eg_nat_write(%q, %s, eg_nat_h_%s);\n", buf.Name+".out", buf.Name, buf.Name)
	}
	b.WriteString("    return 0;\n}\n")

	cu := filepath.Join(dir, "main.cu")
	bin := filepath.Join(dir, "main")
	if err := os.WriteFile(cu, []byte(b.String()), 0o600); err != nil {
		return nil, err
	}
	for _, buf := range p.Buffers {
		if err := os.WriteFile(filepath.Join(dir, buf.Name+".bin"), buf.Data, 0o600); err != nil {
			return nil, err
		}
	}
	ctx := testdeadline.Context(t)
	if out, err := testdeadline.Command(ctx, nvcc, "-std=c++17", "-O2", "-arch="+target, cu, "-o", bin).CombinedOutput(); err != nil {
		return nil, fmt.Errorf("nvcc (%s, CUDA %s): %w\n%s", target, cudaVer, testdeadline.Err(ctx, err), out)
	}
	cmd := testdeadline.Command(ctx, bin)
	cmd.Dir = dir
	if out, err := cmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("native run: %w\n%s", testdeadline.Err(ctx, err), out)
	}
	res := make(map[string][]byte, len(p.Buffers))
	for _, buf := range p.Buffers {
		data, err := os.ReadFile(filepath.Join(dir, buf.Name+".out"))
		if err != nil {
			return nil, err
		}
		res[buf.Name] = data
	}
	return res, nil
}
