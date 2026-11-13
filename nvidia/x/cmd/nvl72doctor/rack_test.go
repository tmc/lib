package main

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudasass"
)

// statuses returns check name -> status.
func checkStatus(cs []KernelCheck) map[string]string {
	m := map[string]string{}
	for _, c := range cs {
		m[c.Name] = c.Status
	}
	return m
}

func cudaKernel(src string) kernel {
	return kernel{name: "k", emit: func(string) (string, int, bool, error) { return src, 0, true, nil }}
}

// TestCheckKernel checks each per-kernel check against constructed
// compiler results and a cubin nvcc 13.5 built for sm_103a. No compiler
// runs; the disassembler is absent, so the SASS check reports not_run.
func TestCheckKernel(t *testing.T) {
	cubin := cubinFixture(t, "sm_103a")
	clean := Compile{Entries: 1, MaxRegisters: 8}
	const bounded = `extern "C" __global__ void k(float* x) { x[threadIdx.x] = 0.f; }`
	const spinning = `extern "C" __global__ void k(unsigned* p) { while (*(volatile unsigned*)p == 0) {} }`
	tests := []struct {
		name  string
		k     kernel
		arch  string
		c     Compile
		check string
		want  string
	}{
		{"clean", cudaKernel(bounded), "sm_103a", clean, "spills", "pass"},
		{"spills", cudaKernel(bounded), "sm_103a", Compile{Entries: 1, SpillBytes: 8}, "spills", "fail"},
		{"shared fits", cudaKernel(bounded), "sm_103a", Compile{Entries: 1, StaticShared: 1 << 10, DynamicShared: 226 << 10}, "shared", "pass"},
		{"shared over", cudaKernel(bounded), "sm_103a", Compile{Entries: 1, StaticShared: 2 << 10, DynamicShared: 226 << 10}, "shared", "fail"},
		{"target", cudaKernel(bounded), "sm_103a", clean, "target", "pass"},
		{"target mislabelled", cudaKernel(bounded), "sm_100a", clean, "target", "fail"},
		{"toolchain", cudaKernel(bounded), "sm_103a", clean, "toolchain", "pass"},
		{"waits bounded", cudaKernel(bounded), "sm_103a", clean, "waits", "pass"},
		{"waits unbounded", cudaKernel(spinning), "sm_103a", clean, "waits", "fail"},
		{"waits ptx", kernel{name: "k", ptx: true, waits: fabricWaits}, "sm_103a", clean, "waits", "declared"},
		{"sass without nvdisasm", cudaKernel(bounded), "sm_103a", clean, "sass", "not_run"},
		{"contract", cudaKernel(bounded), "sm_103a", clean, "contract", "not_run"},
		{"compile error", cudaKernel(bounded), "sm_103a", Compile{Error: "nvcc exit 1"}, "compile", "fail"},
	}
	dis := cudasass.Disassembler{Path: filepath.Join(t.TempDir(), "nvdisasm")}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := &CubinManifest{Target: tt.arch}
			got := checkStatus(checkKernel(context.Background(), dis, tt.k, tt.arch, tt.c, build{cubin: cubin}, m))
			if got[tt.check] != tt.want {
				t.Errorf("%s = %q, want %q (all: %v)", tt.check, got[tt.check], tt.want, got)
			}
		})
	}
}

// TestCheckKernelToolkitMismatch puts two toolkits in one set.
func TestCheckKernelToolkitMismatch(t *testing.T) {
	m := &CubinManifest{Target: "sm_103a", Toolkit: "Cuda compilation tools, release 13.4, V13.4.1"}
	got := checkStatus(checkKernel(context.Background(), cudasass.Disassembler{Path: "/nonexistent"}, cudaKernel(`extern "C" __global__ void k() {}`), "sm_103a",
		Compile{Entries: 1}, build{cubin: cubinFixture(t, "sm_103a")}, m))
	if got["toolchain"] != "fail" {
		t.Errorf("toolchain = %q, want fail", got["toolchain"])
	}
}

// nvccForTest returns a CUDA 13.5 nvcc, or skips: the build tests need
// a toolkit, not a GPU.
func nvccForTest(t *testing.T) string {
	t.Helper()
	nvcc := os.Getenv("NVL72DOCTOR_NVCC")
	if nvcc == "" {
		nvcc = "/usr/local/cuda-13.5/bin/nvcc"
	}
	if _, err := exec.LookPath(nvcc); err != nil {
		t.Skipf("no CUDA 13.5 nvcc at %s (set NVL72DOCTOR_NVCC): %v", nvcc, err)
	}
	return nvcc
}

// TestBuildCubins builds the rack kernel list for sm_103a and the sm_121a
// control set with the toolkit, and checks the manifests and the plan.
func TestBuildCubins(t *testing.T) {
	nvcc := nvccForTest(t)
	dir := t.TempDir()
	ms, err := buildCubins(context.Background(), nvcc, dir, []string{"sm_103a", "sm_121a"}, 5*time.Minute)
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range ms {
		if m.Status != "pass" || !strings.Contains(m.Toolkit, "release 13.5") {
			t.Errorf("%s: status %s, toolkit %q", m.Target, m.Status, m.Toolkit)
		}
		launched := 0
		for _, c := range m.Cubins {
			if c.Launched {
				launched++
			}
			st := checkStatus(c.Checks)
			for _, name := range []string{"compile", "spills", "shared", "target", "toolchain", "sass"} {
				if st[name] != "pass" {
					t.Errorf("%s %s: %s %s", m.Target, c.Kernel, name, st[name])
				}
			}
			b, err := os.ReadFile(filepath.Join(dir, m.Target, c.File))
			if err != nil {
				t.Fatal(err)
			}
			if v := holds(b, []string{dir}); v != "" {
				t.Errorf("%s %s: cubin holds the build directory", m.Target, c.Kernel)
			}
		}
		if launched != 4*len(fabricSizes) {
			t.Errorf("%s: %d launched kernels built, want %d", m.Target, launched, 4*len(fabricSizes))
		}
		if len(m.NoDevice) != 1 || m.NoDevice[0].Kernel != "rack_fanout" {
			t.Errorf("%s: no-device list %+v", m.Target, m.NoDevice)
		}
	}
	data, err := os.ReadFile(filepath.Join(dir, "sm_103a", "cubins.json"))
	if err != nil {
		t.Fatal(err)
	}
	var m CubinManifest
	if err := json.Unmarshal(data, &m); err != nil || m.Target != "sm_103a" {
		t.Fatalf("cubins.json: %v, target %q", err, m.Target)
	}
	p, err := preflightCubins(filepath.Join(dir, "sm_103a"), devices(4, 10, 3, nil), 13000, nil, false, "driver")
	if err != nil || p.Status != "PASS" {
		t.Errorf("preflight on constructed gb300: %v %+v", err, p)
	}
	p, err = preflightCubins(filepath.Join(dir, "sm_121a"), devices(4, 10, 3, nil), 13000, nil, true, "driver")
	if err != nil || p.Status != "PASS" {
		t.Errorf("control on constructed gb300: %v %+v", err, p)
	}
}

// TestSpillGate compiles a kernel whose launch bounds cap it at 32
// registers, and the same kernel without the cap as the control. With
// nvcc 13.5 for sm_103a the capped kernel spills 236 bytes and the
// uncapped one uses 72 registers and spills none.
func TestSpillGate(t *testing.T) {
	nvcc := nvccForTest(t)
	const body = `(const float* x, float* y) {
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = x[threadIdx.x + i * 1024];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++)
#pragma unroll
        for (int j = 0; j < 16; j++) s += v[i] * v[15 - j] * (float)(i ^ j);
    y[threadIdx.x] = s;
}
`
	for _, tt := range []struct {
		name, bounds, want string
	}{
		{"capped", "__launch_bounds__(1024, 2) ", "fail"},
		{"uncapped", "", "pass"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			k := cudaKernel(`extern "C" __global__ void ` + tt.bounds + `spill` + body)
			k.name = "spill_" + tt.name
			c, b, ok := compileKernel(context.Background(), nvcc, t.TempDir(), k, "sm_103a", 5*time.Minute)
			if !ok || c.Error != "" {
				t.Fatalf("compile: %v %s", ok, c.Error)
			}
			got := checkStatus(checkKernel(context.Background(), cudasass.Disassembler{Path: filepath.Join(filepath.Dir(nvcc), "nvdisasm")}, k, "sm_103a", c, b, &CubinManifest{}))
			if got["spills"] != tt.want {
				t.Errorf("spills = %s, want %s (%d bytes)", got["spills"], tt.want, c.SpillBytes)
			}
		})
	}
}
