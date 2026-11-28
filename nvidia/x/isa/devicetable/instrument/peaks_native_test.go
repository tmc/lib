package instrument

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestMeasurePeakFLOPSNative(t *testing.T) {
	if os.Getenv("DEVICETABLE_MEASURE_SM103") != "1" {
		t.Skip("native qualification pending")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("GPU_LOCK_HELD is required")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	run := func(name string, args ...string) []byte {
		t.Helper()
		b, err := exec.CommandContext(ctx, name, args...).CombinedOutput()
		if err != nil {
			t.Fatalf("%s: %v\n%s", name, err, b)
		}
		return b
	}
	t.Logf("nvidia-smi:\n%s", run("nvidia-smi", "-L"))
	nvcc := run("nvcc", "--version")
	t.Logf("nvcc:\n%s", nvcc)
	t.Logf("ptxas:\n%s", run("ptxas", "--version"))
	rev := run("git", "rev-parse", "HEAD")
	dir := t.TempDir()
	source := filepath.Join(dir, "peaks.cu")
	if err := os.WriteFile(source, []byte("#include <cuda_runtime.h>\n"+peakFMA()+peakMMA()+peakDriver), 0600); err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(dir, "peaks")
	t.Logf("compile:\n%s", run("nvcc", "-gencode=arch=compute_103a,code=sm_103a", "-O3", "-Xptxas=-v", source, "-o", bin))
	raw := run(bin)
	var native struct {
		Name    string
		SMs     int
		Driver  int
		Runtime int
		FP32    []float64
		BF16    []float64
	}
	if err := json.Unmarshal(raw, &native); err != nil {
		t.Fatalf("decode native samples: %v\n%s", err, raw)
	}
	measurement := func(ms []float64, iters int, tensor bool) PeakFLOPSMeasurement {
		m := PeakFLOPSMeasurement{Grid: native.SMs * 4, Block: peakBlock, Iters: iters}
		m.FLOPsPerLaunch = peakFLOPs(m.Grid, iters, tensor)
		if tensor {
			m.M, m.N, m.K, m.Opcode = mmaM, mmaN, mmaK, "tcgen05.mma"
		}
		for _, v := range ms {
			m.Samples = append(m.Samples, float64(m.FLOPsPerLaunch)/v/1e9)
		}
		m.Min, m.Median, m.Max, _ = peakStats(m.Samples)
		return m
	}
	r := PeakFLOPSReceipt{
		Schema: peakSchema, Arch: "sm_103a", DeviceName: native.Name, SMCount: native.SMs,
		DriverVersion: string(run("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader")),
		CUDAVersion:   versionText(native.Runtime), NVCCVersion: string(nvcc), GitRev: string(rev),
		FP32: measurement(native.FP32, 4096, false), BF16: measurement(native.BF16, 4096, true),
	}
	r.GitRev = strings.TrimSpace(r.GitRev)
	r.DriverVersion = strings.TrimSpace(strings.SplitN(r.DriverVersion, "\n", 2)[0])
	r.NVCCVersion = strings.TrimSpace(r.NVCCVersion)
	if err := r.Validate(); err != nil {
		t.Fatal(err)
	}
	out := os.Getenv("DEVICETABLE_RECEIPT_OUT")
	if out == "" {
		f, err := os.CreateTemp("", "devicetable-peak-flops-*.json")
		if err != nil {
			t.Fatal(err)
		}
		out = f.Name()
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
	data, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(out, append(data, '\n'), 0600); err != nil {
		t.Fatal(err)
	}
	t.Logf("%s %s / %d SMs / FP32 %.2f TFLOPS / BF16 %.2f TFLOPS / receipt %s",
		r.DeviceName, r.Arch, r.SMCount, r.FP32.Median, r.BF16.Median, out)
}

func versionText(v int) string {
	if v <= 0 {
		return ""
	}
	return fmt.Sprintf("%d.%d", v/1000, v%1000/10)
}

const peakDriver = `
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#define CUDA(call) do { cudaError_t e=(call); if(e!=cudaSuccess) { \
  fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e)); exit(1); } } while(0)
int main() {
  int devices, driver, runtime;
  cudaDeviceProp p;
  CUDA(cudaGetDeviceCount(&devices));
  if (devices != 1) { fprintf(stderr,"expected one visible GPU\n"); return 1; }
  CUDA(cudaGetDeviceProperties(&p, 0));
  if (p.major!=10 || p.minor!=3 || (strcmp(p.name,"NVIDIA GB300") && strcmp(p.name,"NVIDIA GB300 Max-Q"))) {
    fprintf(stderr,"unexpected device: %s sm_%d%d\n",p.name,p.major,p.minor); return 1;
  }
  CUDA(cudaDriverGetVersion(&driver));
  CUDA(cudaRuntimeGetVersion(&runtime));
  const int grid=p.multiProcessorCount*4, block=256, iters=4096, burst=8, samples=7;
  float *out;
  CUDA(cudaMalloc(&out, grid*block*sizeof(float)));
  cudaEvent_t start, end;
  CUDA(cudaEventCreate(&start));
  CUDA(cudaEventCreate(&end));
  printf("{\"Name\":\"%s\",\"SMs\":%d,\"Driver\":%d,\"Runtime\":%d",p.name,p.multiProcessorCount,driver,runtime);
  for (int tensor=0; tensor!=2; ++tensor) {
    auto launch = [&] {
      if (tensor) bf16<<<grid,block>>>(out,iters);
      else fp32<<<grid,block>>>(out,iters,0.9999f,0.0001f);
    };
    for (int i=0; i<3; ++i) launch();
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    float check;
    for (int j=0; j<grid; ++j) {
      CUDA(cudaMemcpy(&check, out+(tensor ? j : j*block), sizeof(float), cudaMemcpyDeviceToHost));
      if (!std::isfinite(check) || check <= 0 || (tensor && check!=16.0f*iters)) {
        fprintf(stderr,"output check failed (%d, block %d): %g\n", tensor, j, check); return 1;
      }
    }
    printf(",\"%s\":[",tensor ? "BF16" : "FP32");
    for (int s=0; s<samples; ++s) {
      CUDA(cudaEventRecord(start));
      for (int i=0; i<burst; ++i) launch();
      CUDA(cudaGetLastError());
      CUDA(cudaEventRecord(end));
      CUDA(cudaEventSynchronize(end));
      float ms;
      CUDA(cudaEventElapsedTime(&ms,start,end));
      printf("%s%.9g",s ? "," : "",ms/burst);
    }
    printf("]");
  }
  printf("}\n");
  CUDA(cudaEventDestroy(start));
  CUDA(cudaEventDestroy(end));
  CUDA(cudaFree(out));
}
`
