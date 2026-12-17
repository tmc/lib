package tilesync_test

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxdrf"
	"github.com/tmc/lib/nvidia/x/tile/tilesync"
)

// tileSyncNativeCUDA is a self-contained CUDA C++ qualification harness for
// MegaOps-style per-data-tile semaphore synchronization on real hardware.
//
// It exercises three distinct qualification stages (with distinct non-zero exit
// codes per stage so compile, launch, correctness, and mutant failures never
// alias):
//
//	stage 1 (exit 11): co-resident single-grid Stream-K producer->consumer handoff
//	stage 2 (exit 12): two-stream consumer-first handoff with bounded spin-wait
//	stage 3 (exit 13): starved-consumer mutant must exit cleanly with AbortSpinExhausted
const tileSyncNativeCUDA = `
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// TILESYNC_SPLITS is the number of Stream-K splits, and so of signals, per
// data tile. The consumer waits for it as a constant: a wait for a runtime
// count exits on the semaphore's initial value when the count is 0, and
// then reads the tile having observed no signal (ptxdrf reports no-wait).
#define TILESYNC_SPLITS 2u

static __device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ void signal_tile_gpu(uint32_t* sem) {
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        atomicAdd(sem, 1u);
    }
}

// wait_tile_gpu_bounded returns nonzero in every thread of the CTA when
// thread 0's bounded spin gave up. The outcome reaches the other threads
// through the barrier (bar.red.or.pred), not shared memory.
static __device__ __forceinline__ int wait_tile_gpu_bounded(const uint32_t* sem, uint32_t target, uint32_t spin_limit) {
    int aborted = 0;
    if (threadIdx.x == 0) {
        uint32_t spins = 0;
        while (ld_acquire_gpu_u32(sem) < target) {
            if (++spins >= spin_limit) {
                aborted = 1;
                break;
            }
        }
    }
    return __syncthreads_or(aborted);
}

// Standalone producer entry for two-stream qualification and ptxdrf verification.
extern "C" __global__ void tilesync_streamk_producer(
    float* __restrict__ data,
    uint32_t* __restrict__ sem,
    int num_tiles,
    int splits_per_tile,
    int tile_elems
) {
    int ktile = blockIdx.x;
    int dtile = ktile / splits_per_tile;
    if (dtile >= num_tiles) return;
    int base = dtile * tile_elems;
    for (int i = threadIdx.x; i < tile_elems; i += blockDim.x) {
        atomicAdd(&data[base + i], 1.0f);
    }
    signal_tile_gpu(&sem[dtile]);
}

// Standalone consumer entry for two-stream qualification and ptxdrf verification.
extern "C" __global__ void tilesync_streamk_consumer(
    const float* __restrict__ data,
    const uint32_t* __restrict__ sem,
    float* __restrict__ out,
    uint32_t* __restrict__ abort_count,
    int num_tiles,
    int tile_elems,
    uint32_t spin_limit
) {
    int dtile = blockIdx.x;
    if (dtile >= num_tiles) return;
    if (wait_tile_gpu_bounded(&sem[dtile], TILESYNC_SPLITS, spin_limit)) {
        if (threadIdx.x == 0) atomicAdd(abort_count, 1u);
        return;
    }
    // The tile is written while this kernel runs, so it is not read-only
    // for the kernel's lifetime: load it through L2 (ld.global.cg), not
    // the non-coherent read-only path that const __restrict__ selects.
    int base = dtile * tile_elems;
    for (int i = threadIdx.x; i < tile_elems; i += blockDim.x) {
        out[base + i] = __ldcg(&data[base + i]) * 2.0f;
    }
}

// Co-resident single-grid kernel: lower CTAs produce Stream-K splits, upper CTAs consume.
extern "C" __global__ void tilesync_coresident_kernel(
    float* __restrict__ data,
    uint32_t* __restrict__ sem,
    float* __restrict__ out,
    uint32_t* __restrict__ abort_count,
    int num_tiles,
    int tile_elems,
    uint32_t spin_limit
) {
    int prod_ctas = num_tiles * (int)TILESYNC_SPLITS;
    int bid = blockIdx.x;
    if (bid < prod_ctas) {
        int dtile = bid / (int)TILESYNC_SPLITS;
        int base = dtile * tile_elems;
        for (int i = threadIdx.x; i < tile_elems; i += blockDim.x) {
            atomicAdd(&data[base + i], 1.0f);
        }
        signal_tile_gpu(&sem[dtile]);
    } else {
        int dtile = bid - prod_ctas;
        if (dtile >= num_tiles) return;
        if (wait_tile_gpu_bounded(&sem[dtile], TILESYNC_SPLITS, spin_limit)) {
            if (threadIdx.x == 0) atomicAdd(abort_count, 1u);
            return;
        }
        int base = dtile * tile_elems;
        for (int i = threadIdx.x; i < tile_elems; i += blockDim.x) {
            out[base + i] = __ldcg(&data[base + i]) * 2.0f;
        }
    }
}

static int check_cuda(cudaError_t err, const char* what, int code) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(err));
        return code;
    }
    return 0;
}

int main(void) {
    cudaDeviceProp prop;
    int rc = check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties", 10);
    if (rc) return rc;
    int driver_ver = 0;
    rc = check_cuda(cudaDriverGetVersion(&driver_ver), "cudaDriverGetVersion", 10);
    if (rc) return rc;
    printf("DEVICE=%s SM=%d%d MULTIPROCESSORS=%d DRIVER_API=%d\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, driver_ver);

    const int num_tiles = 8;
    const int splits_per_tile = (int)TILESYNC_SPLITS;
    const int tile_elems = 128;
    const int total_elems = num_tiles * tile_elems;
    const uint32_t spin_limit = 1u << 20;

    float *d_data = NULL, *d_out = NULL;
    uint32_t *d_sem = NULL, *d_abort = NULL;
    if ((rc = check_cuda(cudaMalloc(&d_data, total_elems * sizeof(float)), "malloc data", 10))) return rc;
    if ((rc = check_cuda(cudaMalloc(&d_out, total_elems * sizeof(float)), "malloc out", 10))) return rc;
    if ((rc = check_cuda(cudaMalloc(&d_sem, num_tiles * sizeof(uint32_t)), "malloc sem", 10))) return rc;
    if ((rc = check_cuda(cudaMalloc(&d_abort, sizeof(uint32_t)), "malloc abort", 10))) return rc;

    float h_out[total_elems];
    uint32_t h_abort = 0;
    cudaEvent_t ev_start, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    // Stage 1: Co-resident single-grid Stream-K handoff.
    cudaMemset(d_data, 0, total_elems * sizeof(float));
    cudaMemset(d_out, 0, total_elems * sizeof(float));
    cudaMemset(d_sem, 0, num_tiles * sizeof(uint32_t));
    cudaMemset(d_abort, 0, sizeof(uint32_t));

    cudaEventRecord(ev_start, 0);
    tilesync_coresident_kernel<<<num_tiles * splits_per_tile + num_tiles, 64>>>(
        d_data, d_sem, d_out, d_abort, num_tiles, tile_elems, spin_limit);
    cudaEventRecord(ev_stop, 0);
    if ((rc = check_cuda(cudaDeviceSynchronize(), "stage1 sync", 11))) return rc;
    float ms1 = 0.0f;
    cudaEventElapsedTime(&ms1, ev_start, ev_stop);
    cudaMemcpy(h_out, d_out, total_elems * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_abort, d_abort, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (h_abort != 0) {
        fprintf(stderr, "stage1 unexpected spin abort count=%u\n", h_abort);
        return 11;
    }
    const float want = (float)splits_per_tile * 2.0f;
    for (int i = 0; i < total_elems; i++) {
        if (h_out[i] != want) {
            fprintf(stderr, "stage1 mismatch at %d: got=%f want=%f\n", i, h_out[i], want);
            return 11;
        }
    }
    printf("STAGE1_CORESIDENT_US=%.2f ABORTS=%u\n", ms1 * 1000.0f, h_abort);

    // Stage 2: Separate-stream small-grid producer->consumer handoff.
    //
    // Load both entries before launching either (CUDA Programming Guide,
    // Lazy Loading). With lazy loading, the default on Linux since CUDA
    // 12.2, a kernel is loaded at its first launch, and the load can wait
    // for the kernels already running. The consumer launches first and
    // spins on the producer, so the producer's load would outlast every
    // consumer's spin budget and each tile would abort.
    cudaFuncAttributes fattr;
    if ((rc = check_cuda(cudaFuncGetAttributes(&fattr, tilesync_streamk_producer), "load producer", 12))) return rc;
    if ((rc = check_cuda(cudaFuncGetAttributes(&fattr, tilesync_streamk_consumer), "load consumer", 12))) return rc;
    cudaStream_t s_prod, s_cons;
    cudaStreamCreate(&s_prod);
    cudaStreamCreate(&s_cons);
    cudaMemset(d_data, 0, total_elems * sizeof(float));
    cudaMemset(d_out, 0, total_elems * sizeof(float));
    cudaMemset(d_sem, 0, num_tiles * sizeof(uint32_t));
    cudaMemset(d_abort, 0, sizeof(uint32_t));

    cudaEventRecord(ev_start, s_cons);
    tilesync_streamk_consumer<<<num_tiles, 64, 0, s_cons>>>(
        d_data, d_sem, d_out, d_abort, num_tiles, tile_elems, spin_limit);
    tilesync_streamk_producer<<<num_tiles * splits_per_tile, 64, 0, s_prod>>>(
        d_data, d_sem, num_tiles, splits_per_tile, tile_elems);
    cudaEventRecord(ev_stop, s_cons);
    if ((rc = check_cuda(cudaDeviceSynchronize(), "stage2 sync", 12))) return rc;
    float ms2 = 0.0f;
    cudaEventElapsedTime(&ms2, ev_start, ev_stop);
    cudaMemcpy(h_out, d_out, total_elems * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_abort, d_abort, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (h_abort != 0) {
        fprintf(stderr, "stage2 unexpected spin abort count=%u\n", h_abort);
        return 12;
    }
    for (int i = 0; i < total_elems; i++) {
        if (h_out[i] != want) {
            fprintf(stderr, "stage2 mismatch at %d: got=%f want=%f\n", i, h_out[i], want);
            return 12;
        }
    }
    printf("STAGE2_STREAMS_US=%.2f ABORTS=%u\n", ms2 * 1000.0f, h_abort);

    // Stage 3: Mutant (consumer launched without producer signal -> must cleanly abort).
    cudaMemset(d_sem, 0, num_tiles * sizeof(uint32_t));
    cudaMemset(d_abort, 0, sizeof(uint32_t));
    tilesync_streamk_consumer<<<num_tiles, 64, 0, s_cons>>>(
        d_data, d_sem, d_out, d_abort, num_tiles, tile_elems, 4096u);
    if ((rc = check_cuda(cudaDeviceSynchronize(), "stage3 mutant sync", 13))) return rc;
    cudaMemcpy(&h_abort, d_abort, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (h_abort != (uint32_t)num_tiles) {
        fprintf(stderr, "stage3 mutant expected %d spin aborts, got %u\n", num_tiles, h_abort);
        return 13;
    }
    printf("STAGE3_MUTANT_ABORTS=%u/%d\n", h_abort, num_tiles);

    cudaStreamDestroy(s_prod);
    cudaStreamDestroy(s_cons);
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaFree(d_data);
    cudaFree(d_out);
    cudaFree(d_sem);
    cudaFree(d_abort);
    return 0;
}
`

// TestNativeTileSyncClosedGateControl verifies the closed-gate default when
// CUDATILESYNC_NATIVE_TEST is unset.
func TestNativeTileSyncClosedGateControl(t *testing.T) {
	if os.Getenv("CUDATILESYNC_NATIVE_TEST") == "1" {
		t.Skip("closed-gate control applies only when CUDATILESYNC_NATIVE_TEST is unset")
	}
	if os.Getenv("CUDATILESYNC_NATIVE_TEST") != "" {
		t.Fatalf("unexpected CUDATILESYNC_NATIVE_TEST=%q, want empty or 1", os.Getenv("CUDATILESYNC_NATIVE_TEST"))
	}
}

// TestNativeTileSyncQualification compiles and runs the tile-semaphore device
// qualification harness on real hardware (e.g. GB10 sm_121a) and verifies the
// compiler-emitted PTX with ptxdrf.CheckTileHandoff.
//
// Enable with CUDATILESYNC_NATIVE_TEST=1 under gpu-lock.
func TestNativeTileSyncQualification(t *testing.T) {
	if os.Getenv("CUDATILESYNC_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: CUDATILESYNC_NATIVE_TEST=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}

	nvcc, ver := cudatest.NVCC(t)
	t.Logf("tilesync native qualification toolchain: nvcc=%s version=%v", nvcc, ver)

	m, err := tilesync.NewStreamK(32, 2)
	if err != nil {
		t.Fatalf("NewStreamK: %v", err)
	}
	g := graph.Granularity{
		Min:                8,
		Alignment:          8,
		Groups:             6,
		IgnoreCoscheduling: true,
	}
	plan, err := graph.ComputePlan("sm_121a", tilesync.DefaultGB10SMs, g, []graph.Spec{
		{Role: graph.RoleCompute, Fraction: 2.0 / 3.0},
		{Role: graph.RoleDecode, Fraction: 1.0 / 3.0},
	})
	if err != nil {
		t.Fatalf("ComputePlan: %v", err)
	}
	if err := tilesync.CheckAdmission(tilesync.Admission{
		Mode:         tilesync.ProgressDisjointGreenSMs,
		GreenPlan:    &plan,
		ProducerRole: graph.RoleCompute,
		ConsumerRole: graph.RoleDecode,
		SpinLimit:    tilesync.DefaultSpinLimit,
	}, m); err != nil {
		t.Fatalf("CheckAdmission: %v", err)
	}

	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatalf("UserHomeDir: %v", err)
	}
	tmpBase := filepath.Join(home, "tmp")
	if err := os.MkdirAll(tmpBase, 0o755); err != nil {
		t.Fatalf("MkdirAll(%s): %v", tmpBase, err)
	}
	dir, err := os.MkdirTemp(tmpBase, "tilesync-native-")
	if err != nil {
		t.Fatalf("MkdirTemp: %v", err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })

	cuPath := filepath.Join(dir, "tilesync_qual.cu")
	ptxPath := filepath.Join(dir, "tilesync_qual.ptx")
	binPath := filepath.Join(dir, "tilesync_qual")
	if err := os.WriteFile(cuPath, []byte(tileSyncNativeCUDA), 0o644); err != nil {
		t.Fatalf("write %s: %v", cuPath, err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	// Stage A: compile to PTX and verify producer->consumer DRF with ptxdrf.
	ptxCmd := exec.CommandContext(ctx, nvcc, "-ptx", "-arch=sm_80", "-o", ptxPath, cuPath)
	var ptxStderr bytes.Buffer
	ptxCmd.Stderr = &ptxStderr
	if err := ptxCmd.Run(); err != nil {
		t.Fatalf("stage A (nvcc -ptx): %v\n%s", err, ptxStderr.String())
	}
	ptxBytes, err := os.ReadFile(ptxPath)
	if err != nil {
		t.Fatalf("stage A (read ptx): %v", err)
	}
	// nvcc names an extern "C" entry's parameters <entry>_param_<n>.
	// Name the tile and semaphore parameters so the check keys on them.
	ptxBytes = []byte(nameParams(string(ptxBytes), map[string]string{
		"tilesync_streamk_producer_param_0": "data",
		"tilesync_streamk_producer_param_1": "sem",
		"tilesync_streamk_consumer_param_0": "data",
		"tilesync_streamk_consumer_param_1": "sem",
	}))
	rep, err := ptxdrf.CheckTileHandoff(ptxBytes, nil, ptxdrf.HandoffOptions{
		ProducerEntry:       "tilesync_streamk_producer",
		ConsumerEntry:       "tilesync_streamk_consumer",
		MinScope:            ptxdrf.ScopeGPU,
		MultiThreadProducer: true,
		MultiThreadConsumer: true,
		SemParam:            "sem",
		DataParam:           "data",
	})
	if err != nil {
		t.Fatalf("stage A (CheckTileHandoff): %v", err)
	}
	if rep.Verdict != ptxdrf.Proved || len(rep.Findings) != 0 {
		// Report, and still run the device stages.
		t.Errorf("stage A (ptxdrf): Verdict=%v Findings=%+v; want Proved with 0 findings", rep.Verdict, rep.Findings)
	}
	t.Logf("stage A ptxdrf: Verdict=%v ProducerScope=%s ConsumerScope=%s", rep.Verdict, rep.ProducerScope, rep.ConsumerScope)

	// Stage B: compile and run device qualification binary.
	buildCmd := exec.CommandContext(ctx, nvcc, "-O2", "-arch=native", "-o", binPath, cuPath)
	var buildStderr bytes.Buffer
	buildCmd.Stderr = &buildStderr
	if err := buildCmd.Run(); err != nil {
		t.Fatalf("stage B (nvcc build): %v\n%s", err, buildStderr.String())
	}
	runCmd := exec.CommandContext(ctx, binPath)
	var runOut, runErr bytes.Buffer
	runCmd.Stdout = &runOut
	runCmd.Stderr = &runErr
	if err := runCmd.Run(); err != nil {
		t.Fatalf("stage B (device run): %v\nstdout:\n%s\nstderr:\n%s", err, runOut.String(), runErr.String())
	}
	out := strings.TrimSpace(runOut.String())
	t.Logf("stage B device output:\n%s", out)
	for _, want := range []string{"STAGE1_CORESIDENT_US=", "STAGE2_STREAMS_US=", "STAGE3_MUTANT_ABORTS=8/8"} {
		if !strings.Contains(out, want) {
			t.Fatalf("stage B missing expected output marker %q in:\n%s", want, fmt.Sprint(out))
		}
	}
}

// nameParams renames the PTX identifiers in names, whole words only.
func nameParams(ptx string, names map[string]string) string {
	return regexp.MustCompile(`[A-Za-z_$%][A-Za-z0-9_$]*`).ReplaceAllStringFunc(ptx, func(id string) string {
		if n, ok := names[id]; ok {
			return n
		}
		return id
	})
}
