package tcgen05

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func requireCLCNative(t *testing.T) {
	t.Helper()
	if os.Getenv("TCGEN05_CLC_NATIVE") != "1" {
		t.Skip("set TCGEN05_CLC_NATIVE=1 to run CLC native qualification")
	}
	if os.Getenv("GPU_LOCK_HELD") != "1" {
		t.Fatal("CLC native qualification requires GPU_LOCK_HELD=1 inside gpu-lock")
	}
}

func clcCommand(t *testing.T, name string, args ...string) (string, error) {
	t.Helper()
	path, err := exec.LookPath(name)
	if err != nil {
		t.Fatalf("CLC native tool %s: %v", name, err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, path, args...).CombinedOutput()
	return string(out), err
}

func clcRun(t *testing.T, name string, args ...string) string {
	t.Helper()
	out, err := clcCommand(t, name, args...)
	if err != nil {
		t.Fatalf("%s %v: %v\n%s", name, args, err, out)
	}
	return out
}

func clcCheckSASS(t *testing.T, cubin, opcode string) {
	t.Helper()
	sass := clcRun(t, "nvdisasm", cubin)
	count := strings.Count(sass, opcode)
	if count == 0 {
		t.Fatalf("nvdisasm did not report %s", opcode)
	}
	t.Logf("SASS %s count=%d", opcode, count)
}

func TestCLCFullGridNative(t *testing.T) {
	requireCLCNative(t)
	for _, tool := range []string{"nvcc", "ptxas", "nvdisasm"} {
		t.Logf("%s version:\n%s", tool, clcRun(t, tool, "--version"))
	}
	t.Logf("driver/GPU: %s", clcRun(t, "nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"))
	dir := t.TempDir()
	src := filepath.Join("testdata", "clc_ab.cu")
	cubin := filepath.Join(dir, "clc_ab.cubin")
	bin := filepath.Join(dir, "clc_ab")
	clcRun(t, "nvcc", "-arch=sm_103a", "-O3", "--cubin", src, "-o", cubin)
	clcCheckSASS(t, cubin, "UGETNEXTWORKID.SELFCAST")
	clcRun(t, "nvcc", "-arch=sm_103a", "-O3", src, "-o", bin)
	out := clcRun(t, bin)
	t.Logf("unprofiled A/B/C:\n%s", out)
	if !strings.Contains(out, "CLC native exact-once and output parity PASS") {
		t.Fatal("native harness omitted its coverage verdict")
	}
	if path := os.Getenv("CUDAPROF_OUT"); path != "" {
		agent := os.Getenv("CUDAPROF_INJECT")
		if agent == "" {
			t.Fatal("set CUDAPROF_INJECT to the CUPTI agent when CUDAPROF_OUT is set")
		}
		trace := clcRun(t, "cudaprof", "capture", "--inject", agent, "-o", path, "--", bin)
		t.Logf("separate capture %s:\n%s", path, trace)
	}
}

const clcMulticastPTX = `.version 8.8
.target %s
.address_size 64

.visible .entry clc_multicast_probe()
.reqnctapercluster 2, 1, 1
{
    .shared .align 16 .b8 response[16];
    .shared .align 8 .b64 barrier;
    .reg .b32 r, b;
    mov.u32 r, response;
    mov.u32 b, barrier;
    clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [r], [b];
    ret;
}
`

func TestCLCMulticastProbeNative(t *testing.T) {
	requireCLCNative(t)
	t.Logf("ptxas version:\n%s", clcRun(t, "ptxas", "--version"))
	for _, arch := range []string{"sm_100a", "sm_103a"} {
		t.Run(arch, func(t *testing.T) {
			dir := t.TempDir()
			ptx, cubin := filepath.Join(dir, "probe.ptx"), filepath.Join(dir, "probe.cubin")
			if err := os.WriteFile(ptx, []byte(fmt.Sprintf(clcMulticastPTX, arch)), 0600); err != nil {
				t.Fatal(err)
			}
			out, err := clcCommand(t, "ptxas", "--gpu-name", arch, ptx, "-o", cubin)
			if err != nil {
				t.Logf("%s multicast rejected: %v\n%s", arch, err, out)
				if arch != "sm_103a" || !strings.Contains(out, "multicast") ||
					!strings.Contains(out, "sm_103") {
					t.Fatal("unexpected assembler rejection")
				}
				return
			}
			t.Logf("%s multicast assembled:\n%s", arch, out)
			clcCheckSASS(t, cubin, "UGETNEXTWORKID.BROADCAST")
		})
	}
}
