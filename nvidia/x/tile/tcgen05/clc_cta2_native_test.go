package tcgen05

import (
	"context"
	"encoding/binary"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/internal/cudatool"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

const clcCTA2NativeEnv = "TCGEN05_CTA2_NATIVE"

// buildCLCCTA2MulticastStructuralPTX returns a minimal 2-CTA (cta_group::2)
// Blackwell PTX 8.8 kernel combining:
//   - cluster launch dimension .reqnctapercluster 2, 1, 1 (cluster_dim = 2),
//   - TMA 2D cluster multicast (cta_mask = 0x3) with mbarrier::complete_tx::bytes,
//   - cooperative tcgen05.mma.cta_group::2 + tcgen05.commit.cta_group::2 multicast,
//   - clusterlaunchcontrol.try_cancel...multicast::cluster::all + query_cancel.
func buildCLCCTA2MulticastStructuralPTX(target string) string {
	return strings.ReplaceAll(`.version 8.8
.target __TARGET__
.address_size 64

.visible .entry clc_cta2_multicast_struct(
    .param .u64 tm_b,
    .param .u64 out_counts,
    .param .u32 num_clusters
)
.reqnctapercluster 2, 1, 1
.reqntid 128, 1, 1
{
    .shared .align 16 .b8 clc_resp[16];
    .shared .align 8 .b64 clc_mbar;
    .shared .align 8 .b64 tma_mbar;
    .shared .align 8 .b64 mma_mbar;
    .shared .align 16 .b8 smem_b[1024];

    .reg .pred %p<6>;
    .reg .b16 %h_mask;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;
    .reg .b128 %q_resp;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %cluster_ctarank;
    mov.u32 %r2, clc_mbar;
    mov.u32 %r3, tma_mbar;
    mov.u32 %r4, mma_mbar;
    mov.u32 %r5, clc_resp;
    mov.u32 %r6, smem_b;
    mov.u16 %h_mask, 3;

    setp.eq.u32 %p0, %r0, 0;
    @%p0 mbarrier.init.shared::cta.b64 [%r2], 1;
    @%p0 mbarrier.init.shared::cta.b64 [%r3], 1;
    @%p0 mbarrier.init.shared::cta.b64 [%r4], 1;
    barrier.cluster.arrive.aligned;
    barrier.cluster.wait.aligned;

    ld.param.u64 %rd0, [tm_b];
    mov.u32 %r7, 0;
    mov.u32 %r8, 0;
    setp.eq.u32 %p1, %r1, 0;
    and.pred %p2, %p0, %p1;

    @%p0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r3], 1024;
    @%p0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r2], 16;
    barrier.cluster.arrive.aligned;
    barrier.cluster.wait.aligned;

    @%p2 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%r6], [%rd0, {%r7, %r8}], [%r3], %h_mask;
    @%p2 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%r5], [%r2];

    @!%p0 bra L_AFTER_TMA;
L_WAIT_TMA:
    mbarrier.try_wait.parity.shared::cta.b64 %p3, [%r3], 0;
    @!%p3 bra L_WAIT_TMA;
L_AFTER_TMA:

    mov.u64 %rd1, 0;
    mov.u64 %rd2, 0;
    mov.u32 %r9, 0;
    mov.u32 %r10, 0;
    setp.ne.b32 %p4, 1, 0;
    @%p2 tcgen05.mma.cta_group::2.kind::tf32 [%r9], %rd1, %rd2, %r10, %p4;
    @%p2 tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r4], %h_mask;

    @!%p0 bra L_AFTER_CLC;
L_WAIT_CLC:
    mbarrier.try_wait.parity.shared::cta.b64 %p5, [%r2], 0;
    @!%p5 bra L_WAIT_CLC;
L_AFTER_CLC:

    @%p0 ld.shared.v2.b64 {%rd3, %rd4}, [%r5];
    @%p0 mov.b128 %q_resp, {%rd3, %rd4};
    @%p0 clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p5, %q_resp;
    @%p0 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r11, %q_resp;

    barrier.cluster.arrive.aligned;
    barrier.cluster.wait.aligned;
    ret;
}
`, "__TARGET__", target)
}

// buildCLCCTA2MulticastExecPTX returns an executable 2-CTA cluster PTX 8.8
// kernel that steals cluster work-tiles via
// clusterlaunchcontrol.try_cancel...multicast::cluster::all and records:
//   - work_counts[cluster_id] += 1 (from CTA 0 of the cluster executing it),
//   - cta_arrivals[cluster_id*2 + cluster_ctarank] += 1 (from each CTA observing
//     the multicast arrival and work assignment).
func buildCLCCTA2MulticastExecPTX(target string) string {
	return strings.ReplaceAll(`.version 8.8
.target __TARGET__
.address_size 64

.visible .entry clc_cta2_multicast_exec(
    .param .u64 work_counts,
    .param .u64 cta_arrivals,
    .param .u32 num_clusters
)
.reqnctapercluster 2, 1, 1
.reqntid 128, 1, 1
{
    .shared .align 16 .b8 clc_resp[16];
    .shared .align 8 .b64 clc_mbar;
    .shared .align 4 .u32 sh_next_cluster;
    .shared .align 4 .u32 sh_has_next;

    .reg .pred %p<8>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<12>;
    .reg .b128 %q_resp;

    ld.param.u64 %rd0, [work_counts];
    ld.param.u64 %rd1, [cta_arrivals];
    ld.param.u32 %r0, [num_clusters];

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %cluster_ctarank;
    shr.u32 %r4, %r2, 1;

    mov.u32 %r5, clc_mbar;
    mov.u32 %r6, clc_resp;
    mov.u32 %r7, 0;

    setp.eq.u32 %p0, %r1, 0;
    setp.eq.u32 %p1, %r3, 0;
    and.pred %p2, %p0, %p1;

    @%p0 mbarrier.init.shared::cta.b64 [%r5], 1;
    barrier.cluster.arrive.aligned;
    barrier.cluster.wait.aligned;

L_LOOP:
    setp.ge.u32 %p3, %r4, %r0;
    @%p3 bra L_DONE;

    // Record exact-once cluster work ownership (CTA 0) and per-CTA arrival (CTA 0 & CTA 1).
    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd3, %rd0, %rd2;
    @%p2 atom.global.add.u32 %r8, [%rd3], 1;

    shl.b32 %r9, %r4, 1;
    add.u32 %r10, %r9, %r3;
    mul.wide.u32 %rd4, %r10, 4;
    add.u64 %rd5, %rd1, %rd4;
    @%p0 atom.global.add.u32 %r11, [%rd5], 1;

    // Both CTAs arm their local mbarrier for the 16-byte multicast CLC response.
    @%p0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r5], 16;
    barrier.cluster.arrive.aligned;
    barrier.cluster.wait.aligned;

    // CTA 0 issues cluster-wide multicast try_cancel; hardware writes clc_resp
    // and completes clc_mbar on both CTAs in the 2-CTA cluster.
    @%p2 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%r6], [%r5];

    @!%p0 bra L_AFTER_WAIT;
L_WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 %p4, [%r5], %r7;
    @!%p4 bra L_WAIT;
L_AFTER_WAIT:
    xor.b32 %r7, %r7, 1;

    @%p0 ld.shared.v2.b64 {%rd6, %rd7}, [%r6];
    @%p0 mov.b128 %q_resp, {%rd6, %rd7};
    @%p0 clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p5, %q_resp;
    @%p0 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r12, %q_resp;
    @%p0 shr.u32 %r13, %r12, 1;
    @%p0 selp.u32 %r14, 1, 0, %p5;
    @%p0 st.shared.u32 [sh_has_next], %r14;
    @%p0 st.shared.u32 [sh_next_cluster], %r13;

    bar.sync 0;
    ld.shared.u32 %r15, [sh_has_next];
    ld.shared.u32 %r4, [sh_next_cluster];
    setp.ne.u32 %p6, %r15, 0;
    @%p6 bra L_LOOP;

L_DONE:
    barrier.cluster.arrive.aligned;
    barrier.cluster.wait.aligned;
    ret;
}
`, "__TARGET__", target)
}

// buildCLCMbarrierParityPTX returns a single-CTA projection of the CLC mbarrier
// phase-parity loop so layout.CheckSync can verify well-synchronization on the
// host today (and reject a planted parity bug).
func buildCLCMbarrierParityPTX(buggyParity bool) string {
	parityToggle := "xor.b32 %r1, %r1, 1;"
	if buggyParity {
		parityToggle = "mov.u32 %r1, 0;"
	}
	return strings.ReplaceAll(`.version 8.8
.target sm_103a
.address_size 64

.visible .entry clc_mbar_parity_loop(
    .param .u32 iters
)
.reqntid 128, 1, 1
{
    .shared .align 8 .b64 clc_mbar;
    .reg .pred %p<4>;
    .reg .b32 %r<8>;

    ld.param.u32 %r2, [iters];
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, 0;
    mov.u32 %r3, 0;
    setp.eq.u32 %p0, %r0, 0;

    @%p0 mbarrier.init.shared::cta.b64 [clc_mbar], 1;
    bar.sync 0;

L_ITER:
    setp.ge.u32 %p1, %r3, %r2;
    @%p1 bra L_EXIT;

    @!%p0 bra L_AFTER_WAIT;
    mbarrier.arrive.shared::cta.b64 _, [clc_mbar];
L_WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [clc_mbar], %r1;
    @!%p2 bra L_WAIT;
L_AFTER_WAIT:

    __PARITY_TOGGLE__
    bar.sync 0;
    add.u32 %r3, %r3, 1;
    bra L_ITER;

L_EXIT:
    ret;
}
`, "__PARITY_TOGGLE__", parityToggle)
}

func verifyCLCMulticastSASS(sass string) (string, error) {
	if strings.Contains(sass, "UGETNEXTWORKID.BROADCAST") {
		return "UGETNEXTWORKID.BROADCAST", nil
	}
	if strings.Contains(sass, "UGETNEXTWORKID.SELFCAST") {
		return "UGETNEXTWORKID.SELFCAST", nil
	}
	return "", fmt.Errorf("disassembled SASS missing UGETNEXTWORKID (.BROADCAST or .SELFCAST)")
}

func TestCLCCTA2MulticastPTXStructure(t *testing.T) {
	for _, target := range []string{"sm_100a", "sm_103a"} {
		t.Run("structural/"+target, func(t *testing.T) {
			src := buildCLCCTA2MulticastStructuralPTX(target)
			mod, err := ptx.ParseString(src)
			if err != nil {
				t.Fatalf("ptx.ParseString(%s): %v", target, err)
			}
			if len(mod.Kernels) != 1 {
				t.Fatalf("parsed %d kernels, want 1", len(mod.Kernels))
			}
			k := mod.Kernels[0]
			if k.Tuning.ReqNCTAPerCluster != [3]int{2, 1, 1} {
				t.Fatalf("ReqNCTAPerCluster = %v, want [2 1 1]", k.Tuning.ReqNCTAPerCluster)
			}
			if k.Tuning.ReqNTID != [3]int{128, 1, 1} {
				t.Fatalf("ReqNTID = %v, want [128 1 1]", k.Tuning.ReqNTID)
			}

			var (
				hasCTAGroup2MMA    bool
				hasCTAGroup2Commit bool
				hasTMAMulticast    bool
				hasCLCMulticast    bool
				hasCLCQueryCancel  bool
				hasCLCFirstCTAID   bool
				hasMulticastMask3  bool
			)
			for _, inst := range k.Instructions {
				op := inst.Opcode
				switch {
				case strings.HasPrefix(op, "tcgen05.mma") && strings.Contains(op, "cta_group::2"):
					hasCTAGroup2MMA = true
				case strings.HasPrefix(op, "tcgen05.commit") && strings.Contains(op, "cta_group::2") && strings.Contains(op, "multicast::cluster"):
					hasCTAGroup2Commit = true
				case strings.HasPrefix(op, "cp.async.bulk.tensor.2d") && strings.Contains(op, "multicast::cluster") && strings.Contains(op, "mbarrier::complete_tx::bytes"):
					hasTMAMulticast = true
				case strings.HasPrefix(op, "clusterlaunchcontrol.try_cancel") && strings.Contains(op, "multicast::cluster::all"):
					hasCLCMulticast = true
				case strings.HasPrefix(op, "clusterlaunchcontrol.query_cancel.is_canceled"):
					hasCLCQueryCancel = true
				case strings.HasPrefix(op, "clusterlaunchcontrol.query_cancel.get_first_ctaid::x"):
					hasCLCFirstCTAID = true
				case op == "mov.u16" && strings.Contains(inst.Operands, "%h_mask") && strings.Contains(inst.Operands, "3"):
					hasMulticastMask3 = true
				}
			}
			for _, check := range []struct {
				name string
				ok   bool
			}{
				{"tcgen05.mma.cta_group::2", hasCTAGroup2MMA},
				{"tcgen05.commit.cta_group::2.multicast", hasCTAGroup2Commit},
				{"cp.async.bulk.tensor.2d.multicast::cluster", hasTMAMulticast},
				{"clusterlaunchcontrol.try_cancel.multicast::cluster::all", hasCLCMulticast},
				{"clusterlaunchcontrol.query_cancel.is_canceled", hasCLCQueryCancel},
				{"clusterlaunchcontrol.query_cancel.get_first_ctaid::x", hasCLCFirstCTAID},
				{"mbarrier/TMA 2-CTA multicast mask 0x3", hasMulticastMask3},
			} {
				if !check.ok {
					t.Errorf("%s: missing expected instruction/operand %s", target, check.name)
				}
			}

			// Run layout.CheckSync on the 2-CTA cluster kernel. On base main
			// (before checksync-blackwell lands), CheckSync reports
			// SyncUnsupported for cta_group::2 / clusterlaunchcontrol; once
			// Blackwell cluster support lands it upgrades to SyncAccepted.
			// Neither SyncRejected nor SyncNoBarriers is acceptable.
			syncRes, err := layout.CheckSync(k, layout.SyncLaunch{
				Block:       [3]int{128, 1, 1},
				Grid:        [3]int{8, 1, 1},
				Args:        map[string]int64{"num_clusters": 4},
				TensorBytes: map[string]int64{"tm_b": 1024},
			})
			if err != nil {
				t.Fatalf("layout.CheckSync(%s): %v", target, err)
			}
			switch syncRes.Verdict {
			case layout.SyncAccepted:
				t.Logf("%s: layout.CheckSync verdict=%s (events=%d)", target, syncRes.Verdict, len(syncRes.Events))
			case layout.SyncUnsupported:
				if syncRes.Witness == nil || syncRes.Witness.Check != layout.SyncCheckSpecialize {
					t.Fatalf("%s: unexpected SyncUnsupported witness: %+v", target, syncRes.Witness)
				}
				t.Logf("%s: layout.CheckSync verdict=%s (%s)", target, syncRes.Verdict, syncRes.Witness.Message)
			default:
				t.Fatalf("%s: layout.CheckSync verdict=%s (witness=%+v), want accepted or unsupported", target, syncRes.Verdict, syncRes.Witness)
			}
		})
	}

	t.Run("exec_ptx_parses", func(t *testing.T) {
		src := buildCLCCTA2MulticastExecPTX("sm_103a")
		mod, err := ptx.ParseString(src)
		if err != nil {
			t.Fatalf("ptx.ParseString(exec): %v", err)
		}
		if len(mod.Kernels) != 1 {
			t.Fatalf("parsed %d kernels, want 1", len(mod.Kernels))
		}
		k := mod.Kernels[0]
		if k.Name != "clc_cta2_multicast_exec" {
			t.Fatalf("kernel name = %q, want clc_cta2_multicast_exec", k.Name)
		}
		if k.Tuning.ReqNCTAPerCluster != [3]int{2, 1, 1} {
			t.Fatalf("ReqNCTAPerCluster = %v, want [2 1 1]", k.Tuning.ReqNCTAPerCluster)
		}
		res, err := layout.CheckSync(k, layout.SyncLaunch{
			Block: [3]int{128, 1, 1},
			Grid:  [3]int{16, 1, 1},
			Args:  map[string]int64{"num_clusters": 8},
		})
		if err != nil {
			t.Fatalf("layout.CheckSync(exec): %v", err)
		}
		if res.Verdict == layout.SyncRejected || res.Verdict == layout.SyncNoBarriers {
			t.Fatalf("layout.CheckSync(exec) = %s (witness=%+v)", res.Verdict, res.Witness)
		}
	})

	t.Run("mbarrier_parity_checksync_and_mutant", func(t *testing.T) {
		goodMod, err := ptx.ParseString(buildCLCMbarrierParityPTX(false))
		if err != nil {
			t.Fatalf("parse good parity PTX: %v", err)
		}
		goodRes, err := layout.CheckSync(goodMod.Kernels[0], layout.SyncLaunch{
			Block: [3]int{128, 1, 1},
			Args:  map[string]int64{"iters": 4},
		})
		if err != nil {
			t.Fatalf("CheckSync(good): %v", err)
		}
		if goodRes.Verdict != layout.SyncAccepted {
			t.Fatalf("CheckSync(good) = %s (witness=%+v), want %s", goodRes.Verdict, goodRes.Witness, layout.SyncAccepted)
		}

		badMod, err := ptx.ParseString(buildCLCMbarrierParityPTX(true))
		if err != nil {
			t.Fatalf("parse buggy parity PTX: %v", err)
		}
		badRes, err := layout.CheckSync(badMod.Kernels[0], layout.SyncLaunch{
			Block: [3]int{128, 1, 1},
			Args:  map[string]int64{"iters": 4},
		})
		if err != nil {
			t.Fatalf("CheckSync(buggy): %v", err)
		}
		if badRes.Verdict != layout.SyncRejected {
			t.Fatalf("CheckSync(buggy) = %s (witness=%+v), want %s", badRes.Verdict, badRes.Witness, layout.SyncRejected)
		}
	})

	t.Run("sass_verifier", func(t *testing.T) {
		if op, err := verifyCLCMulticastSASS("/*0010*/ UGETNEXTWORKID.BROADCAST UR4, [UR2] ;"); err != nil || op != "UGETNEXTWORKID.BROADCAST" {
			t.Fatalf("verifyCLCMulticastSASS(BROADCAST) = (%q, %v)", op, err)
		}
		if _, err := verifyCLCMulticastSASS("/*0010*/ EXIT ;"); err == nil {
			t.Fatal("verifyCLCMulticastSASS accepted SASS without UGETNEXTWORKID")
		}
	})
}

func requireCTA2NativeGate(t *testing.T) {
	t.Helper()
	if os.Getenv(clcCTA2NativeEnv) != "1" {
		t.Skipf("native qualification pending: set %s=1 (inside gpu-lock) to run 2-CTA cluster CLC multicast native harness", clcCTA2NativeEnv)
	}
	held := strings.TrimSpace(os.Getenv("GPU_LOCK_HELD"))
	if held == "" {
		t.Fatalf("%s=1 requires GPU_LOCK_HELD (run under gpu-lock)", clcCTA2NativeEnv)
	}
	if held != "1" {
		owner, err := cudalock.Inherited(os.Getenv)
		if err != nil {
			t.Fatalf("%s=1 with GPU_LOCK_HELD=%q failed lock verification: %v (run under gpu-lock)", clcCTA2NativeEnv, held, err)
		}
		t.Logf("gpu-lock inherited: pid=%d label=%q", owner.PID, owner.Label)
	}
}

func runCTA2Tool(t *testing.T, tool string, args ...string) string {
	t.Helper()
	path, err := cudatool.LookTool(tool, "")
	if err != nil {
		path, err = exec.LookPath(tool)
		if err != nil {
			t.Fatalf("native tool %s unavailable: %v", tool, err)
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, path, args...).CombinedOutput()
	if err != nil {
		t.Fatalf("%s %v failed: %v\n%s", path, args, err, string(out))
	}
	return string(out)
}

func TestCLCCTA2MulticastNative(t *testing.T) {
	requireCTA2NativeGate(t)

	// Log full toolchain provenance.
	_, cudaVer := cudatest.NVCC(t)
	ptxasVer := strings.TrimSpace(runCTA2Tool(t, "ptxas", "--version"))
	nvdisasmVer := strings.TrimSpace(runCTA2Tool(t, "nvdisasm", "--version"))
	t.Logf("ptxas --version:\n%s", ptxasVer)
	t.Logf("nvdisasm --version:\n%s", nvdisasmVer)

	// Initialize purego CUDA driver and verify cluster launch capability.
	if err := driver.Init(0); err != nil {
		t.Fatalf("driver.Init: %v", err)
	}
	drvVer, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatalf("driver.DriverGetVersion: %v", err)
	}
	dev, err := driver.DeviceGet(0)
	if err != nil {
		t.Fatalf("driver.DeviceGet(0): %v", err)
	}
	devName, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	ccMajor, err := dev.Attribute(driver.DevAttrComputeCapabilityMajor)
	if err != nil {
		t.Fatalf("DevAttrComputeCapabilityMajor: %v", err)
	}
	ccMinor, err := dev.Attribute(driver.DevAttrComputeCapabilityMinor)
	if err != nil {
		t.Fatalf("DevAttrComputeCapabilityMinor: %v", err)
	}
	clusterSupport, err := dev.Attribute(driver.DevAttrClusterLaunch)
	if err != nil {
		t.Fatalf("DevAttrClusterLaunch: %v", err)
	}
	if clusterSupport == 0 {
		t.Fatalf("device %q (sm_%d%d) reports DevAttrClusterLaunch=0; 2-CTA cluster launch unsupported", devName, ccMajor, ccMinor)
	}

	target := strings.TrimSpace(os.Getenv("TCGEN05_CTA2_TARGET"))
	if target == "" {
		target = "sm_103a"
	}

	// Keep scratch under ~/tmp (never /tmp) per nvidia-native-gate.
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatalf("os.UserHomeDir: %v", err)
	}
	tmpRoot := filepath.Join(home, "tmp")
	if err := os.MkdirAll(tmpRoot, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", tmpRoot, err)
	}
	dir, err := os.MkdirTemp(tmpRoot, "tcgen05-cta2-native-")
	if err != nil {
		t.Fatalf("MkdirTemp: %v", err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })

	ptxPath := filepath.Join(dir, "clc_cta2_multicast_exec.ptx")
	cubinPath := filepath.Join(dir, "clc_cta2_multicast_exec.cubin")
	if err := os.WriteFile(ptxPath, []byte(buildCLCCTA2MulticastExecPTX(target)), 0o600); err != nil {
		t.Fatalf("write PTX: %v", err)
	}
	runCTA2Tool(t, "ptxas", "--gpu-name", target, ptxPath, "-o", cubinPath)

	sass := runCTA2Tool(t, "nvdisasm", cubinPath)
	sassOp, err := verifyCLCMulticastSASS(sass)
	if err != nil {
		t.Fatalf("SASS verification failed for %s: %v", target, err)
	}
	t.Logf("SASS verified: %s present in %s cubin", sassOp, target)

	cubin, err := os.ReadFile(cubinPath)
	if err != nil {
		t.Fatalf("read cubin: %v", err)
	}

	ctx, err := dev.PrimaryCtxRetain()
	if err != nil {
		t.Fatalf("PrimaryCtxRetain: %v", err)
	}
	defer func() { _ = dev.PrimaryCtxRelease() }()
	if err := ctx.SetCurrent(); err != nil {
		t.Fatalf("ctx.SetCurrent: %v", err)
	}

	mod, err := driver.ModuleLoadData(cubin)
	if err != nil {
		t.Fatalf("ModuleLoadData: %v", err)
	}
	fn, err := mod.Function("clc_cta2_multicast_exec")
	if err != nil {
		t.Fatalf("Module.Function: %v", err)
	}

	const numClusters = 8
	const clusterDimX = 2
	workBytes := uint(numClusters * 4)
	arrivalBytes := uint(numClusters * clusterDimX * 4)

	workBuf, err := driver.MemAllocBytes(workBytes)
	if err != nil {
		t.Fatalf("MemAllocBytes(work_counts): %v", err)
	}
	defer func() { _ = workBuf.Free() }()
	arrivalBuf, err := driver.MemAllocBytes(arrivalBytes)
	if err != nil {
		t.Fatalf("MemAllocBytes(cta_arrivals): %v", err)
	}
	defer func() { _ = arrivalBuf.Free() }()

	if err := workBuf.MemsetD32(0, numClusters); err != nil {
		t.Fatalf("MemsetD32(work_counts): %v", err)
	}
	if err := arrivalBuf.MemsetD32(0, numClusters*clusterDimX); err != nil {
		t.Fatalf("MemsetD32(cta_arrivals): %v", err)
	}

	stream, err := driver.NewStream(0)
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	startEv, err := driver.NewEvent(0)
	if err != nil {
		t.Fatalf("NewEvent(start): %v", err)
	}
	defer func() { _ = startEv.Close() }()
	stopEv, err := driver.NewEvent(0)
	if err != nil {
		t.Fatalf("NewEvent(stop): %v", err)
	}
	defer func() { _ = stopEv.Close() }()

	cfg := driver.LaunchConfig{
		GridDim:  driver.Dim3{X: numClusters * clusterDimX, Y: 1, Z: 1},
		BlockDim: driver.Dim3{X: 128, Y: 1, Z: 1},
		HStream:  stream,
		Attrs:    make([]driver.LaunchAttribute, 1),
	}
	cfg.Attrs[0].Id = driver.LaunchAttributeClusterDimension
	*cfg.Attrs[0].Value.ClusterDim() = driver.Dim3{X: clusterDimX, Y: 1, Z: 1}

	argWork := uint64(workBuf)
	argArrivals := uint64(arrivalBuf)
	argClusters := uint32(numClusters)
	params := []unsafe.Pointer{
		unsafe.Pointer(&argWork),
		unsafe.Pointer(&argArrivals),
		unsafe.Pointer(&argClusters),
	}

	if err := startEv.Record(stream); err != nil {
		t.Fatalf("startEv.Record: %v", err)
	}
	if err := fn.LaunchKernelEx(&cfg, params); err != nil {
		t.Fatalf("LaunchKernelEx(cluster_dim=2, grid=%d): %v", numClusters*clusterDimX, err)
	}
	if err := stopEv.Record(stream); err != nil {
		t.Fatalf("stopEv.Record: %v", err)
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatalf("stream.Synchronize: %v", err)
	}
	elapsedMs, err := startEv.ElapsedTime(stopEv)
	if err != nil {
		t.Fatalf("Event.ElapsedTime: %v", err)
	}

	workHostRaw := make([]byte, workBytes)
	if err := workBuf.CopyToHostPtr(unsafe.Pointer(&workHostRaw[0]), workBytes); err != nil {
		t.Fatalf("CopyToHost(work_counts): %v", err)
	}
	arrivalHostRaw := make([]byte, arrivalBytes)
	if err := arrivalBuf.CopyToHostPtr(unsafe.Pointer(&arrivalHostRaw[0]), arrivalBytes); err != nil {
		t.Fatalf("CopyToHost(cta_arrivals): %v", err)
	}

	for c := 0; c < numClusters; c++ {
		gotWork := binary.LittleEndian.Uint32(workHostRaw[c*4 : (c+1)*4])
		if gotWork != 1 {
			t.Fatalf("cluster work-tile %d executed %d times, want exact-once (1)", c, gotWork)
		}
		cta0 := binary.LittleEndian.Uint32(arrivalHostRaw[(c*2)*4 : (c*2+1)*4])
		cta1 := binary.LittleEndian.Uint32(arrivalHostRaw[(c*2+1)*4 : (c*2+2)*4])
		if cta0 != 1 || cta1 != 1 {
			t.Fatalf("cluster %d multicast CTA arrivals = [cta0=%d, cta1=%d], want [1, 1]", c, cta0, cta1)
		}
	}

	t.Logf("native-qualified on %s sm_%d%d (target=%s), driver=%d, CUDA=%s; workload=TestCLCCTA2MulticastNative (clusters=%d, cluster_dim=2, sass=%s); metric=exact-once=%d/%d multicast_ctas=%d/%d elapsed=%.3fms",
		devName, ccMajor, ccMinor, target, drvVer, cudaVer,
		numClusters, sassOp, numClusters, numClusters, numClusters*2, numClusters*2, elapsedMs)
}
