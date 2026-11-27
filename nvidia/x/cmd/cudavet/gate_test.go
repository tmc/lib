package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/layout"
)

const gateCleanPTX = `.version 9.4
.target sm_100a
.address_size 64
.visible .entry clc_sync_kernel(.param .u32 iters)
{
	.reg .pred %p<4>;
	.reg .b32 %r<8>;
	.shared .align 8 .u64 mbar;
	.shared .align 16 .b8 resp[16];
	ld.param.u32 %r1, [iters];
	mov.u32 %r2, %tid.x;
	setp.eq.u32 %p1, %r2, 0;
	@!%p1 bra $L_init_done;
	mbarrier.init.shared::cta.b64 [mbar], 1;
$L_init_done:
	bar.sync 0;
	mov.u32 %r3, 0;
	mov.u32 %r4, 0;
$L_loop:
	setp.ge.s32 %p2, %r3, %r1;
	@%p2 bra $L_done;
	@!%p1 bra $L_after_issue;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [mbar], 16;
	clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [mbar];
$L_after_issue:
	bar.sync 0;
$L_wait:
	mbarrier.try_wait.parity.shared::cta.b64 %p3, [mbar], %r4;
	@!%p3 bra $L_wait;
	bar.sync 0;
	xor.b32 %r4, %r4, 1;
	add.s32 %r3, %r3, 1;
	bra $L_loop;
$L_done:
	ret;
}
`

func TestGateCheckSyncPassAndFail(t *testing.T) {
	dir := t.TempDir()
	cleanPath := filepath.Join(dir, "clean.ptx")
	if err := os.WriteFile(cleanPath, []byte(gateCleanPTX), 0o644); err != nil {
		t.Fatal(err)
	}

	// 1. Clean PTX passes in JSON mode with exit 0.
	var stdout, stderr bytes.Buffer
	code := runGateVet([]string{"-json", "-block", "64", "-arg", "iters=3", cleanPath}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("clean PTX exit=%d, want 0; stderr=%s stdout=%s", code, stderr.String(), stdout.String())
	}
	var rep gateReport
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal report: %v\n%s", err, stdout.String())
	}
	if !rep.Pass || len(rep.Kernels) != 1 || rep.Kernels[0].Verdict != layout.SyncAccepted {
		t.Fatalf("unexpected clean report: %+v", rep)
	}
	if rep.TargetArch != "sm_100a" || len(rep.PTXSHA256) != 64 {
		t.Fatalf("unexpected metadata: arch=%q sha256=%q", rep.TargetArch, rep.PTXSHA256)
	}

	// 2. Planted unsynced PTX (drop post-wait bar.sync) fails loudly with exit 1.
	badPTX := strings.Replace(gateCleanPTX, "\t@!%p3 bra $L_wait;\n\tbar.sync 0;\n", "\t@!%p3 bra $L_wait;\n", 1)
	badPath := filepath.Join(dir, "bad.ptx")
	if err := os.WriteFile(badPath, []byte(badPTX), 0o644); err != nil {
		t.Fatal(err)
	}

	stdout.Reset()
	stderr.Reset()
	code = runGateVet([]string{"-json", "-block", "64", "-arg", "iters=3", "-ptx", badPath}, &stdout, &stderr)
	if code != 1 {
		t.Fatalf("planted unsynced PTX exit=%d, want 1; stderr=%s stdout=%s", code, stderr.String(), stdout.String())
	}
	rep = gateReport{}
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal bad report: %v\n%s", err, stdout.String())
	}
	if rep.Pass || len(rep.Kernels) != 1 || rep.Kernels[0].Verdict != layout.SyncRejected {
		t.Fatalf("unexpected bad report: %+v", rep)
	}
	if rep.Kernels[0].Witness == nil || rep.Kernels[0].Witness.Check != layout.SyncCheckWait {
		t.Fatalf("unexpected bad witness: %+v", rep.Kernels[0].Witness)
	}
	if len(rep.RejectReasons) == 0 || !strings.Contains(rep.RejectReasons[0], "rejected") {
		t.Fatalf("missing structured reject reason: %+v", rep.RejectReasons)
	}

	// 3. Text output also prints FAIL and exit 1.
	stdout.Reset()
	stderr.Reset()
	code = runGateVet([]string{"-block", "64", "-arg", "iters=3", badPath}, &stdout, &stderr)
	if code != 1 || !strings.Contains(stdout.String(), "FAIL ") || !strings.Contains(stdout.String(), "reject:") {
		t.Fatalf("text mode: code=%d stdout=%q stderr=%q", code, stdout.String(), stderr.String())
	}

	// 4. Unsupported PTX fails by default, passes with -allow-unsupported.
	unsupPTX := `.version 9.4
.target sm_100a
.address_size 64
.visible .entry unsup(.param .u64 bar)
{
	.reg .b64 %rd<2>;
	ld.param.u64 %rd1, [bar];
	cvta.to.shared.u64 %rd1, %rd1;
	mbarrier.init.shared::cta.b64 [%rd1], 1;
	ret;
}
`
	unsupPath := filepath.Join(dir, "unsup.ptx")
	if err := os.WriteFile(unsupPath, []byte(unsupPTX), 0o644); err != nil {
		t.Fatal(err)
	}
	stdout.Reset()
	stderr.Reset()
	if code := runGateVet([]string{"-block", "32", unsupPath}, &stdout, &stderr); code != 1 {
		t.Fatalf("unsupported PTX without waiver: code=%d, want 1", code)
	}
	stdout.Reset()
	stderr.Reset()
	if code := runGateVet([]string{"-block", "32", "-allow-unsupported", unsupPath}, &stdout, &stderr); code != 0 {
		t.Fatalf("unsupported PTX with -allow-unsupported: code=%d, want 0; stderr=%s", code, stderr.String())
	}

	// 5. Missing PTX argument returns usage error code 2.
	stdout.Reset()
	stderr.Reset()
	if code := runGateVet([]string{"-block", "32"}, &stdout, &stderr); code != 2 {
		t.Fatalf("missing PTX arg: code=%d, want 2", code)
	}
}
