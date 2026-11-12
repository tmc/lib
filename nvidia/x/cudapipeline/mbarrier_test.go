package cudapipeline

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cudadevicetable"
)

func TestMBarrierEmitters(t *testing.T) {
	tests := []struct {
		name string
		emit func() (string, error)
		want string
	}{
		{"arrive local", func() (string, error) { return EmitMBarrierArrive("%r1", 1, false) },
			"mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1], 1;"},
		{"arrive local count", func() (string, error) { return EmitMBarrierArrive("%r1", 128, false) },
			"mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1], 128;"},
		{"arrive remote", func() (string, error) { return EmitMBarrierArrive("%r2", 2, true) },
			"mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%r2], 2;"},
		{"expect_tx local", func() (string, error) { return EmitMBarrierExpectTx("%r1", 16384, false) },
			"mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%r1], 16384;"},
		{"expect_tx remote", func() (string, error) { return EmitMBarrierExpectTx("%r2", 0, true) },
			"mbarrier.expect_tx.relaxed.cluster.shared::cluster.b64 [%r2], 0;"},
		{"arrive expect_tx remote", func() (string, error) { return EmitArriveExpectTxRemote("%r2", 4096) },
			"mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [%r2], 4096;"},
		{"inval", func() (string, error) { return EmitMBarrierInvalidate("%r1") },
			"mbarrier.inval.shared::cta.b64 [%r1];"},
		{"fence all", func() (string, error) { return EmitFenceProxyAsync(AsyncProxyAll) }, "fence.proxy.async;"},
		{"fence cta", func() (string, error) { return EmitFenceProxyAsync(AsyncProxySharedCTA) }, "fence.proxy.async.shared::cta;"},
		{"fence cluster", func() (string, error) { return EmitFenceProxyAsync(AsyncProxySharedCluster) }, "fence.proxy.async.shared::cluster;"},
		{"fence global", func() (string, error) { return EmitFenceProxyAsync(AsyncProxyGlobal) }, "fence.proxy.async.global;"},
		{"cp.async ca 4", func() (string, error) { return CPAsyncSpec{Bytes: 4}.FormatPTX("%r1", "%rd1") },
			"cp.async.ca.shared.global [%r1], [%rd1], 4;"},
		{"cp.async cg 16 zfill", func() (string, error) {
			return CPAsyncSpec{Bytes: 16, CacheGlobal: true, SrcSize: "%r3"}.FormatPTX("%r1", "%rd1")
		}, "cp.async.cg.shared.global [%r1], [%rd1], 16, %r3;"},
		{"cp.async wait 63", func() (string, error) { return EmitCPAsyncWaitGroup(63) }, "cp.async.wait_group 63;"},
		{"cp.async mbarrier arrive", func() (string, error) { return EmitCPAsyncMBarrierArrive("%r1", false) },
			"cp.async.mbarrier.arrive.shared::cta.b64 [%r1];"},
		{"cp.async mbarrier arrive noinc", func() (string, error) { return EmitCPAsyncMBarrierArrive("%r1", true) },
			"cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%r1];"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.emit()
			if err != nil {
				t.Fatal(err)
			}
			if got != tt.want {
				t.Errorf("got  %s\nwant %s", got, tt.want)
			}
		})
	}
	if got := EmitClusterBarrier(true); got != "barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" {
		t.Errorf("EmitClusterBarrier(true) = %q", got)
	}
	if got := EmitClusterBarrier(false); got != "barrier.cluster.arrive.aligned;\nbarrier.cluster.wait.aligned;" {
		t.Errorf("EmitClusterBarrier(false) = %q", got)
	}
}

func TestMBarrierEmittersRefuse(t *testing.T) {
	tests := []struct {
		name string
		emit func() (string, error)
	}{
		{"arrive count 0", func() (string, error) { return EmitMBarrierArrive("%r1", 0, false) }},
		{"arrive count 2^20", func() (string, error) { return EmitMBarrierArrive("%r1", 1<<20, true) }},
		{"arrive empty address", func() (string, error) { return EmitMBarrierArrive(" ", 1, false) }},
		{"expect_tx negative", func() (string, error) { return EmitMBarrierExpectTx("%r1", -1, false) }},
		{"expect_tx 2^20", func() (string, error) { return EmitMBarrierExpectTx("%r1", 1<<20, false) }},
		{"remote arrive expect_tx 2^20", func() (string, error) { return EmitArriveExpectTxRemote("%r1", 1<<20) }},
		{"inval empty", func() (string, error) { return EmitMBarrierInvalidate("") }},
		{"fence bogus space", func() (string, error) { return EmitFenceProxyAsync("shared") }},
		{"cp.async 2 bytes", func() (string, error) { return CPAsyncSpec{Bytes: 2}.FormatPTX("%r1", "%rd1") }},
		{"cp.async cg 8 bytes", func() (string, error) { return CPAsyncSpec{Bytes: 8, CacheGlobal: true}.FormatPTX("%r1", "%rd1") }},
		{"cp.async empty dst", func() (string, error) { return CPAsyncSpec{Bytes: 16}.FormatPTX("", "%rd1") }},
		{"cp.async wait 64", func() (string, error) { return EmitCPAsyncWaitGroup(64) }},
		{"cp.async wait -1", func() (string, error) { return EmitCPAsyncWaitGroup(-1) }},
		{"cp.async mbarrier empty", func() (string, error) { return EmitCPAsyncMBarrierArrive("", true) }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got, err := tt.emit(); err == nil {
				t.Errorf("accepted: %q", got)
			}
		})
	}
}

// syncFixture returns a PTX module using every emitter in mbarrier.go and
// asynccopy.go, with the remote forms addressed through mapa. cluster selects
// whether the cluster-scope forms are included.
func syncFixture(t *testing.T, target, isa string, cluster bool) string {
	t.Helper()
	must := func(s string, err error) string {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return "  " + s + "\n"
	}
	var b strings.Builder
	b.WriteString(".version " + isa + "\n.target " + target + "\n.address_size 64\n")
	b.WriteString(".visible .entry sync_fixture(.param .u64 src)\n{\n")
	b.WriteString("  .reg .b64 %rd<2>;\n  .reg .b32 %r<5>;\n")
	b.WriteString("  .shared .align 16 .b8 buf[64];\n  .shared .align 8 .b64 bar;\n")
	b.WriteString("  ld.param.u64 %rd1, [src];\n  cvta.to.global.u64 %rd1, %rd1;\n")
	b.WriteString("  mov.u32 %r1, bar;\n  mov.u32 %r3, buf;\n  mov.u32 %r4, 8;\n")
	b.WriteString(must(EmitMBarrierInit("%r1", 2), nil))
	b.WriteString(must(CPAsyncSpec{Bytes: 4}.FormatPTX("%r3", "%rd1")))
	b.WriteString(must(CPAsyncSpec{Bytes: 8}.FormatPTX("%r3", "%rd1")))
	b.WriteString(must(CPAsyncSpec{Bytes: 16, CacheGlobal: true, SrcSize: "%r4"}.FormatPTX("%r3", "%rd1")))
	b.WriteString(must(CPAsyncSpec{Bytes: 16}.FormatPTX("%r3", "%rd1")))
	b.WriteString(must(EmitCPAsyncMBarrierArrive("%r1", false)))
	b.WriteString(must(EmitCPAsyncMBarrierArrive("%r1", true)))
	b.WriteString(must(EmitCPAsyncCommitGroup(), nil))
	b.WriteString(must(EmitCPAsyncWaitGroup(0)))
	b.WriteString(must(EmitCPAsyncWaitGroup(63)))
	if cluster {
		b.WriteString(must(EmitMBarrierArrive("%r1", 1, false)))
		b.WriteString(must(EmitMBarrierArrive("%r1", 3, false)))
		b.WriteString(must(EmitMBarrierExpectTx("%r1", 64, false)))
		b.WriteString("  mapa.shared::cluster.u32 %r2, %r1, 0;\n")
		b.WriteString(must(EmitMBarrierArrive("%r2", 1, true)))
		b.WriteString(must(EmitMBarrierExpectTx("%r2", 64, true)))
		b.WriteString(must(EmitArriveExpectTxRemote("%r2", 64)))
		for _, sp := range []AsyncProxySpace{AsyncProxyAll, AsyncProxySharedCTA, AsyncProxySharedCluster, AsyncProxyGlobal} {
			b.WriteString(must(EmitFenceProxyAsync(sp)))
		}
		b.WriteString(must(EmitClusterBarrier(false), nil))
		b.WriteString(must(EmitClusterBarrier(true), nil))
	}
	b.WriteString(must(EmitMBarrierInvalidate("%r1")))
	b.WriteString("  ret;\n}\n")
	return b.String()
}

// TestSyncEmittersAssemble requires ptxas to accept every emitted form: the
// cp.async forms from sm_80, and the cluster-scope mbarrier, proxy fence and
// cluster barrier forms from sm_90. It skips where no ptxas is installed;
// $PTXAS names one.
func TestSyncEmittersAssemble(t *testing.T) {
	ptxas, err := cudadevicetable.FindPTXAS()
	if err != nil {
		t.Skip(err)
	}
	for _, tg := range []struct {
		target, isa string
		cluster     bool
	}{
		{"sm_80", "8.0", false},
		{"sm_90a", "8.0", true},
		{"sm_100a", "8.6", true},
		{"sm_121a", "8.8", true},
	} {
		t.Run(tg.target, func(t *testing.T) {
			dir := t.TempDir()
			src := filepath.Join(dir, "sync.ptx")
			if err := os.WriteFile(src, []byte(syncFixture(t, tg.target, tg.isa, tg.cluster)), 0o600); err != nil {
				t.Fatal(err)
			}
			ctx := testdeadline.Context(t)
			out, err := testdeadline.Command(ctx, ptxas, "-arch="+tg.target, src, "-o", filepath.Join(dir, "sync.cubin")).CombinedOutput()
			if err != nil {
				t.Fatalf("ptxas -arch=%s: %v\n%s", tg.target, testdeadline.Err(ctx, err), out)
			}
		})
	}
}
