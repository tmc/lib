package cudatma

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudaptx"
)

func wrapPTX95Snippet(body string) string {
	return fmt.Sprintf(`.version 9.5
.target sm_121a
.address_size 64

.visible .entry lane08_probe() {
	.reg .pred %%p<4>;
	.reg .b32 %%r<8>;
	.reg .b64 %%rd<8>;
	%s
	ret;
}
`, body)
}

func parseAndAuditPTX95(t *testing.T, snippet string, wantOpcode string) *cudaptx.Module {
	t.Helper()
	src := wrapPTX95Snippet(snippet)
	m, err := cudaptx.ParseString(src)
	if err != nil {
		t.Fatalf("cudaptx.ParseString failed: %v\nPTX:\n%s", err, src)
	}
	if err := m.AuditVersion(""); err != nil {
		t.Fatalf("Module.AuditVersion failed: %v\nPTX:\n%s", err, src)
	}
	if err := m.AuditArchitecture(""); err != nil {
		t.Fatalf("Module.AuditArchitecture failed: %v\nPTX:\n%s", err, src)
	}
	if err := AuditTensormapReplaceAllocClass(m); err != nil {
		t.Fatalf("AuditTensormapReplaceAllocClass failed: %v\nPTX:\n%s", err, src)
	}
	if wantOpcode != "" {
		if err := m.AssertOpcodes("lane08_probe", []string{wantOpcode}, nil); err != nil {
			t.Fatalf("Module.AssertOpcodes(%q) failed: %v", wantOpcode, err)
		}
	}
	return m
}

func TestEmitReplaceGlobalAddress(t *testing.T) {
	tests := []struct {
		name      string
		global    bool
		desc      string
		addr      string
		class     AllocClass
		want      string
		wantOp    string
		wantError bool
	}{
		{
			name:   "shared_cta_alloc_small",
			desc:   "%rd1",
			addr:   "%rd2",
			class:  AllocSmall,
			want:   "tensormap.replace.tile.global_address.alloc_small.shared::cta.b1024.b64 [%rd1], %rd2;",
			wantOp: "tensormap.replace.tile.global_address.alloc_small.shared::cta.b1024.b64",
		},
		{
			name:   "shared_cta_alloc_large",
			desc:   "[%rd1]",
			addr:   "%rd2",
			class:  AllocLarge,
			want:   "tensormap.replace.tile.global_address.alloc_large.shared::cta.b1024.b64 [%rd1], %rd2;",
			wantOp: "tensormap.replace.tile.global_address.alloc_large.shared::cta.b1024.b64",
		},
		{
			name:   "shared_cta_alloc_same",
			desc:   "%rd1",
			addr:   "%rd2",
			class:  AllocSame,
			want:   "tensormap.replace.tile.global_address.alloc_same.shared::cta.b1024.b64 [%rd1], %rd2;",
			wantOp: "tensormap.replace.tile.global_address.alloc_same.shared::cta.b1024.b64",
		},
		{
			name:   "global_alloc_large",
			global: true,
			desc:   "%rd1",
			addr:   "%rd2",
			class:  AllocLarge,
			want:   "tensormap.replace.tile.global_address.alloc_large.global.b1024.b64 [%rd1], %rd2;",
			wantOp: "tensormap.replace.tile.global_address.alloc_large.global.b1024.b64",
		},
		{
			name:      "empty_alloc_class_rejected",
			desc:      "%rd1",
			addr:      "%rd2",
			class:     "",
			wantError: true,
		},
		{
			name:      "invalid_alloc_class_rejected",
			desc:      "%rd1",
			addr:      "%rd2",
			class:     AllocClass("alloc_huge"),
			wantError: true,
		},
		{
			name:      "empty_desc_rejected",
			desc:      "[]",
			addr:      "%rd2",
			class:     AllocSame,
			wantError: true,
		},
		{
			name:      "empty_addr_rejected",
			desc:      "%rd1",
			addr:      "  ",
			class:     AllocSame,
			wantError: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var (
				got string
				err error
			)
			if tc.global {
				got, err = EmitReplaceGlobalAddressGlobal(tc.desc, tc.addr, tc.class)
			} else {
				got, err = EmitReplaceGlobalAddress(tc.desc, tc.addr, tc.class)
			}
			if tc.wantError {
				if err == nil {
					t.Fatalf("expected error, got %q", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tc.want {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
			parseAndAuditPTX95(t, got, tc.wantOp)
		})
	}
}

func TestEmitQueryAllocClassLarge(t *testing.T) {
	gotGlobal, err := EmitQueryAllocClassLarge("%p1", "%rd1")
	if err != nil {
		t.Fatalf("EmitQueryAllocClassLarge failed: %v", err)
	}
	const wantGlobal = "tensormap.query.alloc_class_large.global.b1024 %p1, [%rd1];"
	if gotGlobal != wantGlobal {
		t.Fatalf("got %q, want %q", gotGlobal, wantGlobal)
	}
	parseAndAuditPTX95(t, gotGlobal, "tensormap.query.alloc_class_large.global.b1024")

	gotShared, err := EmitQueryAllocClassLargeSharedCTA("%p2", "[%rd3]")
	if err != nil {
		t.Fatalf("EmitQueryAllocClassLargeSharedCTA failed: %v", err)
	}
	const wantShared = "tensormap.query.alloc_class_large.shared::cta.b1024 %p2, [%rd3];"
	if gotShared != wantShared {
		t.Fatalf("got %q, want %q", gotShared, wantShared)
	}
	parseAndAuditPTX95(t, gotShared, "tensormap.query.alloc_class_large.shared::cta.b1024")

	if _, err := EmitQueryAllocClassLarge("", "%rd1"); err == nil {
		t.Fatal("expected error for empty predicate")
	}
	if _, err := EmitQueryAllocClassLarge("%p1", ""); err == nil {
		t.Fatal("expected error for empty descriptor")
	}
}

func TestEmitWaitGroupAsyncProxy(t *testing.T) {
	for _, pending := range []int{0, 1, 8, 63} {
		got, err := EmitWaitGroupAsyncProxy(pending)
		if err != nil {
			t.Fatalf("EmitWaitGroupAsyncProxy(%d) failed: %v", pending, err)
		}
		want := fmt.Sprintf("cp.async.bulk.wait_group.sync_restrict::proxy::async %d;", pending)
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
		parseAndAuditPTX95(t, got, "cp.async.bulk.wait_group.sync_restrict::proxy::async")
	}

	for _, bad := range []int{-1, -10, 64, 100} {
		if got, err := EmitWaitGroupAsyncProxy(bad); err == nil {
			t.Fatalf("EmitWaitGroupAsyncProxy(%d) = %q, want error", bad, got)
		}
	}
}

func TestEmitPrefetchTile2DL2(t *testing.T) {
	got, err := EmitPrefetchTile2DL2("%rd1", "%r1", "%r2", "%rd3")
	if err != nil {
		t.Fatalf("EmitPrefetchTile2DL2 failed: %v", err)
	}
	const want = "cp.async.bulk.prefetch.tensor.2d.L2.global.tile.L2::cache_hint [%rd1, {%r1, %r2}], %rd3;"
	if got != want {
		t.Fatalf("got %q, want %q", got, want)
	}
	parseAndAuditPTX95(t, got, "cp.async.bulk.prefetch.tensor.2d.L2.global.tile.L2::cache_hint")

	if _, err := EmitPrefetchTile2DL2("", "%r1", "%r2", "%rd3"); err == nil {
		t.Fatal("expected error for empty descriptor")
	}
	if _, err := EmitPrefetchTile2DL2("%rd1", "", "%r2", "%rd3"); err == nil {
		t.Fatal("expected error for empty c0")
	}
	if _, err := EmitPrefetchTile2DL2("%rd1", "%r1", "", "%rd3"); err == nil {
		t.Fatal("expected error for empty c1")
	}
	if _, err := EmitPrefetchTile2DL2("%rd1", "%r1", "%r2", ""); err == nil {
		t.Fatal("expected error for empty policy")
	}
}

func TestAuditTensormapReplaceAllocClassRejectsUnqualifiedAndReadWait(t *testing.T) {
	if err := AuditTensormapReplaceAllocClass(nil); err == nil {
		t.Fatal("expected error for nil module")
	}

	unqualified := wrapPTX95Snippet("tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%rd1], %rd2;")
	mUnqualified, err := cudaptx.ParseString(unqualified)
	if err != nil {
		t.Fatalf("cudaptx.ParseString failed: %v", err)
	}
	if err := AuditTensormapReplaceAllocClass(mUnqualified); err == nil {
		t.Fatal("expected AuditTensormapReplaceAllocClass to reject unqualified tensormap.replace.tile.global_address")
	}

	readCombo := wrapPTX95Snippet("cp.async.bulk.wait_group.read.sync_restrict::proxy::async 0;")
	mReadCombo, err := cudaptx.ParseString(readCombo)
	if err != nil {
		t.Fatalf("cudaptx.ParseString failed: %v", err)
	}
	if err := AuditTensormapReplaceAllocClass(mReadCombo); err == nil {
		t.Fatal("expected AuditTensormapReplaceAllocClass to reject .read combined with .sync_restrict::proxy::async")
	}

	placeholderPrefetch := wrapPTX95Snippet("cp.async.bulk.prefetch.tensor.2d.L2.global.tile.level::cache_hint [%rd1, {%r1, %r2}], %rd3;")
	mPlaceholder, err := cudaptx.ParseString(placeholderPrefetch)
	if err != nil {
		t.Fatalf("cudaptx.ParseString failed: %v", err)
	}
	if err := AuditTensormapReplaceAllocClass(mPlaceholder); err == nil {
		t.Fatal("expected AuditTensormapReplaceAllocClass to reject .level::cache_hint placeholder")
	}

	waitBeforeCommit := wrapPTX95Snippet(
		"cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r1], 16;\n\t" +
			"cp.async.bulk.wait_group.sync_restrict::proxy::async 0;\n\t" +
			"cp.async.bulk.commit_group;",
	)
	mWaitBeforeCommit, err := cudaptx.ParseString(waitBeforeCommit)
	if err != nil {
		t.Fatalf("cudaptx.ParseString failed: %v", err)
	}
	if err := AuditTensormapReplaceAllocClass(mWaitBeforeCommit); err == nil {
		t.Fatal("expected AuditTensormapReplaceAllocClass to reject wait_group preceding cp.async.bulk.commit_group")
	}

	copyCommitCopyWaitCommit := wrapPTX95Snippet(
		"cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r1], 16;\n\t" +
			"cp.async.bulk.commit_group;\n\t" +
			"cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r1], 16;\n\t" +
			"cp.async.bulk.wait_group.sync_restrict::proxy::async 0;\n\t" +
			"cp.async.bulk.commit_group;",
	)
	mCopyCommitCopyWaitCommit, err := cudaptx.ParseString(copyCommitCopyWaitCommit)
	if err != nil {
		t.Fatalf("cudaptx.ParseString failed: %v", err)
	}
	if err := AuditTensormapReplaceAllocClass(mCopyCommitCopyWaitCommit); err == nil {
		t.Fatal("expected AuditTensormapReplaceAllocClass to reject copy; commit; copy; wait; commit")
	}

	pipelinedLoop := wrapPTX95Snippet(
		"$L:\n\t" +
			"cp.async.bulk.wait_group.sync_restrict::proxy::async 1;\n\t" +
			"cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r1], 16;\n\t" +
			"cp.async.bulk.commit_group;\n\t" +
			"bra $L;",
	)
	mPipelinedLoop, err := cudaptx.ParseString(pipelinedLoop)
	if err != nil {
		t.Fatalf("cudaptx.ParseString failed: %v", err)
	}
	if err := AuditTensormapReplaceAllocClass(mPipelinedLoop); err != nil {
		t.Fatalf("expected AuditTensormapReplaceAllocClass to accept pipelined store loop, got: %v", err)
	}

	entryDrain := wrapPTX95Snippet(
		"cp.async.bulk.wait_group.sync_restrict::proxy::async 0;\n\t" +
			"cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r1], 16;\n\t" +
			"cp.async.bulk.commit_group;\n\t" +
			"cp.async.bulk.wait_group.sync_restrict::proxy::async 0;",
	)
	mEntryDrain, err := cudaptx.ParseString(entryDrain)
	if err != nil {
		t.Fatalf("cudaptx.ParseString failed: %v", err)
	}
	if err := AuditTensormapReplaceAllocClass(mEntryDrain); err != nil {
		t.Fatalf("expected AuditTensormapReplaceAllocClass to accept entry drain, got: %v", err)
	}
}

func TestVerifyAsyncProxyWaitSASSPosition(t *testing.T) {
	validSASS := `
/*0010*/ UBLKCP.S2G [R2], [R4], 0x10 ;
/*0020*/ DEPBAR.LE SB0, 0x0 ;
/*0030*/ UBLKCP.G2S [R6], [R2], 0x10 ;
`
	if err := verifyAsyncProxyWaitSASSPosition(validSASS); err != nil {
		t.Fatalf("verifyAsyncProxyWaitSASSPosition(validSASS) failed: %v", err)
	}

	badOrderSASS := `
/*0010*/ DEPBAR.LE SB0, 0x0 ;
/*0020*/ UBLKCP.S2G [R2], [R4], 0x10 ;
/*0030*/ UBLKCP.G2S [R6], [R2], 0x10 ;
`
	if err := verifyAsyncProxyWaitSASSPosition(badOrderSASS); err == nil {
		t.Fatal("expected verifyAsyncProxyWaitSASSPosition to reject DEPBAR before first UBLKCP")
	}

	missingSecondCopySASS := `
/*0010*/ UBLKCP.S2G [R2], [R4], 0x10 ;
/*0020*/ UBLKCP.G2S [R6], [R2], 0x10 ;
/*0030*/ DEPBAR.LE SB0, 0x0 ;
`
	if err := verifyAsyncProxyWaitSASSPosition(missingSecondCopySASS); err == nil {
		t.Fatal("expected verifyAsyncProxyWaitSASSPosition to reject DEPBAR after second UBLKCP")
	}
}

func TestPTX95AllocClassFixtureSource(t *testing.T) {
	src, err := PTX95AllocClassFixtureSource("sm_121a")
	if err != nil {
		t.Fatalf("PTX95AllocClassFixtureSource(sm_121a) failed: %v", err)
	}
	for _, needle := range []string{
		"tensormap.replace.tile.global_address.alloc_large.global.b1024.b64 [%1], %2;",
		"tensormap.replace.tile.global_address.alloc_same.global.b1024.b64 [%1], %2;",
		"tensormap.replace.tile.global_address.alloc_small.global.b1024.b64 [%1], %2;",
		"tensormap.query.alloc_class_large.global.b1024 p, [%1];",
		"cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 16;",
		"cp.async.bulk.commit_group;",
		"cp.async.bulk.wait_group.sync_restrict::proxy::async 0;",
		"cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%2], [%0], 16, [%3];",
	} {
		if !strings.Contains(src, needle) {
			t.Fatalf("fixture source missing %q:\n%s", needle, src)
		}
	}

	// Verify positional order: first async-proxy bulk write -> commit_group ->
	// wait_group.sync_restrict::proxy::async 0 -> second async-proxy bulk read.
	ordered := []string{
		"cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 16;",
		"cp.async.bulk.commit_group;",
		"cp.async.bulk.wait_group.sync_restrict::proxy::async 0;",
		"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%3], 16;",
		"cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%2], [%0], 16, [%3];",
	}
	prevIdx := -1
	for _, step := range ordered {
		idx := strings.Index(src, step)
		if idx <= prevIdx {
			t.Fatalf("fixture source async-proxy step %q out of order (idx=%d <= prev=%d):\n%s", step, idx, prevIdx, src)
		}
		prevIdx = idx
	}

	// Extract inline PTX instructions from the fixture and audit them through
	// AuditTensormapReplaceAllocClass.
	var extracted []string
	for _, line := range strings.Split(src, "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "\"") || !strings.HasSuffix(trimmed, "\\n\\t\"") {
			continue
		}
		ptxLine := strings.TrimSuffix(strings.TrimPrefix(trimmed, "\""), "\\n\\t\"")
		ptxLine = strings.TrimSpace(ptxLine)
		if strings.HasPrefix(ptxLine, "tensormap.") || strings.HasPrefix(ptxLine, "cp.async.bulk.") {
			ptxLine = strings.NewReplacer(
				"[%0]", "[%rd1]",
				"[%1]", "[%rd1]",
				"%2", "%rd2",
				"[%2]", "[%r2]",
				"[%3]", "[%r3]",
			).Replace(ptxLine)
			extracted = append(extracted, ptxLine)
		}
	}
	m, err := cudaptx.ParseString(wrapPTX95Snippet(strings.Join(extracted, "\n\t")))
	if err != nil {
		t.Fatalf("cudaptx.ParseString(extracted fixture PTX) failed: %v", err)
	}
	if err := AuditTensormapReplaceAllocClass(m); err != nil {
		t.Fatalf("AuditTensormapReplaceAllocClass(extracted fixture PTX) failed: %v", err)
	}

	if _, err := PTX95AllocClassFixtureSource("sm_89"); !errors.Is(err, cudaerrors.ErrUnsupported) {
		t.Fatalf("PTX95AllocClassFixtureSource(sm_89) error = %v, want cudaerrors.ErrUnsupported", err)
	}
}
