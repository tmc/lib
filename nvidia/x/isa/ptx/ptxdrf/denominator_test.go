package ptxdrf

import (
	"os"
	"slices"
	"strings"
	"testing"
)

// denomGlobal copies a word between global buffers and touches no shared
// memory.
const denomGlobal = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry k(
	.param .u64 k_src,
	.param .u64 k_dst
)
.reqntid 64, 1, 1
{
	.reg .b32 %r<4>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [k_src];
	ld.param.u64 %rd2, [k_dst];
	cvta.to.global.u64 %rd3, %rd1;
	cvta.to.global.u64 %rd4, %rd2;
	mov.u32 %r1, %tid.x;
	mul.wide.u32 %rd5, %r1, 4;
	add.s64 %rd6, %rd3, %rd5;
	add.s64 %rd7, %rd4, %rd5;
	ld.global.u32 %r2, [%rd6];
	st.global.u32 [%rd7], %r2;
	ret;
}
`

// denomSharedReads: every thread reads one shared word; nothing writes
// shared memory, so there is no conflicting pair.
const denomSharedReads = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry k()
.reqntid 64, 1, 1
{
	.reg .b32 %r<4>;
	.shared .align 4 .b32 word;
	ld.shared.u32 %r2, [word];
	ret;
}
`

// denomUnreached: only thread 64, which the 64-thread CTA does not have,
// writes shared memory; thread 0 reads it.
const denomUnreached = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry k()
.reqntid 64, 1, 1
{
	.reg .pred %p<4>;
	.reg .b32 %r<4>;
	.shared .align 4 .b32 word;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 64;
	@%p1 bra $L_read;
	st.shared.u32 [word], 1;
$L_read:
	setp.ne.u32 %p2, %r1, 0;
	@%p2 bra $L_done;
	ld.shared.u32 %r2, [word];
$L_done:
	ret;
}
`

func TestCheckDenominator(t *testing.T) {
	const notShared = "not shared memory"
	const unreached = "shared, not reached on a completed path"
	const unpaired = "shared, in no conflicting pair"
	tests := []struct {
		name     string
		src      string
		want     Verdict
		accesses int
		excluded []Exclusion
	}{
		// ld.param is not counted: a parameter is not a memory access
		// another thread can conflict with.
		{name: "global_only", src: denomGlobal, want: Vacuous, accesses: 2,
			excluded: []Exclusion{{notShared, 2}}},
		{name: "global_only_no_shape", src: strings.Replace(denomGlobal, ".reqntid 64, 1, 1\n", "", 1), want: Vacuous, accesses: 2,
			excluded: []Exclusion{{notShared, 2}}},
		{name: "generic_only_no_shape", src: strings.NewReplacer(".reqntid 64, 1, 1\n", "", "ld.global.u32", "ld.u32", "st.global.u32", "st.u32").Replace(denomGlobal),
			want: Vacuous, accesses: 2, excluded: []Exclusion{{notShared, 2}}},
		// A generic access through a cvta from the shared window may be
		// shared: without the shape, unknown.
		{name: "generic_shared_window_no_shape", src: strings.NewReplacer(".reqntid 64, 1, 1\n", "", "ld.global.u32", "ld.u32", "cvta.to.global.u64 %rd3", "cvta.shared.u64 %rd3").Replace(denomGlobal),
			want: Unknown, accesses: 2},
		{name: "shared_reads", src: denomSharedReads, want: Vacuous, accesses: 1,
			excluded: []Exclusion{{unpaired, 1}}},
		{name: "shared_reads_no_shape", src: strings.Replace(denomSharedReads, ".reqntid 64, 1, 1\n", "", 1), want: Unknown, accesses: 1},
		{name: "unreached_writer", src: denomUnreached, want: Vacuous, accesses: 2,
			excluded: []Exclusion{{unreached, 1}, {unpaired, 1}}},
		{name: "publish", src: orderingPublish, want: Proved, accesses: 2},
		{name: "store_tile_full_wait", src: strings.Replace(mustRead(t, "testdata/storetile.ptx"), "wait_group.read 0;", "wait_group 0;", 1),
			want: Proved, accesses: 3},
		{name: "publish_no_wait", src: strings.Replace(orderingPublish, "mbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;", "", 1),
			want: Racy, accesses: 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rs, err := Check([]byte(tt.src), Options{Solver: solver(t)})
			if err != nil {
				t.Fatal(err)
			}
			r := rs[0]
			if r.Verdict != tt.want {
				t.Errorf("verdict %v, want %v; pairs %d; unknown %v", r.Verdict, tt.want, r.Pairs, r.Unknown)
			}
			if r.Accesses != tt.accesses {
				t.Errorf("accesses %d, want %d", r.Accesses, tt.accesses)
			}
			if tt.want != Unknown && !slices.Equal(r.Excluded, tt.excluded) {
				t.Errorf("excluded %v, want %v", r.Excluded, tt.excluded)
			}
			if r.Verdict == Proved && r.Pairs == 0 {
				t.Errorf("proved over 0 pairs")
			}
		})
	}
}

func mustRead(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}
