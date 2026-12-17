package layout

import (
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// v1Kernel is one thread that copies 256 bytes into tile through bar, waits
// and reads the tile. INIT, COPY and WAIT are replaced by each case.
const v1Kernel = `.version 9.5
.target sm_107a
.address_size 64
.visible .entry v1(.param .u64 src, .param .u64 tmap)
.reqntid 32, 1, 1
{
	.reg .pred %p<4>;
	.reg .b32 %r<4>;
	.reg .b64 %rd<4>;
	.shared .align 8 .b64 bar;
	.shared .align 16 .b8 tile[256];
	ld.param.u64 %rd1, [src];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_done;
	INIT
	mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [bar], 256;
	COPY
$L_w:
	WAIT
	@!%p2 bra $L_w;
	ld.shared.u32 %r2, [tile];
$L_done:
	ret;
}
`

// v1Retry is the retry-on-report protocol: wait on the primary phase,
// capture the validity report, and reissue the copy on the next phase
// while the report flags invalid data.
const v1Retry = `.version 9.5
.target sm_107a
.address_size 64
.visible .entry v1retry(.param .u64 src)
.reqntid 32, 1, 1
{
	.reg .pred %p<4>;
	.reg .b32 %r<4>;
	.reg .b64 %rd<4>;
	.shared .align 8 .b64 bar;
	.shared .align 16 .b8 tile[256];
	ld.param.u64 %rd1, [src];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_done;
	mbarrier.init.layout::v1.shared::cta.b64 [bar], 1;
	mov.u32 %r3, 0;
$L_issue:
	mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [bar], 256;
	cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.mbarrier::report::validity::per_element::ff [tile], [%rd1], 256, [bar];
$L_w:
	mbarrier.try_wait.parity.phase_type::primary.acquire.cta.shared::cta.b64 %p2|%p3, [bar], %r3;
	@!%p2 bra $L_w;
	xor.b32 %r3, %r3, 1;
	@%p3 bra $L_issue;
	ld.shared.u32 %r2, [tile];
$L_done:
	ret;
}
`

// v1Dead reaches only bar.sync; its v1 init follows ret.
const v1Dead = `.version 9.5
.target sm_107a
.address_size 64
.visible .entry v1dead()
.reqntid 32, 1, 1
{
	.shared .align 8 .b64 bar;
	bar.sync 0;
	ret;
	mbarrier.init.layout::v1.shared::cta.b64 [bar], 1;
}
`

// TestCheckSyncLayoutV1 checks that CheckSync never accepts a kernel that
// uses a layout::v1 barrier, a phase_type wait or a reporting bulk copy.
// The model has no validity report or conditional phase, so such a kernel
// is unsupported, including the correct retry-on-report protocol, until
// those are modelled.
func TestCheckSyncLayoutV1(t *testing.T) {
	const (
		v0Init  = "mbarrier.init.shared::cta.b64 [bar], 1;"
		v1Init  = "mbarrier.init.layout::v1.shared::cta.b64 [bar], 1;"
		v0Copy  = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [tile], [%rd1], 256, [bar];"
		ffCopy  = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.mbarrier::report::validity::per_element::ff [tile], [%rd1], 256, [bar];"
		b16Copy = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.mbarrier::report::validity::per_16bytes::8000 [tile], [%rd1], 256, [bar];"
		offCopy = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.mbarrier::report::disabled [tile], [%rd1], 256, [bar];"
		tmCopy  = "cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes.mbarrier::report::validity::per_16bytes::8 [tile], [tmap, {%r1}], [bar];"
		v0Wait  = "mbarrier.try_wait.parity.shared::cta.b64 %p2, [bar], 0;"
		primary = "mbarrier.try_wait.parity.phase_type::primary.acquire.cta.shared::cta.b64 %p2, [bar], 0;"
		cond    = "mbarrier.try_wait.parity.phase_type::conditional.acquire.cta.shared::cta.b64 %p2, [bar], 0;"
		test    = "mbarrier.test_wait.parity.phase_type::primary.shared::cta.b64 %p2, [bar], 0;"
		check   = "mbarrier.check_layout.layout::v1.shared::cta.b64 [bar];"
	)
	sub := func(init, copy, wait string) string {
		return strings.NewReplacer("INIT", init, "COPY", copy, "WAIT", wait).Replace(v1Kernel)
	}
	line := func(src, text string) int {
		return strings.Count(src[:strings.Index(src, text)], "\n") + 1
	}
	launch := SyncLaunch{TensorBytes: map[string]int64{"tmap": 256}}
	tests := []struct {
		name  string
		src   string
		want  SyncVerdict
		check SyncCheck
		line  string // text of the witness line
	}{
		{"v0_control", sub(v0Init, v0Copy, v0Wait), SyncAccepted, "", ""},
		{"v0_wrong_parity", sub(v0Init, v0Copy, strings.Replace(v0Wait, "], 0;", "], 1;", 1)), SyncRejected, SyncCheckWait, "mbarrier.try_wait"},

		{"v1_init", sub(v1Init, v0Copy, v0Wait), SyncUnsupported, SyncCheckSpecialize, v1Init},
		{"check_layout", sub(v0Init+"\n\t"+check, v0Copy, v0Wait), SyncUnsupported, SyncCheckSpecialize, check},
		{"phase_type_primary", sub(v0Init, v0Copy, primary), SyncUnsupported, SyncCheckSpecialize, primary},
		{"phase_type_conditional", sub(v0Init, v0Copy, cond), SyncUnsupported, SyncCheckSpecialize, cond},
		{"phase_type_test_wait", sub(v0Init, v0Copy, test), SyncUnsupported, SyncCheckSpecialize, test},
		{"report_per_element", sub(v0Init, ffCopy, v0Wait), SyncUnsupported, SyncCheckSpecialize, ffCopy},
		{"report_per_16bytes", sub(v0Init, b16Copy, v0Wait), SyncUnsupported, SyncCheckSpecialize, b16Copy},
		{"report_disabled", sub(v0Init, offCopy, v0Wait), SyncUnsupported, SyncCheckSpecialize, offCopy},
		{"report_tensor", sub(v0Init, tmCopy, v0Wait), SyncUnsupported, SyncCheckSpecialize, tmCopy},

		// Waits on the primary phase and never reads the report: the
		// tile can hold invalid data, so this must not be accepted.
		{"primary_ignores_report", sub(v1Init, ffCopy, primary), SyncUnsupported, SyncCheckSpecialize, v1Init},
		{"conditional_wait", sub(v1Init, ffCopy, cond), SyncUnsupported, SyncCheckSpecialize, v1Init},
		// The correct protocol: unsupported until the report is modelled.
		{"retry_on_report_unmodelled", v1Retry, SyncUnsupported, SyncCheckSpecialize, "mbarrier.init.layout::v1"},
		// The walker never reaches the v1 init.
		{"unreached_v1", v1Dead, SyncUnsupported, SyncCheckSpecialize, "mbarrier.init.layout::v1"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m, err := ptx.ParseString(tt.src)
			if err != nil {
				t.Fatal(err)
			}
			r, err := CheckSync(m.Kernels[0], launch)
			if err != nil {
				t.Fatal(err)
			}
			if r.Verdict != tt.want {
				t.Fatalf("verdict %s, want %s; witness %+v", r.Verdict, tt.want, r.Witness)
			}
			if tt.want == SyncAccepted {
				return
			}
			want := []int{line(tt.src, tt.line)}
			if r.Witness == nil || r.Witness.Check != tt.check || !slices.Equal(r.Witness.Lines[:1], want) {
				t.Fatalf("witness %+v, want %s at line %v", r.Witness, tt.check, want)
			}
		})
	}
}
