package ptxast

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// LitmusShape describes a one-dimensional physical launch.
type LitmusShape struct {
	Grid, Block, Cluster uint32
}

// LitmusCase describes a launch and how to interpret its u32 output slots.
// InitialState contains the initial u32 words for each pointer parameter.
type LitmusCase struct {
	Family           string
	Seed             uint64
	Target           string
	PTX              string
	LaunchShape      LitmusShape
	InitialState     map[string][]uint32
	ObservationSlots []string
	Oracle           string
	PTXDigest        string
	ProtocolValid    bool
	pollWriter       bool
	sentinel         uint32
}

// GenerateLitmus selects a protocol template from a separate tape stream.
// Invalid controls are suitable for parsing and checking without device execution.
func GenerateLitmus(tape Tape) (LitmusCase, error) {
	return ReplayLitmus(tape.Uint64())
}

// ReplayLitmus reconstructs a litmus case from its recorded seed.
func ReplayLitmus(seed uint64) (LitmusCase, error) {
	return replayLitmus(seed, false)
}

func replayLitmus(seed uint64, clcWitness bool) (LitmusCase, error) {
	var raw [8]byte
	binary.LittleEndian.PutUint64(raw[:], seed)
	tape := NewBytesTape(raw[:])
	c := LitmusCase{
		Seed:          seed,
		ProtocolValid: true,
		LaunchShape:   LitmusShape{1, 1, 1},
		Target:        "sm_90",
	}
	var body string
	switch tape.IntN(4) {
	case 0:
		c.Family = "relaxed_flag_poll"
		c.LaunchShape.Block = 64
		c.InitialState = map[string][]uint32{"flag": {0}, "out": {0, 0}}
		c.ObservationSlots = []string{"observed_flag", "exhausted"}
		c.Oracle = "(1,0) or (0,1)"
		scope := []string{"cta", "gpu", "sys"}[tape.IntN(3)]
		c.pollWriter = true
		store, load, writer := "relaxed", "relaxed", "st.ORDER.SCOPE.global.u32 [%flag], 1;"
		switch tape.IntN(3) {
		case 1:
			writer = ""
			c.pollWriter = false
			c.Oracle = "(0,1)"
		case 2:
			store, load = "release", "acquire"
		}
		body = strings.NewReplacer("STORE", strings.NewReplacer("ORDER", store, "SCOPE", scope).Replace(writer),
			"ORDER", load, "SCOPE", scope, "LIMIT", strconv.Itoa(1+tape.IntN(128))).Replace(litmusPoll)
	case 1:
		c.Family = "mbarrier"
		c.InitialState = map[string][]uint32{"in": {0x1234, 0, 0, 0}, "out": {0}}
		c.ObservationSlots = []string{"copied_word"}
		c.Oracle = "out[0] == in[0]"
		arrivals := 1 + tape.IntN(2)
		extra := ""
		if arrivals == 2 {
			extra = "mbarrier.arrive.release.cta.shared::cta.b64 %state, [bar];"
		}
		parity, order := "0", "acquire"
		switch tape.IntN(4) {
		case 1:
			parity = "1"
		case 2:
			arrivals++
		case 3:
			order = "relaxed"
		}
		c.ProtocolValid = parity == "0" && order == "acquire" &&
			(arrivals == 1 && extra == "" || arrivals == 2 && extra != "")
		if !c.ProtocolValid {
			c.Oracle = "reject protocol; checker only"
		}
		body = strings.NewReplacer("ARRIVALS", strconv.Itoa(arrivals), "EXTRA", extra, "PHASE", parity, "ORDER", order).Replace(litmusMBarrier)
	case 2:
		c.Family = "clc"
		c.Target = []string{"sm_100", "sm_103a"}[tape.IntN(2)]
		c.LaunchShape.Grid = 2 + uint32(tape.IntN(31))
		c.InitialState = map[string][]uint32{"out": make([]uint32, c.LaunchShape.Grid)}
		c.ObservationSlots = []string{"out[logical_cta] for every physical CTA index"}
		c.Oracle = "every logical CTA count is exactly 1"
		body = litmusCLC
		if clcWitness {
			// The success branch already has an acquire-witnessed response
			// and credits the cancelled CTA. Count only that branch.
			const tail = "DONE:\n"
			marker := fmt.Sprintf("\tadd.u64 %%off, %%out, %d;\n\tred.relaxed.gpu.global.add.u32 [%%off], 1;\n",
				4*c.LaunchShape.Grid)
			body = strings.Replace(body, tail, marker+tail, 1)
			c.InitialState["out"] = append(c.InitialState["out"], 0)
			c.ObservationSlots = append(c.ObservationSlots, "successful one-shot cancellations")
		}
	case 3:
		c.Family = "tcgen05"
		c.Target = []string{"sm_100a", "sm_103a"}[tape.IntN(2)]
		c.LaunchShape = LitmusShape{2, 32, 2}
		c.InitialState = map[string][]uint32{"out": make([]uint32, 128)}
		c.ObservationSlots = []string{"out[thread] after commit and load wait", "out[64+thread] after store and load waits"}
		sentinel := uint32(1 + tape.IntN(65535))
		c.sentinel = sentinel
		c.Oracle = fmt.Sprintf("first 64 words are %d; next 64 words are %d", sentinel, sentinel+1)
		body = strings.ReplaceAll(litmusTCGen05, "SENTINEL", strconv.FormatUint(uint64(sentinel), 10))
	}
	if clcWitness && c.Family != "clc" {
		return LitmusCase{}, fmt.Errorf("seed %d is not a CLC litmus", seed)
	}
	src := ".version 9.4\n.target " + c.Target + "\n.address_size 64\n" + body
	mod, err := Parse([]byte(src))
	if err != nil {
		return LitmusCase{}, fmt.Errorf("%s: parse template: %w", c.Family, err)
	}
	var b bytes.Buffer
	if err := Print(&b, mod); err != nil {
		return LitmusCase{}, fmt.Errorf("%s: render template: %w", c.Family, err)
	}
	c.PTX = b.String()
	legacy, err := ptx.ParseString(c.PTX)
	if err != nil {
		return LitmusCase{}, fmt.Errorf("%s: parse emitted PTX: %w", c.Family, err)
	}
	if err := legacy.AuditVersion(""); err != nil {
		return LitmusCase{}, fmt.Errorf("%s: %w", c.Family, err)
	}
	if err := legacy.AuditArchitecture(""); err != nil {
		return LitmusCase{}, fmt.Errorf("%s: %w", c.Family, err)
	}
	c.PTXDigest = fmt.Sprintf("%x", sha256.Sum256(b.Bytes()))
	return c, nil
}

const litmusPoll = `
.visible .entry litmus(.param .u64 flag, .param .u64 out) {
	.reg .b64 %flag, %out;
	.reg .b32 %thread, %value, %left, %exhausted;
	.reg .pred %p;
	ld.param.u64 %flag, [flag];
	ld.param.u64 %out, [out];
	mov.u32 %thread, %tid.x;
	setp.eq.u32 %p, %thread, 0;
	@%p bra WRITER;
	setp.ne.u32 %p, %thread, 32;
	@%p bra DONE;
	mov.u32 %left, LIMIT;
POLL:
	ld.ORDER.SCOPE.global.u32 %value, [%flag];
	setp.ne.u32 %p, %value, 0;
	@%p bra REPORT;
	sub.u32 %left, %left, 1;
	setp.ne.u32 %p, %left, 0;
	@%p bra POLL;
REPORT:
	setp.eq.u32 %p, %value, 0;
	selp.u32 %exhausted, 1, 0, %p;
	st.global.u32 [%out], %value;
	st.global.u32 [%out+4], %exhausted;
	bra DONE;
WRITER:
	STORE
DONE:
	ret;
}
`

const litmusMBarrier = `
.visible .entry litmus(.param .u64 in, .param .u64 out) {
	.shared .align 8 .b64 bar;
	.shared .align 16 .b8 data[16];
	.reg .b64 %state, %in, %out;
	.reg .b32 %value;
	.reg .pred %done;
	ld.param.u64 %in, [in];
	ld.param.u64 %out, [out];
	mbarrier.init.shared::cta.b64 [bar], ARRIVALS;
	mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %state, [bar], 16;
	cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [data], [%in], 16, [bar];
	EXTRA
WAIT:
	mbarrier.try_wait.parity.ORDER.cta.shared::cta.b64 %done, [bar], PHASE;
	@!%done bra WAIT;
	ld.shared.u32 %value, [data];
	st.global.u32 [%out], %value;
	mbarrier.inval.shared::cta.b64 [bar];
	ret;
}
`

const litmusCLC = `
.visible .entry litmus(.param .u64 out) {
	.shared .align 8 .b64 bar;
	.shared .align 16 .b8 response[16];
	.reg .b64 %state, %out, %off;
	.reg .b128 %response;
	.reg .b32 %id;
	.reg .pred %done;
	ld.param.u64 %out, [out];
	mov.u32 %id, %ctaid.x;
	mul.wide.u32 %off, %id, 4;
	add.u64 %off, %out, %off;
	red.relaxed.gpu.global.add.u32 [%off], 1;
	mbarrier.init.shared::cta.b64 [bar], 1;
	mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %state, [bar], 16;
	clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [response], [bar];
WAIT:
	mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %done, [bar], 0;
	@!%done bra WAIT;
	ld.shared.b128 %response, [response];
	clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %done, %response;
	@!%done bra DONE;
	clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %id, %response;
	mul.wide.u32 %off, %id, 4;
	add.u64 %off, %out, %off;
	red.relaxed.gpu.global.add.u32 [%off], 1;
DONE:
	mbarrier.inval.shared::cta.b64 [bar];
	ret;
}
`

const litmusTCGen05 = `
.visible .entry litmus(.param .u64 out)
.explicitcluster
.reqnctapercluster 2, 1, 1
.reqntid 32, 1, 1
{
	.shared .align 8 .b64 bar;
	.shared .align 4 .b32 slot;
	.shared .align 128 .b8 tile[512];
	.reg .b32 %rank, %lane, %taddr, %shared, %index, %value;
	.reg .b64 %desc, %out, %off;
	.reg .b16 %mask;
	.reg .pred %leader, %done;
	mov.u32 %rank, %cluster_ctarank;
	mov.u32 %lane, %tid.x;
	setp.eq.u32 %leader, %lane, 0;
	@%leader mbarrier.init.shared::cta.b64 [bar], 1;
	mov.u32 %shared, tile;
	shl.b32 %index, %lane, 2;
	add.u32 %shared, %shared, %index;
	mov.u32 %value, SENTINEL;
	st.shared.u32 [%shared], %value;
	st.shared.u32 [%shared+128], %value;
	st.shared.u32 [%shared+256], %value;
	st.shared.u32 [%shared+384], %value;
	fence.proxy.async.shared::cta;
	mov.u32 %shared, slot;
	tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%shared], 32;
	tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;
	bar.sync 0;
	ld.shared.u32 %taddr, [slot];
	fence.mbarrier_init.release.cluster;
	barrier.cluster.arrive.aligned;
	barrier.cluster.wait.aligned;
	setp.eq.u32 %done, %rank, 0;
	and.pred %leader, %leader, %done;
	@!%leader bra WAIT;
	mov.u32 %shared, tile;
	shr.u32 %shared, %shared, 4;
	cvt.u64.u32 %desc, %shared;
	// Linear 16-byte rows. The descriptor encodes offsets in 16-byte units.
	and.b64 %desc, %desc, 0x3fff;
	or.b64 %desc, %desc, 0x0000400800010000;
	mov.u32 %shared, bar;
	mov.u16 %mask, 3;
	tcgen05.cp.cta_group::2.32x128b.warpx4 [%taddr], %desc;
	tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%shared], %mask;
WAIT:
	mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %done, [bar], 0;
	@!%done bra WAIT;
	tcgen05.fence::after_thread_sync;
	tcgen05.ld.sync.aligned.32x32b.x1.b32 {%value}, [%taddr];
	tcgen05.wait::ld.sync.aligned;
	ld.param.u64 %out, [out];
	mad.lo.u32 %index, %rank, 32, %lane;
	mul.wide.u32 %off, %index, 4;
	add.u64 %out, %out, %off;
	st.global.u32 [%out], %value;
	mov.u32 %value, SENTINEL;
	add.u32 %value, %value, 1;
	tcgen05.st.sync.aligned.32x32b.x1.b32 [%taddr], {%value};
	tcgen05.wait::st.sync.aligned;
	tcgen05.ld.sync.aligned.32x32b.x1.b32 {%value}, [%taddr];
	tcgen05.wait::ld.sync.aligned;
	st.global.u32 [%out+256], %value;
	tcgen05.fence::before_thread_sync;
	barrier.cluster.arrive.aligned;
	barrier.cluster.wait.aligned;
	tcgen05.dealloc.cta_group::2.sync.aligned.b32 %taddr, 32;
	ret;
}
`
