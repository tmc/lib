package ptxsync

import (
	"strings"
	"testing"
)

const mbarrierPTX = `
.entry single() .reqntid 1, 1, 1 {
	.shared .align 8 .b64 gate;
	.shared .align 8 .b64 other;
	.reg .b64 %state, %wrong;
	.reg .pred %done;
	mbarrier.init.shared::cta.b64 [gate], 1;
	mbarrier.arrive.release.cta.shared::cta.b64 %state, [gate];
	mbarrier.test_wait.acquire.cta.shared::cta.b64 %done, [gate], %state;
	ret;
}
`

const proxyPTX = `
.global .align 16 .b8 out[16];
.entry single() .reqntid 1, 1, 1 {
	.shared .align 16 .b8 input[16];
	.shared .align 16 .b8 other[16];
	.reg .b32 %x;
	mov.b32 %x, 1;
	st.shared.v4.b32 [input], {%x,%x,%x,%x};
	fence.proxy.async.shared::cta;
	cp.async.bulk.global.shared::cta.bulk_group [out], [input], 16;
	cp.async.bulk.commit_group;
	cp.async.bulk.wait_group 0;
	ret;
}
`

const gridPTX = `
.global .u32 data;
.global .u32 flag;
.entry publish() .reqntid 1, 1, 1 {
	st.global.u32 [data], 42;
	st.release.gpu.global.u32 [flag], 1;
	ret;
}
.entry subscribe() .reqntid 1, 1, 1 {
	.reg .pred %ready;
	.reg .u32 %seen, %val;
	ld.acquire.gpu.global.u32 %seen, [flag];
	setp.eq.u32 %ready, %seen, 1;
	@%ready ld.global.u32 %val, [data];
	ret;
}
`

func gridExchangePTX(sem string) string {
	return strings.Replace(gridPTX, "st.release.gpu.global.u32 [flag], 1;",
		".reg .b32 %old; atom."+sem+".gpu.global.exch.b32 %old, [flag], 1;", 1)
}

var copyPremises = ProtocolPremises{SingleCTA: true, ExclusiveDestination: true}

func TestCheckProtocol(t *testing.T) {
	tests := []struct {
		name       string
		kind       Protocol
		ptx        string
		entries    []string
		wantEvents int
	}{
		{"mbarrier", CTAMBarrier, mbarrierPTX, []string{"single"}, 3},
		{"proxy", SharedAsyncCopy, proxyPTX, []string{"single"}, 5},
		{"grid", GridPublication, gridPTX, []string{"publish", "subscribe"}, 5},
		{"grid release exchange", GridPublication, gridExchangePTX("release"), []string{"publish", "subscribe"}, 5},
		{"grid acquire-release exchange", GridPublication, gridExchangePTX("acq_rel"), []string{"publish", "subscribe"}, 5},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var premises ProtocolPremises
			if tt.kind == SharedAsyncCopy {
				premises = copyPremises
			}
			r, err := CheckProtocol([]byte(header+tt.ptx), tt.kind, premises, tt.entries...)
			if err != nil {
				t.Fatal(err)
			}
			if r.Status != Checked || len(r.Lines) != tt.wantEvents || r.Finding.Reason != "" {
				t.Fatalf("report = %+v, want CHECKED with %d lines", r, tt.wantEvents)
			}
			for _, line := range r.Lines {
				if line <= 0 {
					t.Errorf("line = %d, want source location", line)
				}
			}
		})
	}
}

func TestSharedAsyncCopyRequiresLaunchPremises(t *testing.T) {
	for _, tt := range []struct {
		name     string
		premises ProtocolPremises
		reason   string
	}{
		{"neither", ProtocolPremises{}, "one-CTA launch premise"},
		{"no CTA count", ProtocolPremises{ExclusiveDestination: true}, "one-CTA launch premise"},
		{"no exclusive writer", ProtocolPremises{SingleCTA: true}, "exclusive global destination premise"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r, err := CheckProtocol([]byte(header+proxyPTX), SharedAsyncCopy, tt.premises, "single")
			if err != nil {
				t.Fatal(err)
			}
			if r.Status != Unknown || len(r.Lines) != 0 ||
				r.Finding.Line <= 0 || !strings.Contains(r.Finding.Reason, tt.reason) {
				t.Fatalf("report = %+v, want UNKNOWN containing %q", r, tt.reason)
			}
		})
	}
}

func TestProtocolMutations(t *testing.T) {
	tests := []struct {
		name          string
		kind          Protocol
		before, after string
		want          string
	}{
		{"missing init", CTAMBarrier, "mbarrier.init.shared::cta.b64 [gate], 1;", "", "one initialization"},
		{"extra participant", CTAMBarrier, "[gate], 1;", "[gate], 2;", "one arrival"},
		{"wrong phase", CTAMBarrier, "[gate], %state;", "[gate], %wrong;", "arrival token"},
		{"wrong object", CTAMBarrier, "[gate], %state;", "[other], %state;", "same object"},
		{"guarded arrival", CTAMBarrier, "mbarrier.arrive.release.", "@%done mbarrier.arrive.release.", "phase token"},
		{"multiple threads", CTAMBarrier, "1, 1, 1", "32, 1, 1", "one thread"},
		{"no launch contract", CTAMBarrier, ".reqntid 1, 1, 1", "", "explicit single-thread"},
		{"no fence", SharedAsyncCopy, "fence.proxy.async.shared::cta;", "", "proxy fence"},
		{"generic fence", SharedAsyncCopy, "fence.proxy.async.shared::cta", "fence.acq_rel.cta", "shared proxy fence"},
		{"wrong proxy space", SharedAsyncCopy, "fence.proxy.async.shared::cta", "fence.proxy.async.global", "shared proxy fence"},
		{"copy alias", SharedAsyncCopy, "[out], [input]", "[out], [other]", "fenced object"},
		{"copy offset", SharedAsyncCopy, "[out], [input]", "[out], [input+16]", "fenced object"},
		{"swapped commit and wait", SharedAsyncCopy, "cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group 0;", "cp.async.bulk.wait_group 0;\n\tcp.async.bulk.commit_group;", "following commit"},
		{"weak wait", SharedAsyncCopy, "wait_group 0", "wait_group 1", "full bulk-group wait"},
		{"publish relaxed", GridPublication, "st.release.gpu", "st.relaxed.gpu", "release the one-shot flag"},
		{"exchange relaxed", GridPublication, "st.release.gpu.global.u32 [flag], 1;", ".reg .b32 %old; atom.relaxed.gpu.global.exch.b32 %old, [flag], 1;", "release the one-shot flag"},
		{"acquire relaxed", GridPublication, "ld.acquire.gpu", "ld.relaxed.gpu", "acquire the same flag"},
		{"CTA scope", GridPublication, "ld.acquire.gpu", "ld.acquire.cta", "GPU scope"},
		{"wrong flag", GridPublication, "%seen, [flag]", "%seen, [data]", "same flag"},
		{"payload aliases flag", GridPublication, "[data], 42", "[flag], 42", "distinct scalar global"},
		{"wrong payload", GridPublication, "%val, [data]", "%val, [flag]", "guarded by observation"},
		{"unguarded payload", GridPublication, "@%ready ld.global", "ld.global", "guarded by observation"},
		{"negated guard", GridPublication, "@%ready ld.global", "@!%ready ld.global", "guarded by observation"},
		{"incorrect comparison", GridPublication, "%seen, 1;", "%seen, 0;", "acquired value"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			source := mbarrierPTX
			entries := []string{"single"}
			var premises ProtocolPremises
			switch tt.kind {
			case SharedAsyncCopy:
				source = proxyPTX
				premises = copyPremises
			case GridPublication:
				source = gridPTX
				entries = []string{"publish", "subscribe"}
			}
			if !strings.Contains(source, tt.before) {
				t.Fatal("mutation does not match source")
			}
			source = strings.Replace(source, tt.before, tt.after, 1)
			r, err := CheckProtocol([]byte(header+source), tt.kind, premises, entries...)
			if err != nil {
				t.Fatal(err)
			}
			if r.Status != Unknown || r.Finding.Line <= 0 ||
				!strings.Contains(r.Finding.Reason, tt.want) || len(r.Lines) != 0 {
				t.Fatalf("report = %+v, want UNKNOWN with %q", r, tt.want)
			}
		})
	}
}
