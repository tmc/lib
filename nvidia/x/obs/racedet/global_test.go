package racedet

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// shiftTrace returns the events of a two-CTA shift kernel: CTA 0 loads
// the word CTA 1 stores. With sync, both CTAs pass a grid barrier between
// the load and the store, as cooperative grid.sync() lowers it: thread 0
// publishes with a release add and spins on an acquire load.
func shiftTrace(sync func(cta int) []GEvent) *GTrace {
	tr := &GTrace{Grid: Dim3{2, 1, 1}, Block: Dim3{1, 1, 1}}
	tr.Events = append(tr.Events,
		GEvent{Kind: GLoad, Size: 4, CTA: 0, PTXLine: 10, Addr: 0x1000},
		GEvent{Kind: GLoad, Size: 4, CTA: 1, PTXLine: 10, Addr: 0x1004},
	)
	if sync != nil {
		tr.Events = append(tr.Events, sync(0)...)
		tr.Events = append(tr.Events, sync(1)...)
		// The spins exit once both arrived.
		for c := range 2 {
			tr.Events = append(tr.Events, GEvent{Kind: GObserve, Flags: GStrong, CTA: c, PTXLine: 30, Addr: 0x80})
		}
	}
	tr.Events = append(tr.Events,
		GEvent{Kind: GStore, Size: 4, CTA: 1, PTXLine: 20, Addr: 0x1000},
		GEvent{Kind: GStore, Size: 4, CTA: 0, PTXLine: 20, Addr: 0x0ffc},
	)
	return tr
}

func TestCheckGlobal(t *testing.T) {
	release := func(c int) []GEvent {
		return []GEvent{
			{Kind: GPublish, Flags: GStrong, CTA: c, PTXLine: 25, Addr: 0x80},
			{Kind: GObserve, CTA: c, PTXLine: 25, Addr: 0x80},
		}
	}
	fenced := func(c int) []GEvent {
		// __threadfence(); atomicAdd(&count, 1); ... __threadfence()
		return []GEvent{
			{Kind: GFence, CTA: c, PTXLine: 24},
			{Kind: GPublish, CTA: c, PTXLine: 25, Addr: 0x80},
			{Kind: GObserve, CTA: c, PTXLine: 25, Addr: 0x80},
		}
	}
	relaxed := func(c int) []GEvent {
		// An atomicAdd with no fence orders nothing.
		return []GEvent{
			{Kind: GPublish, CTA: c, PTXLine: 25, Addr: 0x80},
			{Kind: GObserve, CTA: c, PTXLine: 25, Addr: 0x80},
		}
	}
	tests := []struct {
		name string
		tr   *GTrace
		want []string
	}{
		{"racy", shiftTrace(nil), []string{"write-after-read CTA 1 line 20 / CTA 0 line 10"}},
		{"grid sync", shiftTrace(release), nil},
		{"fences", func() *GTrace {
			tr := shiftTrace(fenced)
			// Each CTA fences after its spin.
			var ev []GEvent
			for _, e := range tr.Events {
				if e.Kind == GObserve && e.PTXLine == 30 {
					e.Flags = 0 // a volatile spin
				}
				ev = append(ev, e)
				if e.Kind == GObserve && e.PTXLine == 30 {
					ev = append(ev, GEvent{Kind: GFence, CTA: e.CTA, PTXLine: 31})
				}
			}
			tr.Events = ev
			return tr
		}(), nil},
		// The spin acquires, but nothing released.
		{"relaxed", shiftTrace(relaxed), []string{"write-after-read CTA 1 line 20 / CTA 0 line 10"}},
		{"write write", &GTrace{Grid: Dim3{3, 1, 1}, Block: Dim3{1, 1, 1}, Events: []GEvent{
			{Kind: GStore, Size: 8, CTA: 0, PTXLine: 5, Addr: 0x100},
			{Kind: GStore, Size: 4, CTA: 2, PTXLine: 5, Addr: 0x104},
		}}, []string{"write-after-write CTA 2 line 5 / CTA 0 line 5"}},
		{"read after write", &GTrace{Grid: Dim3{2, 1, 1}, Block: Dim3{1, 1, 1}, Events: []GEvent{
			{Kind: GStore, Size: 4, CTA: 0, PTXLine: 5, Addr: 0x100},
			{Kind: GLoad, Size: 4, CTA: 1, PTXLine: 6, Addr: 0x102},
		}}, []string{"read-after-write CTA 1 line 6 / CTA 0 line 5"}},
		{"same CTA", &GTrace{Grid: Dim3{2, 1, 1}, Block: Dim3{2, 1, 1}, Events: []GEvent{
			{Kind: GStore, Size: 4, CTA: 1, Thread: 0, PTXLine: 5, Addr: 0x100},
			{Kind: GStore, Size: 4, CTA: 1, Thread: 1, PTXLine: 5, Addr: 0x100},
		}}, nil},
		{"adjacent", &GTrace{Grid: Dim3{2, 1, 1}, Block: Dim3{1, 1, 1}, Events: []GEvent{
			{Kind: GStore, Size: 4, CTA: 0, PTXLine: 5, Addr: 0x100},
			{Kind: GStore, Size: 4, CTA: 1, PTXLine: 5, Addr: 0x104},
		}}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var got []string
			for _, r := range CheckGlobal(tt.tr) {
				got = append(got, fmt.Sprintf("%s CTA %d line %d / CTA %d line %d", r.Conflict, r.CTA, r.PTXLine, r.PeerCTA, r.PeerLine))
			}
			if !slices.Equal(got, tt.want) {
				t.Errorf("races %q, want %q", got, tt.want)
			}
		})
	}
}

// TestGlobalInstrument instruments the global litmus module and checks
// that every global load and store has a hook and that grid.sync()'s
// release add and acquire spin are logged as ordering operations.
func TestGlobalInstrument(t *testing.T) {
	b, err := os.ReadFile("testdata/global/litmus.sm_121a.ptx")
	if err != nil {
		t.Fatal(err)
	}
	src := string(b)
	plain := strings.Count(src, "ld.global.") + strings.Count(src, "st.global.")
	for _, rt := range []Runtime{RuntimeOff, RuntimeTrace} {
		m, err := ptxast.ParseString(src)
		if err != nil {
			t.Fatal(err)
		}
		p := &GlobalInstrument{Runtime: rt}
		if _, err := p.Run(m); err != nil {
			t.Fatal(err)
		}
		if p.Accesses != plain {
			t.Errorf("runtime %d: %d access hooks, want %d", rt, p.Accesses, plain)
		}
		// Each grid.sync() has one atom.add.release.gpu and one
		// ld.acquire.gpu.
		syncs := strings.Count(src, "atom.add.release.gpu") + strings.Count(src, "ld.acquire.gpu")
		if p.Syncs != syncs {
			t.Errorf("runtime %d: %d sync hooks, want %d", rt, p.Syncs, syncs)
		}
		out := m.String()
		if _, err := ptxast.ParseString(out); err != nil {
			t.Fatalf("instrumented module does not parse: %v", err)
		}
		if _, err := (&GlobalInstrument{}).Run(m); err == nil {
			t.Errorf("runtime %d: instrumenting twice succeeded", rt)
		}
	}
}

func TestClassifyGlobal(t *testing.T) {
	tests := []struct {
		in                    string
		before, after         GKind
		beforeFlags, afterFlg int
		uncovered             bool
	}{
		{in: "ld.global.f32 %f1, [%rd1];", before: GLoad},
		{in: "st.global.v4.f32 [%rd1], {%f1, %f2, %f3, %f4};", before: GStore},
		{in: "ld.global.nc.f32 %f1, [%rd1];", before: GLoad},
		{in: "ld.shared.f32 %f1, [%r1];"},
		{in: "ld.f32 %f1, [%rd1];", uncovered: true},
		{in: "ld.acquire.gpu.u32 %r1, [%rd1];", after: GObserve, afterFlg: GStrong},
		{in: "ld.volatile.global.u32 %r1, [%rd1];", after: GObserve},
		{in: "ld.relaxed.cta.global.u32 %r1, [%rd1];"},
		{in: "st.release.gpu.u32 [%rd1], %r1;", before: GPublish, beforeFlags: GStrong},
		{in: "atom.add.release.gpu.u32 %r1, [%rd1], %r2;", before: GPublish, beforeFlags: GStrong, after: GObserve},
		{in: "atom.global.add.u32 %r1, [%rd1], 1;", before: GPublish, after: GObserve},
		{in: "atom.acq_rel.gpu.global.cas.b32 %r1, [%rd1], 0, 1;", before: GPublish, beforeFlags: GStrong, after: GObserve, afterFlg: GStrong},
		{in: "red.global.add.u32 [%rd1], 1;", before: GPublish},
		{in: "atom.shared.add.u32 %r1, [%r2], 1;"},
		{in: "fence.acq_rel.gpu;", after: GFence},
		{in: "fence.proxy.async.global;"},
		{in: "fence.acq_rel.cta;"},
		{in: "membar.gl;", after: GFence},
		{in: "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd1, {%r1, %r2}], [%r3];", uncovered: true},
	}
	for _, tt := range tests {
		m, err := ptxast.ParseString(".version 8.0\n.target sm_90a\n.address_size 64\n.entry k() {\n" + tt.in + "\n}\n")
		if err != nil {
			t.Fatalf("%s: %v", tt.in, err)
		}
		var in *ptxast.Instr
		ptxast.Inspect(m.Funcs()[0].Body, func(s ptxast.Stmt) bool {
			if x, ok := s.(*ptxast.Instr); ok && in == nil {
				in = x
			}
			return true
		})
		g, err := classifyGlobal(in)
		if err != nil {
			t.Errorf("%s: %v", tt.in, err)
			continue
		}
		if g.before != tt.before || g.after != tt.after || g.beforeFlags != tt.beforeFlags || g.afterFlags != tt.afterFlg || g.uncovered != tt.uncovered {
			t.Errorf("%s: got before %v/%d after %v/%d uncovered %v, want %v/%d %v/%d %v", tt.in,
				g.before, g.beforeFlags, g.after, g.afterFlags, g.uncovered,
				tt.before, tt.beforeFlags, tt.after, tt.afterFlg, tt.uncovered)
		}
	}
}
