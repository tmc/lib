package main

import (
	"encoding/binary"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

// TestEgraphIKETDecodeMegaStrict checks that decodeMegaBuffer refuses a
// megakernel buffer that does not decode, names no stage, records a range
// outside its stage's CTAs or the grid, or leaves a CTA unrecorded.
func TestEgraphIKETDecodeMegaStrict(t *testing.T) {
	// Stage a (ID 1) runs on CTAs 0-1 and b (ID 2) on CTAs 2-3, of 8 warps
	// each.
	good := cudalower.Megakernel{Name: "mk", Stages: []cudalower.MegaStage{
		{Name: "a", BlockBase: 0, Blocks: 2},
		{Name: "b", BlockBase: 2, Blocks: 2},
	}}
	const ctas, warps = 4, 8
	// build returns m's buffer with a range of stage id(cta) on every warp,
	// each CTA recording itself as CTA at(cta).
	build := func(m cudalower.Megakernel, id func(cta int) uint16, at func(cta int) int) []byte {
		b, err := iket.NewBuffer(m.IKETBufferConfig())
		if err != nil {
			t.Fatal(err)
		}
		for c := range ctas {
			for w := range warps {
				iketWriter(b).pushPop([3]int{c, 0, 0}, ctas, 1, w, id(c), uint8(iket.PayloadUI32), 0, 1000+uint64(c), 2000+uint64(10*w))
				binary.LittleEndian.PutUint32(b[64+(c*warps+w)*72+20:], uint32(at(c)))
			}
		}
		return b
	}
	stageID := func(c int) uint16 { return uint16(1 + c/2) }
	self := func(c int) int { return c }

	tm, err := decodeMegaBuffer(build(good, stageID, self), good)
	if err != nil {
		t.Fatal(err)
	}
	if tm.ctas != ctas || tm.start != 1000 || tm.end != 2070 || tm.skew != 3 || len(tm.durs) != ctas*warps || len(tm.stages) != 2 {
		t.Fatalf("timing ctas %d start %d end %d skew %d, %d durations, %d stages; want 4, 1000, 2070, 3, 32, 2",
			tm.ctas, tm.start, tm.end, tm.skew, len(tm.durs), len(tm.stages))
	}

	// beyond's stage b claims CTAs 3 and 4, past its 4-CTA grid.
	beyond := cudalower.Megakernel{Name: "mk", Stages: []cudalower.MegaStage{
		{Name: "a", BlockBase: 0, Blocks: 2},
		{Name: "b", BlockBase: 3, Blocks: 2},
	}}
	tests := []struct {
		name string
		m    cudalower.Megakernel
		raw  []byte
		want string
	}{
		{"truncated", good, build(good, stageID, self)[:100], "iket:"},
		{"unknown name", good, build(good, func(c int) uint16 {
			if c == 3 {
				return 9
			}
			return stageID(c)
		}, self), `range "id_9" names no stage`},
		{"range outside its stage", good, build(good, func(c int) uint16 { return 1 }, self), "stage a range on cta 2 outside its blocks"},
		{"range outside the grid", beyond, build(beyond, stageID, func(c int) int {
			if c == 2 {
				return 4
			}
			return c
		}), "stage b range on cta 4 outside its blocks"},
		{"cta unrecorded", good, build(good, stageID, func(c int) int { return c &^ 1 }), "2 of 4 ctas recorded"},
	}
	for _, tt := range tests {
		_, err := decodeMegaBuffer(tt.raw, tt.m)
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: error %v, want %q", tt.name, err, tt.want)
		}
	}
}

// TestEgraphIKETTimingsMegaError checks that timings returns the error of a
// megakernel buffer that does not decode, naming its launch, rather than
// a zero timing for it.
func TestEgraphIKETTimingsMegaError(t *testing.T) {
	cfg := llama32_1B
	eg := newBoundIKETDecoder(t, &cfg, egraphOptions{Profile: mustProfile(t, "GB10"), Attn: true, AttnSplits: -1, Mega: true, IKET: true})
	ik := eg.ik
	raws := fakeStepBuffers(t, eg, func(int) uint64 { return 3000 })
	if _, err := ik.timings(eg, raws); err != nil {
		t.Fatal(err)
	}
	if len(ik.megaBuf) == 0 {
		t.Fatal("no megakernel launches")
	}
	for i, b := range ik.megaBuf {
		raws[b][0] ^= 1 // bad magic
		_, err := ik.timings(eg, raws)
		raws[b][0] ^= 1
		want := fmt.Sprintf("launch %d (%s): iket: bad magic", i, ik.launches[i].name)
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("launch %d: timings error %v, want %q", i, err, want)
		}
	}
}
