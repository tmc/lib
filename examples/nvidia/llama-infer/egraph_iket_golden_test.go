package main

import (
	"bytes"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

// jitterStepBuffers returns the buffers eg's kernels would leave after one
// step, as fakeStepBuffers does, but with every warp's (or CTA's) start and
// end drawn from a generator seeded with seed, so that a launch's or a
// stage's first start, last end, and minimum, median and maximum duration
// each come from a different warp.
func jitterStepBuffers(tb testing.TB, eg *egraphDecoder, seed uint64) [][]byte {
	tb.Helper()
	ik := eg.ik
	r := rand.New(rand.NewPCG(seed, 65))
	var raws [][]byte
	for _, c := range ik.configs(eg) {
		b, err := iket.NewBuffer(c)
		if err != nil {
			tb.Fatal(err)
		}
		raws = append(raws, b)
	}
	ts := uint64(1_000_000)
	for i, l := range ik.launches {
		d := 3000 + uint64(i)*10
		start := func() uint64 { return ts + r.Uint64N(200) }
		end := func() uint64 { return ts + d - r.Uint64N(d/2) }
		if b, ok := ik.megaBuf[i]; ok {
			m := eg.megas[l.plan]
			info, err := m.IKETLaunchInfo()
			if err != nil {
				tb.Fatal(err)
			}
			grid, block := m.Grid()
			ids := make(map[string]uint16)
			for id, n := range info.Names {
				ids[n] = id
			}
			for _, st := range m.Stages {
				for c := st.BlockBase; c < st.BlockBase+st.Blocks; c++ {
					for w := range block[0] / 32 {
						iketWriter(raws[b]).pushPop([3]int{c, 0, 0}, grid[0], 1, w, ids[st.RegionName()], uint8(iket.PayloadUI32), 0, start(), end())
					}
				}
			}
		} else {
			slot := ik.slots[baseName(l.name)]
			gx, gy, gz := int(l.grid[0]), int(l.grid[1]), int(l.grid[2])
			for z := range gz {
				for y := range gy {
					for x := range gx {
						iketWriter(raws[slot]).pushPop([3]int{x, y, z}, gx, gy, 0, cudalower.IKETScopeEvent, uint8(iket.PayloadUI32), uint64(slot)|1<<40, start(), end())
					}
				}
			}
		}
		ts += d + 500
	}
	return raws
}

// TestEgraphIKETGolden decodes two jittered decode steps of the 16-layer
// llama32_1B on an L4, with and without -egraph-mega, and compares the
// exported spans with testdata/egraph-iket-l4*.golden.jsonl byte for byte.
func TestEgraphIKETGolden(t *testing.T) {
	for _, mega := range []bool{false, true} {
		t.Run(fmt.Sprintf("mega=%v", mega), func(t *testing.T) {
			cfg := llama32_1B
			eg := newBoundIKETDecoder(t, &cfg, egraphOptions{Profile: mustProfile(t, "L4"), Attn: true, AttnSplits: -1, Mega: mega, IKET: true})
			ik := eg.ik
			ik.traceID = egraphSpanID("golden", "trace", 0)
			for step := range 2 {
				ts, err := ik.timings(eg, jitterStepBuffers(t, eg, uint64(step)))
				if err != nil {
					t.Fatal(err)
				}
				spans := ik.spans(eg, step, 9+step, ts)
				if err := ik.keep(step, spans[:1], spans[1:], egraphStepTimes{}); err != nil {
					t.Fatal(err)
				}
			}
			var got bytes.Buffer
			if _, _, err := ik.write(&got, &cfg); err != nil {
				t.Fatal(err)
			}
			golden := filepath.Join("testdata", "egraph-iket-l4.golden.jsonl")
			if mega {
				golden = filepath.Join("testdata", "egraph-iket-l4-mega.golden.jsonl")
			}
			if *updateGolden {
				if err := os.WriteFile(golden, got.Bytes(), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			want, err := os.ReadFile(golden)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got.Bytes(), want) {
				t.Errorf("exported spans differ from %s; rerun with -update and review the diff", golden)
			}
		})
	}
}

// BenchmarkEgraphIKETStep times the host side of one traced decode step of
// llama32_1B with -egraph-mega on an L4: reading the step's 121 MB of
// buffers, decoding them, and building the step's spans. The read copies
// from synthetic buffers instead of the device, into host buffers reused
// across steps, as egraphIKET.read does.
func BenchmarkEgraphIKETStep(b *testing.B) {
	cfg := llama32_1B
	p, err := cudadevicetable.LookupProfile("L4")
	if err != nil {
		b.Fatal(err)
	}
	eg := newBoundIKETDecoder(b, &cfg, egraphOptions{Profile: p, Attn: true, AttnSplits: -1, Mega: true, IKET: true})
	ik := eg.ik
	ik.traceID = egraphSpanID("bench", "trace", 0)
	dev := jitterStepBuffers(b, eg, 0)
	n := 0
	for _, r := range dev {
		n += len(r)
	}
	raws := make([][]byte, len(dev))
	for i, r := range dev {
		raws[i] = make([]byte, len(r))
	}
	b.SetBytes(int64(n))
	b.ReportAllocs()
	for b.Loop() {
		for i, r := range dev {
			copy(raws[i], r)
		}
		ts, err := ik.timings(eg, raws)
		if err != nil {
			b.Fatal(err)
		}
		if spans := ik.spans(eg, 0, 9, ts); len(spans) != 1+17+82+66 {
			b.Fatalf("%d spans", len(spans))
		}
	}
}
