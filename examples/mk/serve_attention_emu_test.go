package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// attentionCase is one ServeAttention launch: a KV cache of maxSeq
// positions for one slot and layer, one row per entry of pos attending
// positions 0..pos[r], threads per block, tile positions at a time.
type attentionCase struct {
	name                  string
	qHeads, kvHeads, hd   int
	maxSeq, threads, tile int
	pos                   []int32
}

// TestServeAttentionTiledHost runs ServeAttention on the host under
// cudahostemu against the float64 reference, at the tiles the step
// chooses on GB10 and at tiles that divide no length, with rows that end
// inside a tile, at a tile boundary, one past it, and before the first
// tile ends.
func TestServeAttentionTiledHost(t *testing.T) {
	gb10 := func(group, hd, maxSeq, threads int) int {
		return serveAttentionTile(group, hd, maxSeq, threads, optinGB10-serveAttentionStatic)
	}
	if got := gb10(8, 128, 2048, 128); got != 2048 {
		t.Fatalf("GB10 tile at 2048 positions and 128 threads = %d, want 2048", got)
	}
	if got := gb10(8, 128, 2048, 256); got != 1984 {
		t.Fatalf("GB10 tile at 2048 positions and 256 threads = %d, want 1984", got)
	}
	if got := gb10(8, 128, 32768, 256); got != 1984 {
		t.Fatalf("GB10 tile at 32768 positions and 256 threads = %d, want 1984", got)
	}
	tests := []attentionCase{
		// One tile: the launch the step makes on GB10 at its default block.
		{"2048/t128/tile2048", 8, 1, 128, 2048, 128, 2048, []int32{2047, 999}},
		// GB10 at 256 threads: two tiles, the second 64 positions.
		{"2048/t256/tile1984", 8, 1, 128, 2048, 256, 1984, []int32{2047, 1983, 1984, 500}},
		{"4096/t224/tile1000", 8, 1, 128, 4096, 224, 1000, []int32{4095, 999, 1000, 37}},
		// GB10 at 256 threads: 16 full tiles and 1024 positions.
		{"32768/t256/tile1984", 8, 1, 128, 32768, 256, 1984, []int32{32767, 20000}},
		// Two KV heads, a group of 4 and head dimension 96, so the lanes
		// past 16 hold one pair of dimensions; small tiles, many of them.
		{"G4/HD96/t64/tile96", 8, 2, 96, 1024, 64, 96, []int32{700, 95, 96, 0}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			q, kc, vc := attentionInputs(tt, 1)
			scale := float32(1 / math.Sqrt(float64(tt.hd)))
			want := attentionReference(q, kc, vc, tt.pos, tt.qHeads, tt.kvHeads, tt.hd, scale)
			got := emuAttention(t, serveStepCUDA, tt, q, kc, vc)
			d, bad := compareBF16(want, got)
			t.Logf("%d threads, tile %d, %d positions: max abs error %.3g, %d of %d outputs out of bounds", tt.threads, tt.tile, tt.maxSeq, d, bad, len(want))
			if bad != 0 {
				t.Errorf("%d of %d outputs differ from the reference by more than 2^-8 relative + 1e-5 (max abs error %g)", bad, len(want), d)
			}
		})
	}
}

// TestServeAttentionTiledHostMutants checks that the host comparison sees
// each way the tiling could go wrong: each mutant of serve_step.cu must
// fail it.
func TestServeAttentionTiledHostMutants(t *testing.T) {
	tt := attentionCase{"4096/t224/tile1000", 8, 1, 128, 4096, 224, 1000, []int32{4095, 2500}}
	q, kc, vc := attentionInputs(tt, 1)
	scale := float32(1 / math.Sqrt(float64(tt.hd)))
	want := attentionReference(q, kc, vc, tt.pos, tt.qHeads, tt.kvHeads, tt.hd, scale)
	mutants := []struct {
		name, old, new string
	}{
		{"no rescale", "float alpha = __expf(m - mt);", "float alpha = 1.0f;"},
		{"tile one short", "int tn = min(tile, n - t0);", "int tn = min(tile - 1, n - t0);"},
		{"tiles overlap by one", "t0 < n; t0 += tile)", "t0 < n; t0 += tile - 1)"},
		{"exp against the tile maximum", "__expf(scores[g * tile + i] - m)", "__expf(scores[g * tile + i] - tm)"},
		{"running maximum is the tile maximum", "m = mt;", "m = tm;"},
	}
	for _, mu := range mutants {
		t.Run(mu.name, func(t *testing.T) {
			if n := strings.Count(serveStepCUDA, mu.old); n != 1 {
				t.Fatalf("%q occurs %d times in serve_step.cu, want 1", mu.old, n)
			}
			got := emuAttention(t, strings.Replace(serveStepCUDA, mu.old, mu.new, 1), tt, q, kc, vc)
			d, bad := compareBF16(want, got)
			t.Logf("mutant: %d of %d outputs out of bounds, max abs error %.3g", bad, len(want), d)
			if bad == 0 {
				t.Errorf("mutant %q passes the comparison", mu.name)
			}
		})
	}
}

// attentionInputs returns qkv rows for tt.pos and a key and value cache of
// tt.maxSeq positions, uniform on [-1, 1] and exact in bfloat16.
func attentionInputs(tt attentionCase, seed uint64) (q []float32, kc, vc []uint16) {
	rng := rand.New(rand.NewPCG(seed, 2))
	uniform := func() float32 { return bf16Exact(2*rng.Float32() - 1) }
	q = make([]float32, len(tt.pos)*(tt.qHeads+2*tt.kvHeads)*tt.hd)
	for i := range q {
		q[i] = uniform()
	}
	kc = make([]uint16, tt.maxSeq*tt.kvHeads*tt.hd)
	vc = make([]uint16, len(kc))
	for i := range kc {
		kc[i] = bf16Bits(uniform())
		vc[i] = bf16Bits(uniform())
	}
	return q, kc, vc
}

// emuAttention runs ServeAttention from src, serve_step.cu's text, on the
// host for tt with slot 0 of a one-layer cache and returns its output.
func emuAttention(t *testing.T, src string, tt attentionCase, q []float32, kc, vc []uint16) []float64 {
	t.Helper()
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("cudahostemu: %v", err)
	}
	const decl = "extern __shared__ float scores[];"
	if n := strings.Count(src, decl); n != 1 {
		t.Fatalf("%q occurs %d times in the source, want 1", decl, n)
	}
	src = strings.Replace(src, decl, "float* scores = reinterpret_cast<float*>(eg_emu_dynamic_smem());", 1)
	group := tt.qHeads / tt.kvHeads
	shared := serveAttentionShared(group, tt.hd, tt.tile, tt.threads)
	scale := float32(1 / math.Sqrt(float64(tt.hd)))
	rows := len(tt.pos)
	outLen := rows * tt.qHeads * tt.hd
	out, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{
		Source: src,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d, %d), dim3(%d), %d, ServeAttention, qkv, kc, vc, slots, pos, out, %d, %d, %d, %d, %d, 0, 1, __uint_as_float(%#xu))",
			tt.kvHeads, rows, tt.threads, shared, tt.qHeads, tt.kvHeads, tt.hd, tt.maxSeq, tt.tile, math.Float32bits(scale)),
		Buffers: []cudahostemu.Buffer{
			{Name: "qkv", CType: "float", Data: leBytes(q)},
			{Name: "kc", CType: "unsigned short", Data: leBytes(kc)},
			{Name: "vc", CType: "unsigned short", Data: leBytes(vc)},
			{Name: "slots", CType: "int", Data: make([]byte, 4*rows)},
			{Name: "pos", CType: "int", Data: leBytes(tt.pos)},
			{Name: "out", CType: "unsigned short", Data: cudahostemu.Poison(2 * outLen)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	got := make([]float64, outLen)
	for i := range got {
		got[i] = float64(math.Float32frombits(uint32(binary.LittleEndian.Uint16(out["out"][2*i:])) << 16))
	}
	return got
}

func leBytes[T float32 | uint16 | int32](v []T) []byte {
	b, err := binary.Append(nil, binary.LittleEndian, v)
	if err != nil {
		panic(err)
	}
	return b
}
