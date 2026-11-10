package cudalower

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

// TestPagedAttentionCombineWaitMutants runs the split-KV decode kernel at
// the Llama-3.2-1B head layout (32 query heads over 8 KV heads of 64) on
// the emulator against the float64 reference, then with each of the
// combine's waits on the partials removed: the first block to arrive at a
// counter merges, and no other block does. A merge that does not wait for
// its peers reads partials still holding the workspace's NaN.
//
// The emulator runs blocks one after another, so a mutant in which every
// block merges survives here: the last block to run sees every partial and
// writes the output last. The mutants therefore also drop the counter's
// reset, which would otherwise let each later block win the ticket again.
func TestPagedAttentionCombineWaitMutants(t *testing.T) {
	parallelTest(t)
	tests := []struct {
		name    string
		seqlens []int32
		maxKeys int
		edits   [][2]string // old, new
	}{
		{
			// 5 splits of 64 keys, one group: the group's first finisher
			// merges instead of its last.
			name:    "group_merge",
			seqlens: []int32{300, 37, 129},
			maxKeys: 300,
			edits: [][2]string{
				{"last = atomicAdd(cnt + 1 + grp, 1) == gn - 1;", "last = atomicAdd(cnt + 1 + grp, 1) == 0;"},
				{"if (tid == 0) cnt[1 + grp] = 0;", ""},
			},
		},
		{
			// 18 splits, two groups: the first group to finish merges the
			// group results.
			name:    "final_merge",
			seqlens: []int32{1100, 5},
			maxKeys: 1100,
			edits: [][2]string{
				{"last = atomicAdd(cnt, 1) == ng - 1;", "last = atomicAdd(cnt, 1) == 0;"},
				{"if (tid == 0) cnt[0] = 0;", ""},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parallelTest(t)
			a := PagedAttention{Name: "attn_comb_" + tt.name, Hq: 32, Hkv: 8, QLen: 1, Page: 16, Q: BF16, Out: F32, Chunk: 64}
			src, err := a.CUDA()
			if err != nil {
				t.Fatal(err)
			}
			l, err := a.Launcher()
			if err != nil {
				t.Fatal(err)
			}
			full := src + "\n" + l
			mut := full
			for _, e := range tt.edits {
				if n := strings.Count(mut, e[0]); n != 1 {
					t.Fatalf("%q appears %d times, want 1", e[0], n)
				}
				mut = strings.Replace(mut, e[0], e[1], 1)
			}
			q, c := pagedCase(rand.New(rand.NewPCG(71, uint64(tt.maxKeys))), a, tt.seqlens, 1)
			want, err := a.Reference(q, c)
			if err != nil {
				t.Fatal(err)
			}
			run := func(src string) float64 {
				launch := fmt.Sprintf("eg_emu_sms = 8;\n    %s_launch(%d, %d, q, k_cache, v_cache, page_table, %d, seqlens, k_scale, v_scale, out, ws, nullptr)",
					a.Name, len(tt.seqlens), tt.maxKeys, c.MaxPages)
				res := runEmu(t, src, launch,
					emuBuf{"q", "uint16_t", typed{BF16, f64s(q)}.bytes()},
					emuBuf{"k_cache", "uint8_t", c.K},
					emuBuf{"v_cache", "uint8_t", c.V},
					emuBuf{"page_table", "int32_t", i32Bytes(c.PageTable)},
					emuBuf{"seqlens", "int32_t", i32Bytes(c.SeqLens)},
					emuBuf{"k_scale", "float", f32Bytes([]float32{c.KScale})},
					emuBuf{"v_scale", "float", f32Bytes([]float32{c.VScale})},
					emuBuf{"out", "float", poison(4 * len(q))},
					emuBuf{"ws", "unsigned char", attnWorkspace(a, len(tt.seqlens), tt.maxKeys)})
				return relErr(decode(F32, res["out"]), want)
			}
			if e := run(full); e > 5e-4 || math.IsNaN(e) {
				t.Fatalf("unmutated: relative L2 error %.2e", e)
			}
			if e := run(mut); !math.IsNaN(e) {
				t.Errorf("mutant without the wait: relative L2 error %.2e, want NaN", e)
			}
		})
	}
}
