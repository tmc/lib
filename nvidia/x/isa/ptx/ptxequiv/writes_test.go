package ptxequiv

import (
	"context"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/equiv"
)

var copyContract = &equiv.Contract{
	Args: []equiv.Arg{
		{Name: "a", Role: equiv.In, ElemBytes: 4},
		{Name: "c", Role: equiv.Out, ElemBytes: 4},
		{Name: "n", Role: equiv.Count},
	},
	NMax: 1 << 24,
}

func tiles(block, tile int) *equiv.Launch {
	return &equiv.Launch{Block: block, ElemsPerBlock: tile, Params: []int{0, 1, 2}}
}

// TestCheckWrites runs the write-cover check on tiled kernels: each
// planted defect must be refuted by the finding it breaks, with a
// counterexample a concrete replay reproduces.
func TestCheckWrites(t *testing.T) {
	s := z3(t)
	b, err := os.ReadFile("testdata/tiles.ptx")
	if err != nil {
		t.Fatal(err)
	}
	src := string(b)
	tests := []struct {
		name     string
		kernel   string
		edits    []string
		launch   *equiv.Launch
		nmax     uint64
		nmult    uint64
		want     equiv.Verdict
		wantFind string // a refuted finding's name contains this
		once     equiv.Verdict
	}{
		{
			name: "tiled copy", kernel: "tile_copy",
			launch: tiles(64, 256), want: equiv.Proved, once: equiv.Proved,
		},
		{
			name: "tiled copy, block 32", kernel: "tile_copy",
			launch: tiles(32, 256), want: equiv.Proved, once: equiv.Proved,
		},
		{
			// Correct, but no guessed writer fits and z3 answers unknown
			// on the quantified coverage query.
			name: "tiled copy launched for tiles of 128", kernel: "tile_copy",
			launch: tiles(64, 128), want: equiv.VerdictUnknown, once: equiv.Proved,
		},
		{
			name: "missing tail tile", kernel: "tile_copy_no_tail",
			launch: tiles(64, 256), want: equiv.Refuted, wantFind: "every output element is written", once: equiv.Proved,
		},
		{
			name: "missing tail tile, n a multiple of the tile", kernel: "tile_copy_no_tail",
			launch: tiles(64, 256), nmult: 256, want: equiv.Proved, once: equiv.Proved,
		},
		{
			name: "overlapping tiles writing equal values", kernel: "tile_copy_overlap",
			launch: tiles(64, 192), want: equiv.Proved, once: equiv.Refuted,
		},
		{
			name: "padded tile overwrites its neighbour", kernel: "tile_copy_pad",
			launch: tiles(64, 192), want: equiv.Refuted, wantFind: "agree", once: equiv.Refuted,
		},
		{
			name: "tile base off by one element", kernel: "tile_copy",
			edits:  []string{"shl.b32 \t%r1, %r11, 8;", "shl.b32 \t%r1, %r11, 8;\n\tadd.s32 \t%r1, %r1, 1;"},
			launch: tiles(64, 256), want: equiv.Refuted, wantFind: "every output element is written", once: equiv.Proved,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			ksrc := src
			if len(tt.edits) > 0 {
				ksrc = edit(t, src, tt.kernel, tt.edits...)
			}
			k, err := Parse([]byte(ksrc), tt.kernel)
			if err != nil {
				t.Fatal(err)
			}
			c := *copyContract
			if tt.nmax != 0 {
				c.NMax = tt.nmax
			}
			c.NMultiple = tt.nmult
			r, err := equiv.CheckWrites(context.Background(), s, &c, k, tt.launch)
			if err != nil {
				t.Fatal(err)
			}
			var log strings.Builder
			var once *equiv.Finding
			for i, f := range r.Findings {
				fmt.Fprintf(&log, "\t%-8s %6.2fs %s %s\n", f.Verdict, f.Elapsed.Seconds(), f.Name, f.Detail)
				if strings.Contains(f.Name, "at most once") {
					once = &r.Findings[i]
				}
			}
			t.Logf("findings:\n%s", log.String())
			if r.Verdict != tt.want {
				t.Fatalf("verdict %v, want %v", r.Verdict, tt.want)
			}
			if once == nil || once.Verdict != tt.once {
				t.Fatalf("at-most-once finding %v, want %v", once, tt.once)
			}
			if tt.want != equiv.Refuted {
				return
			}
			for _, f := range r.Failed() {
				if f.Verdict == equiv.Refuted && strings.Contains(f.Name, tt.wantFind) && strings.Contains(f.Detail, "replay:") {
					return
				}
			}
			t.Fatalf("no refuted finding matching %q with a replay", tt.wantFind)
		})
	}
}
