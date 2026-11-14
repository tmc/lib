package lower

import (
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// TestGridDependency runs a kernel that copies four elements of %x to
// %out between a grid dependency wait and the launch of dependents, in
// both orders, and checks that the token chain carries through and the
// copy is what it was without them.
func TestGridDependency(t *testing.T) {
	lanes := []int64{4}
	for _, tt := range []struct {
		name string
		emit func(b *tilebuild.Builder, tok string) string
	}{
		{"wait then launch", func(b *tilebuild.Builder, tok string) string {
			return b.GridDependencyLaunchDependents(b.GridDependencyWait(tok))
		}},
		{"launch then wait", func(b *tilebuild.Builder, tok string) string {
			return b.GridDependencyWait(b.GridDependencyLaunchDependents(tok))
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var b tilebuild.Builder
			tok := b.MakeToken()
			idx := b.Iota(4)
			x, tok := b.LoadOf(tileir.Int32, b.OffsetPtrOf(tileir.Int32, "%x", idx, lanes), tok, lanes)
			tok = tt.emit(&b, tok)
			b.Store(b.OffsetPtrOf(tileir.Int32, "%out", idx, lanes), x, tok)
			b.Return()
			ptr := tileir.NewTile(nil, tileir.NewPointer(tileir.Int32))
			mod := &tileir.Module{Name: "m", Functions: []*tileir.Function{{
				Name: "k", Entry: true,
				Params:     []*tileir.Param{tilebuild.Param("%x", ptr), tilebuild.Param("%out", ptr)},
				Operations: b.Ops(),
			}}}
			in, out := []int32{3, 1, 4, 1}, make([]int32, 4)
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": in, "out": out}); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(in, out) {
				t.Errorf("out = %v, want %v", out, in)
			}
		})
	}
}
