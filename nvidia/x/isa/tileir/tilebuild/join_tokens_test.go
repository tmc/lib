package tilebuild_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

func ExampleBuilder_JoinTokens() {
	var b tilebuild.Builder
	t0 := b.MakeToken()
	_, t1 := b.Load("%x", t0, []int64{4})
	_, t2 := b.Load("%y", t0, []int64{4})
	tj := b.JoinTokens(t1, t2)
	fmt.Println(tj, b.Ops()[len(b.Ops())-1].OpCode)
	// Output:
	// %tok_5 cuda_tile.join_tokens
}

func TestJoinTokensBuilder(t *testing.T) {
	t.Run("empty_emits_and_is_refused", func(t *testing.T) {
		var b tilebuild.Builder
		b.JoinTokens()
		b.Return()
		ops := b.Ops()
		if len(ops) != 2 || ops[0].OpCode != "cuda_tile.join_tokens" || len(ops[0].Operands) != 0 {
			t.Fatalf("JoinTokens() emitted %v, want 0-operand cuda_tile.join_tokens + return", ops)
		}
		mod := &tileir.Module{
			Name: "m",
			Functions: []*tileir.Function{{
				Name:       "empty_join",
				Entry:      true,
				Operations: ops,
			}},
		}
		if _, shapes := mod.Verify(); len(shapes) == 0 {
			t.Fatal("Verify accepted 0-operand join_tokens; want shape error")
		}
		if _, err := mod.EncodeBytecode(); err == nil {
			t.Fatal("EncodeBytecode accepted 0-operand join_tokens; want error")
		}
	})

	t.Run("single_returns_input_without_op", func(t *testing.T) {
		var b tilebuild.Builder
		t0 := b.MakeToken()
		n := len(b.Ops())
		got := b.JoinTokens(t0)
		if got != t0 {
			t.Fatalf("JoinTokens(%q) = %q, want %q", t0, got, t0)
		}
		if len(b.Ops()) != n {
			t.Fatalf("JoinTokens(1) emitted %d ops, want 0", len(b.Ops())-n)
		}
	})

	t.Run("multiple_emits_and_encodes", func(t *testing.T) {
		var b tilebuild.Builder
		t0 := b.MakeToken()
		i := b.Iota(4)
		px := b.OffsetPtr("%x", i, lanes)
		py := b.OffsetPtr("%y", i, lanes)
		pz := b.OffsetPtr("%z", i, lanes)
		vx, t1 := b.Load(px, t0, lanes)
		vy, t2 := b.Load(py, t0, lanes)
		tj := b.JoinTokens(t1, t2)
		sum := b.BinaryF("addf", vx, vy, f32x4)
		b.Store(pz, sum, tj)
		b.Return()

		mod := &tileir.Module{
			Name: "m",
			Functions: []*tileir.Function{{
				Name:       "k",
				Entry:      true,
				Params:     []*tileir.Param{tilebuild.Param("%x", ptr), tilebuild.Param("%y", ptr), tilebuild.Param("%z", ptr)},
				Operations: b.Ops(),
			}},
		}
		if !strings.Contains(mod.String(), "cuda_tile.join_tokens") {
			t.Fatalf("module lacks cuda_tile.join_tokens:\n%s", mod.String())
		}
		if _, err := mod.EncodeBytecode(); err != nil {
			t.Fatalf("EncodeBytecode: %v", err)
		}
	})
}
