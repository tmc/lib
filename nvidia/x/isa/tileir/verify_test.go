package tileir_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestVerifyValidKernel(t *testing.T) {
	const validCode = `
cuda_tile.module @valid_module {
  cuda_tile.entry @gemm(%A: !cuda_tile.tile<ptr<f16>>, %B: !cuda_tile.tile<ptr<f16>>, %C: !cuda_tile.tile<ptr<f32>>) {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %vA = cuda_tile.load_view_tko %A, %tok0 : (!cuda_tile.tile<ptr<f16>>, !cuda_tile.token) -> !cuda_tile.tile<64x32xf16>
    %vB = cuda_tile.load_view_tko %B, %tok0 : (!cuda_tile.tile<ptr<f16>>, !cuda_tile.token) -> !cuda_tile.tile<32x64xf16>
    %cst = cuda_tile.constant <f32: 0.0> : !cuda_tile.tile<64x64xf32>
    %acc = cuda_tile.mmaf %vA, %vB, %cst : (!cuda_tile.tile<64x32xf16>, !cuda_tile.tile<32x64xf16>, !cuda_tile.tile<64x64xf32>) -> !cuda_tile.tile<64x64xf32>
    cuda_tile.return
  }
}
`
	mod, err := tileir.ParseString(validCode)
	if err != nil {
		t.Fatalf("ParseString: %v", err)
	}

	fn := mod.FindFunction("gemm")
	if fn == nil {
		t.Fatal("gemm not found")
	}

	hazards, shapes := fn.Verify()
	if len(hazards) != 0 {
		t.Errorf("got %d unexpected hazards: %v", len(hazards), hazards)
	}
	if len(shapes) != 0 {
		t.Errorf("got %d unexpected shape errors: %v", len(shapes), shapes)
	}
}

func TestVerifyTokenHazards(t *testing.T) {
	tests := []struct {
		name        string
		code        string
		wantHazard  tileir.HazardKind
		wantMessage string
	}{
		{
			name: "unconsumed token",
			code: `cuda_tile.module @m {
  cuda_tile.entry @unconsumed() {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %tok_dead = cuda_tile.make_token : !cuda_tile.token
    %vA = cuda_tile.load_view_tko %arg0, %tok0 : (!cuda_tile.tile<ptr<f16>>, !cuda_tile.token) -> !cuda_tile.tile<16x16xf16>
    cuda_tile.return
  }
}`,
			wantHazard:  tileir.HazardUnconsumedToken,
			wantMessage: "never consumed or joined",
		},
		{
			name: "unsynchronized read after write RAW",
			code: `cuda_tile.module @m {
  cuda_tile.entry @raw_hazard(%view: !cuda_tile.tile<ptr<f32>>) {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %tok1 = cuda_tile.make_token : !cuda_tile.token
    %val = cuda_tile.constant <f32: 1.0> : !cuda_tile.tile<16x16xf32>
    %out = cuda_tile.store_view_tko %val, %view, %tok0 : (!cuda_tile.tile<16x16xf32>, !cuda_tile.tile<ptr<f32>>, !cuda_tile.token) -> !cuda_tile.token
    %read = cuda_tile.load_view_tko %view, %tok1 : (!cuda_tile.tile<ptr<f32>>, !cuda_tile.token) -> !cuda_tile.tile<16x16xf32>
    cuda_tile.return
  }
}`,
			wantHazard:  tileir.HazardUnsynchronizedRead,
			wantMessage: "without synchronizing on prior write",
		},
		{
			name: "dangling async transfer at return",
			code: `cuda_tile.module @m {
  cuda_tile.entry @dangling(%view: !cuda_tile.tile<ptr<f32>>) {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %val = cuda_tile.constant <f32: 1.0> : !cuda_tile.tile<16x16xf32>
    %tok_pending = cuda_tile.store_view_tko %val, %view, %tok0 : (!cuda_tile.tile<16x16xf32>, !cuda_tile.tile<ptr<f32>>, !cuda_tile.token) -> !cuda_tile.token
    cuda_tile.return
  }
}`,
			wantHazard:  tileir.HazardDanglingAsyncTransfer,
			wantMessage: "has pending token",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mod, err := tileir.ParseString(tt.code)
			if err != nil {
				t.Fatalf("ParseString: %v", err)
			}
			hazards, _ := mod.Verify()
			if len(hazards) == 0 {
				t.Fatalf("expected hazard %v, got none", tt.wantHazard)
			}
			found := false
			for _, h := range hazards {
				if h.Kind == tt.wantHazard && strings.Contains(h.Message, tt.wantMessage) {
					found = true
					break
				}
			}
			if !found {
				t.Errorf("hazards = %v, want hazard %v with message containing %q", hazards, tt.wantHazard, tt.wantMessage)
			}
		})
	}
}

func TestVerifyShapes(t *testing.T) {
	tests := []struct {
		name       string
		code       string
		wantReason string
	}{
		{
			name: "mma inner dimension mismatch",
			code: `cuda_tile.module @m {
  cuda_tile.entry @bad_inner() {
    %A = cuda_tile.constant <f16: 1.0> : !cuda_tile.tile<64x32xf16>
    %B = cuda_tile.constant <f16: 1.0> : !cuda_tile.tile<16x64xf16>
    %C = cuda_tile.constant <f32: 0.0> : !cuda_tile.tile<64x64xf32>
    %acc = cuda_tile.mmaf %A, %B, %C : (!cuda_tile.tile<64x32xf16>, !cuda_tile.tile<16x64xf16>, !cuda_tile.tile<64x64xf32>) -> !cuda_tile.tile<64x64xf32>
    cuda_tile.return
  }
}`,
			wantReason: "MMA inner dimension mismatch: 32 != 16",
		},
		{
			name: "mma accumulator mismatch",
			code: `cuda_tile.module @m {
  cuda_tile.entry @bad_acc() {
    %A = cuda_tile.constant <f16: 1.0> : !cuda_tile.tile<64x32xf16>
    %B = cuda_tile.constant <f16: 1.0> : !cuda_tile.tile<32x64xf16>
    %C = cuda_tile.constant <f32: 0.0> : !cuda_tile.tile<32x32xf32>
    %acc = cuda_tile.mmaf %A, %B, %C : (!cuda_tile.tile<64x32xf16>, !cuda_tile.tile<32x64xf16>, !cuda_tile.tile<32x32xf32>) -> !cuda_tile.tile<64x64xf32>
    cuda_tile.return
  }
}`,
			wantReason: "MMA accumulator shape [32, 32] does not match result dimensions [64, 64]",
		},
		{
			name: "reshape element count mismatch",
			code: `cuda_tile.module @m {
  cuda_tile.entry @bad_reshape() {
    %src = cuda_tile.constant <f32: 1.0> : !cuda_tile.tile<16x16xf32>
    %res = cuda_tile.reshape %src : (!cuda_tile.tile<16x16xf32>) -> !cuda_tile.tile<8x16xf32>
    cuda_tile.return
  }
}`,
			wantReason: "reshape total elements mismatch: 256 != 128",
		},
		{
			name: "mma operand tile type mismatch",
			code: `cuda_tile.module @m {
  cuda_tile.entry @bad_types() {
    %A = cuda_tile.constant <f16: 1.0> : !cuda_tile.tile<16x16xf16>
    %B = cuda_tile.constant <f32: 1.0> : !cuda_tile.tile<16x16xf32>
    %C = cuda_tile.constant <f32: 0.0> : !cuda_tile.tile<16x16xf32>
    %acc = cuda_tile.mmaf %A, %B, %C : (!cuda_tile.tile<16x16xf16>, !cuda_tile.tile<16x16xf32>, !cuda_tile.tile<16x16xf32>) -> !cuda_tile.tile<16x16xf32>
    cuda_tile.return
  }
}`,
			wantReason: "MMA operand tile type mismatch: f16 != f32",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mod, err := tileir.ParseString(tt.code)
			if err != nil {
				t.Fatalf("ParseString: %v", err)
			}
			_, shapeErrors := mod.Verify()
			if len(shapeErrors) == 0 {
				t.Fatalf("expected shape error, got none")
			}
			found := false
			for _, se := range shapeErrors {
				if strings.Contains(se.Reason, tt.wantReason) {
					found = true
					break
				}
			}
			if !found {
				t.Errorf("shapeErrors = %v, want error containing %q", shapeErrors, tt.wantReason)
			}
		})
	}
}

func TestVerifyNilSafety(t *testing.T) {
	var fn *tileir.Function
	h1, s1 := fn.Verify()
	if len(h1) != 0 || len(s1) != 0 {
		t.Errorf("(*Function)(nil).Verify() = %v, %v, want nil", h1, s1)
	}

	var mod *tileir.Module
	h2, s2 := mod.Verify()
	if len(h2) != 0 || len(s2) != 0 {
		t.Errorf("(*Module)(nil).Verify() = %v, %v, want nil", h2, s2)
	}
}

// TestVerifyViews checks that Verify follows a memory access through the
// views it is made through: a kernel on one token chain has no hazard but
// its unconsumed last token, and a load that does not wait for a store
// through another view of the same pointer is an unsynchronized read.
func TestVerifyViews(t *testing.T) {
	const tv = "!cuda_tile.tensor_view<?x16xf32, strides=[?,1]>"
	const pv = "!cuda_tile.partition_view<tile=(4x2), padding_value = zero, tensor_view<?x16xf32, strides=[?,1]>>"
	const head = `cuda_tile.module @m {
  cuda_tile.entry @k(%p: !cuda_tile.tile<ptr<f32>>, %n: !cuda_tile.tile<i64>, %i: !cuda_tile.tile<i32>) {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %tview = cuda_tile.make_tensor_view %p, %n, %n : ` + tv + `
    %a = cuda_tile.make_partition_view %tview : ` + pv + `
    %b = cuda_tile.make_partition_view %tview : ` + pv + `
    %view_x, %tok1 = cuda_tile.load_view_tko %a, %i, %i, %tok0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<4x2xf32>, !cuda_tile.token)
    %tok2 = cuda_tile.store_view_tko %view_x, %a, %i, %i, %tok1, {memory_ordering_semantics = weak, inbounds = [false, true]} : !cuda_tile.token
`
	const tail = `    cuda_tile.return
  }
}`
	kinds := func(code string) []tileir.HazardKind {
		t.Helper()
		mod, err := tileir.ParseString(code)
		if err != nil {
			t.Fatal(err)
		}
		hazards, shapes := mod.Verify()
		if len(shapes) != 0 {
			t.Errorf("shape errors: %v", shapes)
		}
		var kinds []tileir.HazardKind
		for _, h := range hazards {
			if h.Kind == tileir.HazardUnsynchronizedRead || h.Kind == tileir.HazardUnsynchronizedWrite {
				kinds = append(kinds, h.Kind)
			} else if !strings.Contains(h.Message, `"%tok`) {
				t.Errorf("hazard on a value that is not a token: %v", h)
			}
		}
		return kinds
	}
	if got := kinds(head + tail); len(got) != 0 {
		t.Errorf("chained view kernel: hazards %v", got)
	}
	chained := head + `    %y, %tok3 = cuda_tile.load_view_tko %b, %i, %i, %tok2, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<4x2xf32>, !cuda_tile.token)
` + tail
	if got := kinds(chained); len(got) != 0 {
		t.Errorf("chained load through a second view: hazards %v", got)
	}
	raced := head + `    %tok9 = cuda_tile.make_token : !cuda_tile.token
    %y, %tok3 = cuda_tile.load_view_tko %b, %i, %i, %tok9, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<4x2xf32>, !cuda_tile.token)
` + tail
	if got := kinds(raced); len(got) != 1 || got[0] != tileir.HazardUnsynchronizedRead {
		t.Errorf("load through a second view off the chain: hazards %v, want one unsynchronized read", got)
	}
	// The text above is the encoder's form: it parses to operations that
	// encode.
	unused := "    %b = cuda_tile.make_partition_view %tview : " + pv + "\n"
	mod, err := tileir.ParseString(strings.Replace(head, unused, "", 1) + tail)
	if err != nil {
		t.Fatal(err)
	}
	if len(mod.Functions[0].Operations) != 6 {
		t.Fatalf("parsed %d operations, want 6", len(mod.Functions[0].Operations))
	}
	if _, err := mod.EncodeBytecode(); err != nil {
		t.Errorf("parsed view kernel does not encode: %v\n%s", err, mod)
	}
}

// TestVerifyRegionTokens checks that a token the regions of an operation
// use is consumed, and that the token the operation yields follows the
// accesses before it.
func TestVerifyRegionTokens(t *testing.T) {
	const tv = "!cuda_tile.tensor_view<?x16xf32, strides=[?,1]>"
	const pv = "!cuda_tile.partition_view<tile=(4x2), tensor_view<?x16xf32, strides=[?,1]>>"
	const store = ", {memory_ordering_semantics = weak} : !cuda_tile.token\n"
	const code = `cuda_tile.module @m {
  cuda_tile.entry @k(%p: !cuda_tile.tile<ptr<f32>>, %n: !cuda_tile.tile<i64>, %i: !cuda_tile.tile<i32>, %c: !cuda_tile.tile<i1>, %x: !cuda_tile.tile<4x2xf32>) {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %tview = cuda_tile.make_tensor_view %p, %n, %n : ` + tv + `
    %a = cuda_tile.make_partition_view %tview : ` + pv + `
    %tok1 = cuda_tile.store_view_tko %x, %a, %i, %i, %tok0` + store + `    %tok2 = cuda_tile.if %c : !cuda_tile.token {
    ^bb0:
      %s = cuda_tile.store_view_tko %x, %a, %i, %i, %tok1` + store + `      cuda_tile.yield %s
    } {
    ^bb0:
      cuda_tile.yield %tok1
    }
    %tok3 = cuda_tile.store_view_tko %x, %a, %i, %i, %tok2` + store + `    cuda_tile.return
  }
}`
	mod, err := tileir.ParseString(code)
	if err != nil {
		t.Fatal(err)
	}
	hazards, shapes := mod.Verify()
	if len(shapes) != 0 {
		t.Errorf("shape errors: %v", shapes)
	}
	// Nothing follows the last store.
	for _, h := range hazards {
		if !strings.Contains(h.Message, `"%tok3"`) {
			t.Errorf("hazard: %v", h)
		}
	}
	if len(hazards) == 0 {
		t.Error("no hazard for the token of the last store")
	}
}
