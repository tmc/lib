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
		{
			name: "mmaf_scaled scale shape mismatch",
			code: `cuda_tile.module @m {
  cuda_tile.entry @bad_scale_shape(%A: !cuda_tile.tile<16x32xf8E4M3FN>, %B: !cuda_tile.tile<32x8xf8E4M3FN>, %C: !cuda_tile.tile<16x8xf32>, %SA: !cuda_tile.tile<8x1xf8E8M0FNU>, %SB: !cuda_tile.tile<1x8xf8E8M0FNU>) {
    %acc = cuda_tile.mmaf_scaled %A, %B, %C, %SA, %SB : !cuda_tile.tile<16x8xf32>
    cuda_tile.return
  }
}`,
			wantReason: "mmaf_scaled scale shape mismatch",
		},
		{
			name: "mmaf_scaled unsupported block size",
			code: `cuda_tile.module @m {
  cuda_tile.entry @bad_scale_v(%A: !cuda_tile.tile<16x32xf8E4M3FN>, %B: !cuda_tile.tile<32x8xf8E4M3FN>, %C: !cuda_tile.tile<16x8xf32>, %SA: !cuda_tile.tile<16x2xf8E8M0FNU>, %SB: !cuda_tile.tile<2x8xf8E8M0FNU>) {
    %acc = cuda_tile.mmaf_scaled %A, %B, %C, %SA, %SB : !cuda_tile.tile<16x8xf32>
    cuda_tile.return
  }
}`,
			wantReason: "mmaf_scaled unsupported combination of input f8E4M3FN, scale f8E8M0FNU, and scale factor 16",
		},
		{
			name: "mmaf_scaled arity mismatch",
			code: `cuda_tile.module @m {
  cuda_tile.entry @bad_arity(%A: !cuda_tile.tile<16x32xf8E4M3FN>, %B: !cuda_tile.tile<32x8xf8E4M3FN>, %C: !cuda_tile.tile<16x8xf32>, %SA: !cuda_tile.tile<16x1xf8E8M0FNU>) {
    %acc = cuda_tile.mmaf_scaled %A, %B, %C, %SA : !cuda_tile.tile<16x8xf32>
    cuda_tile.return
  }
}`,
			wantReason: "mmaf_scaled arity mismatch: got 4 operands, want 5",
		},
		{
			name: "mmaf_scaled scale rank mismatch",
			code: `cuda_tile.module @m {
  cuda_tile.entry @bad_scale_rank(%A: !cuda_tile.tile<16x32xf8E4M3FN>, %B: !cuda_tile.tile<32x8xf8E4M3FN>, %C: !cuda_tile.tile<16x8xf32>, %SA: !cuda_tile.tile<1x16x1xf8E8M0FNU>, %SB: !cuda_tile.tile<1x8xf8E8M0FNU>) {
    %acc = cuda_tile.mmaf_scaled %A, %B, %C, %SA, %SB : !cuda_tile.tile<16x8xf32>
    cuda_tile.return
  }
}`,
			wantReason: "mmaf_scaled scale rank mismatch: lhs_scale rank 3, rhs_scale rank 2, want 2",
		},
		{
			name: "mmaf_scaled scale batch mismatch",
			code: `cuda_tile.module @m {
  cuda_tile.entry @bad_scale_batch(%A: !cuda_tile.tile<2x16x32xf8E4M3FN>, %B: !cuda_tile.tile<2x32x8xf8E4M3FN>, %C: !cuda_tile.tile<2x16x8xf32>, %SA: !cuda_tile.tile<4x16x1xf8E8M0FNU>, %SB: !cuda_tile.tile<2x1x8xf8E8M0FNU>) {
    %acc = cuda_tile.mmaf_scaled %A, %B, %C, %SA, %SB : !cuda_tile.tile<2x16x8xf32>
    cuda_tile.return
  }
}`,
			wantReason: "mmaf_scaled scale batch mismatch",
		},
		{
			name: "mmaf_scaled K not multiple of scale K",
			code: `cuda_tile.module @m {
  cuda_tile.entry @bad_scale_k_mult(%A: !cuda_tile.tile<16x32xf8E4M3FN>, %B: !cuda_tile.tile<32x8xf8E4M3FN>, %C: !cuda_tile.tile<16x8xf32>, %SA: !cuda_tile.tile<16x3xf8E8M0FNU>, %SB: !cuda_tile.tile<3x8xf8E8M0FNU>) {
    %acc = cuda_tile.mmaf_scaled %A, %B, %C, %SA, %SB : !cuda_tile.tile<16x8xf32>
    cuda_tile.return
  }
}`,
			wantReason: "mmaf_scaled K dimension 32 is not a multiple of scale K dimension 3",
		},
		{
			name: "mmaf_scaled scale type mismatch",
			code: `cuda_tile.module @m {
  cuda_tile.entry @bad_scale_type(%A: !cuda_tile.tile<16x32xf4E2M1FN>, %B: !cuda_tile.tile<32x8xf4E2M1FN>, %C: !cuda_tile.tile<16x8xf32>, %SA: !cuda_tile.tile<16x2xf8E8M0FNU>, %SB: !cuda_tile.tile<2x8xf8E4M3FN>) {
    %acc = cuda_tile.mmaf_scaled %A, %B, %C, %SA, %SB : !cuda_tile.tile<16x8xf32>
    cuda_tile.return
  }
}`,
			wantReason: "mmaf_scaled scale type mismatch: f8E8M0FNU != f8E4M3FN",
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
	// An atomic reduction writes its view: a load of it off the chain
	// races with it, and one on the chain does not.
	red := head + `    %tok3 = cuda_tile.atomic_red_view_tko %b, %i, %i, %view_x, %tok2, {memory_ordering_semantics = relaxed, memory_scope = device, mode = addf} : !cuda_tile.token
    %y, %tok4 = cuda_tile.load_view_tko %a, %i, %i, TOKEN, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<4x2xf32>, !cuda_tile.token)
`
	if got := kinds(strings.Replace(red, "TOKEN", "%tok3", 1) + tail); len(got) != 0 {
		t.Errorf("load after an atomic reduction on the chain: hazards %v", got)
	}
	if got := kinds(strings.Replace(red, "TOKEN", "%tok2", 1) + tail); len(got) != 1 || got[0] != tileir.HazardUnsynchronizedRead {
		t.Errorf("load after an atomic reduction off the chain: hazards %v, want one unsynchronized read", got)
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

// TestVerifyScanBodyTokens checks what VerifyTokens makes of the body
// of a scan and of a reduce, which has no memory effects. A body that
// combines its arguments takes no part in the token chain: the kernel
// has the one hazard every kernel has, the token of its last store. A
// body that takes a token, or makes one, is reported, and does not
// consume the token it takes.
func TestVerifyScanBodyTokens(t *testing.T) {
	const (
		tv    = "!cuda_tile.tensor_view<?x16xf32, strides=[?,1]>"
		pv    = "!cuda_tile.partition_view<tile=(4x2), tensor_view<?x16xf32, strides=[?,1]>>"
		weak  = ", {memory_ordering_semantics = weak} : "
		store = weak + "!cuda_tile.token\n"
		load  = weak + "() -> (!cuda_tile.tile<4x2xf32>, !cuda_tile.token)\n"
		add   = "      %2 = cuda_tile.addf %0, %1, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>\n"
	)
	// kernel returns a kernel that loads a tile, scans or reduces it
	// with the given body after the block arguments %0 and %1, in a
	// branch of an if for inIf, and stores a tile with the token tok.
	kernel := func(op, body, tok string, inIf bool) string {
		attrs, result := "{dim = 1, reverse = false, identities = [0e+00 : f32]}", "!cuda_tile.tile<4x2xf32>"
		if op == "reduce" {
			attrs, result = "{dim = 1, identities = [0e+00 : f32]}", "!cuda_tile.tile<4xf32>"
		}
		open, shut := "", ""
		if inIf {
			open = "    %r = cuda_tile.if %c : " + result + " {\n    ^bb0:\n"
			shut = "      cuda_tile.yield %s\n    } {\n    ^bb0:\n      cuda_tile.yield %x\n    }\n"
		}
		return `cuda_tile.module @m {
  cuda_tile.entry @k(%p: !cuda_tile.tile<ptr<f32>>, %n: !cuda_tile.tile<i64>, %i: !cuda_tile.tile<i32>, %c: !cuda_tile.tile<i1>) {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %tview = cuda_tile.make_tensor_view %p, %n, %n : ` + tv + `
    %a = cuda_tile.make_partition_view %tview : ` + pv + `
    %x, %tok1 = cuda_tile.load_view_tko %a, %i, %i, %tok0` + load + open +
			`    %s = cuda_tile.` + op + ` %x, ` + attrs + ` : ` + result + ` {
    ^bb0(%0: !cuda_tile.tile<f32>, %1: !cuda_tile.tile<f32>):
` + body + `      cuda_tile.yield %2
    }
` + shut + `    %tok3 = cuda_tile.store_view_tko %x, %a, %i, %i, ` + tok + store + `    cuda_tile.return
  }
}`
	}
	const (
		bodyStore = "      %tok2 = cuda_tile.store_view_tko %x, %a, %i, %i, %tok1" + store
		bodyLoad  = "      %y, %tok2 = cuda_tile.load_view_tko %a, %i, %i, %tok1" + load
		bodyToken = "      %tok2 = cuda_tile.make_token : !cuda_tile.token\n"
		bodyJoin  = "      %tok2 = cuda_tile.join_tokens %tok0, %tok1 : !cuda_tile.token\n"
		nested    = `      %c = cuda_tile.cmpf %0, %1, {comparison_predicate = less_than, comparison_ordering = ordered} : !cuda_tile.tile<i1>
      %tok2 = cuda_tile.if %c : !cuda_tile.token {
      ^bb0:
        %t = cuda_tile.store_view_tko %x, %a, %i, %i, %tok1` + store + `        cuda_tile.yield %t
      } {
      ^bb0:
        cuda_tile.yield %tok1
      }
`
	)
	tests := []struct {
		name     string
		op       string
		body     string
		inIf     bool   // the scan is in a branch of an if
		tok      string // of the store after the scan
		impure   bool   // operations of the body are reported
		unspent  string // a token reported as never consumed, besides %tok3
		unsynced bool   // the store after the scan is reported too
	}{
		{name: "scan", op: "scan", body: add, tok: "%tok1"},
		{name: "reduce", op: "reduce", body: add, tok: "%tok1"},
		{name: "scan that stores", op: "scan", body: bodyStore + add, tok: "%tok1", impure: true},
		{name: "reduce that stores", op: "reduce", body: bodyStore + add, tok: "%tok1", impure: true},
		{name: "scan that loads", op: "scan", body: bodyLoad + add, tok: "%tok1", impure: true},
		{name: "scan that makes a token", op: "scan", body: bodyToken + add, tok: "%tok1", impure: true},
		{name: "scan that joins tokens", op: "scan", body: bodyJoin + add, tok: "%tok1", impure: true},
		{name: "scan that stores in an if", op: "scan", body: nested + add, tok: "%tok1", impure: true},
		{name: "scan in an if", op: "scan", body: add, inIf: true, tok: "%tok1"},
		{name: "scan in an if that stores", op: "scan", body: bodyStore + add, inIf: true, tok: "%tok1", impure: true},
		// The body is the only user of %tok1: it does not consume it,
		// and the store that skips the load is not synchronized with it.
		{name: "scan that takes the last token", op: "scan", body: bodyStore + add, tok: "%tok0", impure: true, unspent: "%tok1", unsynced: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mod, err := tileir.ParseString(kernel(tt.op, tt.body, tt.tok, tt.inIf))
			if err != nil {
				t.Fatal(err)
			}
			hazards, shapes := mod.Verify()
			if len(shapes) != 0 {
				t.Errorf("shape errors: %v", shapes)
			}
			impure, last, unspent := false, false, false
			for _, h := range hazards {
				switch {
				case h.Kind == tileir.HazardImpureBody:
					impure = true
					if !strings.Contains(h.Message, "cuda_tile."+tt.op) {
						t.Errorf("hazard does not name the %s: %v", tt.op, h)
					}
				case strings.Contains(h.Message, `"%tok3"`):
					last = true
				case tt.unspent != "" && h.Kind == tileir.HazardUnconsumedToken && strings.Contains(h.Message, `"`+tt.unspent+`"`):
					unspent = true
				case tt.unspent != "" && h.Kind == tileir.HazardDanglingAsyncTransfer && strings.Contains(h.Message, `"`+tt.unspent+`"`):
				case tt.unsynced && h.Kind == tileir.HazardUnsynchronizedWrite && h.Op.Results[0] == "%tok3":
				default:
					t.Errorf("hazard: %v", h)
				}
			}
			if impure != tt.impure {
				t.Errorf("operations of the body reported: %v, want %v: %v", impure, tt.impure, hazards)
			}
			if !last {
				t.Error("no hazard for the token of the last store")
			}
			if unspent != (tt.unspent != "") {
				t.Errorf("token %s reported as never consumed: %v, want %v", tt.unspent, unspent, tt.unspent != "")
			}
		})
	}
}

// TestVerifyViewKinds checks that a strided view and a gather/scatter
// view are views of their tensor view as a partition view is: a store
// through one that a load through another view of the same tensor does
// not wait for is an unsynchronized read, a load before a store that the
// store does not wait for an unsynchronized write, and a chain of tokens
// is none.
func TestVerifyViewKinds(t *testing.T) {
	const tv = "!cuda_tile.tensor_view<?x16xf32, strides=[?,1]>"
	const pv = "!cuda_tile.partition_view<tile=(4x2), padding_value = zero, " + tv + ">"
	views := []struct {
		name, make, typ string
		index           string
	}{
		{"strided", "make_strided_view", "!cuda_tile.strided_view<tile=(4x2), traversal_strides=[2,4], padding_value = zero, " + tv + ">", "%i, %i"},
		{"gather_scatter", "make_gather_scatter_view", "!cuda_tile.gather_scatter_view<tile=(4x2), padding_value = zero, " + tv + ", sparse_dim=0>", "%rows, %j"},
	}
	const weak = ", {memory_ordering_semantics = weak}"
	for _, v := range views {
		prog := func(body string) string {
			return `cuda_tile.module @m {
  cuda_tile.entry @k(%p: !cuda_tile.tile<ptr<f32>>, %n: !cuda_tile.tile<i64>, %i: !cuda_tile.tile<i32>, %j: !cuda_tile.tile<i64>, %rows: !cuda_tile.tile<4xi64>) {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %tview = cuda_tile.make_tensor_view %p, %n, %n : ` + tv + `
    %b = cuda_tile.make_partition_view %tview : ` + pv + `
    %g = cuda_tile.` + v.make + ` %tview : ` + v.typ + `
    %x, %tok1 = cuda_tile.load_view_tko %b, %i, %i, %tok0` + weak + ` : () -> (!cuda_tile.tile<4x2xf32>, !cuda_tile.token)
` + body + `    cuda_tile.return
  }
}`
		}
		hazards := func(body string) []tileir.HazardKind {
			t.Helper()
			mod, err := tileir.ParseString(prog(body))
			if err != nil {
				t.Fatal(err)
			}
			found, shapes := mod.Verify()
			if len(shapes) != 0 {
				t.Errorf("%s: shape errors: %v", v.name, shapes)
			}
			var kinds []tileir.HazardKind
			for _, h := range found {
				if h.Kind == tileir.HazardUnsynchronizedRead || h.Kind == tileir.HazardUnsynchronizedWrite {
					kinds = append(kinds, h.Kind)
				} else if !strings.Contains(h.Message, `"%tok`) {
					t.Errorf("%s: hazard on a value that is not a token: %v", v.name, h)
				}
			}
			return kinds
		}
		store := "    %tok2 = cuda_tile.store_view_tko %x, %g, " + v.index + ", %tok1" + weak + " : !cuda_tile.token\n"
		load := func(tok string) string {
			return "    %y, %tok3 = cuda_tile.load_view_tko %b, %i, %i, " + tok + weak + " : () -> (!cuda_tile.tile<4x2xf32>, !cuda_tile.token)\n"
		}
		if got := hazards(store + load("%tok2")); len(got) != 0 {
			t.Errorf("%s: load after the store, chained: hazards %v", v.name, got)
		}
		// The load waits for the load that made %x, not for the store.
		if got := hazards(store + load("%tok1")); len(got) != 1 || got[0] != tileir.HazardUnsynchronizedRead {
			t.Errorf("%s: load of what the store writes, off its chain: hazards %v, want one unsynchronized read", v.name, got)
		}
		// A store through the view that the earlier load through the
		// partition view does not precede on the chain.
		after := "    %tok2 = cuda_tile.store_view_tko %x, %g, " + v.index + ", %tok0" + weak + " : !cuda_tile.token\n"
		if got := hazards(after); len(got) != 1 || got[0] != tileir.HazardUnsynchronizedWrite {
			t.Errorf("%s: store off the chain of an earlier load: hazards %v, want one unsynchronized write", v.name, got)
		}
		if got := hazards(store); len(got) != 0 {
			t.Errorf("%s: store after the load, chained: hazards %v", v.name, got)
		}
	}
}

// TestVerifyPrintInChain checks that a print is a step of the token
// chain to Verify: a load through a partition view that takes the token
// of a print after a store through a strided view of the same tensor
// waits for the store, and one whose print took the token from before
// the store does not.
func TestVerifyPrintInChain(t *testing.T) {
	const tv = "!cuda_tile.tensor_view<?x16xf32, strides=[?,1]>"
	const pv = "!cuda_tile.partition_view<tile=(4x2), padding_value = zero, " + tv + ">"
	const sv = "!cuda_tile.strided_view<tile=(4x2), traversal_strides=[2,4], padding_value = zero, " + tv + ">"
	const weak = ", {memory_ordering_semantics = weak}"
	hazards := func(printTok string) []tileir.HazardKind {
		t.Helper()
		mod, err := tileir.ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%p: !cuda_tile.tile<ptr<f32>>, %n: !cuda_tile.tile<i64>, %i: !cuda_tile.tile<i32>) {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %tview = cuda_tile.make_tensor_view %p, %n, %n : ` + tv + `
    %b = cuda_tile.make_partition_view %tview : ` + pv + `
    %g = cuda_tile.make_strided_view %tview : ` + sv + `
    %x, %tok1 = cuda_tile.load_view_tko %b, %i, %i, %tok0` + weak + ` : () -> (!cuda_tile.tile<4x2xf32>, !cuda_tile.token)
    %tok2 = cuda_tile.store_view_tko %x, %g, %i, %i, %tok1` + weak + ` : !cuda_tile.token
    %tok3 = cuda_tile.print_tko %x, ` + printTok + `, {str = "%f\n"} : !cuda_tile.token
    %y, %tok4 = cuda_tile.load_view_tko %b, %i, %i, %tok3` + weak + ` : () -> (!cuda_tile.tile<4x2xf32>, !cuda_tile.token)
    cuda_tile.return
  }
}`)
		if err != nil {
			t.Fatal(err)
		}
		found, shapes := mod.Verify()
		if len(shapes) != 0 {
			t.Errorf("shape errors: %v", shapes)
		}
		var kinds []tileir.HazardKind
		for _, h := range found {
			if h.Kind == tileir.HazardUnsynchronizedRead || h.Kind == tileir.HazardUnsynchronizedWrite {
				kinds = append(kinds, h.Kind)
			}
		}
		return kinds
	}
	if got := hazards("%tok2"); len(got) != 0 {
		t.Errorf("print after the store, load after the print: hazards %v", got)
	}
	if got := hazards("%tok1"); len(got) != 1 || got[0] != tileir.HazardUnsynchronizedRead {
		t.Errorf("print before the store, load after the print: hazards %v, want one unsynchronized read", got)
	}
}
