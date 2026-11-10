package tileir

import (
	"fmt"
	"testing"
)

// widthModule returns a kernel that adds one to n consecutive floats at %p,
// built from an iota and a pointer tile of n lanes.
func widthModule(n int64) string {
	return fmt.Sprintf(`cuda_tile.module @m {
  cuda_tile.entry @k(%%p: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %%t0 = cuda_tile.make_token : !cuda_tile.token
    %%i = cuda_tile.iota : !cuda_tile.tile<%[1]dxi64>
    %%p1 = cuda_tile.reshape %%p : !cuda_tile.tile<1x!cuda_tile.ptr<f32>>
    %%pn = cuda_tile.broadcast %%p1 : !cuda_tile.tile<%[1]dx!cuda_tile.ptr<f32>>
    %%q = cuda_tile.offset %%pn, %%i : !cuda_tile.tile<%[1]dx!cuda_tile.ptr<f32>>
    %%v, %%t1 = cuda_tile.load_ptr_tko %%q, %%t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<%[1]dxf32>, !cuda_tile.token)
    %%one = cuda_tile.constant {value = 1.0} : !cuda_tile.tile<%[1]dxf32>
    %%w = cuda_tile.addf %%v, %%one, {rounding_mode = nearest_even} : !cuda_tile.tile<%[1]dxf32>
    %%t2 = cuda_tile.store_ptr_tko %%q, %%w, %%t1, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}
`, n)
}

// TestEncodeTileWidths checks that the encoder writes iota and pointer
// tiles of any power-of-two width cuda-tile accepts (maxTileNumElements,
// Types.h:43), not only the widths vectorWidth bounds source routes to.
func TestEncodeTileWidths(t *testing.T) {
	tests := []struct {
		n    int64
		want bool
	}{
		{1, true},
		{1024, true},
		{2048, true},
		{4096, true},
		{maxTileElements, true},
		{3, false},
		{2047, false},
		{2 * maxTileElements, false},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprint(tt.n), func(t *testing.T) {
			mod, err := ParseString(widthModule(tt.n))
			if err != nil {
				t.Fatal(err)
			}
			data, err := mod.EncodeBytecode()
			if got := err == nil; got != tt.want {
				t.Fatalf("EncodeBytecode: err = %v, want success %v", err, tt.want)
			}
			if !tt.want {
				return
			}
			bm, err := DecodeBytecodeBytes(data)
			if err != nil {
				t.Fatal(err)
			}
			if fn := bm.Functions[0]; fn.BodyDecodeError != nil {
				t.Fatal(fn.BodyDecodeError)
			}
		})
	}
}
