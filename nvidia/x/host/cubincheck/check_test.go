package cubincheck

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestUnavailable(t *testing.T) {
	if _, ok := SharedLimit(elf.Kernel{}, 90, -1, sass.DeviceProperties{}, [3]int{}); ok {
		t.Fatal("accepted unknown dynamic shared size without hardware limits")
	}
	got, err := Check(nil, 9, 0, []Binding{{Symbol: "x"}, {Symbol: "y"}})
	if err == nil {
		t.Fatal("accepted empty cubin")
	}
	for _, name := range []string{"target", "abi", "static-headroom", "decode", "resources", "asyncwait", "smembounds", "barrier"} {
		want := Coverage{Requested: 2, Unavailable: 2}
		if got[name] != want {
			t.Errorf("%s = %+v, want %+v", name, got[name], want)
		}
	}
}

func TestSharedFindings(t *testing.T) {
	a := []sass.SharedAccess{
		{Address: 0x10, Verdict: sass.SharedUnknown, Reason: "first"},
		{Address: 0x20, Verdict: sass.SharedUnknown, Reason: "second"},
		{Address: 0x30, Verdict: sass.SharedOutOfBounds},
	}
	for _, n := range []int{2, 3} {
		ok, err := sharedFindings(a[:n], nil)
		if ok != (n == 3) || err == nil || !strings.Contains(err.Error(), "first") || !strings.Contains(err.Error(), "second") {
			t.Fatalf("sharedFindings(%d accesses) = %v, %v", n, ok, err)
		}
	}
}

func TestValidateBlockBounds(t *testing.T) {
	for _, tt := range []struct {
		name               string
		block, req, maxdim [3]int
		wantY, wantZ       int
		wantBlockX         int
	}{
		{
			name:       "valid 2D 32x4x1",
			block:      [3]int{32, 4, 1},
			wantY:      4,
			wantZ:      1,
			wantBlockX: 32,
		},
		{
			name:       "valid 3D 16x8x4",
			block:      [3]int{16, 8, 4},
			wantY:      8,
			wantZ:      4,
			wantBlockX: 16,
		},
		{
			name:       "valid max z 1x1x64",
			block:      [3]int{1, 1, 64},
			wantY:      1,
			wantZ:      64,
			wantBlockX: 1,
		},
		{
			name:       "valid max threads 16x1x64",
			block:      [3]int{16, 1, 64},
			wantY:      1,
			wantZ:      64,
			wantBlockX: 16,
		},
		{
			name:       "matching ReqNTID",
			block:      [3]int{32, 4, 1},
			req:        [3]int{32, 4, 1},
			wantY:      4,
			wantZ:      1,
			wantBlockX: 32,
		},
		{
			name:       "ReqNTID mismatch fails closed",
			block:      [3]int{32, 4, 1},
			req:        [3]int{32, 8, 1},
			wantY:      0,
			wantZ:      0,
			wantBlockX: 32,
		},
		{
			name:       "invalid z=65",
			block:      [3]int{1, 1, 65},
			wantY:      0,
			wantZ:      0,
			wantBlockX: 1,
		},
		{
			name:       "invalid x*y*z=1025",
			block:      [3]int{41, 25, 1},
			wantY:      0,
			wantZ:      0,
			wantBlockX: 41,
		},
		{
			name:       "invalid x*y*z=1025 1D",
			block:      [3]int{1025, 1, 1},
			wantY:      0,
			wantZ:      0,
			wantBlockX: 1025,
		},
		{
			name:       "too many threads 32x4x9",
			block:      [3]int{32, 4, 9},
			wantY:      0,
			wantZ:      0,
			wantBlockX: 32,
		},
		{
			name:       "missing z",
			block:      [3]int{32, 4, 0},
			wantY:      0,
			wantZ:      0,
			wantBlockX: 32,
		},
		{
			name:       "negative dim",
			block:      [3]int{32, -4, 1},
			wantY:      0,
			wantZ:      0,
			wantBlockX: 32,
		},
		{
			name:       "overflow x*y",
			block:      [3]int{math.MaxInt, 2, 1},
			wantY:      0,
			wantZ:      0,
			wantBlockX: math.MaxInt,
		},
		{
			name:       "overflow y*z",
			block:      [3]int{1, math.MaxInt, math.MaxInt},
			wantY:      0,
			wantZ:      0,
			wantBlockX: 1,
		},
		{
			name:       "fits MaxNTID",
			block:      [3]int{32, 4, 1},
			maxdim:     [3]int{128, 1, 1},
			wantY:      4,
			wantZ:      1,
			wantBlockX: 32,
		},
		{
			name:       "exceeds MaxNTID",
			block:      [3]int{32, 8, 1},
			maxdim:     [3]int{128, 1, 1},
			wantY:      0,
			wantZ:      0,
			wantBlockX: 32,
		},
		{
			name:       "malformed MaxNTID fails closed",
			block:      [3]int{32, 4, 1},
			maxdim:     [3]int{0, 128, 1},
			wantY:      0,
			wantZ:      0,
			wantBlockX: 32,
		},
		{
			name:       "overflow MaxNTID clamped safely",
			block:      [3]int{32, 4, 1},
			maxdim:     [3]int{math.MaxInt, math.MaxInt, 1},
			wantY:      4,
			wantZ:      1,
			wantBlockX: 32,
		},
		{
			name:       "static-only valid ReqNTID fallback",
			block:      [3]int{},
			req:        [3]int{16, 8, 4},
			wantY:      8,
			wantZ:      4,
			wantBlockX: 16,
		},
		{
			name:       "static-only invalid ReqNTID fails closed",
			block:      [3]int{},
			req:        [3]int{1, 1, 65},
			wantY:      0,
			wantZ:      0,
			wantBlockX: 1,
		},
		{
			name:       "static-only ReqNTID exceeds MaxNTID fails closed",
			block:      [3]int{},
			req:        [3]int{32, 8, 1},
			maxdim:     [3]int{128, 1, 1},
			wantY:      0,
			wantZ:      0,
			wantBlockX: 32,
		},
		{
			name:       "static-only unknown fails closed",
			block:      [3]int{},
			wantY:      0,
			wantZ:      0,
			wantBlockX: 0,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			k := elf.Kernel{ReqNTID: tt.req, MaxNTID: tt.maxdim}
			bb := ValidateBlockBounds(k, tt.block)
			if bb.BlockY != tt.wantY || bb.MaxBlockY != tt.wantY ||
				bb.BlockZ != tt.wantZ || bb.MaxBlockZ != tt.wantZ ||
				bb.BlockX != tt.wantBlockX {
				t.Fatalf("ValidateBlockBounds(%+v, %v) = %+v, want BlockX=%d Y=%d Z=%d",
					k, tt.block, bb, tt.wantBlockX, tt.wantY, tt.wantZ)
			}
			lim, ok := SharedLimit(k, 90, 0, sass.DeviceProperties{}, tt.block)
			if !ok || lim.BlockX != tt.wantBlockX {
				t.Fatalf("SharedLimit = %+v ok=%v, want ok=true BlockX=%d", lim, ok, tt.wantBlockX)
			}
		})
	}
}
