package quant_test

import (
	"fmt"
	"math"
	"testing"

	nnquant "github.com/tmc/lib/nvidia/x/nn/quant"
)

func tensorBox() nnquant.BoxDescriptor {
	return nnquant.BoxDescriptor{
		Rank: 2, DataType: nnquant.TypeFloat16, GlobalAddress: 4096,
		GlobalDims: [3]uint64{64, 8, 1}, GlobalStrides: [3]int64{128, 0, 0},
		BoxDims: [3]uint32{16, 4, 1}, ElementStrides: [3]uint32{1, 1, 1},
	}
}

func TestTensorMapScalarProfiles(t *testing.T) {
	for _, arch := range []string{nnquant.ArchSM100a, nnquant.ArchSM121a} {
		for _, op := range []nnquant.TensorMapOperation{nnquant.TensorMapTiledLoad, nnquant.TensorMapTiledStore} {
			for _, dt := range []nnquant.DataType{nnquant.TypeFloat16, nnquant.TypeFloat32} {
				for _, rank := range []int{2, 3} {
					for _, sw := range []nnquant.SwizzleMode{nnquant.SwizzleNone, nnquant.Swizzle32B, nnquant.Swizzle64B, nnquant.Swizzle128B} {
						t.Run(fmt.Sprintf("%s/%s/%s/%d/%s", arch, op, dt, rank, sw), func(t *testing.T) {
							b := tensorBox()
							b.DataType, b.Rank, b.Swizzle = dt, rank, sw
							b.BoxDims[0] = uint32(32 / (dt.BitsPerElement() / 8))
							b.GlobalDims[0], b.GlobalStrides[0] = 256, 1024
							if rank == 3 {
								b.GlobalDims[2], b.GlobalStrides[1] = 2, 8192
							}
							if err := b.ValidateTensorMap(arch, op); err != nil {
								t.Fatal(err)
							}
						})
					}
				}
			}
		}
	}
}

func TestTensorMapFieldBoundaries(t *testing.T) {
	for _, tt := range []struct {
		name   string
		change func(*nnquant.BoxDescriptor)
	}{
		{"largest unswizzled scalar box", func(b *nnquant.BoxDescriptor) {
			b.DataType = nnquant.TypeFloat32
			b.GlobalDims[0] = 256
			b.GlobalStrides[0] = 1024
			b.BoxDims[0] = 256
		}},
		{"base need not align to box boundary", func(b *nnquant.BoxDescriptor) { b.GlobalAddress += 16; b.BoxDims[0] = 64 }},
		{"dimension boundary", func(b *nnquant.BoxDescriptor) { b.GlobalDims[0] = 1 << 32; b.GlobalStrides[0] = 1 << 33 }},
		{"stride boundary", func(b *nnquant.BoxDescriptor) { b.GlobalStrides[0] = 1<<40 - 16 }},
		{"sampling", func(b *nnquant.BoxDescriptor) { b.ElementStrides = [3]uint32{8, 8, 1} }},
		{"load tail", func(b *nnquant.BoxDescriptor) { b.GlobalDims[1] = 1 }},
		{"interleave16", func(b *nnquant.BoxDescriptor) {
			b.Rank = 3
			b.GlobalDims[2] = 2
			b.GlobalStrides[1] = 1024
			b.Interleave = nnquant.Interleave16B
			b.BoxDims[0] = 1
		}},
		{"interleave32", func(b *nnquant.BoxDescriptor) {
			b.Rank = 3
			b.GlobalDims[2] = 2
			b.GlobalStrides[1] = 1024
			b.Interleave = nnquant.Interleave32B
			b.Swizzle = nnquant.Swizzle32B
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			b := tensorBox()
			tt.change(&b)
			if err := b.ValidateTensorMap(nnquant.ArchSM121a, nnquant.TensorMapTiledLoad); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestTensorMapRejectedFields(t *testing.T) {
	for _, tt := range []struct {
		name   string
		change func(*nnquant.BoxDescriptor)
	}{
		{"dimension limit", func(b *nnquant.BoxDescriptor) { b.GlobalDims[0] = 1<<32 + 1; b.GlobalStrides[0] = 1 << 35 }},
		{"box limit", func(b *nnquant.BoxDescriptor) { b.BoxDims[1] = 257 }},
		{"sampling limit", func(b *nnquant.BoxDescriptor) { b.ElementStrides[1] = 9 }},
		{"stride limit", func(b *nnquant.BoxDescriptor) { b.GlobalStrides[0] = 1 << 40 }},
		{"inner width", func(b *nnquant.BoxDescriptor) { b.BoxDims[0] = 7 }},
		{"swizzle span", func(b *nnquant.BoxDescriptor) { b.BoxDims[0] = 32; b.Swizzle = nnquant.Swizzle32B }},
		{"atom swizzle subset", func(b *nnquant.BoxDescriptor) { b.Swizzle = nnquant.Swizzle128BAtom32B }},
		{"interleave rank", func(b *nnquant.BoxDescriptor) { b.Interleave = nnquant.Interleave16B }},
		{"interleave32 base", func(b *nnquant.BoxDescriptor) {
			b.Rank = 3
			b.GlobalDims[2] = 2
			b.GlobalStrides[1] = 1024
			b.Interleave = nnquant.Interleave32B
			b.Swizzle = nnquant.Swizzle32B
			b.GlobalAddress += 16
		}},
		{"interleave32 swizzle", func(b *nnquant.BoxDescriptor) {
			b.Rank = 3
			b.GlobalDims[2] = 2
			b.GlobalStrides[1] = 1024
			b.Interleave = nnquant.Interleave32B
		}},
		{"interleave32 stride", func(b *nnquant.BoxDescriptor) {
			b.Rank = 3
			b.GlobalDims[2] = 2
			b.GlobalStrides = [3]int64{144, 1152, 0}
			b.Interleave = nnquant.Interleave32B
			b.Swizzle = nnquant.Swizzle32B
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			b := tensorBox()
			tt.change(&b)
			if err := b.ValidateTensorMap(nnquant.ArchSM121a, nnquant.TensorMapTiledLoad); err == nil {
				t.Fatal("invalid tiled metadata accepted")
			}
		})
	}
	b := tensorBox()
	if err := b.ValidateTensorMap("sm_999a", nnquant.TensorMapTiledLoad); err == nil {
		t.Fatal("unknown target accepted")
	}
	for _, op := range []nnquant.TensorMapOperation{"", "im2col", "tiled-reduction", "global-to-tmem"} {
		if err := b.ValidateTensorMap(nnquant.ArchSM121a, op); err == nil {
			t.Fatalf("unknown operation %q accepted", op)
		}
	}
	b.GlobalDims[1] = 1
	if err := b.ValidateTensorMap(nnquant.ArchSM121a, nnquant.TensorMapTiledStore); err == nil {
		t.Fatal("store outside full-box profile accepted")
	}
}

func TestPrepackRejectsNonexistentSM90f(t *testing.T) {
	b := tensorBox()
	if err := b.Validate("sm_90f"); err == nil {
		t.Errorf("BoxDescriptor.Validate(\"sm_90f\") = nil, want error (Hopper has no family target)")
	}
	if err := b.ValidateTensorMap("sm_90f", nnquant.TensorMapTiledLoad); err == nil {
		t.Errorf("BoxDescriptor.ValidateTensorMap(\"sm_90f\") = nil, want error (Hopper has no family target)")
	}
	if _, err := nnquant.NewLayoutTransformer("sm_90f", nnquant.TypeFloat16); err == nil {
		t.Errorf("NewLayoutTransformer(\"sm_90f\") = nil, want error (Hopper has no family target)")
	}
}

func TestHostDescriptorMalformedStorage(t *testing.T) {
	for _, tt := range []struct {
		name   string
		change func(*nnquant.BoxDescriptor)
	}{
		{"rank", func(b *nnquant.BoxDescriptor) { b.Rank = 4 }},
		{"dtype", func(b *nnquant.BoxDescriptor) { b.DataType = "future" }},
		{"swizzle", func(b *nnquant.BoxDescriptor) { b.Swizzle = 99 }},
		{"interleave", func(b *nnquant.BoxDescriptor) { b.Interleave = 99 }},
		{"base", func(b *nnquant.BoxDescriptor) { b.GlobalAddress++ }},
		{"zero dimension", func(b *nnquant.BoxDescriptor) { b.GlobalDims[0] = 0 }},
		{"zero box", func(b *nnquant.BoxDescriptor) { b.BoxDims[1] = 0 }},
		{"zero element stride", func(b *nnquant.BoxDescriptor) { b.ElementStrides[1] = 0 }},
		{"negative stride", func(b *nnquant.BoxDescriptor) { b.GlobalStrides[0] = -128 }},
		{"zero stride", func(b *nnquant.BoxDescriptor) { b.GlobalStrides[0] = 0 }},
		{"unaligned stride", func(b *nnquant.BoxDescriptor) { b.GlobalStrides[0] = 129 }},
		{"overlapping rows", func(b *nnquant.BoxDescriptor) { b.GlobalStrides[0] = 16 }},
		{"overlapping planes", func(b *nnquant.BoxDescriptor) { b.Rank = 3; b.GlobalDims[2] = 2; b.GlobalStrides[1] = 128 }},
		{"unused dimension", func(b *nnquant.BoxDescriptor) { b.GlobalDims[2] = 2 }},
		{"unused box", func(b *nnquant.BoxDescriptor) { b.BoxDims[2] = 2 }},
		{"unused element stride", func(b *nnquant.BoxDescriptor) { b.ElementStrides[2] = 2 }},
		{"unused global stride", func(b *nnquant.BoxDescriptor) { b.GlobalStrides[1] = 128 }},
		{"row overflow", func(b *nnquant.BoxDescriptor) { b.GlobalDims[0] = math.MaxUint64 }},
		{"storage overflow", func(b *nnquant.BoxDescriptor) { b.GlobalDims[1] = math.MaxUint64; b.GlobalAddress = 0 }},
		{"address overflow", func(b *nnquant.BoxDescriptor) { b.GlobalAddress = math.MaxUint64 - 15 }},
		{"box overflow", func(b *nnquant.BoxDescriptor) {
			b.Rank = 3
			b.GlobalDims[2] = 2
			b.GlobalStrides[1] = 1024
			b.BoxDims = [3]uint32{math.MaxUint32, math.MaxUint32, math.MaxUint32}
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			b := tensorBox()
			tt.change(&b)
			if err := b.Validate(nnquant.ArchSM121a); err == nil {
				t.Fatal("invalid host metadata accepted")
			}
			if b.TotalSizeBytes() != 0 || b.BoxSizeBytes() != 0 {
				t.Fatal("malformed metadata returned usable byte extents")
			}
		})
	}
	var nilBox *nnquant.BoxDescriptor
	if nilBox.Validate(nnquant.ArchSM121a) == nil || nilBox.TotalSizeBytes() != 0 || nilBox.BoxSizeBytes() != 0 {
		t.Fatal("nil descriptor accepted")
	}
	b := tensorBox()
	if got := b.TotalSizeBytes(); got != 1024 {
		t.Fatal("host padded size", got)
	}
	if got := b.BoxSizeBytes(); got != 128 {
		t.Fatal("host box size", got)
	}
}

func TestHostFormatsAreNotTensorMapDtypes(t *testing.T) {
	for _, dt := range []nnquant.DataType{nnquant.TypeQ8_0, nnquant.TypeIQ2_XXS, nnquant.TypeMXFP4, nnquant.TypeFP8_E4M3, nnquant.TypeFP8_E5M2} {
		t.Run(string(dt), func(t *testing.T) {
			b := tensorBox()
			b.DataType = dt
			if err := b.Validate(nnquant.ArchSM121a); err != nil {
				t.Fatal("host storage refused", err)
			}
			for _, op := range []nnquant.TensorMapOperation{nnquant.TensorMapTiledLoad, nnquant.TensorMapTiledStore} {
				if err := b.ValidateTensorMap(nnquant.ArchSM121a, op); err == nil {
					t.Fatal("host format reinterpreted as a CUDA scalar dtype")
				}
			}
		})
	}
	for _, tt := range []struct {
		name string
		pack func() (*nnquant.PrepackedTensor, error)
	}{
		{"q8", func() (*nnquant.PrepackedTensor, error) { return nnquant.RepackQ8_0(make([]byte, 34), 1, 32) }},
		{"iq2", func() (*nnquant.PrepackedTensor, error) {
			return nnquant.RepackIQ2_XXS(make([]byte, 66), 1, 256)
		}},
		{"mxfp4", func() (*nnquant.PrepackedTensor, error) {
			return nnquant.PackMXFP4(make([]float32, 32), 1, 32, 32)
		}},
		{"fp8", func() (*nnquant.PrepackedTensor, error) {
			return nnquant.QuantizeFP8(make([]float32, 32), 1, 32, nnquant.TypeFP8_E4M3)
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			p, err := tt.pack()
			if err != nil {
				t.Fatal(err)
			}
			if err := p.BoxDesc.Validate(p.Arch); err != nil {
				t.Fatal("ordinary pack no longer describes valid host storage", err)
			}
		})
	}
}
