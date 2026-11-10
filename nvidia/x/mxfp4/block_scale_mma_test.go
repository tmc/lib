package mxfp4

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

func TestConformantBlock32RoundTripVsFloat32Block(t *testing.T) {
	tests := []struct {
		name string
		gen  func(i int) float32
	}{
		{
			name: "power_of_two_exact_grid",
			gen: func(i int) float32 {
				return E2M1Table[i%16] * 2.0
			},
		},
		{
			name: "sinusoid_weights",
			gen: func(i int) float32 {
				return float32(math.Sin(float64(i+1)*0.37)) * 4.5
			},
		},
		{
			name: "all_zeros",
			gen: func(int) float32 {
				return 0
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var blockVals [32]float32
			for i := range blockVals {
				blockVals[i] = tt.gen(i)
			}

			cb := QuantizeConformantBlock32(blockVals)
			wire, err := cb.MarshalBinary()
			if err != nil {
				t.Fatalf("MarshalBinary: %v", err)
			}
			if len(wire) != OCPBlockBytes {
				t.Fatalf("MarshalBinary len = %d, want %d (17-byte OCP block)", len(wire), OCPBlockBytes)
			}

			ocpPacked, err := PackOCPBlocks(blockVals[:])
			if err != nil {
				t.Fatalf("PackOCPBlocks: %v", err)
			}
			if !bytes.Equal(wire, ocpPacked) {
				t.Errorf("MarshalBinary bytes differ from PackOCPBlocks")
			}

			// Contrast with the legacy 20-byte float32-scaled group representation (16 packed + 4 float32).
			fp32Packed, fp32Scales, err := Quantize(blockVals[:], DefaultGroupSize)
			if err != nil {
				t.Fatalf("Quantize: %v", err)
			}
			fp32BlockBytes := len(fp32Packed) + len(fp32Scales)*4
			if fp32BlockBytes != 20 {
				t.Fatalf("float32-scaled block size = %d, want 20", fp32BlockBytes)
			}
			if len(wire) >= fp32BlockBytes {
				t.Errorf("conformant block (%dB) should be smaller than float32-scaled block (%dB)", len(wire), fp32BlockBytes)
			}

			var decoded ConformantBlock32
			if err := decoded.UnmarshalBinary(wire); err != nil {
				t.Fatalf("UnmarshalBinary: %v", err)
			}
			deq := DequantizeConformantBlock32(decoded)
			for i, want := range blockVals {
				if math.IsNaN(float64(deq[i])) || math.IsInf(float64(deq[i]), 0) {
					t.Fatalf("deq[%d] = %v, want finite", i, deq[i])
				}
				if tt.name == "power_of_two_exact_grid" && deq[i] != want {
					t.Errorf("deq[%d] = %v, want exact %v", i, deq[i], want)
				}
			}
		})
	}

	var b ConformantBlock32
	if err := b.UnmarshalBinary(make([]byte, 20)); err == nil {
		t.Error("expected error when unmarshaling 20-byte slice into 17-byte ConformantBlock32")
	}
	nanBlock := make([]byte, 17)
	nanBlock[16] = 0xFF
	if err := b.UnmarshalBinary(nanBlock); err == nil {
		t.Error("expected error when unmarshaling 0xFF NaN scale")
	}
}

func TestNewBlockScaleMMAPlan(t *testing.T) {
	tests := []struct {
		name            string
		cfg             BlockScaleMMAConfig
		wantErr         bool
		wantUnsupported bool
		wantHWMMA       bool
	}{
		{
			name: "sm_121a_hw_mma",
			cfg: BlockScaleMMAConfig{
				M:                  16,
				N:                  8,
				K:                  64,
				TargetArch:         "sm_121a",
				RequireHardwareMMA: true,
			},
			wantHWMMA: true,
		},
		{
			name: "sm_120a_hw_mma",
			cfg: BlockScaleMMAConfig{
				M:                  32,
				N:                  16,
				K:                  128,
				TargetArch:         "sm_120a",
				RequireHardwareMMA: true,
			},
			wantHWMMA: true,
		},
		{
			name: "sm_121f_hw_mma",
			cfg: BlockScaleMMAConfig{
				M:                  16,
				N:                  8,
				K:                  64,
				TargetArch:         "sm_121f",
				RequireHardwareMMA: true,
			},
			wantHWMMA: true,
		},
		{
			// mma.sync block_scale is sm_120-family only; sm_100a uses tcgen05.mma.
			name: "sm_100a_require_hw_unsupported",
			cfg: BlockScaleMMAConfig{
				M:                  16,
				N:                  8,
				K:                  64,
				TargetArch:         "sm_100a",
				RequireHardwareMMA: true,
			},
			wantErr:         true,
			wantUnsupported: true,
		},
		{
			name: "sm_100a_lut_fallback",
			cfg: BlockScaleMMAConfig{
				M:                  16,
				N:                  8,
				K:                  64,
				TargetArch:         "sm_100a",
				RequireHardwareMMA: false,
			},
			wantHWMMA: false,
		},
		{
			name: "sm_80_require_hw_unsupported",
			cfg: BlockScaleMMAConfig{
				M:                  16,
				N:                  8,
				K:                  64,
				TargetArch:         "sm_80",
				RequireHardwareMMA: true,
			},
			wantErr:         true,
			wantUnsupported: true,
		},
		{
			name: "sm_80_lut_fallback",
			cfg: BlockScaleMMAConfig{
				M:                  16,
				N:                  8,
				K:                  64,
				TargetArch:         "sm_80",
				RequireHardwareMMA: false,
			},
			wantHWMMA: false,
		},
		{
			name: "unaligned_M",
			cfg: BlockScaleMMAConfig{
				M:          8,
				N:          8,
				K:          64,
				TargetArch: "sm_121a",
			},
			wantErr: true,
		},
		{
			name: "unaligned_N",
			cfg: BlockScaleMMAConfig{
				M:          16,
				N:          4,
				K:          64,
				TargetArch: "sm_121a",
			},
			wantErr: true,
		},
		{
			name: "unaligned_K",
			cfg: BlockScaleMMAConfig{
				M:          16,
				N:          8,
				K:          32,
				TargetArch: "sm_121a",
			},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			plan, err := NewBlockScaleMMAPlan(tt.cfg)
			if (err != nil) != tt.wantErr {
				t.Fatalf("NewBlockScaleMMAPlan(%+v) err = %v, wantErr %v", tt.cfg, err, tt.wantErr)
			}
			if tt.wantUnsupported && !errors.Is(err, cudaerrors.ErrUnsupported) {
				t.Fatalf("err = %v, want errors.Is(_, cudaerrors.ErrUnsupported)", err)
			}
			if tt.wantErr {
				return
			}
			if got := plan.UsesHardwareBlockScaleMMA(); got != tt.wantHWMMA {
				t.Errorf("UsesHardwareBlockScaleMMA() = %v, want %v", got, tt.wantHWMMA)
			}
			if got := plan.Config(); got != tt.cfg {
				t.Errorf("Config() = %+v, want %+v", got, tt.cfg)
			}
		})
	}
}

func TestBlockScaleMMASimulateGEMMAndEmitCUDA(t *testing.T) {
	plan, err := NewBlockScaleMMAPlan(BlockScaleMMAConfig{
		M:                  16,
		N:                  8,
		K:                  64,
		TargetArch:         "sm_121a",
		RequireHardwareMMA: true,
	})
	if err != nil {
		t.Fatalf("NewBlockScaleMMAPlan: %v", err)
	}

	blocksPerK := 64 / DefaultGroupSize
	a := make([][32]float32, 16*blocksPerK)
	for i := range a {
		for j := range a[i] {
			a[i][j] = float32(math.Sin(float64(i*32+j+1)*0.19)) * 2.5
		}
	}
	b := make([][32]float32, 8*blocksPerK)
	for i := range b {
		for j := range b[i] {
			b[i][j] = float32(math.Cos(float64(i*32+j+3)*0.23)) * 1.8
		}
	}

	out, cosSim, err := plan.SimulateGEMM(a, b)
	if err != nil {
		t.Fatalf("SimulateGEMM: %v", err)
	}
	if len(out) != 16*8 {
		t.Fatalf("len(out) = %d, want %d", len(out), 16*8)
	}
	if cosSim <= 0.98 {
		t.Errorf("SimulateGEMM cosine similarity = %.6f, want > 0.98", cosSim)
	}

	src, err := plan.EmitCUDA("mxfp4_block_mma_kernel")
	if err != nil {
		t.Fatalf("EmitCUDA: %v", err)
	}
	if strings.Contains(src, "#include <stdint.h>") {
		t.Errorf("EmitCUDA must not contain #include <stdint.h>")
	}
	const wantPTX = "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0"
	if !strings.Contains(src, wantPTX) {
		t.Errorf("EmitCUDA missing PTX mnemonic %q", wantPTX)
	}
	const wantOperands = "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};"
	if !strings.Contains(src, wantOperands) {
		t.Errorf("EmitCUDA missing exact PTX operands %q", wantOperands)
	}
	// The asm must be compiled only for the sm_120 family: an sm_100a build
	// would otherwise reach an instruction ptxas rejects there.
	const wantGuard = "#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || " +
		"(defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300)\n"
	if !strings.Contains(src, wantGuard) {
		t.Errorf("EmitCUDA missing sm_120-family guard %q", wantGuard)
	}
	if !strings.Contains(src, "mxfp4_block_mma_kernel_e2m1_lut") {
		t.Errorf("EmitCUDA missing software LUT fallback helper")
	}
}

// TestBlockScaleMMATileFallback runs EmitCUDA's tile helper on the host
// emulator, where __CUDA_ARCH__ is undefined and the software fallback is
// compiled, and checks every lane's d0..d3 against the m16n8k64 product
// assembled from the PTX ISA fragment layout.
func TestBlockScaleMMATileFallback(t *testing.T) {
	plan, err := NewBlockScaleMMAPlan(BlockScaleMMAConfig{M: 16, N: 8, K: 64, TargetArch: "sm_80"})
	if err != nil {
		t.Fatal(err)
	}
	src, err := plan.EmitCUDA("mx")
	if err != nil {
		t.Fatal(err)
	}
	src += `
__global__ void tile(const uint32_t* a, const uint32_t* b, const uint32_t* sfa, const uint32_t* sfb, const float* c, float* d) {
    const int l = threadIdx.x;
    mx_tile_m16n8k64(d[4*l], d[4*l+1], d[4*l+2], d[4*l+3],
        a[4*l], a[4*l+1], a[4*l+2], a[4*l+3], b[2*l], b[2*l+1],
        c[4*l], c[4*l+1], c[4*l+2], c[4*l+3], sfa[l], sfb[l]);
}`

	rng := rand.New(rand.NewPCG(5, 6))
	var A [16][64]uint8
	var B [64][8]uint8
	var sfA [16][2]uint8 // UE8M0 exponents, near 127 to keep products finite
	var sfB [2][8]uint8
	for r := range A {
		for k := range A[r] {
			A[r][k] = uint8(rng.IntN(16))
		}
		sfA[r] = [2]uint8{uint8(124 + rng.IntN(7)), uint8(124 + rng.IntN(7))}
	}
	for k := range B {
		for c := range B[k] {
			B[k][c] = uint8(rng.IntN(16))
		}
	}
	for c := range 8 {
		sfB[0][c], sfB[1][c] = uint8(124+rng.IntN(7)), uint8(124+rng.IntN(7))
	}

	// Place operands in lane registers per the PTX ISA m16n8k64 .e2m1
	// layout, and scales per thread-id 0, byte-id 0.
	a := make([]uint32, 32*4)
	b := make([]uint32, 32*2)
	sfa := make([]uint32, 32)
	sfb := make([]uint32, 32)
	c := make([]float32, 32*4)
	for lane := range 32 {
		g, tg := lane>>2, lane&3
		for reg := range 4 {
			row, k0 := g+8*(reg&1), 8*tg+32*(reg>>1)
			for n := range 8 {
				a[4*lane+reg] |= uint32(A[row][k0+n]) << (4 * n)
			}
		}
		for reg := range 2 {
			k0 := 8*tg + 32*reg
			for n := range 8 {
				b[2*lane+reg] |= uint32(B[k0+n][g]) << (4 * n)
			}
		}
		switch tg {
		case 0:
			sfa[lane] = uint32(sfA[g][0]) | uint32(sfA[g][1])<<8
			sfb[lane] = uint32(sfB[0][g]) | uint32(sfB[1][g])<<8
		case 1:
			sfa[lane] = uint32(sfA[g+8][0]) | uint32(sfA[g+8][1])<<8
		}
		for i := range 4 {
			c[4*lane+i] = float32(lane*4+i) / 8
		}
	}

	res, err := cudahostemu.Run(t.Context(), t.TempDir(), cudahostemu.Program{
		Source: src,
		Launch: "eg_emu_launch(dim3(1), dim3(32), 0, tile, a, b, sfa, sfb, c, d)",
		Buffers: []cudahostemu.Buffer{
			{Name: "a", CType: "uint32_t", Data: u32Bytes(a)},
			{Name: "b", CType: "uint32_t", Data: u32Bytes(b)},
			{Name: "sfa", CType: "uint32_t", Data: u32Bytes(sfa)},
			{Name: "sfb", CType: "uint32_t", Data: u32Bytes(sfb)},
			{Name: "c", CType: "float", Data: f32Bytes(c)},
			{Name: "d", CType: "float", Data: cudahostemu.Poison(32 * 4 * 4)},
		},
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip("no host C++ compiler")
	}
	if err != nil {
		t.Fatal(err)
	}
	d := res["d"]
	for lane := range 32 {
		g, tg := lane>>2, lane&3
		for i := range 4 {
			row, col := g+8*(i>>1), 2*tg+i&1
			want := float64(c[4*lane+i])
			for k := range 64 {
				want += float64(E2M1Table[A[row][k]]) * float64(UE8M0(sfA[row][k/32]).Float32()) *
					float64(E2M1Table[B[k][col]]) * float64(UE8M0(sfB[k/32][col]).Float32())
			}
			got := math.Float32frombits(binary.LittleEndian.Uint32(d[16*lane+4*i:]))
			if !closeRel(got, float32(want), 1e-5) {
				t.Errorf("lane %d d%d (row %d, col %d) = %v, want %v", lane, i, row, col, got, want)
			}
		}
	}
}

func u32Bytes(v []uint32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], x)
	}
	return b
}

func f32Bytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
	}
	return b
}

// TestHardwareBlockScaleMMAMatchesDeviceTable checks the target gate shared by
// EmitBlockScaleMMA and EmitNVFP4GEMV against what ptxas accepted for the
// mmasyncmxf4 fixture in cudadevicetable, for every target it probed. sm_121
// and sm_121a differ there: only the arch-specific target has the instruction.
func TestHardwareBlockScaleMMAMatchesDeviceTable(t *testing.T) {
	var supported int
	for _, target := range cudadevicetable.Targets() {
		rec, _ := cudadevicetable.LookupTarget(target)
		want, err := rec.Supports("mmasyncmxf4")
		if err != nil {
			t.Errorf("%s: %v", target, err)
			continue
		}
		if got := supportsHardwareBlockScaleMMA(target); got != want {
			t.Errorf("supportsHardwareBlockScaleMMA(%q) = %v, but ptxas %s the mmasyncmxf4 probe", target, got, map[bool]string{true: "accepted", false: "rejected"}[want])
		}
		if want {
			supported++
		}
	}
	if supported < 2 {
		t.Fatalf("device table has %d targets with mmasyncmxf4, want sm_120a and sm_121a at least", supported)
	}
}
