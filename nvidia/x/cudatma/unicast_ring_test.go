package cudatma

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaerrors"
)

func TestUnicastRingConfigValidate(t *testing.T) {
	validBase := UnicastRingConfig{
		Stages:       3,
		TileWidth:    64,
		TileHeight:   32,
		ElementBytes: 2,
		SwizzleBytes: 128,
		TargetArch:   "sm_121a",
	}

	tests := []struct {
		name            string
		cfg             UnicastRingConfig
		wantErr         bool
		wantUnsupported bool
		wantTileBytes   int
		wantSharedBytes int
	}{
		{
			name:            "ValidSM121aBF16",
			cfg:             validBase,
			wantErr:         false,
			wantTileBytes:   4096,
			wantSharedBytes: 3*4096 + 3*8,
		},
		{
			name: "ValidSM90aFP8",
			cfg: UnicastRingConfig{
				Stages:       4,
				TileWidth:    128,
				TileHeight:   16,
				ElementBytes: 1,
				SwizzleBytes: 64,
				TargetArch:   "sm_90a",
			},
			wantErr:         false,
			wantTileBytes:   2048,
			wantSharedBytes: 4*2048 + 4*8,
		},
		{
			name: "ValidSM100aFP32Unswizzled",
			cfg: UnicastRingConfig{
				Stages:       2,
				TileWidth:    32,
				TileHeight:   16,
				ElementBytes: 4,
				SwizzleBytes: 0,
				TargetArch:   "sm_100a",
			},
			wantErr:         false,
			wantTileBytes:   2048,
			wantSharedBytes: 2*2048 + 2*8,
		},
		{
			name: "MaxAdmittedTxBytesUnder1MiB",
			cfg: UnicastRingConfig{
				Stages:       2,
				TileWidth:    256,
				TileHeight:   1023,
				ElementBytes: 4,
				SwizzleBytes: 128,
				TargetArch:   "sm_121a",
			},
			wantErr:         false,
			wantTileBytes:   1047552,
			wantSharedBytes: 2*1047552 + 16,
		},
		{
			name: "ExceedsMbarrierTxByteLimit1MiB",
			cfg: UnicastRingConfig{
				Stages:       2,
				TileWidth:    512,
				TileHeight:   512,
				ElementBytes: 4, // 1,048,576 bytes > 2^20 - 1 (1,048,575)
				SwizzleBytes: 128,
				TargetArch:   "sm_121a",
			},
			wantErr:         true,
			wantUnsupported: true,
		},
		{
			name: "UnalignedTileBytesNotMultipleOf16",
			cfg: UnicastRingConfig{
				Stages:       2,
				TileWidth:    6,
				TileHeight:   1,
				ElementBytes: 2, // 12 bytes
				SwizzleBytes: 0,
				TargetArch:   "sm_121a",
			},
			wantErr:         true,
			wantUnsupported: true,
		},
		{
			name: "PreHopperSM80Refused",
			cfg: UnicastRingConfig{
				Stages:       3,
				TileWidth:    64,
				TileHeight:   32,
				ElementBytes: 2,
				SwizzleBytes: 128,
				TargetArch:   "sm_80",
			},
			wantErr:         true,
			wantUnsupported: true,
		},
		{
			name: "PreHopperSM89Refused",
			cfg: UnicastRingConfig{
				Stages:       3,
				TileWidth:    64,
				TileHeight:   32,
				ElementBytes: 2,
				SwizzleBytes: 128,
				TargetArch:   "sm_89",
			},
			wantErr:         true,
			wantUnsupported: true,
		},
		{
			name: "MalformedTargetRefused",
			cfg: UnicastRingConfig{
				Stages:       3,
				TileWidth:    64,
				TileHeight:   32,
				ElementBytes: 2,
				SwizzleBytes: 128,
				TargetArch:   "gfx942",
			},
			wantErr:         true,
			wantUnsupported: true,
		},
		{
			name: "StagesTooSmall",
			cfg: UnicastRingConfig{
				Stages:       1,
				TileWidth:    64,
				TileHeight:   32,
				ElementBytes: 2,
				SwizzleBytes: 128,
				TargetArch:   "sm_121a",
			},
			wantErr: true,
		},
		{
			name: "StagesTooLarge",
			cfg: UnicastRingConfig{
				Stages:       9,
				TileWidth:    64,
				TileHeight:   32,
				ElementBytes: 2,
				SwizzleBytes: 128,
				TargetArch:   "sm_121a",
			},
			wantErr: true,
		},
		{
			name: "ZeroTileWidth",
			cfg: UnicastRingConfig{
				Stages:       3,
				TileWidth:    0,
				TileHeight:   32,
				ElementBytes: 2,
				SwizzleBytes: 128,
				TargetArch:   "sm_121a",
			},
			wantErr: true,
		},
		{
			name: "ZeroTileHeight",
			cfg: UnicastRingConfig{
				Stages:       3,
				TileWidth:    64,
				TileHeight:   0,
				ElementBytes: 2,
				SwizzleBytes: 128,
				TargetArch:   "sm_121a",
			},
			wantErr: true,
		},
		{
			name: "InvalidElementBytes",
			cfg: UnicastRingConfig{
				Stages:       3,
				TileWidth:    64,
				TileHeight:   32,
				ElementBytes: 3,
				SwizzleBytes: 128,
				TargetArch:   "sm_121a",
			},
			wantErr: true,
		},
		{
			name: "InvalidSwizzleBytes",
			cfg: UnicastRingConfig{
				Stages:       3,
				TileWidth:    64,
				TileHeight:   32,
				ElementBytes: 2,
				SwizzleBytes: 16,
				TargetArch:   "sm_121a",
			},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.cfg.Validate()
			if (err != nil) != tc.wantErr {
				t.Fatalf("Validate() error = %v, wantErr %v", err, tc.wantErr)
			}
			if tc.wantUnsupported && !errors.Is(err, cudaerrors.ErrUnsupported) {
				t.Fatalf("Validate() error = %v, want errors.Is(..., cudaerrors.ErrUnsupported)", err)
			}
			plan, planErr := NewUnicastRingPlan(tc.cfg)
			if (planErr != nil) != tc.wantErr {
				t.Fatalf("NewUnicastRingPlan() error = %v, wantErr %v", planErr, tc.wantErr)
			}
			if tc.wantErr {
				return
			}
			if got := plan.Config().TileBytes(); got != tc.wantTileBytes {
				t.Errorf("TileBytes() = %d, want %d", got, tc.wantTileBytes)
			}
			if got := plan.Config().SharedBytes(); got != tc.wantSharedBytes {
				t.Errorf("SharedBytes() = %d, want %d", got, tc.wantSharedBytes)
			}
		})
	}
}

func TestSimulateRingTransfer(t *testing.T) {
	cfg := UnicastRingConfig{
		Stages:       2,
		TileWidth:    4,
		TileHeight:   4,
		ElementBytes: 2, // 4 * 4 * 2 = 32 bytes per tile
		SwizzleBytes: 32,
		TargetArch:   "sm_121a",
	}
	plan, err := NewUnicastRingPlan(cfg)
	if err != nil {
		t.Fatalf("NewUnicastRingPlan: %v", err)
	}

	// Build a 6x5 (width=6 elements = 12 bytes, height=5 rows) source matrix.
	const (
		srcW          = 6
		srcH          = 5
		elemBytes     = 2
		srcWidthBytes = srcW * elemBytes
	)
	src2D := make([]byte, srcWidthBytes*srcH)
	for y := 0; y < srcH; y++ {
		for x := 0; x < srcW; x++ {
			off := y*srcWidthBytes + x*elemBytes
			src2D[off] = byte((y+1)*10 + (x + 1))
			src2D[off+1] = byte(0x80 | ((y+1)*10 + (x + 1)))
		}
	}

	// Independent 2D boxed TMA extraction oracle with OOB zero-fill.
	oracleTile := func(coord [2]int) []byte {
		want := make([]byte, cfg.TileBytes())
		for dy := 0; dy < cfg.TileHeight; dy++ {
			sy := coord[1] + dy
			for dx := 0; dx < cfg.TileWidth; dx++ {
				sx := coord[0] + dx
				if sx >= 0 && sx < srcW && sy >= 0 && sy < srcH {
					sOff := sy*srcWidthBytes + sx*elemBytes
					dOff := (dy*cfg.TileWidth + dx) * elemBytes
					want[dOff] = src2D[sOff]
					want[dOff+1] = src2D[sOff+1]
				}
			}
		}
		return want
	}

	coords := [][2]int{
		{0, 0},   // interior top-left
		{2, 1},   // interior bottom-right fit
		{4, 3},   // partial right and bottom OOB tail (2x2 in-bounds, rest zero-filled)
		{-2, -1}, // negative coordinate OOB prefix (top row and left 2 cols zero-filled)
		{10, 10}, // completely out-of-bounds positive -> all zeros
		{-8, -8}, // completely out-of-bounds negative -> all zeros
		{1, 2},   // second pass over ring stage 0 (verifies prior stage state is overwritten cleanly)
	}

	gotTiles, err := plan.SimulateRingTransfer(src2D, srcWidthBytes, srcH, coords)
	if err != nil {
		t.Fatalf("SimulateRingTransfer: %v", err)
	}
	if len(gotTiles) != len(coords) {
		t.Fatalf("SimulateRingTransfer returned %d tiles, want %d", len(gotTiles), len(coords))
	}

	comparedBytes := 0
	for i, c := range coords {
		want := oracleTile(c)
		if !bytes.Equal(gotTiles[i], want) {
			t.Errorf("tile %d at coord %v:\ngot  %x\nwant %x", i, c, gotTiles[i], want)
		}
		comparedBytes += len(want)
	}
	if comparedBytes < 200 {
		t.Fatalf("oracle compared only %d bytes", comparedBytes)
	}

	// Verify completely OOB tiles are strictly zero-filled.
	if !bytes.Equal(gotTiles[4], make([]byte, cfg.TileBytes())) {
		t.Errorf("positive OOB tile not zero-filled: %x", gotTiles[4])
	}
	if !bytes.Equal(gotTiles[5], make([]byte, cfg.TileBytes())) {
		t.Errorf("negative OOB tile not zero-filled: %x", gotTiles[5])
	}

	// Verify input validation errors on SimulateRingTransfer.
	if _, err := plan.SimulateRingTransfer(src2D[:10], srcWidthBytes, srcH, coords); err == nil {
		t.Errorf("expected error for mismatched src2D length")
	}
	if _, err := plan.SimulateRingTransfer(src2D, 0, srcH, coords); err == nil {
		t.Errorf("expected error for zero widthBytes")
	}
	if _, err := plan.SimulateRingTransfer(make([]byte, 15), 3, 5, coords); err == nil {
		t.Errorf("expected error for widthBytes not divisible by ElementBytes")
	}
	var nilPlan *UnicastRingPlan
	if _, err := nilPlan.SimulateRingTransfer(src2D, srcWidthBytes, srcH, coords); err == nil {
		t.Errorf("expected error for nil UnicastRingPlan")
	}
}

func TestUnicastRingEmitCUDA(t *testing.T) {
	cfg := UnicastRingConfig{
		Stages:       3,
		TileWidth:    64,
		TileHeight:   32,
		ElementBytes: 2,
		SwizzleBytes: 128,
		TargetArch:   "sm_121a",
	}
	plan, err := NewUnicastRingPlan(cfg)
	if err != nil {
		t.Fatalf("NewUnicastRingPlan: %v", err)
	}

	src, err := plan.EmitCUDA("megakernel_tma_unicast_ring")
	if err != nil {
		t.Fatalf("EmitCUDA: %v", err)
	}

	if strings.Contains(src, "#include <stdint.h>") || strings.Contains(src, "<stdint.h>") {
		t.Errorf("EmitCUDA must not include <stdint.h>:\n%s", src)
	}

	requiredSnippets := []string{
		"__device__ __forceinline__ void megakernel_tma_unicast_ring(",
		"constexpr int kStages = 3;",
		"constexpr int kTileBytes = 4096;",
		"constexpr int kBarrierOffset = 12288;",
		"constexpr int kSharedBytes = 12312;",
		"if (threadIdx.x == 0)",
		"mbarrier.init.shared::cta.b64",
		"mbarrier.arrive.expect_tx.shared::cta.b64",
		"cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes",
		"mbarrier.try_wait.parity.shared::cta.b64",
	}
	for _, snip := range requiredSnippets {
		if !strings.Contains(src, snip) {
			t.Errorf("EmitCUDA output missing %q:\n%s", snip, src)
		}
	}

	if _, err := plan.EmitCUDA(""); err == nil {
		t.Errorf("EmitCUDA(\"\") succeeded, want error")
	}
	if _, err := plan.EmitCUDA("123invalid"); err == nil {
		t.Errorf("EmitCUDA(\"123invalid\") succeeded, want error")
	}
}
