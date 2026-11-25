package afmoe

import (
	_ "embed"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
)

// afmoeTileCUDA is the register-tiled dot product engine shared by the
// prompt-batched kernels of the core and MoE modules.
//
//go:embed afmoe_tile.cuh
var afmoeTileCUDA string

// Each prompt-batched projection block computes afmoeTileRows weight rows
// (gate/up kernels: afmoeTileRows/2 gate rows and the same up rows) for
// afmoeTileTokens tokens. They equal AFMOE_TILE_ROWS and AFMOE_TILE_TOKENS
// in afmoe_tile.cuh.
const (
	afmoeTileRows   = 8
	afmoeTileTokens = 8
)

// afmoeTileHeader makes afmoe_tile.cuh includable by a module's source.
func afmoeTileHeader() nvrtc.Option {
	return nvrtc.WithHeader("afmoe_tile.cuh", afmoeTileCUDA)
}

// afmoeTiles returns the number of tiles of size per covering n.
func afmoeTiles(n, per int) uint32 {
	return uint32((n + per - 1) / per)
}
