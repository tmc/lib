package lower

import "github.com/tmc/lib/nvidia/x/tile/tcgen05"

const wgmmaSwizzleHelpers = tcgen05.WGMMASwizzleHelpers
const warpSpecHelpers = tcgen05.CUDALowerWarpSpecHelpers
const nvfp4TMADevice = tcgen05.CUDALowerNVFP4TMADevice

var nvfp4WGMMAHelpers = tcgen05.CUDALowerNVFP4WGMMAHelpers(
	bitoptNVFP4Prog1.CUDA("eg_dequant_1w"),
	bitoptNVFP4Prog2.CUDA("eg_dequant_2w"),
)

func wgmmaFunc(name string, n int) string     { return tcgen05.WGMMAFunc(name, n) }
func wgmmaE4M3Func(name string, n int) string { return tcgen05.WGMMAE4M3Func(name, n) }
func wgmmaRSFunc(name string, n int) string   { return tcgen05.CUDALowerWGMMARSFunc(name, n) }
