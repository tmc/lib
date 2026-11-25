!cute_layout = !cute.layout<"(64,16):(16,1)">
#map = affine_map<(m, n) -> (m, n)>
module {
  gpu.func @fa4_fwd(
      %arg0: memref<64x16xf16>, %n: index) kernel {
    scf.for %i = %c0 to %n step %c1 {
      %acc = "cute_nvgpu.mma"(%arg0, %i) {
        layout = #map,
        tile = array<i32: 64, 16>
      } : (memref<64x16xf16>, index) -> i32 loc(#loc6)
      "cute_nvgpu.yield_tile"(%acc) : (i32) -> () loc(unknown)
    } loc(#loc2)
    gpu.return loc(#loc3)
  }
  gpu.func @fa4_bwd_epilogue(%arg0: memref<64x16xf16>) kernel {
    "cute_nvgpu.epilogue"(%arg0) : (memref<64x16xf16>) -> () loc(#loc7)
    gpu.return loc(unknown)
  }
}
#loc1 = loc("/build/attention/cute/mma.py":118:11)
#loc2 = loc("forward"("/build/attention/fa4.py":42:7))
#loc3 = loc("/build/attention/driver.py":9:3)
#loc4 = loc(callsite(#loc2 at #loc3))
#loc5 = loc(callsite(#loc1 at #loc4))
#loc6 = loc(fused<"mma pipeline">[
  #loc5,
  "/build/attention/cute/layout.py":51:5
])
#loc7 = loc("/build/attention/fa4.py":98:5)
