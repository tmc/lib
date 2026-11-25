module {
  gpu.func @fa4() kernel {
    %tile = "cute.load_tile"() : () -> i32 loc(#loc3)
    gpu.return loc(#loc4)
  }
}
#loc1 = loc("/build/attention/fa4.py":42:7)
#loc2 = loc("launch"("/build/attention/driver.py":9:3))
#loc3 = loc(callsite(#loc1 at #loc2))
#loc4 = loc("/build/attention/fa4.py":43:1)
