package main

import "github.com/tmc/lib/nvidia/x/isa/sass"

func checkProxyWait(u *kernelUnit) {
	if u.fn == nil {
		return
	}
	pcs, err := sass.UnfencedBulkSources(u.fn, u.target.String())
	if err != nil {
		u.unknownf("proxywait", -1, "%v", err)
		return
	}
	for _, pc := range pcs {
		u.unknownf("proxywait", int64(pc), "bulk copy reads the preceding shared store without an intervening proxy fence")
	}
}
