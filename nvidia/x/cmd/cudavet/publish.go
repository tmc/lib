package main

import "github.com/tmc/lib/nvidia/x/isa/sass"

func checkPublish(u *kernelUnit) {
	if u.fn == nil {
		return
	}
	shape := u.k.ReqNTID
	if shape == [3]int{} {
		shape = u.opts.Spec.BlockDim
	}
	findings, err := sass.CheckPublish(u.fn, shape)
	if err != nil {
		u.unknownf("publish", -1, "%v", err)
		return
	}
	for _, f := range findings {
		u.unknownf("publish", int64(f.Address), "%v", f)
	}
}
