package sanpatch_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

func ExampleTracker_CheckAccess() {
	var trk sanpatch.Tracker
	if err := trk.SetRanges(
		sanpatch.Range{Lo: 0x1000, Hi: 0x1400},
		sanpatch.Range{Lo: 0x2000, Hi: 0x2400},
	); err != nil {
		panic(err)
	}

	okIn := trk.CheckAccess(0x100, 0x1000, 4, 0)
	okOut := trk.CheckAccess(0x120, 0x1400, 4, 1)
	v, hasViolation := trk.Violation()
	fmt.Printf("in=%v out=%v accesses=%d violations=%d first_pc=%#x first_addr=%#x has=%v\n",
		okIn, okOut, trk.Accesses, trk.Violations, v.PC, v.Addr, hasViolation)
	// Output:
	// in=true out=false accesses=2 violations=1 first_pc=0x120 first_addr=0x1400 has=true
}

func ExampleCheckLiveness() {
	okErr := sanpatch.CheckLiveness(sanpatch.Stats{ModulesPatched: 1, Accesses: 2})
	zeroErr := sanpatch.CheckLiveness(sanpatch.Stats{ModulesPatched: 1, Accesses: 0})
	fmt.Printf("live=%v zero_err=%v\n", okErr == nil, zeroErr != nil)
	// Output:
	// live=true zero_err=true
}
