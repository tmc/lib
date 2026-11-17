package cuptix

import (
	"fmt"
)

func ExampleSASSSession_FlushBounded() {
	limits := FlushLimits{MaxRecords: 1024, MaxInstances: 128, MaxBytes: 8 << 20, MaxFunctionNameBytes: 256}
	// Use a live session returned by NewSession.
	collect := func(session *SASSSession) ([]SASSRecord, error) {
		return session.FlushBounded(limits)
	}
	_ = collect
	fmt.Println(limits.MaxRecords, limits.MaxFunctionNameBytes)
	// Output: 1024 256
}
