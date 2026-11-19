//go:build !linux

package main

import (
	"fmt"
	"runtime"
)

func pinCurrentThread(core int) (bool, string) {
	return false, fmt.Sprintf("cpu affinity pinning unsupported on %s/%s", runtime.GOOS, runtime.GOARCH)
}

func detectLLCBytes() int64 {
	return 0
}
