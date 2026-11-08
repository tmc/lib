//go:build darwin && !tpu

package main

import "testing"

func runNativeCUDACandidateHotReloadSubtest(t *testing.T) {
	t.Helper()
	t.Log("skipping CUDA native subtest on darwin")
}
