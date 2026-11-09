//go:build !llamaaot

package main

import (
	"go/build"
	"slices"
	"testing"
)

// TestUntaggedBuildHasNoAOT checks that, without the llamaaot tag, the
// linux and darwin builds contain no precompiled-kernel code: no
// bindings, no embedded copies of the kernel sources and no AOT loader.
func TestUntaggedBuildHasNoAOT(t *testing.T) {
	for _, goos := range []string{"linux", "darwin"} {
		ctx := build.Default
		ctx.GOOS, ctx.BuildTags = goos, nil
		pkg, err := ctx.ImportDir(".", 0)
		if err != nil {
			t.Fatal(err)
		}
		if slices.Contains(pkg.Imports, "github.com/tmc/lib/nvidia/x/cudaprecompiled") {
			t.Errorf("%s: untagged build imports cudaprecompiled", goos)
		}
		for _, f := range []string{"serve_aot.go", "serve_iket_aot.go", "forward_aot.go", "kernels_aot_cuda.go", "kernels_aot_tagged.go"} {
			if slices.Contains(pkg.GoFiles, f) {
				t.Errorf("%s: untagged build compiles %s", goos, f)
			}
		}
	}
}
