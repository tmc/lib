package main

import (
	"path/filepath"
	"testing"
)

func TestCubinPublishFixture(t *testing.T) {
	report, err := vetCubinFile(plantHex, cubinOptions{
		Checks: checkSet{"publish": true}, DynSmem: -1,
		Spec: HostLaunchSpec{BlockDim: [3]int{256, 1, 1}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !report.EncodingsVerified {
		t.Fatal("publication fixture disassembly was not verified against the cubin")
	}
	foundClean := false
	for _, k := range report.Kernels {
		foundClean = foundClean || k.Name == "pub_ok"
	}
	if !foundClean {
		t.Fatal("missing pub_ok control in publication fixture")
	}
	want := map[string]bool{"pub_no_bar": false, "pub_fence_before_bar": false}
	for _, f := range report.Findings {
		if f.Check != "publish" {
			continue
		}
		if _, ok := want[f.Kernel]; !ok {
			t.Errorf("%s: unexpected publication candidate %+v", filepath.Base(plantHex), f)
		}
		if f.PC == "" || f.Severity != "unknown" {
			t.Errorf("publication candidate requires a PC and unknown severity: %+v", f)
		}
		want[f.Kernel] = true
	}
	for k, ok := range want {
		if !ok {
			t.Errorf("missing publication candidate in %s", k)
		}
	}
}
