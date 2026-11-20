package main

import (
	"bytes"
	"path/filepath"
	"testing"
)

func TestCubinPublishFixture(t *testing.T) {
	image, err := readCubinBytes(plantHex)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(image, []byte("pub_no_bar\x00")) {
		t.Skip("publication kernels absent from cubin: regenerate fixtures with testdata/kernels/gen.sh on a CUDA toolkit host")
	}
	report, err := vetCubinFile(plantHex, cubinOptions{
		Checks: checkSet{"publish": true}, DynSmem: -1,
		Spec: HostLaunchSpec{BlockDim: [3]int{256, 1, 1}},
	})
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]bool{"pub_no_bar": false, "pub_fence_before_bar": false}
	for _, f := range report.Findings {
		if f.Check != "publish" {
			continue
		}
		if _, ok := want[f.Kernel]; !ok {
			t.Errorf("%s: unexpected publication candidate %+v", filepath.Base(plantHex), f)
		}
		if f.PC == "" {
			t.Errorf("publication candidate lacks a PC: %+v", f)
		}
		want[f.Kernel] = true
	}
	for k, ok := range want {
		if !ok {
			t.Errorf("missing publication candidate in %s", k)
		}
	}
}
