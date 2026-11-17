package nvtx_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/nvtx"
)

func TestDomainCloseNilZeroAndRepeat(t *testing.T) {
	var nilDomain *nvtx.Domain
	if err := nilDomain.Close(); err != nil {
		t.Fatalf("nil Close: %v", err)
	}
	var zero nvtx.Domain
	if err := zero.Close(); err != nil {
		t.Fatalf("zero Close: %v", err)
	}
	d := nvtx.CreateDomain("close-test")
	for i := range 2 {
		if err := d.Close(); err != nil {
			t.Fatalf("Close #%d: %v", i+1, err)
		}
	}
}
