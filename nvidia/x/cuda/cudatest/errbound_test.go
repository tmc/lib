package cudatest

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
)

func TestCertifyCUDAOutputFP32(t *testing.T) {
	// (a+b)+c with a and b large and opposite: the bound is too loose to
	// accept, but far-off results are still rejected.
	g := errbound.NewGraph()
	a, b, c := g.Input("a", 1), g.Input("b", 1), g.Input("c", 1)
	g.Output(a.Add(b).Add(c))
	loose, err := g.Bound(errbound.FP32, [][]float64{{1 << 24}, {-(1 << 24) + 1}, {0.75}})
	if err != nil {
		t.Fatal(err)
	}
	tight, err := g.Bound(errbound.FP32, [][]float64{{1}, {2}, {0.75}})
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		b    *errbound.Bounds
		got  float32
		want error // nil, ErrUncertified, or a *CUDABoundViolation
	}{
		{"accept", tight, 3.75, nil},
		{"reject", tight, 3.76, &CUDABoundViolation{}},
		{"abstain", loose, 2, ErrUncertified},
		{"loose-reject", loose, 100, &CUDABoundViolation{}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := CertifyCUDAOutputFP32(tt.b, []float32{tt.got})
			var v *CUDABoundViolation
			switch tt.want.(type) {
			case nil:
				if err != nil {
					t.Fatalf("got %v, want nil", err)
				}
			case *CUDABoundViolation:
				if !errors.As(err, &v) {
					t.Fatalf("got %v, want a CUDABoundViolation", err)
				}
			default:
				if !errors.Is(err, tt.want) {
					t.Fatalf("got %v, want %v", err, tt.want)
				}
			}
		})
	}
	if err := CertifyCUDAOutputFP32(tight); err == nil {
		t.Errorf("missing output: got nil error")
	}
}
