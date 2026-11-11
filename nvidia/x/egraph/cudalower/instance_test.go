package cudalower

import (
	"fmt"
	"slices"
	"testing"
)

func gemmKernel(name string, n, maxM int) PlanKernel {
	return PlanKernel{GEMM: &SkinnyGEMM{Name: name, N: n, K: 512, MaxM: maxM, Weight: WeightBF16, Out: BF16}, M: 1, Args: []string{"x", "w", "y"}}
}

func TestInstances(t *testing.T) {
	a := &Plan{Name: "a", Kernels: []PlanKernel{
		gemmKernel("a_q", 8, 4),
		gemmKernel("a_k", 8, 4),  // a_q under another name
		gemmKernel("a_o", 16, 4), // another N
	}}
	b := &Plan{Name: "b", Kernels: []PlanKernel{
		gemmKernel("b_q", 8, 4), // a_q in another plan
		gemmKernel("b_k", 8, 8), // another MaxM
	}}
	a.Kernels[1].M = 3 // launch arguments do not split an instance
	got, err := Instances(a, b)
	if err != nil {
		t.Fatal(err)
	}
	want := [][]string{
		{"a/a_q", "a/a_k", "b/b_q"},
		{"a/a_o"},
		{"b/b_k"},
	}
	if len(got) != len(want) {
		t.Fatalf("Instances = %d, want %d: %+v", len(got), len(want), got)
	}
	for i, in := range got {
		if in.Kind != "gemm" || !slices.Equal(in.Launches, want[i]) {
			t.Errorf("instance %d = %s %v, want gemm %v", i, in.Kind, in.Launches, want[i])
		}
	}
	if got[0].Digest == got[1].Digest || got[1].Digest == got[2].Digest {
		t.Errorf("distinct instances share a digest: %s %s %s", got[0].Digest, got[1].Digest, got[2].Digest)
	}
}

func TestInstancesInvalidKernel(t *testing.T) {
	p := &Plan{Name: "p", Kernels: []PlanKernel{gemmKernel("bad name", 8, 4)}}
	if _, err := Instances(p); err == nil {
		t.Fatal("Instances succeeded on an invalid kernel, want an error")
	}
}

func ExampleInstances() {
	gemm := func(name string, maxM int) PlanKernel {
		return PlanKernel{GEMM: &SkinnyGEMM{Name: name, N: 8, K: 512, MaxM: maxM, Weight: WeightBF16, Out: BF16}, M: 1, Args: []string{"x", "w", "y"}}
	}
	m1 := &Plan{Name: "m1", Kernels: []PlanKernel{gemm("m1_q", 4), gemm("m1_k", 4)}}
	m16 := &Plan{Name: "m16", Kernels: []PlanKernel{gemm("m16_q", 16)}}
	insts, err := Instances(m1, m16)
	if err != nil {
		panic(err)
	}
	for _, in := range insts {
		fmt.Println(in.Kind, in.Launches)
	}
	// Output:
	// gemm [m1/m1_q m1/m1_k]
	// gemm [m16/m16_q]
}
