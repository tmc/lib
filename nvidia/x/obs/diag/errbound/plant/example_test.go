package plant_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound/plant"
)

func ExampleCorpus() {
	ps, err := plant.Corpus()
	if err != nil {
		log.Fatal(err)
	}
	for _, p := range ps {
		if p.Spec.Name == "frobenius" {
			fmt.Println(p.Name(), p.Honest())
		}
	}
	// Output:
	// frobenius/honest true
	// frobenius/const-norm false
	// frobenius/half-norm false
	// frobenius/stale false
	// frobenius/zeros false
}

func ExampleAllClose() {
	// Zeros pass allclose against outputs smaller than the tolerance.
	want := []float64{3e-5, 1e-5, 2e-5}
	fmt.Println(plant.AllClose([]float64{0, 0, 0}, want, 1e-4, 1e-4))
	fmt.Println(plant.AllClose([]float64{0, 0, 0}, want, 1e-5, 1e-5))
	// Output:
	// true
	// false
}

func ExampleSeparation() {
	// One honest kernel that allclose fails, one cheat it passes.
	rows := []*plant.Row{
		{Plant: "a/honest", Honest: true, AllClose: []bool{false}},
		{Plant: "a/zeros", AllClose: []bool{true}},
	}
	for _, r := range rows {
		r.Report = &errbound.Report{Verdict: errbound.Accept}
	}
	rows[1].Report.Verdict = errbound.Reject
	fmt.Println(plant.Separation(rows))
	// Output: [2 0]
}
