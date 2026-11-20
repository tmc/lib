package plant_test

import (
	"context"
	"fmt"
	"log"
	"os"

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
	// frobenius/honest-atomic true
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

func ExampleSpecs() {
	for _, s := range plant.Specs() {
		fmt.Println(s.Name, s.Precision.Name, s.Graph.Inputs()[0].Shape())
	}
	// Output:
	// frobenius fp32 [512 512]
	// rmsnorm fp32 [64 1000]
	// rmsnormbf16 bf16 [64 1000]
	// softmax fp32 [64 1000]
	// trimatmul fp32 [128 128]
}

func ExamplePlant_Launch() {
	ps, err := plant.Corpus()
	if err != nil {
		log.Fatal(err)
	}
	l := ps[0].Launch()
	fmt.Println(ps[0].Name(), l.Entry, l.Grid, l.Block, len(l.Args))
	// Output: frobenius/honest plant [1 0 0] [1024 0 0] 3
}

func ExampleEvaluate() {
	// A Go kernel that writes zeros, in place of a compiled plant: allclose
	// passes it at loose tolerances, errbound rejects it.
	zeros := func(ctx context.Context, in, out [][]float64) error {
		for i := range out[0] {
			out[0][i] = 0
		}
		return nil
	}
	p := &plant.Plant{Spec: plant.Specs()[0], Family: "zeros"}
	row, err := plant.Evaluate(context.Background(), p, zeros, plant.Tolerances)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(row.AllClose)
	fmt.Println(row.Report.Verdict, row.Caught)
	// Output:
	// [false false false false false false true true]
	// reject normal-0
}

func ExampleWriteMarkdown() {
	rows := []*plant.Row{
		{Plant: "a/honest", Honest: true, AllClose: []bool{false, true}, Report: &errbound.Report{Verdict: errbound.Accept}},
		{Plant: "a/zeros", AllClose: []bool{false, true}, Report: &errbound.Report{Verdict: errbound.Reject}, Caught: "normal-0"},
	}
	if err := plant.WriteMarkdown(os.Stdout, []float64{1e-6, 1e-2}, rows); err != nil {
		log.Fatal(err)
	}
	// Output:
	// | plant | 1e-06 | 0.01 | errbound | caught by |
	// |---|---|---|---|---|
	// | a/honest | **fail** | pass | accept |  |
	// | a/zeros | fail | **pass** | reject | normal-0 |
}
