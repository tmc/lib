package kernelrank_test

import (
	"fmt"
	"log"
	"os"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

func Example() {
	f, err := os.Open("testdata/l4-planted.jsonl")
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	ds, err := kernelrank.Read(f)
	if err != nil {
		log.Fatal(err)
	}
	m := kernelrank.Calibrate("NVIDIA L4", ds, true)
	tally, _ := kernelrank.Score(ds, m.Rank, kernelrank.HeldOutPairs)
	fmt.Println(tally)
	// Output:
	// pairs 94: correct 30, backwards 0, tied 0, too close 34 | tie agreed 13, overclaim 0 | unknown 17, illegal 0, unresolved 0
}
