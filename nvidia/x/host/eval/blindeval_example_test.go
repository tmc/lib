package eval_test

import (
	"fmt"
	"log"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/host/eval"
)

func Example_blindeval() {
	dir, err := os.MkdirTemp("", "blindeval")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)

	// Seal the labels and record their digest before any analysis.
	labels := make(eval.Labels)
	for i := range 40 {
		labels[fmt.Sprintf("run%02d", i)] = []string{"slow-gemm", "l2-neighbour", "none", "wrong-chunk"}[i%4]
	}
	path := filepath.Join(dir, "labels.json")
	labelsSHA, err := eval.Seal(path, labels.Encode())
	if err != nil {
		log.Fatal(err)
	}

	// The analysis predicts without the labels; record its digest.
	pred := make(eval.Predictions)
	for id := range labels {
		pred[id] = "none"
	}
	predSHA := pred.Digest()

	// Only now open the labels, and score against 99 shuffles of them.
	data, err := eval.Open(path, labelsSHA)
	if err != nil {
		log.Fatal(err)
	}
	opened, err := eval.DecodeLabels(data)
	if err != nil {
		log.Fatal(err)
	}
	res, err := eval.HoldOut(opened, pred, predSHA, 99, 1, 0.05)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%d of %d correct\n", res.Correct, res.Items)
	fmt.Println(res.Null.Err())
	// Output:
	// 10 of 40 correct
	// null gate: 99 of 99 null runs scored at least 0.25 (p=1 > 0.05)
}
