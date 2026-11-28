package main

import (
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/nvidia/x/cmd/internal/windowattest"
	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

func runPairedEvidenceDigest(args []string, stdout, stderr io.Writer) int {
	if len(args) != 1 {
		fmt.Fprintln(stderr, "Usage: cudavet evaluate paired-evidence-digest BENCH")
		return 2
	}
	f, err := os.Open(args[0])
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	defer f.Close()
	run, err := benchfmt.Decode(f)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	digest, err := windowattest.PairedLoadEvidenceSHA256(run)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	if _, err := fmt.Fprintln(stdout, digest); err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	return 0
}
