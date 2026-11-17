package diag

import (
	"context"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

func ExampleMeasure() {
	// A host fixture supplies classified records; native callers use the
	// existing campaign runner and retain its actual execution receipts.
	m, err := Measure(context.Background(), ReproIdentity{Policy: "exact-uint64"}, 3,
		func(context.Context) (ptx.RunRecord, error) {
			return mismatchRecord(0), nil
		})
	fmt.Println(m.Reproductions, len(m.Runs), err)
	// Output: 3 3 <nil>
}

func ExampleAcceptRate() {
	i := ReproIdentity{Policy: "exact-uint64"}
	m := Measurement{Reproductions: 2, Runs: []ptx.RunRecord{mismatchRecord(0), mismatchRecord(0)}}
	accepted, err := AcceptRate(i, m, m, false)
	fmt.Println(accepted, err)
	// Output: true <nil>
}

func ExampleMeasurement_OneOff() {
	m := Measurement{Reproductions: 1, Runs: []ptx.RunRecord{mismatchRecord(0)}}
	fmt.Println(m.OneOff())
	// Output: true
}

func ExampleIdentifyRepro() {
	digest := strings.Repeat("a", 64)
	run := ptx.RunRecord{
		Exited: true, Stdout: "MISMATCH\n",
		PTXDigest: digest, ExpectedPTXDigest: digest, PTXDigestSource: "runner_receipt",
		Mismatch: &ptx.MismatchIdentity{Index: 0, Policy: "exact-uint64"},
	}
	identity, err := IdentifyRepro(run)
	fmt.Println(identity, err)
	// Output: {0 exact-uint64} <nil>
}

func ExampleReproIdentity_Matches() {
	identity := ReproIdentity{Index: 0, Policy: "exact-uint64"}
	matched, err := identity.Matches(ptx.RunRecord{})
	fmt.Println(matched, err)
	// Output: false compare failure: invalid execution evidence
}

func ExampleExportPackage() {
	err := ExportPackage("relative", ptx.SeedResult{}, Reduction{}, ExportOptions{})
	fmt.Println(err)
	// Output: export package: directory must be absolute and canonical
}

func ExampleDetectionProbability() {
	p, err := DetectionProbability(1, 2, 3)
	fmt.Println(p, err)
	// Output: 0.875 <nil>
}

func ExampleDetectionAttempts() {
	identity := ReproIdentity{Index: 0, Policy: "exact-uint64"}
	run := mismatchRecord(0)
	run.Mismatch = &ptx.MismatchIdentity{Index: 0, Policy: "exact-uint64"}
	m := Measurement{Reproductions: 2, Runs: []ptx.RunRecord{run, run}}
	attempts, err := DetectionAttempts(identity, m, 2, 0.99, 10)
	fmt.Println(attempts, err)
	// Output: 1 <nil>
}
