package parityproduce

import (
	"context"
	"fmt"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/parityrun"
)

// A Producer runs every subject and oracle of a spec, caching each run's
// evidence in Out, and then writes the graded receipt. This example uses
// the test binary's fake driver in place of python; on a GPU host,
// "cudabin receipt -parity spec.json -out bundle" does the same under
// gpu-lock.
func Example() {
	dir, _ := os.MkdirTemp("", "parityproduce-example-")
	defer os.RemoveAll(dir)
	specPath, err := writeFiles(dir, testFiles(finalSpecText()))
	if err != nil {
		fmt.Println(err)
		return
	}
	spec, err := ReadSpec(specPath)
	if err != nil {
		fmt.Println(err)
		return
	}
	p, err := New(spec, Options{Out: filepath.Join(dir, "bundle"), Phase: "all", Run: parityrun.Options{
		WorkDir:   dir,
		CheckLock: func() error { return nil }, // a GPU run needs gpu-lock
		Command:   []string{os.Args[0], "-test.run=^TestHelperDriver$", "--"},
	}})
	if err != nil {
		fmt.Println(err)
		return
	}
	if err := p.Collect(context.Background()); err != nil {
		fmt.Println(err)
		return
	}
	r, err := p.WriteReceipt()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(r.Parity.Verdict, r.Parity.Reason, r.Parity.Counts.Fail)
	// Output: WITHHELD non_discriminating 2
}
