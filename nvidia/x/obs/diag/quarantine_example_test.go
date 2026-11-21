package diag

import (
	"context"
	"fmt"
	"log"
	"os"
)

// The test binary is its own quarantine child: TestMain calls
// ServeQuarantine first. With no gpu-lock lease to inherit, the child
// refuses before touching a GPU, and the parent reports why.
func ExampleQuarantine() {
	spec, err := newQuarantineFixture()
	if err != nil {
		log.Fatal(err)
	}
	dir, err := os.MkdirTemp("", "quarantine-example-")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)
	v, err := Quarantine(context.Background(), spec, QuarantineConfig{
		Env: []string{"GPU_LOCK_HELD=", "GPU_LOCKDIR=" + dir},
		Dir: dir,
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(v.Verdict, v.OK())
	// Output: no-lease false
}
