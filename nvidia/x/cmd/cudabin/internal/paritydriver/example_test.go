package paritydriver_test

import (
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/paritydriver"
)

// A producer records Digest as each run subject's driver_sha256, and
// verify compares it with its own embedded copy.
func Example() {
	path, cleanup, err := paritydriver.Install(os.TempDir())
	if err != nil {
		fmt.Println(err)
		return
	}
	defer cleanup()
	data, _ := os.ReadFile(path)
	fmt.Println(paritydriver.Version, len(data) == len(paritydriver.Source()))
	fmt.Println(paritydriver.Digest())
	// Output:
	// paritydriver/1 true
	// sha256:c259c365fcf88e4ad9274c79d430ff737d8933aa858245d048a4433ff6e73a92
}
