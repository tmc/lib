package sys_test

import (
	"fmt"
	"log"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/host/sys"
)

func Example() {
	dir, err := os.MkdirTemp("", "filemap")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)
	name := filepath.Join(dir, "weights.bin")
	if err := os.WriteFile(name, []byte("weights"), 0o644); err != nil {
		log.Fatal(err)
	}

	f, err := sys.Open(name)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	fmt.Printf("%d bytes: %s\n", f.Len(), f.Bytes())
	// Output: 7 bytes: weights
}
