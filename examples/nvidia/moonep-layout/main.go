// Moonep-layout calculates a single-rank expert-parallel buffer layout.
package main

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"log"
)

func main() {
	// NumSMs must match the cooperative grid size the loaded MoonEP cubins were built for.
	l, err := ncclx.NewLayout(ncclx.Config{S: 8, H: 16, K: 2, E: 4, R: 1, NumSMs: 132}, 64*1024, 64*1024)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("hidden=%d bytes meta=%d bytes\n", l.HiddenChunkBytes(), l.MetaChunkBytes())
}
