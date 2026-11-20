package cuptifinalize

import (
	"log"
	"os"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func lost(fail bool) {
	defer cudaprof.Finalize()
	if fail {
		log.Fatal("failed") // want `process exit skips deferred CUPTI finalization \(Finalize\); return or finalize explicitly`
	}
}

func explicit(fail bool) {
	defer cudaprof.Finalize()
	if fail {
		cudaprof.Finalize()
		os.Exit(1)
	}
}

func ordinary() {
	defer cudaprof.Finalize()
}
