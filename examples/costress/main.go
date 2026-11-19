package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"syscall"
)

func main() {
	var (
		arm        = flag.String("arm", ArmCPU, "stressor arm: idle, cpu, llc, tlb, membw")
		coresSpec  = flag.String("cores", "", "CPU core list to pin workers to (e.g. 0-3,6)")
		threads    = flag.Int("threads", 0, "worker threads when -cores is empty (default NumCPU)")
		duration   = flag.Duration("duration", 0, "how long to run (0 = until SIGINT/SIGTERM)")
		llcBytes   = flag.Int64("llc-bytes", 0, "working-set bytes for llc arm (0 = auto 2x LLC or 32MiB)")
		tlbPages   = flag.Int("tlb-pages", defaultTLBPages, "pages per mmap/munmap cycle for tlb arm")
		membwBytes = flag.Int64("membw-bytes", defaultMemBWBytes, "total streaming buffer bytes for membw arm")
		readyFile  = flag.String("ready-file", "", "path to write JSON readiness record once workers are active")
		seed       = flag.Uint64("seed", 1, "PRNG seed for pointer-chase and spin initialization")
	)
	flag.Parse()

	cores, err := parseCoreSet(*coresSpec)
	if err != nil {
		fmt.Fprintf(os.Stderr, "costress: %v\n", err)
		os.Exit(2)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	sum, err := run(ctx, Config{
		Arm:        *arm,
		Cores:      cores,
		Threads:    *threads,
		Duration:   *duration,
		LLCBytes:   *llcBytes,
		TLBPages:   *tlbPages,
		MemBWBytes: *membwBytes,
		ReadyFile:  *readyFile,
		Seed:       *seed,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "costress: %v\n", err)
		os.Exit(1)
	}
	b, err := json.Marshal(sum)
	if err != nil {
		fmt.Fprintf(os.Stderr, "costress: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("%s\n", b)
}
