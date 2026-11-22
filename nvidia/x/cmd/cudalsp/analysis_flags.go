package main

import (
	"flag"
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func analysisFlags(f *flag.FlagSet, opts *cudalsp.EngineOptions) {
	shared := &sass.SharedLimit{Bytes: 48 * 1024, MaxBlockX: 1024}
	opts.SharedLimit = shared
	f.StringVar(&opts.TargetArch, "arch", "", "target architecture (for example sm_90)")
	f.Func("shared-limit", "shared-memory limit in bytes", func(value string) error {
		n, err := strconv.ParseInt(value, 10, 64)
		if err != nil || n < 1 {
			return fmt.Errorf("expected a positive byte count")
		}
		shared.Bytes = n
		return nil
	})
	f.Func("block-dims", "block dimensions as x[,y[,z]]", func(value string) error {
		parts := strings.Split(value, ",")
		if len(parts) > 3 {
			return fmt.Errorf("expected x[,y[,z]]")
		}
		dims := [3]int{1, 1, 1}
		threads := 1
		for i, part := range parts {
			n, err := strconv.Atoi(part)
			if err != nil || n < 1 || n > 1024/threads {
				return fmt.Errorf("expected positive dimensions with at most 1024 threads")
			}
			dims[i] = n
			threads *= n
		}
		opts.BlockDims = dims
		shared.BlockX = dims[0]
		return nil
	})
}
