// Hostmembw measures the CPU memory streaming bandwidth of one host, or of
// one NUMA node of it.
//
// Usage:
//
//	hostmembw [-node N] [-bytes B] [-threads T] [-runs R]
//	numactl --cpunodebind=0 --membind=0 hostmembw -node 0
//
// It allocates one buffer of -bytes (4 GiB, far larger than any CPU cache),
// writes every word of it from the measuring threads, then times -runs
// passes of two kernels over it, split evenly across -threads goroutines,
// each locked to its OS thread:
//
//   - read: each thread sums its share of the buffer as uint64 words. A
//     pass counts -bytes. The sum of every pass is checked against the
//     known contents; a wrong sum is an error, not a rate.
//   - copy: copy() of the first half of the buffer to the second half. A
//     pass counts -bytes, the half read plus the half written, as STREAM
//     does, without the write-allocate reads a CPU may add. After the
//     passes the second half's sum is checked.
//
// A rate is the bytes of one pass over its wall-clock time, from the
// moment the threads are started until the last one finishes, in GB/s
// (1e9 bytes per second). It prints one JSON object holding the median,
// minimum and maximum of each kernel's rates and every rate.
//
// With -node N on Linux each thread's CPU affinity is set to the CPUs of
// node N, read from /sys/devices/system/node/nodeN/cpulist; the record
// says whether that was done. hostmembw does not bind memory: run it under
// numactl --membind for that, as the runbook in x/cudainstrument/runbook
// does. The rate is an achieved rate for this access pattern, thread count
// and binding, not the memory system's peak.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"runtime"
)

func main() {
	var (
		node    = flag.Int("node", -1, "NUMA node whose CPUs the threads run on; -1 sets no affinity")
		bytes   = flag.Int64("bytes", 4<<30, "buffer size in bytes")
		threads = flag.Int("threads", runtime.NumCPU(), "measuring threads")
		runs    = flag.Int("runs", 10, "timed passes of each kernel")
	)
	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "usage: hostmembw [-node N] [-bytes B] [-threads T] [-runs R]\n")
		flag.PrintDefaults()
	}
	flag.Parse()
	if flag.NArg() != 0 {
		flag.Usage()
		os.Exit(2)
	}

	cfg := Config{Bytes: *bytes, Threads: *threads, Runs: *runs, Node: *node}
	if *node >= 0 {
		cpus, err := nodeCPUs(*node)
		if err != nil {
			fatalf("%v", err)
		}
		cfg.CPUs = cpus
	}
	res, err := Measure(cfg, sumWords)
	if err != nil {
		fatalf("%v", err)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "\t")
	if err := enc.Encode(res); err != nil {
		fatalf("write result: %v", err)
	}
}

func fatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "hostmembw: "+format+"\n", args...)
	os.Exit(1)
}
