// This CPU-only probe checks the kernel-enforced guest sandbox invariants.
package main

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"strings"
)

func main() {
	if err := probe(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func probe() error {
	if len(os.Args) != 7 || os.Args[1] != "-I" || os.Args[2] != "-S" || os.Getpid() != 1 || os.Geteuid() != 1001 || os.Getegid() != 1001 {
		return errors.New("unexpected invocation or guest identity")
	}
	s, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return err
	}
	for _, line := range []string{"Uid:\t1001\t1001\t1001\t1001", "Gid:\t1001\t1001\t1001\t1001", "Groups:\t", "CapInh:\t0000000000000000", "CapPrm:\t0000000000000000", "CapEff:\t0000000000000000", "CapBnd:\t0000000000000000", "CapAmb:\t0000000000000000", "NoNewPrivs:\t1"} {
		if !strings.Contains(string(s), "\n"+line+"\n") && !strings.Contains(string(s), "\n"+line+" \n") {
			return fmt.Errorf("missing status invariant %q", line)
		}
	}
	for _, p := range []string{"/etc/passwd", "/dev/nvidia0", "/sys/class/net", "/replay-tools/unlisted", "/evidence/unlisted"} {
		if _, err := os.Stat(p); !errors.Is(err, fs.ErrNotExist) {
			return fmt.Errorf("unexpected access to %s", p)
		}
	}
	for _, n := range []string{os.Args[3], os.Args[4], os.Args[5], "/replay-tools/cudaprof"} {
		f, err := os.OpenFile(n, os.O_WRONLY, 0)
		if err == nil {
			f.Close()
			return fmt.Errorf("writable projection %s", n)
		}
	}
	if err := os.WriteFile("/tmp/probe", []byte("writable"), 0600); err != nil {
		return err
	}
	b, err := os.ReadFile(os.Args[4])
	if err != nil {
		return err
	}
	fmt.Printf("{\"campaign_sha256\":\"%x\",\"gpu_uuid\":%q,\"paired_load_evidence_sha256\":\"%x\",\"plan_sha256\":\"%x\",\"schema\":\"cudaprof-site-paired-load/v1\"}\n", sha256.Sum256(b), os.Args[6], sha256.Sum256([]byte("evidence")), sha256.Sum256([]byte("plan")))
	return nil
}
