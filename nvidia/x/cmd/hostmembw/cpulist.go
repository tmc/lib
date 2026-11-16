package main

import (
	"fmt"
	"os"
	"strconv"
	"strings"
)

// nodeCPUs returns the CPUs of NUMA node n, from sysfs.
func nodeCPUs(n int) ([]int, error) {
	f := fmt.Sprintf("/sys/devices/system/node/node%d/cpulist", n)
	b, err := os.ReadFile(f)
	if err != nil {
		return nil, fmt.Errorf("read node %d cpus: %w", n, err)
	}
	cpus, err := parseCPUList(string(b))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", f, err)
	}
	return cpus, nil
}

// parseCPUList parses a Linux CPU list such as "0-3,8,10-11" into its
// CPUs in order. An empty list, as a memory-only node has, is no CPUs.
func parseCPUList(s string) ([]int, error) {
	s = strings.TrimSpace(s)
	cpus := []int{}
	if s == "" {
		return cpus, nil
	}
	for _, r := range strings.Split(s, ",") {
		a, b, isRange := strings.Cut(r, "-")
		lo, err := parseCPU(a)
		if err != nil {
			return nil, fmt.Errorf("cpu list %q: %w", s, err)
		}
		hi := lo
		if isRange {
			if hi, err = parseCPU(b); err != nil {
				return nil, fmt.Errorf("cpu list %q: %w", s, err)
			}
			if hi < lo {
				return nil, fmt.Errorf("cpu list %q: range %s descends", s, r)
			}
		}
		if n := len(cpus); n > 0 && lo <= cpus[n-1] {
			return nil, fmt.Errorf("cpu list %q: %s not ascending", s, r)
		}
		for c := lo; c <= hi; c++ {
			cpus = append(cpus, c)
		}
	}
	return cpus, nil
}

func parseCPU(s string) (int, error) {
	n, err := strconv.ParseUint(s, 10, 31)
	if err != nil {
		return 0, fmt.Errorf("bad cpu %q", s)
	}
	return int(n), nil
}

// formatCPUList formats ascending CPUs as a Linux CPU list.
func formatCPUList(cpus []int) string {
	var b strings.Builder
	for i := 0; i < len(cpus); {
		j := i
		for j+1 < len(cpus) && cpus[j+1] == cpus[j]+1 {
			j++
		}
		if b.Len() > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.Itoa(cpus[i]))
		if j > i {
			b.WriteByte('-')
			b.WriteString(strconv.Itoa(cpus[j]))
		}
		i = j + 1
	}
	return b.String()
}
