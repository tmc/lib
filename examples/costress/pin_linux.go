//go:build linux

package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"unsafe"
)

const cpuSetWords = 16 // supports up to 1024 CPUs

func pinCurrentThread(core int) (bool, string) {
	if core < 0 || core >= cpuSetWords*64 {
		return false, fmt.Sprintf("core %d out of supported range [0,%d)", core, cpuSetWords*64)
	}
	var mask [cpuSetWords]uint64
	mask[core/64] = 1 << uint(core%64)
	size := uintptr(unsafe.Sizeof(mask))
	_, _, errno := syscall.RawSyscall(
		syscall.SYS_SCHED_SETAFFINITY,
		0,
		size,
		uintptr(unsafe.Pointer(&mask[0])),
	)
	if errno != 0 {
		return false, fmt.Sprintf("sched_setaffinity(core %d): %v", core, errno)
	}
	var check [cpuSetWords]uint64
	_, _, errno = syscall.RawSyscall(
		syscall.SYS_SCHED_GETAFFINITY,
		0,
		size,
		uintptr(unsafe.Pointer(&check[0])),
	)
	if errno != 0 {
		return true, ""
	}
	if check[core/64]&(1<<uint(core%64)) == 0 {
		return false, fmt.Sprintf("sched_getaffinity did not retain core %d", core)
	}
	return true, ""
}

// detectLLCBytes returns the largest cache size reported by sysfs for cpu0,
// or 0 if unavailable.
func detectLLCBytes() int64 {
	matches, err := filepath.Glob("/sys/devices/system/cpu/cpu0/cache/index*/size")
	if err != nil {
		return 0
	}
	var maxBytes int64
	for _, path := range matches {
		b, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		if n := parseCacheSize(string(b)); n > maxBytes {
			maxBytes = n
		}
	}
	return maxBytes
}

func parseCacheSize(s string) int64 {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0
	}
	mult := int64(1)
	switch s[len(s)-1] {
	case 'K', 'k':
		mult = 1 << 10
		s = s[:len(s)-1]
	case 'M', 'm':
		mult = 1 << 20
		s = s[:len(s)-1]
	case 'G', 'g':
		mult = 1 << 30
		s = s[:len(s)-1]
	}
	n, err := strconv.ParseInt(s, 10, 64)
	if err != nil || n <= 0 {
		return 0
	}
	return n * mult
}
