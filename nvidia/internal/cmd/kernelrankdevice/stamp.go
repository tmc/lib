package main

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// A stamp is the state of the host and the device at one moment of a run:
// what else could have taken time from the kernels being measured. It
// names no process, user or host.
type stamp struct {
	Load      string `json:"host_load_average"`       // 1, 5 and 15 minute averages; empty when not read
	OtherApps int    `json:"other_compute_apps"`      // compute processes on the device besides this one; -1 when not read
	OtherMiB  int64  `json:"other_compute_apps_mib"`  // device memory they hold; -1 when the device does not say
	FreeMiB   int64  `json:"device_memory_free_mib"`  // -1 when not read
	TotalMiB  int64  `json:"device_memory_total_mib"` // -1 when not read
	Unread    string `json:"unread,omitempty"`        // why a field above was not read
}

// quiet reports whether the stamp shows no other compute process on the
// device. A stamp that could not read the list is not quiet.
func (s stamp) quiet() bool { return s.OtherApps == 0 }

func (s stamp) String() string {
	or := func(known bool, format string, args ...any) string {
		if !known {
			return "not read"
		}
		return fmt.Sprintf(format, args...)
	}
	apps := or(s.OtherApps >= 0, "%d", s.OtherApps)
	if s.OtherApps > 0 {
		apps += " holding " + or(s.OtherMiB >= 0, "%d MiB", s.OtherMiB)
	}
	return fmt.Sprintf("host load average %s, other compute apps on the device %s, device memory free %s",
		or(s.Load != "", "%s", s.Load), apps, or(s.FreeMiB >= 0, "%d of %d MiB", s.FreeMiB, s.TotalMiB))
}

// takeStamp reads the host's load average from /proc/loadavg, the
// device's other compute processes from nvidia-smi and the device's free
// memory from the driver. What it cannot read it marks as not read.
func takeStamp(dev *cuda.Device) stamp {
	s := stamp{OtherApps: -1, OtherMiB: -1, FreeMiB: -1, TotalMiB: -1}
	var unread []string
	if b, err := os.ReadFile("/proc/loadavg"); err != nil {
		unread = append(unread, "load average: "+err.Error())
	} else {
		s.Load = parseLoad(b)
	}
	out, err := exec.Command("nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits").Output()
	if err == nil {
		s.OtherApps, s.OtherMiB, err = parseApps(out, os.Getpid())
	}
	if err != nil {
		unread = append(unread, "compute apps: "+err.Error())
	}
	err = dev.WithContext(func() error {
		free, total, err := driver.MemGetInfo()
		s.FreeMiB, s.TotalMiB = int64(free>>20), int64(total>>20)
		return err
	})
	if err != nil {
		s.FreeMiB, s.TotalMiB = -1, -1
		unread = append(unread, "device memory: "+err.Error())
	}
	s.Unread = strings.Join(unread, "; ")
	return s
}

// parseLoad returns the three load averages of a /proc/loadavg line.
func parseLoad(b []byte) string {
	f := strings.Fields(string(b))
	return strings.Join(f[:min(3, len(f))], " ")
}

// parseApps counts the rows of "nvidia-smi --query-compute-apps=pid,used_memory
// --format=csv,noheader,nounits" that are not process self, and sums the
// memory they hold in MiB. The sum is -1 when any row does not state it.
func parseApps(out []byte, self int) (n int, mib int64, err error) {
	for _, line := range bytes.Split(bytes.TrimSpace(out), []byte("\n")) {
		if len(bytes.TrimSpace(line)) == 0 {
			continue
		}
		pid, mem, ok := strings.Cut(string(line), ",")
		p, perr := strconv.Atoi(strings.TrimSpace(pid))
		if !ok || perr != nil {
			return -1, -1, fmt.Errorf("unexpected nvidia-smi row %q", line)
		}
		if p == self {
			continue
		}
		n++
		if m, merr := strconv.ParseInt(strings.TrimSpace(mem), 10, 64); merr != nil {
			mib = -1
		} else if mib >= 0 {
			mib += m
		}
	}
	return n, mib, nil
}

// A runState is what a run records about itself besides its samples.
type runState struct {
	seed       uint64
	start, end stamp
}

// quiet returns the run's statement about the device: yes when both
// stamps show no other compute process on it, no otherwise. It says
// nothing else about whether the run can be cited.
func (s runState) quiet() string {
	if s.start.quiet() && s.end.quiet() {
		return "quiet: yes (no other compute app on the device at the start or at the end of the run)"
	}
	return fmt.Sprintf("quiet: no (start: %v; end: %v)", s.start, s.end)
}
