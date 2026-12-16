package expguard

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
)

// ProcHostProvider reads host memory and process telemetry from a Linux-style
// /proc directory tree, plus filesystem free space via statfs.
type ProcHostProvider struct {
	root string
}

// NewProcHostProvider constructs a pure-Go /proc host provider rooted at
// procRoot (default "/proc"). Passing a synthetic directory allows full parser
// verification on non-Linux hosts.
func NewProcHostProvider(procRoot string) *ProcHostProvider {
	if strings.TrimSpace(procRoot) == "" {
		procRoot = "/proc"
	}
	return &ProcHostProvider{root: filepath.Clean(procRoot)}
}

// SampleHost reads MemAvailable from <root>/meminfo and, when pid > 0, reads
// <root>/<pid>/status, <root>/<pid>/stat, and <root>/<pid>/maps with separate
// per-file error handling so one unreadable or vanished /proc/<pid> file never
// masks MemAvailable or surviving fields.
func (p *ProcHostProvider) SampleHost(pid int) (HostSample, error) {
	root := p.procRoot()
	memPath := filepath.Join(root, "meminfo")
	memBytes, memErr := os.ReadFile(memPath)
	if memErr != nil && errors.Is(memErr, os.ErrNotExist) && runtime.GOOS != "linux" && root == "/proc" {
		return HostSample{
			MemAvailStatus: diff.StatusUnsupported,
			RSSStatus:      diff.StatusUnsupported,
			RSSFileStatus:  diff.StatusUnsupported,
			MajFltStatus:   diff.StatusUnsupported,
		}, nil
	}

	out := HostSample{
		MemAvailStatus: diff.StatusUnmeasured,
		RSSStatus:      diff.StatusUnmeasured,
		RSSFileStatus:  diff.StatusUnmeasured,
		MajFltStatus:   diff.StatusUnmeasured,
	}
	if memErr == nil {
		if kib, ok := parseProcFieldKiB(string(memBytes), "MemAvailable:"); ok {
			out.MemAvailStatus = diff.StatusMeasured
			out.MemAvailKiB = kib
		}
	}
	if pid <= 0 {
		return out, nil
	}

	pidDir := filepath.Join(root, strconv.Itoa(pid))
	if statusBytes, err := os.ReadFile(filepath.Join(pidDir, "status")); err == nil {
		text := string(statusBytes)
		if kib, ok := parseProcFieldKiB(text, "VmRSS:"); ok {
			out.RSSStatus = diff.StatusMeasured
			out.RSSKiB = kib
		}
		if kib, ok := parseProcFieldKiB(text, "RssFile:"); ok {
			out.RSSFileStatus = diff.StatusMeasured
			out.RSSFileKiB = kib
		}
	}
	if statBytes, err := os.ReadFile(filepath.Join(pidDir, "stat")); err == nil {
		if majFlt, _, ok := parseProcStat(string(statBytes)); ok {
			out.MajFltStatus = diff.StatusMeasured
			out.MajFlt = majFlt
		}
	}
	if mapsBytes, err := os.ReadFile(filepath.Join(pidDir, "maps")); err == nil {
		out.NVRTCPath = parseProcMapsNVRTC(string(mapsBytes))
	}
	return out, nil
}

// ScanProcesses enumerates running processes under <root>/<pid>, reading the
// complete /proc/<pid>/cmdline without token truncation and recording PPID for
// ancestor/descendant ownership checks.
func (p *ProcHostProvider) ScanProcesses() ([]HostProcess, error) {
	root := p.procRoot()
	entries, err := os.ReadDir(root)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) && runtime.GOOS != "linux" && root == "/proc" {
			return nil, nil
		}
		return nil, fmt.Errorf("read proc root %s: %w", root, err)
	}
	var procs []HostProcess
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		pid, err := strconv.Atoi(e.Name())
		if err != nil || pid <= 0 {
			continue
		}
		pidDir := filepath.Join(root, e.Name())
		cmdBytes, err := os.ReadFile(filepath.Join(pidDir, "cmdline"))
		if err != nil {
			continue
		}
		cmdline := parseProcCmdline(cmdBytes)
		ppid := readProcPPID(pidDir)
		procs = append(procs, HostProcess{
			PID:     pid,
			PPID:    ppid,
			Cmdline: cmdline,
		})
	}
	slices.SortFunc(procs, func(a, b HostProcess) int { return a.PID - b.PID })
	return procs, nil
}

// FreeDiskBytes returns the unprivileged available bytes on the filesystem that
// holds dir (or its nearest existing ancestor directory when dir does not yet
// exist).
func (p *ProcHostProvider) FreeDiskBytes(dir string) (uint64, error) {
	target := strings.TrimSpace(dir)
	if target == "" {
		target = "."
	}
	cur, err := filepath.Abs(target)
	if err != nil {
		cur = filepath.Clean(target)
	}
	for {
		if fi, err := os.Stat(cur); err == nil && fi.IsDir() {
			return statfsFreeBytes(cur)
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return statfsFreeBytes(cur)
		}
		cur = parent
	}
}

func (p *ProcHostProvider) procRoot() string {
	if p == nil || p.root == "" {
		return "/proc"
	}
	return p.root
}

func parseProcFieldKiB(text, prefix string) (uint64, bool) {
	for line := range strings.SplitSeq(text, "\n") {
		rest, ok := strings.CutPrefix(line, prefix)
		if !ok {
			continue
		}
		fields := strings.Fields(rest)
		if len(fields) == 0 {
			return 0, false
		}
		v, err := strconv.ParseUint(fields[0], 10, 64)
		if err != nil {
			return 0, false
		}
		return v, true
	}
	return 0, false
}

func parseProcStat(text string) (majFlt int64, ppid int, ok bool) {
	idx := strings.LastIndexByte(text, ')')
	if idx < 0 || idx+1 >= len(text) {
		return 0, 0, false
	}
	fields := strings.Fields(text[idx+1:])
	if len(fields) <= 9 {
		return 0, 0, false
	}
	p, err := strconv.Atoi(fields[1])
	if err != nil || p < 0 {
		return 0, 0, false
	}
	flt, err := strconv.ParseInt(fields[9], 10, 64)
	if err != nil || flt < 0 {
		return 0, 0, false
	}
	return flt, p, true
}

func readProcPPID(pidDir string) int {
	if statBytes, err := os.ReadFile(filepath.Join(pidDir, "stat")); err == nil {
		if _, ppid, ok := parseProcStat(string(statBytes)); ok {
			return ppid
		}
	}
	if statusBytes, err := os.ReadFile(filepath.Join(pidDir, "status")); err == nil {
		if v, ok := parseProcFieldKiB(string(statusBytes), "PPid:"); ok {
			return int(v)
		}
	}
	return 0
}

func parseProcCmdline(raw []byte) string {
	raw = bytes.TrimRight(raw, "\x00\r\n ")
	if len(raw) == 0 {
		return ""
	}
	parts := bytes.Split(raw, []byte{0})
	out := make([]string, 0, len(parts))
	for _, part := range parts {
		if len(part) > 0 {
			out = append(out, string(part))
		}
	}
	return strings.Join(out, " ")
}

func parseProcMapsNVRTC(text string) string {
	for line := range strings.SplitSeq(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || !strings.Contains(line, "libnvrtc.so") {
			continue
		}
		// /proc/<pid>/maps has 5 whitespace-separated columns before the pathname.
		rest := line
		ok := true
		for range 5 {
			idx := strings.IndexAny(rest, " \t")
			if idx < 0 {
				ok = false
				break
			}
			rest = strings.TrimLeft(rest[idx:], " \t")
		}
		if !ok || rest == "" {
			continue
		}
		path, _, _ := strings.Cut(rest, " (deleted)")
		path = strings.TrimSpace(path)
		if strings.Contains(filepath.Base(path), "libnvrtc.so") {
			return path
		}
	}
	return ""
}
