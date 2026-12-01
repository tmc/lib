package telemetry

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

func podUID(s string) string {
	s = strings.ToLower(strings.ReplaceAll(s, "_", "-"))
	if len(s) != 36 {
		return ""
	}
	for i, c := range s {
		if i == 8 || i == 13 || i == 18 || i == 23 {
			if c != '-' {
				return ""
			}
		} else if !strings.ContainsRune("0123456789abcdef", c) {
			return ""
		}
	}
	return s
}

func runtimeID(s string) string {
	for _, prefix := range []string{"containerd://", "cri-o://", "docker://", "cri-containerd-", "crio-", "docker-"} {
		if strings.HasPrefix(s, prefix) {
			s = strings.TrimPrefix(s, prefix)
			break
		}
	}
	s = strings.TrimSuffix(s, ".scope")
	if len(s) != 64 || strings.Trim(s, "0123456789abcdef") != "" {
		return ""
	}
	return s
}

// ParseKubernetesCgroup extracts an unambiguous Kubernetes pod and runtime ID.
func ParseKubernetesCgroup(lines []string) (uid, container string) {
	for _, line := range lines {
		fields := strings.SplitN(line, ":", 3)
		if len(fields) != 3 {
			continue
		}
		parts := strings.Split(fields[2], "/")
		kubernetes := false
		for i, component := range parts {
			if component == "kubepods" || component == "kubepods.slice" {
				kubernetes = true
			}
			if !kubernetes {
				continue
			}
			p := strings.TrimSuffix(component, ".slice")
			if strings.HasPrefix(p, "kubepods-") {
				_, p, _ = strings.Cut(p, "-pod")
				p = "pod" + p
			}
			if !strings.HasPrefix(p, "pod") {
				continue
			}
			candidate := podUID(strings.TrimPrefix(p, "pod"))
			if candidate == "" {
				continue
			}
			id := ""
			if i+1 < len(parts) {
				id = runtimeID(parts[i+1])
			}
			if uid != "" && (uid != candidate || (id != "" && container != "" && container != id)) {
				return "", ""
			}
			uid = candidate
			if id != "" {
				container = id
			}
		}
	}
	return uid, container
}

type cgroupIdentity struct {
	start          uint64
	uid, container string
}

type cgroupCache struct {
	mu      sync.Mutex
	entries map[int]cgroupIdentity
}

func (c *cgroupCache) lookup(root, boot, node string, pid int) (cgroupIdentity, error) {
	if pid <= 0 {
		return cgroupIdentity{}, fmt.Errorf("cgroup: invalid pid")
	}
	dir := filepath.Join(root, fmt.Sprint(pid))
	read := func(cgroups bool) (ProcEntityFacts, error) {
		stat, err := os.Open(filepath.Join(dir, "stat"))
		if err != nil {
			return ProcEntityFacts{}, err
		}
		defer stat.Close()
		var groups = strings.NewReader("")
		if !cgroups {
			return ReadProcEntity(stat, strings.NewReader(""), groups, boot, node, "")
		}
		file, err := os.Open(filepath.Join(dir, "cgroup"))
		if err != nil {
			return ProcEntityFacts{}, err
		}
		defer file.Close()
		return ReadProcEntity(stat, strings.NewReader(""), file, boot, node, "")
	}
	facts, err := read(false)
	if err != nil {
		return cgroupIdentity{}, err
	}
	if int(facts.Process.Process.PID) != pid {
		return cgroupIdentity{}, fmt.Errorf("cgroup: unexpected pid")
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if entry := c.entries[pid]; entry.start == facts.StartTimeTicks {
		return entry, nil
	}
	current, err := read(true)
	if err != nil {
		return cgroupIdentity{}, err
	}
	after, err := read(false)
	if err != nil {
		return cgroupIdentity{}, err
	}
	if facts.StartTimeTicks != current.StartTimeTicks || facts.StartTimeTicks != after.StartTimeTicks ||
		facts.Process.Process.PID != current.Process.Process.PID || facts.Process.Process.PID != after.Process.Process.PID {
		return cgroupIdentity{}, fmt.Errorf("cgroup: process changed during lookup")
	}
	uid, id := ParseKubernetesCgroup(current.Cgroups)
	entry := cgroupIdentity{facts.StartTimeTicks, uid, id}
	if c.entries == nil {
		c.entries = make(map[int]cgroupIdentity)
	}
	if len(c.entries) >= 4096 {
		for key := range c.entries {
			delete(c.entries, key)
			break
		}
	}
	c.entries[pid] = entry
	return entry, nil
}
