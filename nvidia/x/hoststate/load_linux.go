package hoststate

import (
	"bufio"
	"bytes"
	"os"
	"strings"
)

func readLoad(s *State) error {
	b, err := os.ReadFile("/proc/loadavg")
	if err != nil {
		return err
	}
	return parseLoadavg(s, string(b))
}

func cpuModel() string {
	b, err := os.ReadFile("/proc/cpuinfo")
	if err != nil {
		return ""
	}
	sc := bufio.NewScanner(bytes.NewReader(b))
	for sc.Scan() {
		k, v, ok := strings.Cut(sc.Text(), ":")
		if ok && strings.TrimSpace(k) == "model name" {
			return strings.TrimSpace(v)
		}
	}
	return ""
}
