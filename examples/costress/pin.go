package main

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// parseCoreSet parses a Linux-style CPU list such as "0-3,6,8-9" into a
// sorted, deduplicated slice of non-negative core indices.
func parseCoreSet(spec string) ([]int, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return nil, nil
	}
	seen := make(map[int]bool)
	var cores []int
	for part := range strings.SplitSeq(spec, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			return nil, fmt.Errorf("empty element in core set %q", spec)
		}
		if loStr, hiStr, isRange := strings.Cut(part, "-"); isRange {
			lo, err := strconv.Atoi(strings.TrimSpace(loStr))
			if err != nil || lo < 0 {
				return nil, fmt.Errorf("invalid range start %q in core set %q", loStr, spec)
			}
			hi, err := strconv.Atoi(strings.TrimSpace(hiStr))
			if err != nil || hi < lo {
				return nil, fmt.Errorf("invalid range %q in core set %q", part, spec)
			}
			for c := lo; c <= hi; c++ {
				if !seen[c] {
					seen[c] = true
					cores = append(cores, c)
				}
			}
			continue
		}
		c, err := strconv.Atoi(part)
		if err != nil || c < 0 {
			return nil, fmt.Errorf("invalid core %q in core set %q", part, spec)
		}
		if !seen[c] {
			seen[c] = true
			cores = append(cores, c)
		}
	}
	slices.Sort(cores)
	return cores, nil
}

// formatCoreSet formats a slice of core indices as a compact CPU list.
func formatCoreSet(cores []int) string {
	if len(cores) == 0 {
		return ""
	}
	s := slices.Clone(cores)
	slices.Sort(s)
	s = slices.Compact(s)
	var b strings.Builder
	for i := 0; i < len(s); {
		j := i
		for j+1 < len(s) && s[j+1] == s[j]+1 {
			j++
		}
		if b.Len() > 0 {
			b.WriteByte(',')
		}
		if j == i {
			b.WriteString(strconv.Itoa(s[i]))
		} else {
			fmt.Fprintf(&b, "%d-%d", s[i], s[j])
		}
		i = j + 1
	}
	return b.String()
}
