package bpfprobe

import (
	"errors"
	"strconv"
	"strings"
)

func parseTracepointID(data []byte) (uint64, error) {
	id, err := strconv.ParseUint(strings.TrimSpace(string(data)), 10, 32)
	if err != nil || id == 0 {
		return 0, errors.New("bpf probe: invalid scheduler tracepoint id")
	}
	return id, nil
}
