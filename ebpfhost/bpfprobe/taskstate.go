package bpfprobe

import (
	"encoding/binary"
	"errors"
	"syscall"
)

type taskStateMap interface {
	NextKey([]byte, []byte) error
	Delete([]byte) error
}

func forgetTaskMap(m taskStateMap, keySize int, pidtgid, generation, exec uint64) (int, error) {
	var keys [][]byte
	var current []byte
	for len(keys) < 4096 {
		next := make([]byte, keySize)
		err := m.NextKey(current, next)
		if errors.Is(err, syscall.ENOENT) {
			break
		}
		if err != nil {
			return 0, err
		}
		keys = append(keys, next)
		current = next
	}
	// A full map has at most 4096 entries. One additional lookup distinguishes
	// a full snapshot from concurrent iteration restart or unexpected growth.
	if len(keys) == 4096 {
		err := m.NextKey(current, make([]byte, keySize))
		if err == nil {
			return 0, errors.New("bpf probe: task cleanup iteration changed")
		}
		if !errors.Is(err, syscall.ENOENT) {
			return 0, err
		}
	}
	removed := 0
	for _, key := range keys {
		if binary.LittleEndian.Uint64(key) != pidtgid || binary.LittleEndian.Uint64(key[8:]) != generation || binary.LittleEndian.Uint64(key[16:]) != exec {
			continue
		}
		if err := m.Delete(key); err != nil {
			if errors.Is(err, syscall.ENOENT) {
				continue
			}
			return removed, err
		}
		removed++
	}
	return removed, nil
}
