package bpfprobe

import (
	"crypto/sha256"
	"errors"
	"fmt"

	"github.com/tmc/lib/ebpfhost/bpfload"
)

type taskLayout struct {
	start, exec, execSize uint32
	leader                uint32
	signal, live          uint32
	hash                  string
}

func decodeTaskLayout(data []byte, process bool) (taskLayout, error) {
	return decodeTaskLayoutOptions(data, process, false)
}

func decodeTaskLayoutOptions(data []byte, process, lifecycle bool) (taskLayout, error) {
	if lifecycle {
		process = true
	}
	b, err := bpfload.ParseBTF(data)
	if err != nil {
		return taskLayout{}, err
	}
	matches := b.Find("task_struct", 4)
	if len(matches) != 1 {
		return taskLayout{}, errors.New("bpf probe: ambiguous or missing task_struct btf")
	}
	field := func(name string) (offset, size uint32, err error) {
		var fields []bpfload.BTFMember
		for _, m := range matches[0].Members {
			if m.Name == name {
				fields = append(fields, m)
			}
		}
		if len(fields) != 1 || fields[0].BitfieldSize != 0 || fields[0].BitOffset%8 != 0 {
			return 0, 0, fmt.Errorf("bpf probe: missing aligned task %s", name)
		}
		id := fields[0].Type
		for n := 0; n < 64; n++ {
			t, ok := b.Type(id)
			if !ok {
				break
			}
			if t.Kind == 1 {
				size = t.SizeOrType
				break
			}
			switch t.Kind {
			case 8, 9, 10, 11, 18:
				id = t.SizeOrType
			default:
				n = 64
			}
		}
		offset = fields[0].BitOffset / 8
		if size != 4 && size != 8 || uint64(offset)+uint64(size) > uint64(matches[0].SizeOrType) {
			return 0, 0, fmt.Errorf("bpf probe: task %s is not a bounded integer", name)
		}
		return offset, size, nil
	}
	start, startSize, err := field("start_boottime")
	if err != nil {
		return taskLayout{}, err
	}
	if startSize != 8 {
		return taskLayout{}, errors.New("bpf probe: task start_boottime is not a u64")
	}
	exec, size, err := field("self_exec_id")
	if err != nil {
		return taskLayout{}, err
	}
	var leader uint32
	if process {
		members := matches[0].Members
		found := false
		for _, m := range members {
			if m.Name != "group_leader" {
				continue
			}
			if found || m.BitfieldSize != 0 || m.BitOffset%8 != 0 {
				return taskLayout{}, errors.New("bpf probe: invalid task group_leader")
			}
			found = true
			leader = m.BitOffset / 8
			pointer, ok := b.Type(m.Type)
			if !ok || pointer.Kind != 2 || uint64(leader)+8 > uint64(matches[0].SizeOrType) {
				return taskLayout{}, errors.New("bpf probe: task group_leader is not a bounded pointer")
			}
			target, ok := b.Type(pointer.SizeOrType)
			if !ok || target.Kind != 4 || target.Name != "task_struct" || target.ID != matches[0].ID {
				return taskLayout{}, errors.New("bpf probe: task group_leader target is not task_struct")
			}
		}
		if !found {
			return taskLayout{}, errors.New("bpf probe: missing task group_leader")
		}
	}
	var signal, live uint32
	if lifecycle {
		var pointer bpfload.BTFType
		signal, pointer, err = layoutMember(b, matches[0], "signal")
		if err != nil {
			return taskLayout{}, err
		}
		if pointer.Kind != 2 {
			return taskLayout{}, errors.New("bpf probe: task signal is not a pointer")
		}
		target, err := layoutType(b, pointer.SizeOrType)
		if err != nil || target.Kind != 4 || target.Name != "signal_struct" {
			return taskLayout{}, errors.New("bpf probe: task signal target is not signal_struct")
		}
		var atomic bpfload.BTFType
		live, atomic, err = layoutMember(b, target, "live")
		if err != nil {
			return taskLayout{}, err
		}
		if atomic.Kind != 4 {
			return taskLayout{}, errors.New("bpf probe: signal live is not an atomic struct")
		}
		counterOffset, counter, err := layoutMember(b, atomic, "counter")
		if err != nil {
			return taskLayout{}, err
		}
		if counter.Kind != 1 || counter.SizeOrType != 4 {
			return taskLayout{}, errors.New("bpf probe: live counter is not a 32-bit integer")
		}
		if uint64(live)+uint64(counterOffset) > 32767 || signal > 32767 {
			return taskLayout{}, errors.New("bpf probe: lifecycle typed-load offset too large")
		}
		live += counterOffset
	}
	return taskLayout{start: start, exec: exec, execSize: size, leader: leader, signal: signal, live: live, hash: fmt.Sprintf("%x", sha256.Sum256(data))}, nil
}

func layoutType(b *bpfload.BTF, id uint32) (bpfload.BTFType, error) {
	for n := 0; n < 64; n++ {
		t, ok := b.Type(id)
		if !ok {
			break
		}
		switch t.Kind {
		case 8, 9, 10, 11, 18:
			id = t.SizeOrType
		default:
			return t, nil
		}
	}
	return bpfload.BTFType{}, errors.New("bpf probe: unresolved lifecycle BTF type")
}
func layoutMember(b *bpfload.BTF, parent bpfload.BTFType, name string) (uint32, bpfload.BTFType, error) {
	var found *bpfload.BTFMember
	for _, m := range parent.Members {
		if m.Name == name {
			if found != nil {
				return 0, bpfload.BTFType{}, fmt.Errorf("bpf probe: ambiguous lifecycle field %s", name)
			}
			copy := m
			found = &copy
		}
	}
	if parent.Kind != 4 || found == nil || found.BitfieldSize != 0 || found.BitOffset%8 != 0 {
		return 0, bpfload.BTFType{}, fmt.Errorf("bpf probe: missing aligned lifecycle field %s", name)
	}
	t, err := layoutType(b, found.Type)
	if err != nil {
		return 0, t, err
	}
	size := t.SizeOrType
	if t.Kind == 2 {
		size = 8
	}
	offset := found.BitOffset / 8
	if (t.Kind != 1 && t.Kind != 2 && t.Kind != 4) || size == 0 || uint64(offset)+uint64(size) > uint64(parent.SizeOrType) {
		return 0, t, fmt.Errorf("bpf probe: lifecycle field %s exceeds struct", name)
	}
	return offset, t, nil
}
