package bpfprobe

import (
	"encoding/binary"
	"testing"
)

func fixtureTaskBTF(mode string) []byte {
	strings := []byte{0}
	names := make(map[string]uint32)
	for _, name := range []string{"u64", "u32", "task_struct", "start_boottime", "self_exec_id", "group_leader", "other"} {
		names[name] = uint32(len(strings))
		strings = append(strings, []byte(name)...)
		strings = append(strings, 0)
	}
	pointerTarget := uint32(4)
	if mode == "wrong_target" {
		pointerTarget = 1
	}
	memberType := uint32(3)
	if mode == "integer" {
		memberType = 1
	}
	memberName := names["group_leader"]
	if mode == "missing" {
		memberName = names["other"]
	}
	memberOffset := uint32(128)
	if mode == "unaligned" {
		memberOffset = 129
	}
	if mode == "out_of_bounds" {
		memberOffset = 256
	}
	words := []uint32{names["u64"], 1 << 24, 8, 64, names["u32"], 1 << 24, 4, 32, 0, 2 << 24, pointerTarget, names["task_struct"], 4<<24 | 3, 32, names["start_boottime"], 1, 0, names["self_exec_id"], 2, 64, memberName, memberType, memberOffset}
	data := make([]byte, 24+len(words)*4+len(strings))
	binary.LittleEndian.PutUint16(data, 0xeb9f)
	data[2] = 1
	binary.LittleEndian.PutUint32(data[4:], 24)
	binary.LittleEndian.PutUint32(data[12:], uint32(len(words)*4))
	binary.LittleEndian.PutUint32(data[16:], uint32(len(words)*4))
	binary.LittleEndian.PutUint32(data[20:], uint32(len(strings)))
	for i, w := range words {
		binary.LittleEndian.PutUint32(data[24+i*4:], w)
	}
	copy(data[24+len(words)*4:], strings)
	return data
}

func TestTaskLeaderLayout(t *testing.T) {
	layout, err := decodeTaskLayout(fixtureTaskBTF("valid"), true)
	if err != nil {
		t.Fatal(err)
	}
	if layout.start != 0 || layout.exec != 8 || layout.execSize != 4 || layout.leader != 16 || len(layout.hash) != 64 {
		t.Fatalf("layout %+v", layout)
	}
	for _, mode := range []string{"wrong_target", "integer", "missing", "unaligned", "out_of_bounds"} {
		t.Run(mode, func(t *testing.T) {
			if _, err := decodeTaskLayout(fixtureTaskBTF(mode), true); err == nil {
				t.Fatal("accepted invalid leader layout")
			}
		})
	}
	// Existing single-task attachment has no new group_leader prerequisite.
	if _, err := decodeTaskLayout(fixtureTaskBTF("missing"), false); err != nil {
		t.Fatal(err)
	}
}
