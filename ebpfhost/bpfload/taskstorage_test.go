package bpfload

import (
	"encoding/binary"
	"testing"
)

func TestTaskStorageRequest(t *testing.T) {
	b, err := ParseBTF(taskStorageBTF())
	if err != nil {
		t.Fatal(err)
	}
	key, ok := b.Type(1)
	if !ok || key.Kind != 1 || key.SizeOrType != 4 {
		t.Fatal("invalid pidfd key BTF", key)
	}
	value, ok := b.Type(2)
	if !ok || value.Kind != 1 || value.SizeOrType != 8 {
		t.Fatal("invalid cookie value BTF", value)
	}
	a := taskStorageAttr(123)
	if a.Type != 29 || a.KeySize != 4 || a.ValueSize != 8 || a.MaxEntries != 0 || a.Flags != 1 || a.BTFFD != 123 || a.BTFKey != 1 || a.BTFValue != 2 {
		t.Fatalf("create request %+v", a)
	}
	encoded, err := taskStorageKey(71)
	if err != nil || len(encoded) != 4 || binary.LittleEndian.Uint32(encoded) != 71 {
		t.Fatal(encoded, err)
	}
	oversized := int64(1) << 31
	for _, fd := range []int{-1, int(oversized)} {
		if _, err := taskStorageKey(fd); err == nil {
			t.Fatal("accepted invalid pidfd", fd)
		}
	}
}
