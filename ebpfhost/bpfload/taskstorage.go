package bpfload

import (
	"encoding/binary"
	"errors"
)

// taskStorageBTF supplies the mandatory 32-bit integer pidfd key and u64 value
// types. It contains no kernel-layout assumptions or external BTF references.
func taskStorageBTF() []byte {
	words := []uint32{1, 1 << 24, 4, 1<<24 | 32, 5, 1 << 24, 8, 64}
	names := []byte("\x00int\x00u64\x00")
	data := make([]byte, 24+len(words)*4+len(names))
	binary.LittleEndian.PutUint16(data, 0xeb9f)
	data[2] = 1
	binary.LittleEndian.PutUint32(data[4:], 24)
	binary.LittleEndian.PutUint32(data[12:], uint32(len(words)*4))
	binary.LittleEndian.PutUint32(data[16:], uint32(len(words)*4))
	binary.LittleEndian.PutUint32(data[20:], uint32(len(names)))
	for i, w := range words {
		binary.LittleEndian.PutUint32(data[24+i*4:], w)
	}
	copy(data[24+len(words)*4:], names)
	return data
}

type taskStorageCreateAttr struct {
	Type, KeySize, ValueSize, MaxEntries, Flags, InnerFD, NUMANode uint32
	Name                                                           [16]byte
	IfIndex, BTFFD, BTFKey, BTFValue, BTFVmlinux                   uint32
}

func taskStorageAttr(btfFD int) taskStorageCreateAttr {
	a := taskStorageCreateAttr{Type: 29, KeySize: 4, ValueSize: 8, Flags: 1, BTFFD: uint32(btfFD), BTFKey: 1, BTFValue: 2}
	copy(a.Name[:], "lib_task_allow")
	return a
}
func taskStorageKey(pidfd int) ([]byte, error) {
	if pidfd < 0 || uint64(pidfd) > 1<<31-1 {
		return nil, errors.New("bpf task storage: invalid pidfd")
	}
	key := make([]byte, 4)
	binary.LittleEndian.PutUint32(key, uint32(pidfd))
	return key, nil
}
