package bpfprobe

import (
	"encoding/binary"
	"fmt"
	"testing"
)

func TestDecodeMemory(t *testing.T) {
	for _, test := range []struct {
		name  string
		meta  uint64
		valid bool
	}{
		{"omitted", 0, true}, {"requested", 8 | 1<<16, true}, {"known", 64 | 1<<16 | 1<<17, true}, {"failed", 8 | 1<<16 | 4<<18, true},
		{"empty", 1 << 16, false}, {"overlong", 65 | 1<<16, false}, {"known omitted", 8 | 1<<17, false}, {"unknown flag", 8 | 1<<16 | 1<<22, false}, {"contradictory", 8 | 1<<16 | 1<<17 | 1<<18, false}, {"size omitted", 8, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			b := make([]byte, 240)
			binary.LittleEndian.PutUint64(b[232:], test.meta)
			e, err := DecodeEvent(b)
			if (err == nil) != test.valid {
				t.Fatal(e, err)
			}
			if e.MemoryKnown {
				b[168] = 1
				if e.Memory[0] != 0 {
					t.Fatal("memory aliases input")
				}
			}
		})
	}
}

func ExampleMemoryRead() {
	read := MemoryRead{Argument: 0, Offset: 8, Size: 64}
	fmt.Println(read.Size, read.AtReturn)
	// Output: 64 false
}
func ExampleSystemConfig() {
	config := SystemConfig{CPUs: []int{0, 1}, MaxAttachments: 128}
	fmt.Println(len(config.CPUs), config.MaxAttachments)
	// Output: 2 128
}
func ExampleSystemGroup_Epoch() {
	var group *SystemGroup
	fmt.Println(group.Epoch())
	// Output: 0
}

func ExampleAttachSystemGroup() {
	// An explicit CPU set is required; this configuration never attaches.
	_, err := AttachSystemGroup(SystemConfig{MaxAttachments: 128})
	fmt.Println(err != nil)
	// Output: true
}

func ExampleSystemGroup() {
	var group *SystemGroup
	fmt.Println(group.Close())
	// Output: <nil>
}

func ExampleSystemGroup_Add() {
	var group SystemGroup
	fmt.Println(group.Add("image", []Config{{Path: "image.so"}}) != nil)
	// Output: true
}

func ExampleSystemGroup_Remove() {
	var group SystemGroup
	fmt.Println(group.Remove("unknown") != nil)
	// Output: true
}

func ExampleSystemGroup_AttachmentCount() {
	var group SystemGroup
	fmt.Println(group.AttachmentCount())
	// Output: 0
}

func ExampleSystemGroup_Disable() {
	var group *SystemGroup
	fmt.Println(group.Disable())
	// Output: <nil>
}

func ExampleSystemGroup_Close() {
	var group *SystemGroup
	fmt.Println(group.Close())
	// Output: <nil>
}

func ExampleSystemGroup_ForgetTask() {
	var group SystemGroup
	_, err := group.ForgetTask(1, 0, 0)
	fmt.Println(err != nil)
	// Output: true
}

func TestDecodeProcessGeneration(t *testing.T) {
	for _, size := range []int{184, 256} {
		for _, tt := range []struct {
			value, flags uint64
			valid        bool
		}{{123, 3, true}, {0, 5, true}, {0, 0, false}, {0, 3, false}, {123, 5, false}, {123, 7, false}, {123, 11, false}, {0, 1, false}} {
			b := make([]byte, size)
			binary.LittleEndian.PutUint64(b[size-16:], tt.value)
			binary.LittleEndian.PutUint64(b[size-8:], tt.flags)
			_, err := DecodeEvent(b)
			if (err == nil) != tt.valid {
				t.Fatalf("size%d value%d flags%d err%v", size, tt.value, tt.flags, err)
			}
		}
	}
}

func ExampleProbe_ProcessGenerationFailures() {
	var probe Probe
	_, err := probe.ProcessGenerationFailures()
	fmt.Println(err != nil)
	// Output: true
}
