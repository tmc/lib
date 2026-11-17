package cuda

import (
	"bytes"
	"strings"
	"testing"
	"unsafe"
)

func TestMappedHostAllocFlagsAndSlotLayout(t *testing.T) {
	if HostAllocPortable != 0x01 {
		t.Fatalf("HostAllocPortable = %#x, want 0x01", HostAllocPortable)
	}
	if HostAllocDeviceMap != 0x02 {
		t.Fatalf("HostAllocDeviceMap = %#x, want 0x02", HostAllocDeviceMap)
	}
	if HostAllocWriteCombined != 0x04 {
		t.Fatalf("HostAllocWriteCombined = %#x, want 0x04", HostAllocWriteCombined)
	}
	if got := unsafe.Sizeof(MappedCommandSlot{}); got != 64 {
		t.Fatalf("sizeof(MappedCommandSlot) = %d, want 64", got)
	}
}

func TestMappedAllocationValidationAndLifecycle(t *testing.T) {
	if _, err := AllocMapped[uint32](nil, 16); err == nil {
		t.Fatal("AllocMapped(nil, 16) succeeded, want error")
	}

	tests := []struct {
		name    string
		length  int
		wantErr bool
	}{
		{name: "negative", length: -4, wantErr: true},
		{name: "zero", length: 0, wantErr: true},
		{name: "one", length: 1, wantErr: false},
		{name: "sixty_four", length: 64, wantErr: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			m, err := NewSimulatedMapped[uint64](tc.length)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("NewSimulatedMapped(%d) succeeded, want error", tc.length)
				}
				return
			}
			if err != nil {
				t.Fatalf("NewSimulatedMapped(%d): %v", tc.length, err)
			}
			if m.Len() != tc.length {
				t.Fatalf("m.Len() = %d, want %d", m.Len(), tc.length)
			}
			if m.HostPtr() == 0 {
				t.Fatal("m.HostPtr() = 0, want non-zero")
			}
			if m.DevicePtr() == 0 {
				t.Fatal("m.DevicePtr() = 0, want non-zero")
			}
			s := m.HostSlice()
			if len(s) != tc.length {
				t.Fatalf("len(m.HostSlice()) = %d, want %d", len(s), tc.length)
			}
			s[0] = 0x123456789abcdef0
			alias := m
			if alias.HostSlice()[0] != 0x123456789abcdef0 {
				t.Fatalf("alias view mismatch: got %#x", alias.HostSlice()[0])
			}

			// First Free clears state across all copies; second Free is idempotent.
			if err := m.Close(); err != nil {
				t.Fatalf("first Free(): %v", err)
			}
			if err := alias.Close(); err != nil {
				t.Fatalf("second Free(): %v", err)
			}
			if m.HostSlice() != nil || m.HostPtr() != 0 || m.DevicePtr() != 0 || m.Len() != 0 {
				t.Fatalf("after Free: slice=%v hostPtr=%#x devPtr=%#x len=%d, want all zero/nil",
					m.HostSlice(), m.HostPtr(), m.DevicePtr(), m.Len())
			}
		})
	}
}

func TestMappedCommandRingCapacityValidation(t *testing.T) {
	tests := []struct {
		name    string
		cap     int
		wantErr bool
	}{
		{name: "zero_value_alloc", cap: 0, wantErr: true},
		{name: "power_of_two_1", cap: 1, wantErr: false},
		{name: "power_of_two_4", cap: 4, wantErr: false},
		{name: "non_power_of_two_3", cap: 3, wantErr: true},
		{name: "non_power_of_two_6", cap: 6, wantErr: true},
		{name: "power_of_two_16", cap: 16, wantErr: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var alloc MappedAllocation[MappedCommandSlot]
			if tc.cap > 0 {
				var err error
				alloc, err = NewSimulatedMapped[MappedCommandSlot](tc.cap)
				if err != nil {
					t.Fatalf("NewSimulatedMapped(%d): %v", tc.cap, err)
				}
				defer alloc.Close()
			}
			ring, err := NewMappedCommandRing(alloc)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("NewMappedCommandRing(cap=%d) = %v, want error", tc.cap, ring)
				}
				return
			}
			if err != nil {
				t.Fatalf("NewMappedCommandRing(cap=%d): %v", tc.cap, err)
			}
			if ring.Allocation().Len() != tc.cap {
				t.Fatalf("ring.Allocation().Len() = %d, want %d", ring.Allocation().Len(), tc.cap)
			}
		})
	}
}

func TestMappedCommandRingEnqueueAndPoll(t *testing.T) {
	alloc, err := NewSimulatedMapped[MappedCommandSlot](4)
	if err != nil {
		t.Fatalf("NewSimulatedMapped(4): %v", err)
	}
	defer alloc.Close()

	ring, err := NewMappedCommandRing(alloc)
	if err != nil {
		t.Fatalf("NewMappedCommandRing: %v", err)
	}

	if _, ok := ring.PollSlot(0); ok {
		t.Fatal("PollSlot(0) on empty ring = true, want false")
	}
	if _, ok := ring.PollSlot(-1); ok {
		t.Fatal("PollSlot(-1) = true, want false")
	}
	if _, ok := ring.PollSlot(4); ok {
		t.Fatal("PollSlot(4) = true, want false")
	}

	prompt := "Q: What is zero-copy?\nA: "
	seq1, idx1 := ring.EnqueuePrompt(prompt)
	if seq1 != 1 || idx1 != 0 {
		t.Fatalf("EnqueuePrompt = (seq=%d, idx=%d), want (1, 0)", seq1, idx1)
	}
	slot0, ok := ring.PollSlot(idx1)
	if !ok {
		t.Fatal("PollSlot(0) after EnqueuePrompt = false, want true")
	}
	if slot0.Seq != 1 || slot0.Kind != CommandKindPrompt || int(slot0.Arg0) != len(prompt) {
		t.Fatalf("slot0 = %+v, want Seq=1 Kind=1 Arg0=%d", slot0, len(prompt))
	}
	if got := string(bytes.TrimRight(slot0.Payload[:], "\x00")); got != prompt {
		t.Fatalf("slot0.Payload = %q, want %q", got, prompt)
	}

	seq2, idx2 := ring.EnqueueKeyEvent(0x61, true)
	if seq2 != 2 || idx2 != 1 {
		t.Fatalf("EnqueueKeyEvent(pressed) = (seq=%d, idx=%d), want (2, 1)", seq2, idx2)
	}
	slot1, ok := ring.PollSlot(idx2)
	if !ok {
		t.Fatal("PollSlot(1) after EnqueueKeyEvent = false, want true")
	}
	if slot1.Seq != 2 || slot1.Kind != CommandKindKeyEvent || slot1.Arg0 != 0x61 || slot1.Arg1 != 1 {
		t.Fatalf("slot1 = %+v, want Seq=2 Kind=2 Arg0=0x61 Arg1=1", slot1)
	}

	// Verify truncation of long prompts > 48 bytes and ring wrap-around at capacity 4.
	longPrompt := strings.Repeat("Z", 80)
	_, _ = ring.EnqueueKeyEvent(0x61, false)
	_, _ = ring.EnqueuePrompt("fourth")
	seq5, idx5 := ring.EnqueuePrompt(longPrompt)
	if seq5 != 5 || idx5 != 0 {
		t.Fatalf("5th enqueue wrap-around = (seq=%d, idx=%d), want (5, 0)", seq5, idx5)
	}
	wrapped, ok := ring.PollSlot(0)
	if !ok || wrapped.Seq != 5 || wrapped.Arg0 != 48 || string(wrapped.Payload[:]) != strings.Repeat("Z", 48) {
		t.Fatalf("wrapped slot0 = (Seq=%d, Arg0=%d, Payload=%q), want Seq=5 Arg0=48",
			wrapped.Seq, wrapped.Arg0, string(wrapped.Payload[:]))
	}
}
