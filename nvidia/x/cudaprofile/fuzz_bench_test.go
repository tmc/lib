package cudaprofile

import (
	"encoding/binary"
	"slices"
	"testing"
)

func FuzzDecode(f *testing.F) {
	cfg := Config{Rings: 2, Capacity: 4}
	emptyBuf, err := NewBuffer(cfg)
	if err != nil {
		f.Fatal(err)
	}
	f.Add(emptyBuf)
	f.Add([]byte{})

	validBuf := slices.Clone(emptyBuf)
	record(validBuf, Event{Start: 1000, End: 1500, SM: 0, Block: 0, Warp: 0, ID: 1})
	record(validBuf, Event{Start: 1500, End: 2100, SM: 1, Block: 1, Warp: 1, ID: 2})
	f.Add(validBuf)

	// Corrupted header seeds: bad magic, bad version, non-zero reserved header, short buffer.
	badMagic := slices.Clone(validBuf)
	badMagic[0] ^= 0xff
	f.Add(badMagic)

	badVersion := slices.Clone(validBuf)
	binary.LittleEndian.PutUint32(badVersion[4:], 99)
	f.Add(badVersion)

	badReserved := slices.Clone(validBuf)
	badReserved[24] = 1
	f.Add(badReserved)

	f.Add(validBuf[:headerSize-1])

	f.Fuzz(func(t *testing.T, data []byte) {
		tr, err := Decode(data)
		if err == nil {
			if tr == nil {
				t.Fatal("Decode returned nil trace with nil error")
			}
			if len(tr.Events) == 0 {
				t.Fatal("Decode returned 0 events with nil error")
			}
		}
	})
}

func FuzzLiveStreamPoll(f *testing.F) {
	cfg := Config{Rings: 2, Capacity: 4}
	emptyBuf, err := NewBuffer(cfg)
	if err != nil {
		f.Fatal(err)
	}
	f.Add(emptyBuf)
	f.Add([]byte{})

	validBuf := slices.Clone(emptyBuf)
	record(validBuf, Event{Start: 100, End: 250, SM: 0, Block: 0, Warp: 0, ID: 1})
	record(validBuf, Event{Start: 300, End: 450, SM: 1, Block: 0, Warp: 1, ID: 2})
	f.Add(validBuf)

	// Unsealed slot seed (in-flight GPU write).
	unsealedBuf := slices.Clone(validBuf)
	eventsOff := headerSize + counterSize*cfg.Rings
	binary.LittleEndian.PutUint32(unsealedBuf[eventsOff+28:], 0)
	f.Add(unsealedBuf)

	f.Fuzz(func(t *testing.T, data []byte) {
		consumer, err := NewLiveStreamConsumer(cfg)
		if err != nil {
			t.Fatal(err)
		}
		_, _, _ = consumer.Poll(data)

		consumer2, err := NewLiveStreamConsumer(cfg)
		if err != nil {
			t.Fatal(err)
		}
		bufCopy := slices.Clone(data)
		_, _ = consumer2.DrainAndResetRing(bufCopy)
	})
}

func BenchmarkDecode(b *testing.B) {
	cfg := Config{Rings: 8, Capacity: 64}
	buf, err := NewBuffer(cfg)
	if err != nil {
		b.Fatal(err)
	}
	for r := 0; r < cfg.Rings; r++ {
		for i := 0; i < cfg.Capacity; i++ {
			start := uint64(1000 + i*100)
			record(buf, Event{
				Start: start,
				End:   start + 80,
				SM:    uint32(r),
				Block: uint32(r),
				Warp:  uint16(i % 4),
				ID:    uint16((i % 4) + 1),
			})
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := Decode(buf); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkLiveStreamPoll(b *testing.B) {
	cfg := Config{Rings: 8, Capacity: 64}
	buf, err := NewBuffer(cfg)
	if err != nil {
		b.Fatal(err)
	}
	for r := 0; r < cfg.Rings; r++ {
		for i := 0; i < cfg.Capacity; i++ {
			start := uint64(1000 + i*100)
			record(buf, Event{
				Start: start,
				End:   start + 80,
				SM:    uint32(r),
				Block: uint32(r),
				Warp:  uint16(i % 4),
				ID:    uint16((i % 4) + 1),
			})
		}
	}
	consumer, err := NewLiveStreamConsumer(cfg)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		clear(consumer.cursors)
		ev, _, err := consumer.Poll(buf)
		if err != nil || len(ev) == 0 {
			b.Fatalf("Poll: len=%d err=%v", len(ev), err)
		}
	}
}
