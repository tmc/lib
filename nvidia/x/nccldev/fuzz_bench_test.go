package nccldev

import (
	"bytes"
	"encoding/binary"
	"math"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
)

func FuzzDecodeGinDescriptor(f *testing.F) {
	validDesc := GinDescriptor{
		WindowIndex:  1,
		Context:      2,
		Signal0:      4,
		SignalCount:  8,
		Counter0:     12,
		CounterCount: 4,
		GinBarrier:   nccl.GinBarrierHandle{Signal0: 16},
	}
	validBytes, err := validDesc.Bytes()
	if err != nil {
		f.Fatal(err)
	}
	f.Add(validBytes)
	f.Add([]byte{})
	f.Add(validBytes[:GinDescriptorSize-1])

	badMagic := slices.Clone(validBytes)
	binary.LittleEndian.PutUint32(badMagic[0:4], 0xdeadbeef)
	f.Add(badMagic)

	highFields := slices.Clone(validBytes)
	binary.LittleEndian.PutUint32(highFields[4:8], math.MaxUint32)
	binary.LittleEndian.PutUint32(highFields[16:20], math.MaxUint32)
	f.Add(highFields)

	f.Fuzz(func(t *testing.T, data []byte) {
		desc, err := DecodeGinDescriptor(data)
		if err != nil {
			return
		}
		rt, err := desc.Bytes()
		if err != nil {
			t.Fatalf("DecodeGinDescriptor succeeded (%+v) but Bytes() failed: %v", desc, err)
		}
		if !bytes.Equal(rt, data) {
			t.Fatalf("round-trip mismatch:\n got %x\nwant %x", rt, data)
		}
		reqs := Requirements{
			GinSignals:  desc.SignalCount,
			GinCounters: desc.CounterCount,
		}
		_ = reqs.validate()
	})
}

func FuzzWindowTablePutSignal(f *testing.F) {
	f.Add(0, 0, uint64(0), uint64(0x1000), uint64(64), 0, uint64(1))
	f.Add(-1, 0, uint64(0), uint64(0x1000), uint64(1), 0, uint64(1))
	f.Add(0, -1, uint64(0), uint64(0x1000), uint64(1), 0, uint64(1))
	f.Add(0, 0, uint64(math.MaxUint64), uint64(math.MaxUint64), uint64(math.MaxUint64), 0, uint64(math.MaxUint64))
	f.Add(0, 1, uint64(4096), uint64(0), uint64(math.MaxUint64/4), -1, uint64(0))

	tab := &WindowTable{
		Props: nccl.CommProperties{NRanks: 4},
		Lsa:   nccl.Team{NRanks: 2},
		Windows: []Window{
			{Base: 0x1000, Size: 4096},
			{Base: 0x2000, Size: 8192},
		},
	}

	f.Fuzz(func(t *testing.T, slot int, peer int, dstOff, srcOff, count uint64, signalIndex int, signalVal uint64) {
		_ = tab.PutSignal(
			slot,
			driver.DevicePtr(srcOff),
			uint(count),
			nccl.Uint64,
			int32(peer),
			uint(dstOff),
			int32(signalIndex),
			0,
			0,
		)
		_ = tab.WaitSignal([]nccl.WaitSignalDesc{
			{
				OpCnt:  int32(signalVal),
				Peer:   int32(peer),
				SigIdx: int32(signalIndex),
				Ctx:    0,
			},
		}, 0)
	})
}

func BenchmarkGinDescriptorRoundTrip(b *testing.B) {
	desc := GinDescriptor{
		WindowIndex:  1,
		Context:      2,
		Signal0:      4,
		SignalCount:  8,
		Counter0:     12,
		CounterCount: 4,
		GinBarrier:   nccl.GinBarrierHandle{Signal0: 16},
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		raw, err := desc.Bytes()
		if err != nil {
			b.Fatal(err)
		}
		if _, err := DecodeGinDescriptor(raw); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkWindowTablePutSignal(b *testing.B) {
	tab := &WindowTable{
		Props: nccl.CommProperties{NRanks: 4},
		Lsa:   nccl.Team{NRanks: 2},
		Windows: []Window{
			{Base: 0x1000, Size: 4096},
		},
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = tab.PutSignal(0, 0x1000, 64, nccl.Uint64, 1, 128, 0, 0, 0)
	}
}
