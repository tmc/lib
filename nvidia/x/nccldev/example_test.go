package nccldev_test

import (
	"encoding/binary"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/cudagreen"
	"github.com/tmc/lib/nvidia/x/nccldev"
)

func ExampleGinCapabilityFromProperties() {
	props := nccl.NewCommProperties()
	props.GinType = nccl.GinTypeProxy
	props.GinConnectionType = nccl.GinConnectionFull
	props.HostRmaSupport = true
	props.GinSupport[nccl.GinTypeProxy] = true

	cap := nccldev.GinCapabilityFromProperties(props)
	fmt.Printf("supported=%t type=%s conn=%s hostRMA=%t\n",
		cap.Supported(), cap.GinType, cap.ConnectionType, cap.HostRMASupport)
	// Output:
	// supported=true type=GinTypeProxy conn=GinConnectionFull hostRMA=true
}

func ExampleGinDescriptor() {
	desc := nccldev.GinDescriptor{
		WindowIndex:  0,
		Context:      1,
		Signal0:      2,
		SignalCount:  4,
		Counter0:     0,
		CounterCount: 2,
		GinBarrier:   nccl.GinBarrierHandle{Signal0: 6},
	}
	b, err := desc.Bytes()
	if err != nil {
		panic(err)
	}
	got, err := nccldev.DecodeGinDescriptor(b)
	if err != nil {
		panic(err)
	}
	fmt.Printf("size=%d win=%d ctx=%d sig0=%d sigCount=%d barSig0=%d\n",
		len(b), got.WindowIndex, got.Context, got.Signal0, got.SignalCount, got.GinBarrier.Signal0)
	// Output:
	// size=32 win=0 ctx=1 sig0=2 sigCount=4 barSig0=6
}

// GB10 makes four coscheduled groups of 8 SMs, so a 40 + 8 split needs
// IgnoreCoscheduling.
func ExamplePlanGreenComm() {
	for _, g := range []cudagreen.Granularity{
		{Min: 8, Alignment: 8, Groups: 4},
		{Min: 8, Alignment: 8, Groups: 6, IgnoreCoscheduling: true},
	} {
		p, err := nccldev.PlanGreenComm("sm_121a", 48, 8, g)
		if err != nil {
			fmt.Println(err)
			continue
		}
		fmt.Printf("ignore coscheduling %t: kernel %d SMs, collectives %d SMs\n",
			g.IgnoreCoscheduling, p.Partitions[0].SMs, p.Partitions[1].SMs)
	}
	// Output:
	// ignore coscheduling false: kernel 24 SMs, collectives 8 SMs
	// ignore coscheduling true: kernel 40 SMs, collectives 8 SMs
}

// A descriptor holds, per window, the handle, base, size and multicast
// address, then the LSA and peer addresses.
func ExampleWindowTable_Descriptor() {
	t := &nccldev.WindowTable{
		Props: nccl.CommProperties{Rank: 0, NRanks: 1},
		Lsa:   nccl.Team{NRanks: 1, Rank: 0, Stride: 1},
		Windows: []nccldev.Window{{
			Handle: 0x21c000d058, Base: 0x32e000000, Size: 1 << 20,
			Lsa: []driver.DevicePtr{0x2240200000}, Peers: []driver.DevicePtr{0x2240200000},
		}},
	}
	d := t.Descriptor()
	fmt.Printf("%d bytes, magic %#x, lsa[0] %#x\n", len(d), binary.LittleEndian.Uint32(d), binary.LittleEndian.Uint64(d[32+4*8:]))
	// Output: 80 bytes, magic 0x5744434e, lsa[0] 0x2240200000
}
