package nccldev_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/nccl"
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
