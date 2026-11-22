package racedet_test

import (
	"context"
	"fmt"
	"os"
	"strings"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
	"github.com/tmc/lib/nvidia/x/obs/racedet"
)

func ExampleRace_String() {
	r := racedet.Race{
		Conflict: racedet.WAW,
		Space:    "shared",
		Offset:   12,
		Size:     4,
		Thread:   32,
		Peer:     0,
		SiteA:    racedet.Site{PTXLine: 30},
		SiteB:    racedet.Site{PTXLine: 31},
		Engine:   racedet.EngineDevice,
	}
	fmt.Print(r)
	// Output:
	// ==================
	// WARNING: DATA RACE (write-after-write, shared memory)
	// Write at offset 12 (4 bytes) by thread 32 of CTA 0:
	//   PTX line 31
	// Previous write by thread 0 of CTA 0:
	//   PTX line 30
	// Engine: device
	// ==================
}

func ExampleDecode() {
	tr := &racedet.Trace{
		Grid:  racedet.Dim3{X: 1, Y: 1, Z: 1},
		Block: racedet.Dim3{X: 64, Y: 1, Z: 1},
		Events: []racedet.Event{
			{Kind: racedet.Store, Thread: 0, Offset: 12, Size: 4, PTXLine: 30},
			{Kind: racedet.Bar, Thread: 0, PTXLine: 31},
		},
	}
	b, err := tr.Encode()
	if err != nil {
		panic(err)
	}
	got, err := racedet.Decode(b)
	if err != nil {
		panic(err)
	}
	fmt.Println(len(b), "bytes")
	for _, e := range got.Events {
		fmt.Printf("%s thread %d offset %d size %d line %d\n", e.Kind, e.Thread, e.Offset, e.Size, e.PTXLine)
	}

	tr.Dropped = 1
	b, _ = tr.Encode()
	_, err = racedet.Decode(b)
	fmt.Println(err)
	// Output:
	// 96 bytes
	// store thread 0 offset 12 size 4 line 30
	// bar thread 0 offset 0 size 0 line 31
	// decode trace: trace dropped events: 1
}

func ExampleInstrument() {
	const src = `.version 9.0
.target sm_121a
.address_size 64

.visible .entry k()
{
	.reg .b32 %r<3>;
	.shared .align 4 .b8 s[256];
	mov.u32 %r1, %tid.x;
	st.shared.u32 [s+12], %r1;
	bar.sync 0;
	ld.shared.u32 %r2, [s+12];
	ret;
}
`
	m, err := ptxast.ParseString(src)
	if err != nil {
		panic(err)
	}
	p := &racedet.Instrument{Runtime: racedet.RuntimeOff}
	if _, err := ptxpass.Run(m, p); err != nil {
		panic(err)
	}
	fmt.Println(p.Accesses, "accesses,", p.Barriers, "barriers")
	for _, s := range m.Func("k").Body.Stmts {
		if b, ok := s.(*ptxast.Block); ok {
			last := b.Stmts[len(b.Stmts)-1].(*ptxast.Instr)
			fmt.Println(strings.Join(strings.Fields(last.String()), " "))
		}
	}
	// Output:
	// 2 accesses, 1 barriers
	// call __racedet_access, (racedet_p0, racedet_p1, racedet_p2, racedet_p3);
	// call __racedet_bar, (racedet_p0, racedet_p1);
	// call __racedet_access, (racedet_p0, racedet_p1, racedet_p2, racedet_p3);
}

// ExampleRun traces one launch of a kernel on the current CUDA context and
// prints its races. It needs a GPU, so it has no checked output.
func ExampleRun() {
	src, err := os.ReadFile("testdata/litmus.sm_121a.ptx")
	if err != nil {
		panic(err)
	}
	var out driver.DevicePtr // a 256-byte device buffer, allocated by the caller
	res, err := racedet.Run(context.Background(), string(src), racedet.Launch{
		Kernel: "waw",
		Grid:   racedet.Dim3{X: 1, Y: 1, Z: 1},
		Block:  racedet.Dim3{X: 64, Y: 1, Z: 1},
		Args:   []unsafe.Pointer{unsafe.Pointer(&out)},
	})
	if err != nil {
		panic(err)
	}
	for _, r := range res.Races {
		fmt.Print(r)
	}
}
