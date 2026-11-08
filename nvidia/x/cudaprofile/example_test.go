package cudaprofile_test

import (
	"bytes"
	"encoding/binary"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaprofile"
)

func Example() {
	buf, err := cudaprofile.NewBuffer(cudaprofile.Config{Rings: 2, Capacity: 4})
	if err != nil {
		panic(err)
	}

	// Simulate one sealed span recorded on SM 0, block 0, warp 0, id 1.
	le := binary.LittleEndian
	le.PutUint64(buf[32:], 1) // ring 0 count = 1
	slot := buf[32+2*8:]
	le.PutUint64(slot[0:], 1_000_000)
	le.PutUint64(slot[8:], 1_002_500)
	le.PutUint32(slot[16:], 0)          // smid 0
	le.PutUint32(slot[20:], 0)          // block 0
	le.PutUint16(slot[24:], 1)          // id 1
	le.PutUint16(slot[26:], 0)          // warp 0
	le.PutUint32(slot[28:], 0x4c414553) // "SEAL"

	trace, err := cudaprofile.Decode(buf)
	if err != nil {
		panic(err)
	}
	var out bytes.Buffer
	if err := trace.WriteChromeTrace(&out, map[uint16]string{1: "train_p1"}); err != nil {
		panic(err)
	}
	fmt.Printf("events=%d dropped=%d first_dur=%v has_name=%v\n",
		len(trace.Events), trace.Dropped, trace.Events[0].Duration(),
		bytes.Contains(out.Bytes(), []byte(`"train_p1"`)))
	// Output:
	// events=1 dropped=0 first_dur=2.5µs has_name=true
}
