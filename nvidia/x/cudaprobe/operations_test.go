package cudaprobe

import (
	"encoding/binary"
	"fmt"
	"testing"
	"time"
)

func TestCopyDecode(t *testing.T) {
	for _, tt := range []struct {
		symbol, direction string
		async             bool
	}{
		{"cudaMemcpy", "runtime_kind", false}, {"cudaMemcpyAsync", "runtime_kind", true},
		{"cuMemcpyHtoD_v2", "host_to_device", false}, {"cuMemcpyDtoH_v2", "device_to_host", false}, {"cuMemcpyDtoD_v2", "device_to_device", false},
		{"cuMemcpyHtoDAsync_v2", "host_to_device", true}, {"cuMemcpyDtoHAsync_v2", "device_to_host", true}, {"cuMemcpyDtoDAsync_v2", "device_to_device", true},
	} {
		t.Run(tt.symbol, func(t *testing.T) {
			c := capture(tt.symbol, 1, 0xfedcba9876543210, 0x123456789abcdef0, 1<<54, 4, 9)
			e, err := Decode(c)
			if err != nil || !e.Decoded || e.Copy == nil {
				t.Fatalf("event=%+v err=%v", e, err)
			}
			want := Copy{Destination: 0xfedcba9876543210, Source: 0x123456789abcdef0, Bytes: 1 << 54, Direction: tt.direction, Async: tt.async}
			if tt.direction == "runtime_kind" {
				want.Kind = 4
				if tt.async {
					want.Stream = 9
				}
			} else if tt.async {
				want.Stream = 4
			}
			if *e.Copy != want {
				t.Fatalf("copy=%+v want=%+v", *e.Copy, want)
			}
			binary.LittleEndian.PutUint16(c.Data[2:], 1)
			e, err = Decode(c)
			if err != nil || !e.Decoded || e.ReturnKnown {
				t.Fatalf("entry=%+v err=%v", e, err)
			}
			r, err := e.Record(time.Unix(1, 0))
			if err != nil || r.Labels["duration_status"] != "unavailable" || r.Labels["probe.copy.source"] != "1311768467463790320" {
				t.Fatalf("record=%+v err=%v", r, err)
			}
		})
	}
}

func TestSynchronizationAndGraphDecode(t *testing.T) {
	for _, tt := range []struct {
		symbol, scope string
		stream        uint64
	}{
		{"cudaDeviceSynchronize", "device", 0}, {"cuCtxSynchronize", "context", 0}, {"cudaStreamSynchronize", "stream", 123}, {"cuStreamSynchronize", "stream", 123},
	} {
		t.Run(tt.symbol, func(t *testing.T) {
			c := capture(tt.symbol, 1, 123)
			binary.LittleEndian.PutUint32(c.Data[24:], 17)
			e, err := Decode(c)
			if err != nil || !e.Decoded || e.Sync == nil || *e.Sync != (Sync{Scope: tt.scope, Stream: tt.stream}) || e.Status != 17 {
				t.Fatalf("event=%+v err=%v", e, err)
			}
		})
	}
	for _, symbol := range []string{"cudaGraphLaunch", "cuGraphLaunch"} {
		e, err := Decode(capture(symbol, 1, 0xdeadbeef, 7))
		if err != nil || !e.Decoded || e.Graph == nil || *e.Graph != (Graph{Exec: 0xdeadbeef, Stream: 7}) || e.Launch != nil {
			t.Fatalf("event=%+v err=%v", e, err)
		}
	}
}

func TestUnsupportedSignatures(t *testing.T) {
	for _, symbol := range []string{"cuMemcpyHtoD", "cuMemcpy2D_v2", "cudaMemcpy2DAsync", "cuMemcpyPeerAsync", "cudaLaunchKernelExC", "cuLaunchKernel_ptsz", "cudaMemcpyAsync_ptsz", "cuGraphLaunch_ptsz"} {
		e, err := Decode(capture(symbol, 1, 1, 2, 3))
		if err != nil || e.Decoded || e.Reason != "unsupported CUDA symbol" {
			t.Fatalf("%s event=%+v err=%v", symbol, e, err)
		}
	}
}

func ExampleCopy() {
	e := Event{Decoded: true, Copy: &Copy{Bytes: 4096, Direction: "host_to_device", Async: true}}
	fmt.Println(e.Copy.Bytes, e.Copy.Direction, e.Copy.Async)
	// Output: 4096 host_to_device true
}

func ExampleSync() {
	e := Event{Decoded: true, Sync: &Sync{Scope: "stream", Stream: 7}}
	fmt.Println(e.Sync.Scope, e.Sync.Stream)
	// Output: stream 7
}

func ExampleGraph() {
	e := Event{Decoded: true, Graph: &Graph{Exec: 9, Stream: 7}}
	fmt.Println(e.Graph.Exec, e.Graph.Stream)
	// Output: 9 7
}
