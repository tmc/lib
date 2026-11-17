package ncclx_test

import (
	"bytes"
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"io"
	"os"
)

func ExampleRead() {
	f, err := os.Open("testdata/stats.jsonl")
	if err != nil {
		panic(err)
	}
	defer f.Close()
	r, err := ncclx.Read(f, ncclx.Limits{})
	if err != nil {
		panic(err)
	}
	fmt.Println(r[0].Header.Rank, r[0].Stats.CollectiveDropped)
	// Output: 2 512
}

func ExampleLimits() {
	l := ncclx.Limits{Records: 128}
	fmt.Println(l.Records)
	// Output: 128
}

func ExampleHeader() {
	h := ncclx.Header{ID: "comm", Rank: 1, Ranks: 2, Nodes: 1}
	fmt.Println(h.ID, h.Rank)
	// Output: comm 1
}

func ExampleMetadata() {
	m := ncclx.Metadata{Version: "v4.1", PID: 42}
	fmt.Println(m.Version, m.PID)
	// Output: v4.1 42
}

func ExampleCollective() {
	c := ncclx.Collective{Name: "AllReduce", Sequence: 3}
	fmt.Println(c.Name, c.Sequence)
	// Output: AllReduce 3
}

func ExamplePointToPoint() {
	p := ncclx.PointToPoint{Name: "Send", Sequence: 3, Peer: 1}
	fmt.Println(p.Name, p.Sequence, p.Peer)
	// Output: Send 3 1
}

func ExampleDumpStats() {
	s := ncclx.DumpStats{Collectives: 4, CollectiveDroppedTotal: 3, CollectiveDropped: 1}
	fmt.Println(s.Collectives, s.CollectiveDropped)
	// Output: 4 1
}

func ExampleRecord() {
	r := ncclx.Record{Collective: &ncclx.Collective{Sequence: 3}}
	fmt.Println(r.Stats == nil)
	// Output: true
}

func ExampleNewDecoder() {
	b, err := os.ReadFile("testdata/stats.jsonl")
	if err != nil {
		panic(err)
	}
	var input bytes.Buffer
	input.Write(b[:len(b)-1])
	d, err := ncclx.NewDecoder(&input, ncclx.Limits{})
	if err != nil {
		panic(err)
	}
	_, err = d.Next()
	fmt.Println(err == io.EOF, d.Offset())
	input.WriteByte('\n')
	r, err := d.Next()
	if err != nil {
		panic(err)
	}
	_, err = d.Next()
	fmt.Println(r.Stats.CollectiveDropped, err == io.EOF, d.Finish() == nil)
	// Output:
	// true 0
	// 512 true true
}

func ExampleOpenFile() {
	d, err := ncclx.OpenFile("testdata/stats.jsonl", ncclx.Limits{}, nil)
	if err != nil {
		panic(err)
	}
	_, err = d.Next()
	if err != nil {
		panic(err)
	}
	position, err := d.Position()
	if err != nil {
		panic(err)
	}
	encoded, err := position.MarshalText()
	if err != nil {
		panic(err)
	}
	if err = d.Close(); err != nil {
		panic(err)
	}
	// Persist encoded with the consumed records; a restarted consumer decodes it.
	var restored ncclx.FilePosition
	if err = restored.UnmarshalText(encoded); err != nil {
		panic(err)
	}
	d, err = ncclx.OpenFile("testdata/stats.jsonl", ncclx.Limits{}, &restored)
	if err != nil {
		panic(err)
	}
	_, err = d.Next()
	fmt.Println(position.Offset() > 0, err == io.EOF, d.Finish() == nil)
	if err = d.Close(); err != nil {
		panic(err)
	}
	// Output: true true true
}

func ExampleFilePosition_Offset() {
	var p ncclx.FilePosition
	fmt.Println(p.Offset())
	// Output: 0
}
