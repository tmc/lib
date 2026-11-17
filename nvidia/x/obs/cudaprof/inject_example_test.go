package cudaprof_test

import (
	"bytes"
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"os"
	"path/filepath"
)

func Example_inject() {
	var stream bytes.Buffer
	_ = cudaprof.WriteRecord(&stream, cudaprof.InjectRecord{Kind: cudaprof.KindCapability, Sequence: 1, Dropped: 2}, cudaprof.InjectLimits{})
	decoder := cudaprof.NewDecoder(&stream, cudaprof.InjectLimits{})
	record, _ := decoder.Next()
	fmt.Println(record.Sequence, decoder.Stats().Dropped)
	// Output: 1 2
}

func ExampleNewDecoder() {
	_, err := cudaprof.NewDecoder(bytes.NewReader(nil), cudaprof.InjectLimits{}).Next()
	fmt.Println(err)
	// Output: EOF
}

func ExampleWriteRecord() {
	var stream bytes.Buffer
	err := cudaprof.WriteRecord(&stream, cudaprof.InjectRecord{Sequence: 1}, cudaprof.InjectLimits{})
	fmt.Println(err, stream.Len())
	// Output: <nil> 80
}

func ExampleReadJournal() {
	dir, _ := os.MkdirTemp("", "cudainject-example-")
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "journal")
	_ = os.WriteFile(path, nil, 0600)
	recovery, err := cudaprof.ReadJournal(path, cudaprof.InjectLimits{})
	fmt.Println(recovery.Complete, len(recovery.Records), err)
	// Output: true 0 <nil>
}

func ExampleReadCapture() {
	_, err := cudaprof.ReadCapture(bytes.NewReader(nil), cudaprof.Limits{})
	fmt.Println(err != nil)
	// Output: true
}

func ExampleJoinCorrelations() {
	joins, err := cudaprof.JoinCorrelations([]cudaprof.InjectRecord{{Kind: cudaprof.KindAPI, Payload: []byte(`{"domain":"runtime","callback_id":0,"thread_id":5,"correlation":8}`)}})
	fmt.Println(joins.MissingActivity, err)
	// Output: [8] <nil>
}

func ExampleBuildAgent() {
	// A real build uses a deadline, absolute compiler/toolkit paths and a fresh
	// output directory. An unbounded context is refused before any file writes.
	_, err := cudaprof.BuildAgent(context.Background(), cudaprof.BuildOptions{})
	fmt.Println(err)
	// Output: cudainject: build context requires deadline
}
