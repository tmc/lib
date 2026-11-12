package cudabulkload_test

import (
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/cudabulkload"
)

// hostDevice is a Device in host memory, standing in for a
// [cudabulkload.Memory] so that the example runs without a GPU.
type hostDevice []byte

type hostBuffer []byte

func (b hostBuffer) Bytes() []byte { return b }
func (b hostBuffer) Free() error   { return nil }

type done struct{}

func (done) Wait() error { return nil }

func (d hostDevice) Size() int64 { return int64(len(d)) }

func (d hostDevice) AllocBuffer(n int) (cudabulkload.Buffer, error) {
	return hostBuffer(make([]byte, n)), nil
}

func (d hostDevice) Write(b cudabulkload.Buffer, n int, off int64) (cudabulkload.Pending, error) {
	copy(d[off:], b.Bytes()[:n])
	return done{}, nil
}

func (d hostDevice) ReadAt(p []byte, off int64) (int, error) { return copy(p, d[off:]), nil }

func Example() {
	dir, err := os.MkdirTemp("", "cudabulkload")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)
	file := filepath.Join(dir, "weights.bin")
	if err := os.WriteFile(file, []byte("....hello, device...."), 0o644); err != nil {
		log.Fatal(err)
	}

	dev := make(hostDevice, 32)
	ranges := []cudabulkload.Range{
		{Name: "greeting", File: file, Offset: 4, Len: 5, Dst: 16},
		{Name: "noun", File: file, Offset: 11, Len: 6, Dst: 0},
	}
	res, err := cudabulkload.Load(context.Background(), dev, ranges, cudabulkload.Options{})
	if err != nil {
		log.Fatal(err)
	}
	_, rated := res.Rate()
	fmt.Printf("%q %q\n", dev[0:6], dev[16:21])
	fmt.Println(res.Backend, res.Mode, res.Bytes, res.Verify, res.Verified, res.VerifiedBytes, rated)
	fmt.Println(res.Ranges[0].Name, res.Ranges[0].SHA256[:16])

	res, err = cudabulkload.Load(context.Background(), dev, ranges, cudabulkload.Options{Verify: cudabulkload.VerifyNone})
	if err != nil {
		log.Fatal(err)
	}
	_, rated = res.Rate()
	fmt.Println(res.Verify, res.Verified, rated)
	// Output:
	// "device" "hello"
	// buffered buffered 11 all true 11 true
	// greeting 2cf24dba5fb0a30e
	// none false false
}
