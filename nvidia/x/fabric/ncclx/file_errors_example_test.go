package ncclx_test

import (
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"io"
	"os"
	"path/filepath"
)

func ExampleFileDecoder_Next_truncated() {
	b, err := os.ReadFile("testdata/stats.jsonl")
	if err != nil {
		panic(err)
	}
	dir, err := os.MkdirTemp("", "inspector")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "capture.jsonl")
	if err = os.WriteFile(path, b, 0600); err != nil {
		panic(err)
	}
	d, err := ncclx.OpenFile(path, ncclx.Limits{}, nil)
	if err != nil {
		panic(err)
	}
	defer d.Close()
	if _, err = d.Next(); err != nil {
		panic(err)
	}
	// A rotation that truncates the file in place is not more data to wait for.
	if err = os.Truncate(path, 0); err != nil {
		panic(err)
	}
	_, err = d.Next()
	fmt.Println(errors.Is(err, ncclx.ErrFileTruncated), errors.Is(err, io.EOF))
	// Output: true false
}

func ExampleFileDecoder_Next_replaced() {
	b, err := os.ReadFile("testdata/stats.jsonl")
	if err != nil {
		panic(err)
	}
	dir, err := os.MkdirTemp("", "inspector")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "capture.jsonl")
	if err = os.WriteFile(path, b, 0600); err != nil {
		panic(err)
	}
	d, err := ncclx.OpenFile(path, ncclx.Limits{}, nil)
	if err != nil {
		panic(err)
	}
	defer d.Close()
	if _, err = d.Next(); err != nil {
		panic(err)
	}
	// A rotation that renames the file and creates a new one starts a new epoch.
	if err = os.Rename(path, path+".1"); err != nil {
		panic(err)
	}
	if err = os.WriteFile(path, b, 0600); err != nil {
		panic(err)
	}
	_, err = d.Next()
	fmt.Println(errors.Is(err, ncclx.ErrFileReplaced), errors.Is(err, io.EOF))
	// Output: true false
}
