package cudammap_test

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudammap"
)

func ExampleMapReadOnly() {
	dir, err := os.MkdirTemp("", "cudammap-example-*")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)

	header := `{"embed.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}`
	raw := make([]byte, 8+len(header)+16)
	binary.LittleEndian.PutUint64(raw[:8], uint64(len(header)))
	copy(raw[8:], header)
	vals := []float32{1.5, -0.5, 2.25, 4.0}
	for i, v := range vals {
		binary.LittleEndian.PutUint32(raw[8+len(header)+i*4:], math.Float32bits(v))
	}

	path := filepath.Join(dir, "tiny.safetensors")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		panic(err)
	}

	mf, err := cudammap.MapReadOnly(path)
	if err != nil {
		panic(err)
	}
	defer mf.Close()

	buf, span, err := mf.TensorBytes("embed.weight")
	if err != nil {
		panic(err)
	}
	first := math.Float32frombits(binary.LittleEndian.Uint32(buf[:4]))
	_, devErr := mf.DevicePtr("embed.weight")

	fmt.Printf("format=%s dtype=%s shape=%v bytes=%d first=%.2f hw_pending=%t\n",
		mf.Layout().Format,
		span.DType,
		span.Shape,
		span.ByteLen,
		first,
		errors.Is(devErr, cudaerrors.ErrHardwarePending),
	)
	// Output:
	// format=safetensors dtype=F32 shape=[2 2] bytes=16 first=1.50 hw_pending=true
}

func ExampleMappedFile_Register() {
	dir, err := os.MkdirTemp("", "cudammap-register-*")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)

	header := `{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}`
	raw := make([]byte, 8+len(header)+4)
	binary.LittleEndian.PutUint64(raw[:8], uint64(len(header)))
	copy(raw[8:], header)
	path := filepath.Join(dir, "w.safetensors")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		panic(err)
	}

	mf, err := cudammap.MapReadOnly(path)
	if err != nil {
		panic(err)
	}
	defer mf.Close()

	// A serving process passes its *cuda.Device; Register refuses a device
	// without coherent unified memory instead of falling back to a copy.
	_, err = mf.DeviceSlice("w")
	fmt.Println(errors.Is(err, cudaerrors.ErrHardwarePending))
	fmt.Println(mf.Register(nil))
	// Output:
	// true
	// cudammap: register with nil device
}
