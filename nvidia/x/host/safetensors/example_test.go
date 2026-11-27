package safetensors_test

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

func Example() {
	data, err := safetensors.EncodeFloat32(safetensors.BF16, []float32{1, 0.5, -3})
	if err != nil {
		log.Fatal(err)
	}
	var buf bytes.Buffer
	w := safetensors.Tensor{Name: "head.bias", Dtype: safetensors.BF16, Shape: []int{3}, Data: data}
	if err := safetensors.Write(&buf, []safetensors.Tensor{w}, map[string]string{"format": "pt"}); err != nil {
		log.Fatal(err)
	}

	f, err := safetensors.NewFile(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	if err != nil {
		log.Fatal(err)
	}
	t, err := f.Tensor("head.bias")
	if err != nil {
		log.Fatal(err)
	}
	vals, err := safetensors.DecodeFloat32(t.Dtype, t.Data)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(t.Name, t.Dtype, t.Shape, vals, f.Metadata["format"])
	// Output: head.bias BF16 [3] [1 0.5 -3] pt
}

func ExampleFloat32ToFloat16() {
	h := safetensors.Float32ToFloat16(0.1)
	fmt.Printf("%#04x %v\n", h, safetensors.Float16ToFloat32(h))
	// Output: 0x2e66 0.099975586
}

func ExampleFile_TensorReader() {
	data, err := safetensors.EncodeFloat32(safetensors.F32, []float32{1, 2, 3, 4})
	if err != nil {
		log.Fatal(err)
	}
	var buf bytes.Buffer
	w := safetensors.Tensor{Name: "w", Dtype: safetensors.F32, Shape: []int{4}, Data: data}
	if err := safetensors.Write(&buf, []safetensors.Tensor{w}, nil); err != nil {
		log.Fatal(err)
	}
	f, err := safetensors.NewFile(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	if err != nil {
		log.Fatal(err)
	}

	// Read the tensor 8 bytes, two elements, at a time.
	r, err := f.TensorReader("w")
	if err != nil {
		log.Fatal(err)
	}
	chunk := make([]byte, 8)
	for {
		n, err := io.ReadFull(r, chunk)
		if err == io.EOF {
			break
		}
		if err != nil {
			log.Fatal(err)
		}
		vals, err := safetensors.DecodeFloat32(safetensors.F32, chunk[:n])
		if err != nil {
			log.Fatal(err)
		}
		fmt.Println(vals)
	}
	// Output:
	// [1 2]
	// [3 4]
}

func ExampleMap() {
	dir, err := os.MkdirTemp("", "safetensors")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)
	name := filepath.Join(dir, "model.safetensors")
	w := safetensors.Tensor{Name: "w", Dtype: safetensors.U8, Shape: []int{4}, Data: []byte{1, 2, 3, 4}}
	if err := safetensors.WriteFile(name, []safetensors.Tensor{w}, nil); err != nil {
		log.Fatal(err)
	}

	m, err := safetensors.Map(name)
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()
	b, err := m.TensorBytes("w") // a subslice of the mapping, valid until Close
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(b)
	// Output: [1 2 3 4]
}

func ExampleWriteAligned() {
	dir, err := os.MkdirTemp("", "safetensors")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)

	// A 6-byte tensor ahead of a 512-byte one leaves the second misaligned.
	err = safetensors.WriteFile(filepath.Join(dir, "model.safetensors"), []safetensors.Tensor{
		{Name: "bias", Dtype: safetensors.BF16, Shape: []int{3}, Data: make([]byte, 6)},
		{Name: "weight", Dtype: safetensors.BF16, Shape: []int{256}, Data: make([]byte, 512)},
	}, nil)
	if err != nil {
		log.Fatal(err)
	}
	src, err := safetensors.OpenSharded(dir)
	if err != nil {
		log.Fatal(err)
	}
	defer src.Close()

	var buf bytes.Buffer
	if err := safetensors.WriteAligned(&buf, src, nil, 256); err != nil {
		log.Fatal(err)
	}
	m, err := safetensors.View(buf.Bytes())
	if err != nil {
		log.Fatal(err)
	}
	for _, t := range m.Tensors {
		fmt.Printf("%s offset%%256=%d\n", t.Name, (m.DataOffset()+t.Offset)%256)
	}
	// Output:
	// weight offset%256=0
	// bias offset%256=0
}

func ExampleEncodeHeader() {
	// A writer that streams tensor bytes encodes the header from sizes alone.
	infos := []safetensors.TensorInfo{
		{Name: "w", Dtype: safetensors.F16, Shape: []int{1024, 1024}, Offset: 0, Size: 2 << 20},
	}
	h, err := safetensors.EncodeHeader(infos, nil, 64)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(len(h), len(h)%64)
	// Output: 128 0
}

func ExampleOpenShardedIndex() {
	dir, err := os.MkdirTemp("", "safetensors-example-")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)
	err = safetensors.WriteFile(filepath.Join(dir, "weights.safetensors"), []safetensors.Tensor{
		{Name: "gain", Dtype: safetensors.F32, Shape: []int{2}, Data: make([]byte, 8)},
	}, nil)
	if err != nil {
		log.Fatal(err)
	}
	index := []byte(`{"weight_map":{"gain":"weights.safetensors"}}`)
	checkpoint, err := safetensors.OpenShardedIndex(dir, index)
	if err != nil {
		log.Fatal(err)
	}
	defer checkpoint.Close()
	info, _ := checkpoint.Info("gain")
	fmt.Println(info.Dtype, info.Shape)
	// Output: F32 [2]
}

func ExampleOpenVerifiedShardedIndex() {
	dir, err := os.MkdirTemp("", "safetensors-verified-")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)
	var shard bytes.Buffer
	err = safetensors.Write(&shard, []safetensors.Tensor{
		{Name: "gain", Dtype: safetensors.F32, Shape: []int{2}, Data: make([]byte, 8)},
	}, nil)
	if err != nil {
		log.Fatal(err)
	}
	digests := map[string][sha256.Size]byte{"weights.safetensors": sha256.Sum256(shard.Bytes())}
	if err := os.WriteFile(filepath.Join(dir, "weights.safetensors"), shard.Bytes(), 0o644); err != nil {
		log.Fatal(err)
	}
	index := []byte(`{"weight_map":{"gain":"weights.safetensors"}}`)
	checkpoint, err := safetensors.OpenVerifiedShardedIndex(dir, index, digests)
	if err != nil {
		log.Fatal(err)
	}
	defer checkpoint.Close()
	info, _ := checkpoint.Info("gain")
	fmt.Println(info.Dtype, info.Shape)
	// Output: F32 [2]
}
