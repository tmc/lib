package weighttransfer

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

func fixture(t testing.TB) (string, []byte, map[string][sha256.Size]byte, map[string]Tensor) {
	t.Helper()
	dir := t.TempDir()
	const count = 65538
	bf, half := make([]byte, 2*count), make([]byte, 2*count)
	for i := range count {
		binary.LittleEndian.PutUint16(bf[i*2:], [...]uint16{0x3f80, 0x8000, 0x7f80}[i%3])
		binary.LittleEndian.PutUint16(half[i*2:], [...]uint16{0x3c00, 0x8000, 0x7c00}[i%3])
	}
	group := [][]safetensors.Tensor{{
		{Name: "bf", Dtype: safetensors.BF16, Shape: []int{2, count / 2}, Data: bf},
		{Name: "b", Dtype: safetensors.F32, Shape: []int{1, 2}, Data: []byte{2, 3, 4, 5, 6, 7, 8, 9}},
	}, {
		{Name: "half", Dtype: safetensors.F16, Shape: []int{count}, Data: half},
		{Name: "a", Dtype: safetensors.F32, Shape: []int{1, 2}, Data: []byte{10, 11, 12, 13, 14, 15, 16, 17}},
	}}
	weightMap := make(map[string]string)
	digests := make(map[string][sha256.Size]byte)
	tensors := make(map[string]Tensor)
	for i, ts := range group {
		shard := fmt.Sprintf("shard-%d.safetensors", i)
		path := filepath.Join(dir, shard)
		if err := safetensors.WriteFile(path, ts, nil); err != nil {
			t.Fatal(err)
		}
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		digests[shard] = sha256.Sum256(b)
		f, err := safetensors.NewFile(bytes.NewReader(b), int64(len(b)))
		if err != nil {
			t.Fatal(err)
		}
		for _, item := range ts {
			info, ok := f.Info(item.Name)
			if !ok {
				t.Fatalf("missing fixture tensor %s", item.Name)
			}
			weightMap[item.Name] = shard
			tensors[item.Name] = Tensor{item.Name, shard, info.Dtype, info.Shape, info.Offset, info.Size}
		}
	}
	index, err := json.Marshal(map[string]any{"weight_map": weightMap})
	if err != nil {
		t.Fatal(err)
	}
	return dir, index, digests, tensors
}

func TestTransfer(t *testing.T) {
	dir, index, shards, x := fixture(t)
	c, err := Open(dir, index, sha256.Sum256(index), shards)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	for _, tt := range []struct {
		name  string
		w     Weight
		bytes int
		want  []byte
	}{
		{"raw bf16 stack", Weight{"bf16", safetensors.BF16, []int{2, 32769}, []Tensor{x["bf"]}},
			2 * 65538, []byte{0x80, 0x3f, 0, 0x80, 0x80, 0x7f}},
		{"ordered f32 slices", Weight{"f32", safetensors.F32, []int{2, 1, 2}, []Tensor{x["a"], x["b"]}},
			16, []byte{10, 11, 12, 13, 14, 15, 16, 17, 2, 3, 4, 5, 6, 7, 8, 9}},
		{"widen bf16", Weight{"widen_bf16", safetensors.F32, []int{2, 32769}, []Tensor{x["bf"]}},
			4 * 65538, []byte{0, 0, 0x80, 0x3f, 0, 0, 0, 0x80, 0, 0, 0x80, 0x7f}},
		{"widen f16", Weight{"widen_f16", safetensors.F32, []int{65538}, []Tensor{x["half"]}},
			4 * 65538, []byte{0, 0, 0x80, 0x3f, 0, 0, 0, 0x80, 0, 0, 0x80, 0x7f}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var out bytes.Buffer
			n, err := c.Transfer(t.Context(), &out, tt.w)
			if err != nil || n != int64(tt.bytes) || out.Len() != tt.bytes {
				t.Fatalf("transfer %d bytes, %v", n, err)
			}
			for b := out.Bytes(); len(b) > 0; b = b[len(tt.want):] {
				if !bytes.Equal(b[:len(tt.want)], tt.want) {
					t.Fatalf("transferred bytes %x, want %x", b[:len(tt.want)], tt.want)
				}
			}
		})
	}
}

func TestTransferRejectsBeforeWriting(t *testing.T) {
	dir, index, shards, x := fixture(t)
	pin := sha256.Sum256(index)
	wrongPin := pin
	wrongPin[0] ^= 1
	if c, err := Open(dir, index, wrongPin, shards); err == nil {
		c.Close()
		t.Fatal("accepted modified index digest")
	}
	badShards := map[string][sha256.Size]byte{}
	for name, digest := range shards {
		digest[0] ^= 1
		badShards[name] = digest
	}
	if c, err := Open(dir, index, pin, badShards); err == nil {
		c.Close()
		t.Fatal("accepted incorrect shard digests")
	}
	c, err := Open(dir, index, pin, shards)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	b := x["b"]
	b.Offset++
	for _, w := range []Weight{
		{"f32", safetensors.F32, []int{2, 1, 2}, []Tensor{x["a"], b}},
		{"f32", safetensors.F32, []int{2, 1, 2}, []Tensor{x["a"], x["a"]}},
		{"f32", safetensors.F32, []int{3, 1, 2}, []Tensor{x["a"], x["b"]}},
		{"f32", safetensors.BF16, []int{1, 2}, []Tensor{x["a"]}},
		{"f32", safetensors.F32, []int{1, 2}, []Tensor{x["half"]}},
	} {
		var out bytes.Buffer
		if n, err := c.Transfer(t.Context(), &out, w); n != 0 || err == nil || out.Len() != 0 {
			t.Fatalf("invalid binding %+v wrote %d bytes, %v", w, n, err)
		}
	}
}

type testWriter func([]byte) (int, error)

func (w testWriter) Write(p []byte) (int, error) { return w(p) }

func TestTransferBoundedAndCancelable(t *testing.T) {
	dir, index, shards, x := fixture(t)
	c, err := Open(dir, index, sha256.Sum256(index), shards)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	w := Weight{"widen_bf16", safetensors.F32, []int{2, 32769}, []Tensor{x["bf"]}}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	writes := 0
	n, err := c.Transfer(ctx, testWriter(func(p []byte) (int, error) {
		writes++
		if len(p) != 128<<10 {
			t.Fatalf("unexpected chunk of %d bytes", len(p))
		}
		cancel()
		return len(p), nil
	}), w)
	if n != 128<<10 || !errors.Is(err, context.Canceled) || writes != 1 {
		t.Fatalf("canceled transfer: %d bytes, %d writes, %v", n, writes, err)
	}
	n, err = c.Transfer(t.Context(), testWriter(func([]byte) (int, error) { return 4, nil }), w)
	if n != 4 || !errors.Is(err, io.ErrShortWrite) {
		t.Fatalf("short transfer: %d bytes, %v", n, err)
	}
}

func TestValidateWeight(t *testing.T) {
	dir, index, shards, tensors := fixture(t)
	c, err := Open(dir, index, sha256.Sum256(index), shards)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	w := Weight{"widen_bf16", safetensors.F32, []int{2, 32769}, []Tensor{tensors["bf"]}}
	if n, err := c.ValidateWeight(w); err != nil || n != 4*65538 {
		t.Fatalf("decoded weight size %d, error %v", n, err)
	}
	w.Tensors[0].Offset++
	if _, err := c.ValidateWeight(w); err == nil {
		t.Fatal("accepted offset drift")
	}
}

func ExampleCheckpoint_ValidateWeight() {
	var verified *Checkpoint
	// An unopened checkpoint cannot validate a weight description.
	_, err := verified.ValidateWeight(Weight{})
	fmt.Println(err)
	// Output: weighttransfer: missing checkpoint
}
