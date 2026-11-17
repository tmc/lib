package mmap

import (
	"bytes"
	"context"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	ckptbind "github.com/tmc/lib/nvidia/x/nn/ckpt"
)

// checkpoint writes a two-shard checkpoint and returns its directory.
func checkpoint(t *testing.T) (dir string, data map[string][]byte) {
	t.Helper()
	dir = t.TempDir()
	data = map[string][]byte{"a.weight": pattern(20, 6000), "b.weight": pattern(21, 4096), "skipped": pattern(22, 64)}
	shard := map[string]string{"a.weight": "one.safetensors", "b.weight": "two.safetensors", "skipped": "two.safetensors"}
	for _, file := range []string{"one.safetensors", "two.safetensors"} {
		var ts []safetensors.Tensor
		for _, name := range []string{"a.weight", "skipped", "b.weight"} {
			if shard[name] == file {
				ts = append(ts, safetensors.Tensor{Name: name, Dtype: safetensors.U8, Shape: []int{len(data[name])}, Data: data[name]})
			}
		}
		if err := safetensors.WriteFile(filepath.Join(dir, file), ts, nil); err != nil {
			t.Fatal(err)
		}
	}
	index, err := json.Marshal(map[string]any{"weight_map": shard})
	if err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(dir, safetensors.IndexFile), index)
	return dir, data
}

func TestRecord(t *testing.T) {
	dir, data := checkpoint(t)
	tensors, err := ckptbind.Manifest(dir)
	if err != nil {
		t.Fatal(err)
	}
	slots := []ckptbind.Slot{
		{Name: "a.weight", Dtypes: []safetensors.Dtype{safetensors.U8}, Shape: []int{6000}},
		{Name: "b.weight", Dtypes: []safetensors.Dtype{safetensors.U8}, Shape: []int{4096}},
	}
	bind, err := ckptbind.Bind(slots, []ckptbind.Ignore{{Pattern: "skipped", Reason: "not read"}}, tensors)
	if err != nil {
		t.Fatal(err)
	}
	ck, err := safetensors.OpenSharded(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer ck.Close()
	place := map[string]int64{"a.weight": 8192, "b.weight": 100}
	ranges, err := BoundRanges(dir, ck, bind, func(t ckptbind.Tensor) (int64, error) { return place[t.Name], nil })
	if err != nil {
		t.Fatal(err)
	}
	if len(ranges) != 2 || ranges[0].Name != "a.weight" || ranges[1].Name != "b.weight" || ranges[0].File != filepath.Join(dir, "one.safetensors") {
		t.Fatalf("ranges = %+v", ranges)
	}
	dev := newFake(16384)
	res, err := Load(context.Background(), dev, ranges, Options{Backend: Direct, Chunk: 4096})
	if err != nil {
		t.Fatal(err)
	}
	for name, off := range place {
		if !bytes.Equal(dev.mem[off:off+int64(len(data[name]))], data[name]) {
			t.Errorf("device does not hold tensor %s at %d", name, off)
		}
	}
	rec, err := NewRecord(bind, res)
	if err != nil {
		t.Fatal(err)
	}
	out, err := json.Marshal(rec)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"State":"ignored"`, `"name":"a.weight"`, `"verified":true`, `"sha256":"`, `"mode":"`} {
		if !strings.Contains(string(out), want) {
			t.Errorf("record JSON lacks %s:\n%s", want, out)
		}
	}

	edit := func(f func(r *Result)) *Result {
		c := *res
		c.Ranges = append([]RangeResult(nil), res.Ranges...)
		f(&c)
		return &c
	}
	refused := &ckptbind.Receipt{Entries: append([]ckptbind.Entry{{Tensor: ckptbind.Tensor{Name: "0.extra"}, State: ckptbind.Unbound}}, bind.Entries...)}
	for _, tt := range []struct {
		name string
		bind *ckptbind.Receipt
		load *Result
		want string
	}{
		{"no receipt", nil, res, "no bind receipt"},
		{"no result", bind, nil, "no load result"},
		{"refused receipt", refused, res, `receipt is not accepted: tensor "0.extra" is unbound`},
		{"bound tensor not loaded", bind, edit(func(r *Result) { r.Ranges = r.Ranges[:1] }), `bound tensor "b.weight" was not loaded`},
		{"loaded twice", bind, edit(func(r *Result) { r.Ranges = append(r.Ranges, r.Ranges[0]) }), `tensor "a.weight" was loaded twice`},
		{"not a bound tensor", bind, edit(func(r *Result) { r.Ranges[1].Name = "skipped" }), "range 1 (skipped) is not a bound tensor"},
		{"unnamed range", bind, edit(func(r *Result) { r.Ranges[1].Name = "" }), "range 1 is not a bound tensor"},
		{"part of a tensor", bind, edit(func(r *Result) { r.Ranges[0].Len-- }), `tensor "a.weight" is 6000 bytes in the receipt and 5999 were loaded`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			rec, err := NewRecord(tt.bind, tt.load)
			if err == nil || !strings.Contains(err.Error(), tt.want) || rec != nil {
				t.Errorf("NewRecord = %v, %v; want an error containing %q", rec, err, tt.want)
			}
		})
	}
	if _, err := BoundRanges(dir, ck, refused, nil); err == nil || !strings.Contains(err.Error(), "not accepted") {
		t.Errorf("BoundRanges with a refused receipt: %v", err)
	}
	wrong := &ckptbind.Receipt{Entries: append([]ckptbind.Entry(nil), bind.Entries...)}
	wrong.Entries[0].Size++
	if _, err := BoundRanges(dir, ck, wrong, func(ckptbind.Tensor) (int64, error) { return 0, nil }); err == nil || !strings.Contains(err.Error(), "is 6000 bytes in the checkpoint and 6001 in the receipt") {
		t.Errorf("BoundRanges with a receipt of another size: %v", err)
	}
}
