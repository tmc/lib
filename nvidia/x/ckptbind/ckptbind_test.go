package ckptbind

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/modelfacts"
	"github.com/tmc/lib/nvidia/x/safetensors"
)

var (
	bf16 = []safetensors.Dtype{safetensors.BF16}
	half = []safetensors.Dtype{safetensors.F16, safetensors.BF16, safetensors.F32}
)

// states maps each entry's name to its state.
func states(r *Receipt) map[string]State {
	out := make(map[string]State)
	for _, e := range r.Entries {
		out[e.Name] = e.State
	}
	return out
}

func TestBind(t *testing.T) {
	slots := []Slot{
		{Name: "a.weight", Dtypes: bf16, Shape: []int{4, 2}},
		{Name: "b.weight", Dtypes: half, Shape: []int{2}},
		{Name: "c.scale", Dtypes: []safetensors.Dtype{safetensors.F32}},
	}
	ignore := []Ignore{{Pattern: "*.inv_freq", Reason: "computed"}, {Pattern: "vision.*", Reason: "no vision tower"}}
	ok := []Tensor{
		{Name: "a.weight", Dtype: safetensors.BF16, Shape: []int{4, 2}, Size: 16, Shard: "s1"},
		{Name: "b.weight", Dtype: safetensors.F32, Shape: []int{2}, Size: 8, Shard: "s2"},
		{Name: "c.scale", Dtype: safetensors.F32, Shape: []int{}, Size: 4, Shard: "s1"},
		{Name: "l.0.rope.inv_freq", Dtype: safetensors.F32, Shape: []int{1}},
		{Name: "vision.patch.weight", Dtype: safetensors.U8, Shape: []int{3}},
	}
	with := func(f func([]Tensor) []Tensor) []Tensor { return f(slices.Clone(ok)) }
	tests := []struct {
		name    string
		tensors []Tensor
		want    map[string]State
		problem string // "" means accepted
	}{
		{"accepted", ok, map[string]State{"a.weight": Bound, "b.weight": Bound, "c.scale": Bound, "l.0.rope.inv_freq": Ignored, "vision.patch.weight": Ignored}, ""},
		{"missing", with(func(ts []Tensor) []Tensor { return ts[1:] }), map[string]State{"a.weight": Missing}, "missing a.weight"},
		{"shape", with(func(ts []Tensor) []Tensor {
			ts[0].Shape = []int{2, 4}
			return ts
		}), map[string]State{"a.weight": Mismatched}, "a.weight is BF16 [2 4], want BF16 [4 2]"},
		{"dtype", with(func(ts []Tensor) []Tensor {
			ts[1].Dtype = safetensors.F8E4M3
			return ts
		}), map[string]State{"b.weight": Mismatched}, "b.weight is F8_E4M3 [2], want F16|BF16|F32 [2]"},
		{"scalar shape", with(func(ts []Tensor) []Tensor {
			ts[2].Shape = []int{1}
			return ts
		}), map[string]State{"c.scale": Mismatched}, "c.scale is F32 [1], want F32 []"},
		{"unbound", with(func(ts []Tensor) []Tensor {
			return append(ts, Tensor{Name: "lm_head.weight", Dtype: safetensors.BF16, Shape: []int{8, 2}})
		}), map[string]State{"lm_head.weight": Unbound}, "unbound tensor lm_head.weight (BF16 [8 2])"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, err := Bind(slots, ignore, tt.tensors)
			if r == nil {
				t.Fatalf("Bind returned no receipt: %v", err)
			}
			got := states(r)
			for name, s := range tt.want {
				if got[name] != s {
					t.Errorf("%s: %s, want %s", name, got[name], s)
				}
			}
			if !slices.IsSortedFunc(r.Entries, func(a, b Entry) int { return strings.Compare(a.Name, b.Name) }) {
				t.Error("entries are not sorted by name")
			}
			if tt.problem == "" {
				if err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(got, tt.want) {
					t.Errorf("states %v, want %v", got, tt.want)
				}
				return
			}
			var e *Error
			if !errors.As(err, &e) || !slices.Equal(e.Problems, []string{tt.problem}) {
				t.Fatalf("err = %v, want one problem %q", err, tt.problem)
			}
		})
	}
}

// TestBindReceipt checks the receipt carries each tensor's header facts
// and each rule's reason.
func TestBindReceipt(t *testing.T) {
	tensors := []Tensor{
		{Name: "w", Dtype: safetensors.BF16, Shape: []int{2}, Size: 4, Shard: "s1"},
		{Name: "x.inv_freq", Dtype: safetensors.F32, Shape: []int{1}, Size: 4, Shard: "s2"},
	}
	r, err := Bind([]Slot{{Name: "w", Dtypes: bf16, Shape: []int{2}}, {Name: "gone", Dtypes: bf16, Shape: []int{3}}}, []Ignore{{Pattern: "*.inv_freq", Reason: "computed"}}, tensors)
	if err == nil {
		t.Fatal("Bind accepted a missing slot")
	}
	want := []Entry{
		{Tensor: Tensor{Name: "gone"}, State: Missing, Reason: "want BF16 [3]"},
		{Tensor: tensors[0], State: Bound},
		{Tensor: tensors[1], State: Ignored, Reason: "computed"},
	}
	if !reflect.DeepEqual(r.Entries, want) {
		t.Errorf("entries\n got %+v\nwant %+v", r.Entries, want)
	}
	if r.Count(Bound) != 1 || r.Count(Missing) != 1 || r.Count(Unbound) != 0 {
		t.Errorf("counts bound %d missing %d unbound %d, want 1 1 0", r.Count(Bound), r.Count(Missing), r.Count(Unbound))
	}
}

func TestBindRefusesDeclarations(t *testing.T) {
	w := Slot{Name: "w", Dtypes: bf16, Shape: []int{2}}
	tw := Tensor{Name: "w", Dtype: safetensors.BF16, Shape: []int{2}}
	tests := []struct {
		name    string
		slots   []Slot
		ignore  []Ignore
		tensors []Tensor
		want    string
	}{
		{"unnamed slot", []Slot{{Dtypes: bf16}}, nil, nil, "slot has no name"},
		{"no dtypes", []Slot{{Name: "w", Shape: []int{2}}}, nil, []Tensor{tw}, "slot w accepts no dtype"},
		{"duplicate slot", []Slot{w, w}, nil, []Tensor{tw}, "slot w declared twice"},
		{"slot ignored", []Slot{w}, []Ignore{{Pattern: "*", Reason: "all"}}, []Tensor{tw}, `slot w is also ignored by "*"`},
		{"no reason", []Slot{w}, []Ignore{{Pattern: "x.*"}}, []Tensor{tw}, `ignore "x.*" has no reason`},
		{"bad pattern", []Slot{w}, []Ignore{{Pattern: "[", Reason: "r"}}, []Tensor{tw}, `ignore "["`},
		{"duplicate tensor", []Slot{w}, nil, []Tensor{tw, tw}, "tensor w listed twice"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, err := Bind(tt.slots, tt.ignore, tt.tensors)
			if r != nil || err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Bind = %v, %v; want no receipt and %q", r != nil, err, tt.want)
			}
		})
	}
}

func TestErrorTruncates(t *testing.T) {
	var p []string
	for i := range 12 {
		p = append(p, fmt.Sprint("missing ", i))
	}
	got := (&Error{Problems: p}).Error()
	if !strings.HasSuffix(got, "missing 9; and 2 more") || strings.Contains(got, "missing 10") {
		t.Errorf("Error() = %q", got)
	}
	if got := (&Error{Problems: p[:2]}).Error(); got != "ckptbind: missing 0; missing 1" {
		t.Errorf("Error() = %q", got)
	}
}

func writeTensors(t *testing.T, file string, names ...string) {
	t.Helper()
	var ts []safetensors.Tensor
	for i, name := range names {
		ts = append(ts, safetensors.Tensor{Name: name, Dtype: safetensors.F32, Shape: []int{i + 1}, Data: make([]byte, 4*(i+1))})
	}
	if err := safetensors.WriteFile(file, ts, nil); err != nil {
		t.Fatal(err)
	}
}

func TestManifest(t *testing.T) {
	t.Run("single", func(t *testing.T) {
		dir := t.TempDir()
		writeTensors(t, filepath.Join(dir, "model.safetensors"), "b", "a")
		got, err := Manifest(dir)
		if err != nil {
			t.Fatal(err)
		}
		want := []Tensor{
			{Name: "a", Dtype: safetensors.F32, Shape: []int{2}, Size: 8, Shard: "model.safetensors"},
			{Name: "b", Dtype: safetensors.F32, Shape: []int{1}, Size: 4, Shard: "model.safetensors"},
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("Manifest\n got %+v\nwant %+v", got, want)
		}
	})
	t.Run("sharded", func(t *testing.T) {
		dir := t.TempDir()
		writeTensors(t, filepath.Join(dir, "s1.safetensors"), "x")
		writeTensors(t, filepath.Join(dir, "s2.safetensors"), "y", "z")
		index, _ := json.Marshal(map[string]any{"weight_map": map[string]string{"x": "s1.safetensors", "y": "s2.safetensors", "z": "s2.safetensors"}})
		if err := os.WriteFile(filepath.Join(dir, safetensors.IndexFile), index, 0o644); err != nil {
			t.Fatal(err)
		}
		got, err := Manifest(dir)
		if err != nil {
			t.Fatal(err)
		}
		var shards []string
		for _, ts := range got {
			shards = append(shards, ts.Name+"@"+ts.Shard)
		}
		if want := []string{"x@s1.safetensors", "y@s2.safetensors", "z@s2.safetensors"}; !slices.Equal(shards, want) {
			t.Errorf("Manifest shards %q, want %q", shards, want)
		}
	})
	t.Run("absent", func(t *testing.T) {
		if _, err := Manifest(t.TempDir()); err == nil || !strings.HasPrefix(err.Error(), "ckptbind: ") {
			t.Fatalf("Manifest of an empty dir = %v, want a ckptbind error", err)
		}
	})
}

// facts reads a record of the egraph frontend's reference corpus.
func facts(t *testing.T, name string) *modelfacts.Model {
	t.Helper()
	f, err := os.Open(filepath.Join("..", "egraph", "frontend", "testdata", "facts", name+".json"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	m, err := modelfacts.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// checkpoint returns the tensors a checkpoint holding exactly slots has.
func checkpoint(slots []Slot) []Tensor {
	var out []Tensor
	for _, s := range slots {
		out = append(out, Tensor{Name: s.Name, Dtype: s.Dtypes[0], Shape: s.Shape})
	}
	return out
}

// TestModelSlotsQKNorm binds the Qwen3-0.6B record, whose QK-norm only the
// checkpoint records, against checkpoints with and without the norms.
func TestModelSlotsQKNorm(t *testing.T) {
	qwen3 := facts(t, "Qwen3-0.6B")
	slots, err := ModelSlots(qwen3)
	if err != nil {
		t.Fatal(err)
	}
	// 28 layers of 2 norms, 2 QK-norms, 4 attention and 3 MLP projections.
	if len(slots) != 28*11 {
		t.Fatalf("%d slots, want %d", len(slots), 28*11)
	}
	const qnorm = "model.layers.5.self_attn.q_norm.weight"
	full := checkpoint(slots)
	if _, err := Bind(slots, nil, full); err != nil {
		t.Fatal(err)
	}
	without := slices.DeleteFunc(slices.Clone(full), func(t Tensor) bool { return t.Name == qnorm })
	if _, err := Bind(slots, nil, without); err == nil || !strings.Contains(err.Error(), "missing "+qnorm) {
		t.Errorf("Bind without %s = %v", qnorm, err)
	}

	// The same record with QK-norm dropped binds no q_norm or k_norm
	// tensor of the checkpoint.
	noQK := *qwen3
	noQK.Layers = slices.Clone(qwen3.Layers)
	for i := range noQK.Layers {
		noQK.Layers[i].QKNorm = nil
	}
	slots, err = ModelSlots(&noQK)
	if err != nil {
		t.Fatal(err)
	}
	_, err = Bind(slots, nil, full)
	var e *Error
	if !errors.As(err, &e) || len(e.Problems) != 2*28 || !strings.HasPrefix(e.Problems[0], "unbound tensor model.layers.0.self_attn.k_norm.weight") {
		t.Errorf("Bind of a record without QK-norm = %v", err)
	}
}

// TestModelSlotsShapes checks each slot ModelSlots derives for a layer
// that names every weight the record can.
func TestModelSlotsShapes(t *testing.T) {
	norm := func(w string) modelfacts.Norm { return modelfacts.Norm{Weight: w, Eps: 1e-6} }
	proj := func(w, b string) modelfacts.Projection { return modelfacts.Projection{Weight: w, Bias: b} }
	m := &modelfacts.Model{Hidden: 16, Weights: "bf16", KVCache: "bf16", Layers: []modelfacts.Layer{{
		Heads: 4, KVHeads: 2, HeadDim: 8,
		AttnNorm: norm("an"), MLPNorm: norm("mn"),
		PostAttnNorm: &modelfacts.Norm{Weight: "pan", Eps: 1e-6}, PostMLPNorm: &modelfacts.Norm{Weight: "pmn", Eps: 1e-6},
		QKNorm: &modelfacts.QKNorm{Q: norm("qn"), K: norm("kn")},
		Q:      proj("q", "qb"), K: proj("k", "kb"), V: proj("v", "vb"), O: proj("o", ""),
		RoPE:      modelfacts.RoPE{Theta: 1e4, RotaryDim: 8},
		Attention: modelfacts.Attention{Scale: 0.35},
		Residual:  1,
		MLP: modelfacts.MLP{
			Activation: modelfacts.ActivationSiLU, Intermediate: 24,
			Gate: proj("sg", ""), Up: proj("su", ""), Down: proj("sd", "sdb"),
			Experts: &modelfacts.Experts{Count: 6, TopK: 2, Intermediate: 12, Router: "router", Score: modelfacts.ScoreSigmoid, SelectionBias: "bias", Scale: 1},
		},
	}}}
	slots, err := ModelSlots(m)
	if err != nil {
		t.Fatal(err)
	}
	got := make(map[string][]int)
	for _, s := range slots {
		if !slices.Equal(s.Dtypes, bf16) {
			t.Errorf("%s accepts %v, want %v", s.Name, s.Dtypes, bf16)
		}
		got[s.Name] = s.Shape
	}
	want := map[string][]int{
		"an": {16}, "mn": {16}, "pan": {16}, "pmn": {16}, "qn": {8}, "kn": {8},
		"q": {32, 16}, "qb": {32}, "k": {16, 16}, "kb": {16}, "v": {16, 16}, "vb": {16}, "o": {16, 32},
		"sg": {24, 16}, "su": {24, 16}, "sd": {16, 24}, "sdb": {16},
		"router": {6, 16}, "bias": {6},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("slots\n got %v\nwant %v", got, want)
	}
}

func TestModelSlotsRefuses(t *testing.T) {
	llama := facts(t, "Llama-3.2-1B-Instruct")
	nvfp4 := *llama
	nvfp4.Weights = "nvfp4"
	if _, err := ModelSlots(&nvfp4); err == nil || !strings.Contains(err.Error(), "nvfp4") {
		t.Errorf("ModelSlots(nvfp4) = %v, want a refusal naming the format", err)
	}
	invalid := *llama
	invalid.Hidden = 0
	if _, err := ModelSlots(&invalid); err == nil || !strings.Contains(err.Error(), "hidden") {
		t.Errorf("ModelSlots(hidden 0) = %v, want the validation error", err)
	}
}
