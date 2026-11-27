package graph

import (
	"fmt"
	"strings"
	"testing"
)

// lowerAll returns Caps that lower every fact, with over applied on top.
func lowerAll(over map[string]Cap) *Caps {
	c := &Caps{Name: "test", Fields: make(map[string]Cap)}
	for _, p := range Paths() {
		c.Fields[p] = Lower()
	}
	for p, cp := range over {
		if cp.Use == 0 {
			delete(c.Fields, p)
			continue
		}
		c.Fields[p] = cp
	}
	return c
}

func TestPaths(t *testing.T) {
	seen := make(map[string]bool)
	for _, p := range Paths() {
		if seen[p] {
			t.Errorf("Paths repeats %s", p)
		}
		seen[p] = true
	}
	for _, p := range []string{
		"hidden",
		"layers.head_dim",
		"layers.attn_norm.eps",
		"layers.post_attn_norm",
		"layers.post_attn_norm.eps",
		"layers.qk_norm.k.eps",
		"layers.rope",
		"layers.rope.scaling.type",
		"layers.attention.sliding_window",
		"layers.attention.scale_expr",
		"layers.attention.softcap",
		"layers.attention.sinks",
		"layers.mlp.experts",
		"layers.mlp.experts.score",
		"visits.ordinal",
		"visits.layer",
		"visits.kv_slot",
		"embed_scale",
		"weight_format",
	} {
		if !seen[p] {
			t.Errorf("Paths lacks %s", p)
		}
	}
	for _, p := range []string{"layers", "layers.attention", "visits"} {
		if seen[p] {
			t.Errorf("Paths has container %s", p)
		}
	}
}

func TestCoverage(t *testing.T) {
	tests := []struct {
		name string
		over map[string]Cap
		want string // "" for no error
	}{
		{"all lowered", nil, ""},
		{"missing", map[string]Cap{"layers.attention.sliding_window": {}}, "fact layers.attention.sliding_window is neither"},
		{"refused pointer covers its fields", map[string]Cap{
			"layers.mlp.experts":       Only(),
			"layers.mlp.experts.count": {},
		}, ""},
		{"ignored pointer covers its fields", map[string]Cap{
			"layers.rope.scaling":      Ignore("no rope"),
			"layers.rope.scaling.type": {},
		}, ""},
		{"lowered pointer does not cover its fields", map[string]Cap{"layers.mlp.experts.count": {}}, "fact layers.mlp.experts.count is neither"},
		{"unknown", map[string]Cap{"layers.attention.window": Lower()}, "layers.attention.window is not a fact path"},
		{"container", map[string]Cap{"layers.attention": Lower()}, "layers.attention is not a fact path"},
		{"no reason", map[string]Cap{"weights": Ignore("")}, "ignored fact weights gives no reason"},
		{"wrong type", map[string]Cap{"layers.head_dim": Only(64.0)}, "fact layers.head_dim is int, but allows float64"},
		{"pointer value", map[string]Cap{"layers.qk_norm": Only(QKNorm{})}, "refused pointer fact layers.qk_norm allows values"},
		{"no use", map[string]Cap{"hidden": {Use: 9}}, "fact hidden has no use"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := lowerAll(tt.over).Coverage()
			if tt.want == "" {
				if err != nil {
					t.Fatalf("Coverage() = %v, want nil", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Coverage() = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestCheck(t *testing.T) {
	window := llama()
	window.Layers = append(window.Layers, window.Layers[0])
	window.Layers[1].Attention.SlidingWindow = 128
	moe := llama()
	moe.Layers[0].MLP.Experts = &Experts{Count: 8, TopK: 2, Intermediate: 64, Router: "r", Score: "softmax", Scale: 1}
	tests := []struct {
		name string
		m    *Model
		over map[string]Cap
		want string // "" for no error
	}{
		{"all lowered", llama(), nil, ""},
		{"allowed value", llama(), map[string]Cap{"layers.head_dim": Only(32, 64)}, ""},
		{"refused value", llama(), map[string]Cap{"layers.head_dim": Only(128)}, "test: layer 0: layers.head_dim 64 is not lowered"},
		{"refused model fact", llama(), map[string]Cap{"weights": Only("fp8")}, "test: weights bf16 is not lowered"},
		{"refused in a later layer", window, map[string]Cap{"layers.attention.sliding_window": Only(0)}, "layer 1: layers.attention.sliding_window 128"},
		{"nil refused pointer", llama(), map[string]Cap{"layers.mlp.experts": Only()}, ""},
		{"set refused pointer", moe, map[string]Cap{"layers.mlp.experts": Only()}, "layer 0: layers.mlp.experts is not lowered"},
		{"lowered pointer checks its fields", moe, map[string]Cap{"layers.mlp.experts.score": Only("sigmoid")}, "layers.mlp.experts.score softmax is not lowered"},
		{"nil lowered pointer skips its fields", llama(), map[string]Cap{"layers.mlp.experts.score": Only("sigmoid")}, ""},
		{"ignored", llama(), map[string]Cap{"weights": Ignore("bound by slot")}, ""},
		{"undeclared", llama(), map[string]Cap{"layers.attention.sinks": {}}, "fact layers.attention.sinks is neither"},
		{"every refusal", moe, map[string]Cap{"layers.head_dim": Only(128), "layers.mlp.experts.score": Only("sigmoid")},
			"test: layer 0: layers.head_dim 64 is not lowered\ntest: layer 0: layers.mlp.experts.score softmax is not lowered"},
		{"each fact once", window, map[string]Cap{"layers.head_dim": Only(128)}, "layers.head_dim 64 is not lowered"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := lowerAll(tt.over).Check(tt.m)
			if tt.want == "" {
				if err != nil {
					t.Fatalf("Check() = %v, want nil", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Check() = %v, want %q", err, tt.want)
			}
			if got, want := strings.Count(err.Error(), "\n"), strings.Count(tt.want, "\n"); got != want {
				t.Fatalf("Check() = %v: %d refusals, want %d", err, got+1, want+1)
			}
		})
	}
}

func TestSet(t *testing.T) {
	m := llama()
	m.Layers = append(m.Layers, m.Layers[0])
	if err := Set(m, "layers.attention.sliding_window", 64); err != nil {
		t.Fatal(err)
	}
	for i, l := range m.Layers {
		if l.Attention.SlidingWindow != 64 {
			t.Errorf("layer %d window = %d, want 64", i, l.Attention.SlidingWindow)
		}
	}
	if err := Set(m, "layers.qk_norm.k.eps", 1e-6); err != nil {
		t.Fatal(err)
	}
	if m.Layers[1].QKNorm == nil || m.Layers[1].QKNorm.K.Eps != 1e-6 {
		t.Errorf("qk_norm = %+v, want k eps 1e-6", m.Layers[1].QKNorm)
	}
	if err := Set(m, "layers.rope.scaling", nil); err != nil {
		t.Fatal(err)
	}
	if m.Layers[0].RoPE.Scaling != nil {
		t.Errorf("scaling = %+v, want nil", m.Layers[0].RoPE.Scaling)
	}
	if err := Set(m, "hidden", 512); err != nil || m.Hidden != 512 {
		t.Errorf("Set hidden: err %v, hidden %d", err, m.Hidden)
	}
	for _, tt := range []struct {
		path string
		v    any
		want string
	}{
		{"layers.head_dim", 64.0, "value is float64, fact is int"},
		{"layers.window", 1, "no such fact"},
	} {
		if err := Set(m, tt.path, tt.v); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("Set(%s, %v) = %v, want %q", tt.path, tt.v, err, tt.want)
		}
	}
	empty := llama()
	empty.Layers = nil
	if err := Set(empty, "layers.head_dim", 64); err == nil || !strings.Contains(err.Error(), "no layers") {
		t.Errorf("Set on no layers = %v, want no layers", err)
	}
}

// fakeLower reads hidden and head_dim, refuses a sliding window or E4M3
// weights, and drops everything else.
func fakeLower(m *Model) (string, error) {
	switch {
	case m.Layers[0].Attention.SlidingWindow != 0:
		return "", fmt.Errorf("fake: layers.attention.sliding_window %d", m.Layers[0].Attention.SlidingWindow)
	case m.Weights == "e4m3":
		return "", fmt.Errorf("fake: weights e4m3")
	}
	return fmt.Sprint(m.Hidden, m.Layers[0].HeadDim), nil
}

func TestHold(t *testing.T) {
	tests := []struct {
		name string
		path string
		cap  Cap // the zero Cap removes the entry
		v    any
		want string // "" for no error
	}{
		{"lowered and read", "hidden", Lower(), 512, ""},
		{"lowered but dropped", "vocab", Lower(), 7, "vocab is lowered, but changing it does not change the result"},
		{"lowered but refused", "layers.attention.sliding_window", Lower(), 128, "is lowered, but the edited record is refused"},
		{"ignored and dropped", "vocab", Ignore("no head"), 7, ""},
		{"ignored but read", "hidden", Ignore("no head"), 512, "hidden is ignored (no head), but changing it changes the result"},
		{"ignored but refused", "layers.attention.sliding_window", Ignore("no window"), 128, "is ignored, but the edited record is refused"},
		{"refused and refused", "layers.attention.sliding_window", Only(0), 128, ""},
		{"refused but accepted", "layers.attention.softcap", Only(0.0), 30.0, "softcap is refused, but lowering the edited record gives error <nil>"},
		{"allowed value refused", "layers.attention.sliding_window", Only(0, 64), 128, "allows 64, but the record is refused"},
		{"allowed values alike", "weights", Only("bf16", "nvfp4"), "e4m3", "allows bf16 and nvfp4, but they lower alike"},
		{"refused head_dim accepted", "layers.head_dim", Only(64, 32), 128, "head_dim is refused, but"},
		{"no entry", "hidden", Cap{}, 512, "no entry for hidden"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := lowerAll(map[string]Cap{tt.path: tt.cap}).Hold(tt.path, llama, nil, tt.v, fakeLower)
			if tt.want == "" {
				if err != nil {
					t.Fatalf("Hold() = %v, want nil", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Hold() = %v, want %q", err, tt.want)
			}
		})
	}

	// An edit replaces Set, and a base the lowering refuses is an error.
	c := lowerAll(nil)
	edit := func(m *Model) error { m.Hidden *= 2; return nil }
	if err := c.Hold("hidden", llama, edit, nil, fakeLower); err != nil {
		t.Errorf("Hold with an edit = %v", err)
	}
	refused := func() *Model { m := llama(); m.Weights = "e4m3"; return m }
	if err := c.Hold("hidden", refused, nil, 512, fakeLower); err == nil || !strings.Contains(err.Error(), "base record refused") {
		t.Errorf("Hold on a refused base = %v, want base record refused", err)
	}
}

func ExampleCaps_Check() {
	caps := &Caps{Name: "dense", Fields: make(map[string]Cap)}
	for _, p := range Paths() {
		caps.Fields[p] = Lower()
	}
	caps.Fields["layers.attention.sliding_window"] = Only(0)
	caps.Fields["layers.mlp.experts"] = Only()

	m := llama()
	fmt.Println(caps.Check(m))
	m.Layers[0].Attention.SlidingWindow = 4096
	fmt.Println(caps.Check(m))

	delete(caps.Fields, "layers.attention.sinks")
	fmt.Println(caps.Coverage())
	// Output:
	// <nil>
	// dense: layer 0: layers.attention.sliding_window 4096 is not lowered
	// dense: fact layers.attention.sinks is neither lowered, ignored nor refused
}
