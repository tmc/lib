package egraphfacts

import (
	"bytes"
	"fmt"
	"os"
	"reflect"
	"strings"
	"testing"

	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
)

const qwen35ConfigPath = "../../nvidia/llama-infer/testdata/qwen35/config.json"

func TestQwen35Inventory(t *testing.T) {
	data, err := os.ReadFile(qwen35ConfigPath)
	if err != nil {
		t.Fatal(err)
	}
	inventory, err := Qwen35InventoryFromConfig(data)
	if err != nil {
		t.Fatal(err)
	}
	if inventory.Repository != qwen35Repository || inventory.Revision != qwen35Revision || inventory.ConfigSHA256 != qwen35ConfigSHA {
		t.Fatalf("unexpected source: %+v", inventory)
	}
	if inventory.HiddenSize != 3072 || len(inventory.AttentionKinds) != 48 {
		t.Fatalf("unexpected text layer inventory: %+v", inventory)
	}
	for i, got := range inventory.AttentionKinds {
		want := Qwen35GDN
		if (i+1)%4 == 0 {
			want = Qwen35FullAttention
		}
		if got != want {
			t.Errorf("layer %d: attention kind %q, want %q", i, got, want)
		}
	}

	mutant := bytes.Replace(data, []byte(`"linear_attention"`), []byte(`"full_attention"`), 1)
	if inventory, err := Qwen35InventoryFromConfig(mutant); inventory != nil || err == nil || !strings.Contains(err.Error(), "config sha256") {
		t.Errorf("changed layer kind returned (%v, %v), want provenance rejection", inventory, err)
	}
}

func TestQwen35ModelFacts(t *testing.T) {
	data, err := os.ReadFile(qwen35ConfigPath)
	if err != nil {
		t.Fatal(err)
	}
	m, err := FromConfig(data)
	if err != nil {
		t.Fatal(err)
	}
	if m.Hidden != 3072 || m.Vocab != 248320 || m.Weights != "bf16" || m.KVCache != "e4m3" || len(m.Layers) != 48 {
		t.Fatalf("unexpected model facts: hidden %d, vocab %d, formats %s/%s, layers %d", m.Hidden, m.Vocab, m.Weights, m.KVCache, len(m.Layers))
	}
	for i, l := range m.Layers {
		p := fmt.Sprintf("model.language_model.layers.%d.", i)
		e := l.MLP.Experts
		if e == nil || e.Count != 256 || e.TopK != 8 || e.Intermediate != 1024 || e.Router != p+"mlp.gate.weight" ||
			e.Score != modelfacts.ScoreSoftmax || !e.Normalize || e.Scale != 1 || e.WeightFormat != "nvfp4" ||
			e.TensorPrefix != p+"mlp.experts." || l.MLP.SharedExpertGate == nil || l.MLP.SharedExpertGate.Weight != p+"mlp.shared_expert_gate.weight" {
			t.Errorf("layer %d: unexpected expert facts: %+v, shared gate: %+v", i, e, l.MLP.SharedExpertGate)
		}
		if l.AttnNorm.Offset != 1 || l.MLPNorm.Offset != 1 || l.AttnNorm.Eps != 1e-6 || l.MLPNorm.Eps != 1e-6 {
			t.Errorf("layer %d: unexpected layer norms: %+v, %+v", i, l.AttnNorm, l.MLPNorm)
		}
		if (i+1)%4 == 0 {
			if l.Kind != modelfacts.LayerAttention || l.GatedDeltaNet != nil || l.Heads != 32 || l.KVHeads != 2 || l.HeadDim != 256 ||
				l.QKNorm == nil || l.QKNorm.Q.Offset != 1 || l.QKNorm.K.Offset != 1 || !l.Attention.OutputGate || !l.Attention.PackedQGate ||
				l.Q.Weight != p+"self_attn.q_proj.weight" || l.RoPE.Theta != 1e7 || l.RoPE.RotaryDim != 64 || l.RoPE.Interleaved {
				t.Errorf("layer %d: unexpected full attention facts: %+v", i, l)
			}
			continue
		}
		g := l.GatedDeltaNet
		if l.Kind != modelfacts.LayerGatedDeltaNet || g == nil {
			t.Errorf("layer %d: missing GDN", i)
			continue
		}
		layout, err := g.Layout()
		if err != nil || layout.ConvHistory != [2]int{12288, 3} || layout.RecurrentState != [3]int{64, 128, 128} ||
			g.QKV.Weight != p+"linear_attn.in_proj_qkv.weight" || g.ConvWeight != p+"linear_attn.conv1d.weight" ||
			g.ALog != p+"linear_attn.A_log" || g.DTBias != p+"linear_attn.dt_bias" ||
			g.OutputNorm.Offset != 0 || g.ConvHistoryDType != "f32" || g.StateDType != "f32" {
			t.Errorf("layer %d: unexpected GDN facts: %+v, derived layout %+v, error %v", i, g, layout, err)
		}
	}
	var buf bytes.Buffer
	if err := modelfacts.Encode(&buf, m); err != nil {
		t.Fatal(err)
	}
	got, err := modelfacts.Decode(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, m) {
		t.Fatal("graph facts changed after encode/decode")
	}

	mutant := bytes.Replace(data, []byte(`"linear_attention"`), []byte(`"full_attention"`), 1)
	if got, err := FromConfig(mutant); got != nil || err == nil || !strings.Contains(err.Error(), "config sha256") {
		t.Errorf("changed layer kind returned (%v, %v), want provenance rejection", got, err)
	}
}

func ExampleQwen35InventoryFromConfig() {
	// Read the exact public config from the pinned checkpoint.
	data, err := os.ReadFile(qwen35ConfigPath)
	if err != nil {
		fmt.Println(err)
		return
	}
	inventory, err := Qwen35InventoryFromConfig(data)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(inventory.HiddenSize, len(inventory.AttentionKinds))
	fmt.Println(inventory.AttentionKinds[:4])
	// Output:
	// 3072 48
	// [linear_attention linear_attention linear_attention full_attention]
}
