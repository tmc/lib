package egraphfacts

import (
	"bytes"
	"fmt"
	"os"
	"strings"
	"testing"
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

	if model, err := FromConfig(data); model != nil || err == nil || !strings.Contains(err.Error(), "GDN convolution and recurrent state") {
		t.Errorf("FromConfig returned (%v, %v), want unsupported hybrid facts error", model, err)
	}
	mutant := bytes.Replace(data, []byte(`"linear_attention"`), []byte(`"full_attention"`), 1)
	if inventory, err := Qwen35InventoryFromConfig(mutant); inventory != nil || err == nil || !strings.Contains(err.Error(), "config sha256") {
		t.Errorf("changed layer kind returned (%v, %v), want provenance rejection", inventory, err)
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
