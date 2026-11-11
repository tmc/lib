package resolvercorpus

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

var update = flag.Bool("update", false, "rewrite testdata/modelir.states")

// TestModelir compares modelir v0.2.16's resolved view of every corpus
// config with the derived facts. A row that changes state fails; run with
// -update to accept the new states after checking them.
func TestModelir(t *testing.T) {
	entries, err := Load("testdata/corpus")
	if err != nil {
		t.Fatal(err)
	}
	var rows []Row
	for _, e := range entries {
		r, err := e.Compare(Modelir)
		if err != nil {
			t.Fatal(err)
		}
		rows = append(rows, r...)
	}
	const states = "testdata/modelir.states"
	if *update {
		data := append([]byte("# Fact states of modelir v0.2.16 against the corpus. Regenerate with go test -update.\n"), FormatStates(rows)...)
		if err := os.WriteFile(states, data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	pinned, err := os.ReadFile(states)
	if err != nil {
		t.Fatal(err)
	}
	changes, err := Changes(pinned, rows)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range changes {
		t.Error(c)
	}
	n := make(map[State]int)
	for _, r := range rows {
		n[r.State]++
	}
	t.Logf("%d entries, %d rows: %v", len(entries), len(rows), n)
}

// entryDir writes a valid one-entry corpus to a temporary directory and
// returns it with the entry's JSON form for editing.
func entryDir(t *testing.T) (string, map[string]any) {
	t.Helper()
	dir := t.TempDir()
	config := []byte(`{"model_type": "toy", "hidden_size": 8, "use_cache": true}`)
	if err := os.WriteFile(filepath.Join(dir, "toy.config"), config, 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(config)
	facts := make(map[string]any)
	for _, name := range Facts {
		facts[name] = map[string]any{"keys": []string{}, "want": nil, "cite": "toy.py:1"}
	}
	facts["model_type"] = map[string]any{"keys": []string{"model_type"}, "want": "toy", "cite": "toy.py:2"}
	facts["hidden"] = map[string]any{"keys": []string{"hidden_size"}, "want": 8, "cite": "toy.py:3"}
	return dir, map[string]any{
		"repo": "x/toy", "revision": "abc", "sha256": hex.EncodeToString(sum[:]),
		"source": "toy 1.0", "config": "toy.config",
		"facts": facts,
		"inert": map[string]any{"use_cache": "generation option"},
	}
}

func writeEntry(t *testing.T, dir string, e map[string]any) {
	t.Helper()
	data, err := json.Marshal(e)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "toy.json"), data, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestLoad(t *testing.T) {
	dir, e := entryDir(t)
	writeEntry(t, dir, e)
	entries, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	got := entries[0]
	if got.Name != "toy" || got.Repo != "x/toy" || got.Facts["hidden"].Want != 8.0 || got.Facts["experts"].Want != nil || got.Inert["use_cache"] == "" {
		t.Errorf("Load = %+v", got)
	}
	if _, err := Load(t.TempDir()); err == nil {
		t.Error("Load of an empty directory succeeded")
	}
}

func TestLoadRefuses(t *testing.T) {
	fact := func(e map[string]any, name string) map[string]any {
		return e["facts"].(map[string]any)[name].(map[string]any)
	}
	tests := []struct {
		name string
		edit func(e map[string]any)
		want string
	}{
		{"sha256", func(e map[string]any) { e["sha256"] = strings.Repeat("0", 64) }, "config sha256"},
		{"no revision", func(e map[string]any) { delete(e, "revision") }, "needs repo, revision"},
		{"unknown field", func(e map[string]any) { e["license"] = "mit" }, "unknown field"},
		{"fact not stated", func(e map[string]any) { delete(e["facts"].(map[string]any), "qk_norm") }, "fact qk_norm is not stated"},
		{"unknown fact", func(e map[string]any) {
			e["facts"].(map[string]any)["mrope"] = map[string]any{"keys": []string{}, "want": nil, "cite": "x"}
		}, "fact mrope is not one of Facts"},
		{"no cite", func(e map[string]any) { delete(fact(e, "hidden"), "cite") }, "fact hidden has no citation"},
		{"no want", func(e map[string]any) { delete(fact(e, "experts"), "want") }, "fact experts has no want"},
		{"absent key", func(e map[string]any) { fact(e, "vocab")["keys"] = []string{"vocab_size"} }, "fact vocab cites key vocab_size"},
		{"unaccounted key", func(e map[string]any) { e["inert"] = map[string]any{} }, "config key use_cache is neither"},
		{"inert and fact", func(e map[string]any) { e["inert"].(map[string]any)["hidden_size"] = "no" }, "inert key hidden_size is also"},
		{"inert absent", func(e map[string]any) { e["inert"].(map[string]any)["pad_token_id"] = "tokenizer" }, "inert key pad_token_id is not in the config"},
		{"inert no reason", func(e map[string]any) { e["inert"].(map[string]any)["use_cache"] = "" }, "inert key use_cache has no reason"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir, e := entryDir(t)
			tt.edit(e)
			writeEntry(t, dir, e)
			if _, err := Load(dir); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Load = %v, want an error containing %q", err, tt.want)
			}
		})
	}
}

func TestCompare(t *testing.T) {
	dir, e := entryDir(t)
	fs := e["facts"].(map[string]any)
	fs["norm_eps"] = map[string]any{"keys": []string{}, "want": 1e-6, "cite": "toy.py:4"}
	fs["sliding_layers"] = map[string]any{"keys": []string{}, "want": []int{1, 3}, "cite": "toy.py:5"}
	writeEntry(t, dir, e)
	entries, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	toy := entries[0]
	state := func(rows []Row, fact string) State {
		for _, r := range rows {
			if r.Fact == fact {
				return r.State
			}
		}
		return ""
	}
	tests := []struct {
		name string
		got  map[string]any
		fact string
		want State
	}{
		{"int against float", map[string]any{"hidden": 8}, "hidden", Equal},
		{"float32 against float64", map[string]any{"norm_eps": float32(1e-6)}, "norm_eps", Equal},
		{"list", map[string]any{"sliding_layers": []int{1, 3}}, "sliding_layers", Equal},
		{"list differs", map[string]any{"sliding_layers": []int{1, 2, 3}}, "sliding_layers", Differs},
		{"value differs", map[string]any{"hidden": 16}, "hidden", Differs},
		{"type differs", map[string]any{"hidden": "8"}, "hidden", Differs},
		{"missing", map[string]any{}, "hidden", Missing},
		{"none and absent", map[string]any{}, "experts", Equal},
		{"none but present", map[string]any{"experts": 0}, "experts", Differs},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rows, err := toy.Compare(func([]byte) (map[string]any, error) { return tt.got, nil })
			if err != nil {
				t.Fatal(err)
			}
			if len(rows) != len(Facts) {
				t.Fatalf("%d rows, want %d", len(rows), len(Facts))
			}
			if got := state(rows, tt.fact); got != tt.want {
				t.Errorf("%s: %s, want %s", tt.fact, got, tt.want)
			}
		})
	}

	refused := []struct {
		name string
		read Reader
		want string
	}{
		{"unknown fact", func([]byte) (map[string]any, error) { return map[string]any{"mrope": true}, nil }, "unknown fact mrope"},
		{"not json", func([]byte) (map[string]any, error) { return map[string]any{"norm_eps": math.NaN()}, nil }, "fact norm_eps"},
		{"reader error", func([]byte) (map[string]any, error) { return nil, errors.New("boom") }, "boom"},
	}
	for _, tt := range refused {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := toy.Compare(tt.read); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Compare = %v, want an error containing %q", err, tt.want)
			}
		})
	}
}

func TestChanges(t *testing.T) {
	rows := []Row{
		{Entry: "a", Fact: "hidden", State: Equal},
		{Entry: "a", Fact: "qk_norm", Want: true, State: Missing},
		{Entry: "a", Fact: "sliding_layers", Want: []any{1.0}, Got: []any{}, State: Differs},
	}
	tests := []struct {
		name   string
		pinned string
		want   []string
	}{
		{"unchanged", "# comment\n\na hidden equal\na qk_norm missing\na sliding_layers differs []\n", nil},
		{"changed", "a hidden equal\na qk_norm equal\na sliding_layers differs []\n", []string{"a qk_norm: missing (want true, got null), pinned equal"}},
		{"value changed", "a hidden equal\na qk_norm missing\na sliding_layers differs [0, 1]\n", []string{"a sliding_layers: differs with [], pinned differs with [0, 1]"}},
		{"not pinned", "a hidden equal\na sliding_layers differs []\n", []string{"a qk_norm: missing, not pinned"}},
		{"stale", "a hidden equal\na qk_norm missing\na sliding_layers differs []\nb hidden equal\n", []string{"b hidden: pinned equal, no such row"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := Changes([]byte(tt.pinned), rows)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, tt.want) {
				t.Errorf("Changes = %q, want %q", got, tt.want)
			}
		})
	}
	for _, bad := range []string{"a hidden\n", "a hidden equal\na hidden equal\n", "a hidden differs\n", "a hidden equal 8\n"} {
		if _, err := Changes([]byte(bad), rows); err == nil {
			t.Errorf("Changes(%q) succeeded", bad)
		}
	}
	if got, err := Changes(FormatStates(rows), rows); err != nil || got != nil {
		t.Errorf("Changes(FormatStates(rows)) = %q, %v; want none", got, err)
	}
}

// TestModelirReads checks the facts Modelir reads from one config, so a
// change in the reader is caught here and not only through the states.
func TestModelirReads(t *testing.T) {
	data, err := os.ReadFile("../egraphfacts/testdata/Mixtral-8x7B-Instruct-v0.1.config.json")
	if err != nil {
		t.Fatal(err)
	}
	got, err := Modelir(data)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]string{
		"model_type": "mixtral", "hidden": "4096", "layers": "32", "heads": "32", "kv_heads": "8",
		"head_dim": "128", "vocab": "32000", "norm_eps": "1e-05", "activation": "silu",
		"rope_theta": "1e+06", "rope_scaling": "", "sliding_window": "0", "sliding_layers": "[]",
		"moe_layers": fmt.Sprint(slices.Collect(func(yield func(int) bool) {
			for i := range 32 {
				yield(i)
			}
		})),
		"experts": "8", "top_k": "2", "score": "softmax", "expert_intermediate": "14336", "shared_experts": "always",
	}
	if len(got) != len(want) {
		t.Errorf("Modelir returned %d facts, want %d: %v", len(got), len(want), got)
	}
	for k, w := range want {
		if g := fmt.Sprint(got[k]); g != w {
			t.Errorf("%s = %s, want %s", k, g, w)
		}
	}
	if _, err := Modelir([]byte("{")); err == nil {
		t.Error("Modelir accepted malformed JSON")
	}
}
