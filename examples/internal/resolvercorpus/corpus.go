package resolvercorpus

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
)

// Facts lists the facts every entry states, in report order. Values are
// JSON: numbers, strings, booleans, and lists of layer indices.
//
//	model_type            config model_type
//	hidden                residual stream width
//	layers                decoder layers
//	heads, kv_heads       query and key-value heads
//	head_dim              width of one head
//	vocab                 vocabulary size
//	intermediate          dense MLP width, null if no layer has a dense MLP
//	norm_eps              RMSNorm epsilon
//	activation            MLP activation, "silu" or "gelu_tanh"
//	rope_theta            RoPE base
//	rope_scaling          RoPE scaling type, "" for none
//	qk_norm               per-head RMSNorm of queries and keys before RoPE
//	attn_bias             biases on the q, k and v projections
//	mlp_bias              biases on the MLP projections
//	tie_embeddings        output head shares the embedding
//	sliding_window        window of the sliding layers, 0 for none
//	sliding_layers        indices of the layers with a sliding window
//	moe_layers            indices of the layers with routed experts
//	experts               routed experts per layer, null for none
//	top_k                 experts chosen per token
//	expert_intermediate   width of one routed expert
//	score                 router score function, "softmax" or "sigmoid"
//	normalize             chosen scores divided by their sum
//	route_scale           multiplier of the routed output
//	shared_experts        always-active experts per layer
//	embedding_multiplier  multiplier of the embedding output
//	dtype                 checkpoint storage dtype
var Facts = []string{
	"model_type", "hidden", "layers", "heads", "kv_heads", "head_dim",
	"vocab", "intermediate", "norm_eps", "activation", "rope_theta",
	"rope_scaling", "qk_norm", "attn_bias", "mlp_bias", "tie_embeddings",
	"sliding_window", "sliding_layers", "moe_layers", "experts", "top_k",
	"expert_intermediate", "score", "normalize", "route_scale",
	"shared_experts", "embedding_multiplier", "dtype",
}

// An Entry is one pinned config.json and the facts derived for it.
type Entry struct {
	// Name is the entry file's name without .json.
	Name     string
	Repo     string
	Revision string
	SHA256   string
	// Source names the model source the facts cite, such as a
	// transformers release.
	Source string
	// Config is the pinned config.json.
	Config []byte
	Facts  map[string]Fact
	// Inert maps each config key that changes no fact to the reason.
	Inert map[string]string
}

// A Fact is one fact of an entry.
type Fact struct {
	// Keys lists the config keys the fact is derived from; it is empty
	// for a fact only the model source records.
	Keys []string
	// Want is the value, decoded from JSON; nil means the model has no
	// such fact.
	Want any
	// Cite is the source line the fact was derived from.
	Cite string
}

// factFile is the JSON form of a fact. Want must be present, as null when
// the model has no such fact.
type factFile struct {
	Keys []string        `json:"keys"`
	Want json.RawMessage `json:"want"`
	Cite string          `json:"cite"`
}

// entryFile is the JSON form of an entry. Config is a path relative to
// the entry file.
type entryFile struct {
	Repo     string              `json:"repo"`
	Revision string              `json:"revision"`
	SHA256   string              `json:"sha256"`
	Source   string              `json:"source"`
	Config   string              `json:"config"`
	Facts    map[string]factFile `json:"facts"`
	Inert    map[string]string   `json:"inert"`
}

// Load reads every *.json entry in dir, in name order. It refuses an
// entry whose config does not match its sha256, which does not state
// every fact in [Facts] with a citation, which states another fact, which
// cites a key the config lacks, or which leaves a config key unaccounted.
func Load(dir string) ([]*Entry, error) {
	files, err := filepath.Glob(filepath.Join(dir, "*.json"))
	if err != nil {
		return nil, fmt.Errorf("resolvercorpus: %w", err)
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("resolvercorpus: no entries in %s", dir)
	}
	var out []*Entry
	for _, file := range files {
		e, err := load(file)
		if err != nil {
			return nil, fmt.Errorf("resolvercorpus: %s: %w", filepath.Base(file), err)
		}
		out = append(out, e)
	}
	return out, nil
}

func load(file string) (*Entry, error) {
	data, err := os.ReadFile(file)
	if err != nil {
		return nil, err
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var f entryFile
	if err := dec.Decode(&f); err != nil {
		return nil, err
	}
	if f.Repo == "" || f.Revision == "" || f.SHA256 == "" || f.Source == "" || f.Config == "" {
		return nil, fmt.Errorf("needs repo, revision, sha256, source and config")
	}
	config, err := os.ReadFile(filepath.Join(filepath.Dir(file), f.Config))
	if err != nil {
		return nil, err
	}
	if sum := sha256.Sum256(config); hex.EncodeToString(sum[:]) != f.SHA256 {
		return nil, fmt.Errorf("config sha256 %x, want %s", sum, f.SHA256)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(config, &raw); err != nil {
		return nil, fmt.Errorf("config: %w", err)
	}
	accounted := make(map[string]bool)
	facts := make(map[string]Fact)
	for _, name := range Facts {
		fact, ok := f.Facts[name]
		switch {
		case !ok:
			return nil, fmt.Errorf("fact %s is not stated", name)
		case fact.Cite == "":
			return nil, fmt.Errorf("fact %s has no citation", name)
		case fact.Want == nil:
			return nil, fmt.Errorf("fact %s has no want; null states that the model has none", name)
		}
		var want any
		if err := json.Unmarshal(fact.Want, &want); err != nil {
			return nil, fmt.Errorf("fact %s: %w", name, err)
		}
		facts[name] = Fact{Keys: fact.Keys, Want: want, Cite: fact.Cite}
		for _, k := range fact.Keys {
			if _, ok := raw[k]; !ok {
				return nil, fmt.Errorf("fact %s cites key %s, which the config lacks", name, k)
			}
			accounted[k] = true
		}
	}
	for _, name := range slices.Sorted(maps.Keys(f.Facts)) {
		if !slices.Contains(Facts, name) {
			return nil, fmt.Errorf("fact %s is not one of Facts", name)
		}
	}
	for _, k := range slices.Sorted(maps.Keys(f.Inert)) {
		switch _, ok := raw[k]; {
		case !ok:
			return nil, fmt.Errorf("inert key %s is not in the config", k)
		case accounted[k]:
			return nil, fmt.Errorf("inert key %s is also a fact's key", k)
		case f.Inert[k] == "":
			return nil, fmt.Errorf("inert key %s has no reason", k)
		}
		accounted[k] = true
	}
	for _, k := range slices.Sorted(maps.Keys(raw)) {
		if !accounted[k] {
			return nil, fmt.Errorf("config key %s is neither a fact's key nor inert", k)
		}
	}
	return &Entry{
		Name:     strings.TrimSuffix(filepath.Base(file), ".json"),
		Repo:     f.Repo,
		Revision: f.Revision,
		SHA256:   f.SHA256,
		Source:   f.Source,
		Config:   config,
		Facts:    facts,
		Inert:    f.Inert,
	}, nil
}

// A Reader returns the facts it reads from a config.json, keyed by the
// names in [Facts]. A fact it cannot read is absent from the map.
type Reader func(config []byte) (map[string]any, error)

// A State is the outcome of comparing one fact.
type State string

// The comparison states.
const (
	Equal   State = "equal"   // the reader's value is the entry's, or both are absent
	Differs State = "differs" // the reader's value is another one
	Missing State = "missing" // the reader has no value for a fact the model has
)

// A Row is one fact of one entry as a reader read it.
type Row struct {
	Entry, Fact string
	Want, Got   any // Got is nil when the reader has no value
	State       State
}

// Compare reads e's config with read and compares each fact with the
// entry's value, in [Facts] order. Values are compared as JSON, so an
// int and a float64 of the same value, or a float32 and the float64 it
// rounds from, are equal. A reader that returns a fact not in [Facts], or
// a value that does not encode as JSON, is an error.
func (e *Entry) Compare(read Reader) ([]Row, error) {
	got, err := read(e.Config)
	if err != nil {
		return nil, fmt.Errorf("resolvercorpus: %s: %w", e.Name, err)
	}
	for _, name := range slices.Sorted(maps.Keys(got)) {
		if !slices.Contains(Facts, name) {
			return nil, fmt.Errorf("resolvercorpus: %s: reader returned unknown fact %s", e.Name, name)
		}
	}
	var rows []Row
	for _, name := range Facts {
		want := e.Facts[name].Want
		row := Row{Entry: e.Name, Fact: name, Want: want}
		v, ok := got[name]
		switch {
		case !ok && want == nil:
			row.State = Equal
		case !ok:
			row.State = Missing
		default:
			c, err := canonical(v)
			if err != nil {
				return nil, fmt.Errorf("resolvercorpus: %s: fact %s: %w", e.Name, name, err)
			}
			row.Got = c
			row.State = Differs
			if reflect.DeepEqual(c, want) {
				row.State = Equal
			}
		}
		rows = append(rows, row)
	}
	return rows, nil
}

// canonical returns v as encoding/json decodes its encoding into an any.
func canonical(v any) (any, error) {
	data, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	var c any
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, err
	}
	return c, nil
}

// FormatStates formats rows as a states file: one "entry fact state" line
// per row, followed for a Differs row by the reader's value as JSON.
func FormatStates(rows []Row) []byte {
	var b bytes.Buffer
	for _, r := range rows {
		fmt.Fprintf(&b, "%s %s %s", r.Entry, r.Fact, r.State)
		if r.State == Differs {
			fmt.Fprintf(&b, " %s", jsonString(r.Got))
		}
		b.WriteByte('\n')
	}
	return b.Bytes()
}

// Changes compares rows with the pinned states file and returns one line
// per row whose state differs, or whose Differs value does, per row the
// file does not pin, and per pinned line no row matches. Blank lines and
// lines starting with # are ignored.
func Changes(pinned []byte, rows []Row) ([]string, error) {
	type key struct{ entry, fact string }
	want := make(map[key]State)
	value := make(map[key]string)
	var order []key
	sc := bufio.NewScanner(bytes.NewReader(pinned))
	for n := 1; sc.Scan(); n++ {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		f := strings.SplitN(line, " ", 4)
		if len(f) < 3 || (State(f[2]) == Differs) != (len(f) == 4) {
			return nil, fmt.Errorf("resolvercorpus: states line %d: want \"entry fact state\", and the value after differs", n)
		}
		k := key{f[0], f[1]}
		if _, ok := want[k]; ok {
			return nil, fmt.Errorf("resolvercorpus: states line %d: %s %s pinned twice", n, f[0], f[1])
		}
		want[k] = State(f[2])
		if len(f) == 4 {
			value[k] = f[3]
		}
		order = append(order, k)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("resolvercorpus: states: %w", err)
	}
	var out []string
	seen := make(map[key]bool)
	for _, r := range rows {
		k := key{r.Entry, r.Fact}
		seen[k] = true
		s, ok := want[k]
		switch {
		case !ok:
			out = append(out, fmt.Sprintf("%s %s: %s, not pinned", r.Entry, r.Fact, r.State))
		case s != r.State:
			out = append(out, fmt.Sprintf("%s %s: %s (want %s, got %s), pinned %s", r.Entry, r.Fact, r.State, jsonString(r.Want), jsonString(r.Got), s))
		case s == Differs && value[k] != jsonString(r.Got):
			out = append(out, fmt.Sprintf("%s %s: differs with %s, pinned differs with %s", r.Entry, r.Fact, jsonString(r.Got), value[k]))
		}
	}
	for _, k := range order {
		if !seen[k] {
			out = append(out, fmt.Sprintf("%s %s: pinned %s, no such row", k.entry, k.fact, want[k]))
		}
	}
	return out, nil
}

func jsonString(v any) string {
	data, err := json.Marshal(v)
	if err != nil {
		return fmt.Sprint(v)
	}
	return string(data)
}
