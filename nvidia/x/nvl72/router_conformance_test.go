package nvl72

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"testing"
)

// The router conformance vectors in testdata/conformance are described in
// its README.md. routerVectors is their source:
// TestRouterVectorsCurrent checks that the files are exactly what it
// encodes, and NVL72_CONFORMANCE_OUT=dir writes them to dir.

type routerVectorFile struct {
	Format  string       `json:"format"`
	Version int          `json:"version"`
	Op      string       `json:"op"`
	Cases   []routerCase `json:"cases"`
}

type routerCase struct {
	Name       string     `json:"name"`
	Provenance string     `json:"provenance"` // hand, hand-experts or implementation
	NumExperts int        `json:"num_experts"`
	NumGroups  int        `json:"num_groups"`
	TopGroups  int        `json:"top_groups"`
	TopK       int        `json:"top_k"`
	Scoring    string     `json:"scoring"`
	Logits     [][]string `json:"logits"`
	Biases     []string   `json:"biases,omitempty"`
	Want       routerWant `json:"want"`
}

type routerWant struct {
	Error   string     `json:"error,omitempty"`
	Experts [][]int    `json:"experts,omitempty"`
	Weights [][]string `json:"weights,omitempty"`
}

type routerManifest struct {
	Format  string                `json:"format"`
	Version int                   `json:"version"`
	Files   []routerManifestEntry `json:"files"`
}

type routerManifestEntry struct {
	Name   string `json:"name"`
	Op     string `json:"op"`
	Cases  int    `json:"cases"`
	SHA256 string `json:"sha256"`
}

const routerVectorFormat = "nvl72-moe-router-conformance"

func f32bits(f float32) string { return fmt.Sprintf("0x%08x", math.Float32bits(f)) }

func f32parse(s string) (float32, error) {
	u, err := strconv.ParseUint(s, 0, 32)
	if err != nil {
		return 0, fmt.Errorf("float32 bits %q: %w", s, err)
	}
	return math.Float32frombits(uint32(u)), nil
}

func f32bitsAll(fs []float32) []string {
	out := make([]string, len(fs))
	for i, f := range fs {
		out[i] = f32bits(f)
	}
	return out
}

var scoringNames = map[string]RouterScoringMode{
	RouterSigmoidBiasFree.String(): RouterSigmoidBiasFree,
	RouterSoftmaxTopK.String():     RouterSoftmaxTopK,
	RouterSinkhornKnopp.String():   RouterSinkhornKnopp,
}

func runRouterCase(c routerCase) (routerWant, error) {
	mode, ok := scoringNames[c.Scoring]
	if !ok {
		return routerWant{}, fmt.Errorf("unknown scoring %q", c.Scoring)
	}
	cfg := MoERouterConfig{NumExperts: c.NumExperts, NumGroups: c.NumGroups, TopGroups: c.TopGroups, TopK: c.TopK, Scoring: mode}
	logits := make([][]float32, len(c.Logits))
	for t, row := range c.Logits {
		for _, s := range row {
			v, err := f32parse(s)
			if err != nil {
				return routerWant{}, err
			}
			logits[t] = append(logits[t], v)
		}
	}
	var biases []float32
	for _, s := range c.Biases {
		v, err := f32parse(s)
		if err != nil {
			return routerWant{}, err
		}
		biases = append(biases, v)
	}
	p, err := ComputeRoutingPlan(cfg, logits, biases, 1)
	if errors.Is(err, ErrNonFiniteRouterInput) {
		return routerWant{Error: "non_finite"}, nil
	}
	if err != nil {
		return routerWant{}, err
	}
	w := routerWant{Experts: p.SelectedExperts}
	for _, ws := range p.SelectedWeights {
		w.Weights = append(w.Weights, f32bitsAll(ws))
	}
	return w, nil
}

// tokenRow returns one token's logits: fill everywhere, with set applied.
func tokenRow(n int, fill float32, set map[int]float32) []string {
	x := make([]float32, n)
	for i := range x {
		x[i] = fill
	}
	for i, v := range set {
		x[i] = v
	}
	return f32bitsAll(x)
}

func handWant(experts [][]int, weights ...[]float32) routerWant {
	w := routerWant{Experts: experts}
	for _, ws := range weights {
		w.Weights = append(w.Weights, f32bitsAll(ws))
	}
	return w
}

func routerVectors() routerVectorFile {
	const E = 32
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	softmax, sigmoid, sinkhorn := RouterSoftmaxTopK.String(), RouterSigmoidBiasFree.String(), RouterSinkhornKnopp.String()
	rc := func(name, scoring string, groups, topGroups, topK int, logits [][]string, want routerWant) routerCase {
		return routerCase{Name: name, Provenance: "hand", NumExperts: E, NumGroups: groups, TopGroups: topGroups, TopK: topK,
			Scoring: scoring, Logits: logits, Want: want}
	}
	ramp := make(map[int]float32)
	for i := range E {
		ramp[i] = float32(i) * 0.125
	}
	distinct := rc("distinct scores", softmax, 1, 1, 2, [][]string{tokenRow(E, 0, ramp)}, routerWant{})
	distinct.Provenance = "implementation"
	var err error
	if distinct.Want, err = runRouterCase(distinct); err != nil {
		panic(err)
	}
	if !slices.Equal(distinct.Want.Experts[0], []int{31, 30}) {
		panic(fmt.Sprintf("distinct scores selected %v, hand value [31 30]", distinct.Want.Experts[0]))
	}

	tieInside := rc("tie inside the selection keeps index order", softmax, 1, 1, 3,
		[][]string{tokenRow(E, 0, map[int]float32{20: 1, 7: 1, 30: 3})}, routerWant{Experts: [][]int{{30, 7, 20}}})
	tieInside.Provenance = "hand-experts"

	biased := rc("bias breaks a tie and does not weight", sigmoid, 1, 1, 2, [][]string{tokenRow(E, 0, nil)}, handWant([][]int{{31, 0}}, []float32{0.5, 0.5}))
	biased.Biases = tokenRow(E, 0, map[int]float32{31: 0.25})
	nanBias := rc("NaN bias", sigmoid, 1, 1, 1, [][]string{tokenRow(E, 0, nil)}, routerWant{Error: "non_finite"})
	nanBias.Biases = tokenRow(E, 0, map[int]float32{3: nan})

	return routerVectorFile{
		Format: routerVectorFormat, Version: 1, Op: "moe_route",
		Cases: []routerCase{
			rc("all scores equal", softmax, 1, 1, 4, [][]string{tokenRow(E, 0, nil)},
				handWant([][]int{{0, 1, 2, 3}}, []float32{0.25, 0.25, 0.25, 0.25})),
			rc("tie at the top-k boundary", softmax, 1, 1, 2, [][]string{tokenRow(E, 0, map[int]float32{9: 2, 5: 2, 3: 2})},
				handWant([][]int{{3, 5}}, []float32{0.5, 0.5})),
			tieInside,
			rc("group tie goes to the lower group", sigmoid, 4, 1, 2,
				[][]string{tokenRow(E, 0, map[int]float32{8: 1, 9: 1, 16: 1, 17: 1})},
				handWant([][]int{{8, 9}}, []float32{0.5, 0.5})),
			rc("all scores equal, sinkhorn", sinkhorn, 1, 1, 2, [][]string{tokenRow(E, 0, nil), tokenRow(E, 0, nil)},
				handWant([][]int{{0, 1}, {0, 1}}, []float32{0.5, 0.5}, []float32{0.5, 0.5})),
			rc("group limit excludes a higher expert", sigmoid, 4, 1, 2,
				[][]string{tokenRow(E, 0, map[int]float32{0: 1.5, 8: 1, 9: 1})},
				handWant([][]int{{8, 9}}, []float32{0.5, 0.5})),
			biased,
			distinct,
			rc("NaN logit", softmax, 1, 1, 2, [][]string{tokenRow(E, 0, map[int]float32{0: nan})}, routerWant{Error: "non_finite"}),
			rc("NaN logit after the running best", sigmoid, 1, 1, 1, [][]string{tokenRow(E, 0, map[int]float32{31: nan})}, routerWant{Error: "non_finite"}),
			rc("+Inf logit", sigmoid, 1, 1, 1, [][]string{tokenRow(E, 0, map[int]float32{4: inf})}, routerWant{Error: "non_finite"}),
			nanBias,
		},
	}
}

// encodeRouterVectors returns the vector file and manifest, by name. A
// case with a nil Weights wants only experts checked, so its weights are
// filled from the implementation.
func encodeRouterVectors(t *testing.T) map[string][]byte {
	t.Helper()
	f := routerVectors()
	for i, c := range f.Cases {
		got, err := runRouterCase(c)
		if err != nil {
			t.Fatalf("%s: %v", c.Name, err)
		}
		if c.Want.Error == "" && c.Want.Weights == nil {
			c.Want.Weights = got.Weights
			f.Cases[i] = c
		}
		if !reflect.DeepEqual(got, c.Want) {
			t.Errorf("%s: implementation gives %s, %s value %s", c.Name, jsonString(got), c.Provenance, jsonString(c.Want))
		}
	}
	data, err := json.MarshalIndent(f, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	data = append(data, '\n')
	m := routerManifest{Format: routerVectorFormat, Version: 1, Files: []routerManifestEntry{
		{Name: "moe_route.json", Op: f.Op, Cases: len(f.Cases), SHA256: fmt.Sprintf("%x", sha256.Sum256(data))},
	}}
	md, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	return map[string][]byte{"moe_route.json": data, "manifest.json": append(md, '\n')}
}

const routerVectorDir = "testdata/conformance"

// TestRouterVectors reads the vectors through the manifest, as another
// implementation would, checks every digest, and runs every case.
func TestRouterVectors(t *testing.T) {
	data, err := os.ReadFile(filepath.Join(routerVectorDir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	var m routerManifest
	if err := strictDecode(data, &m); err != nil {
		t.Fatalf("manifest: %v", err)
	}
	if m.Format != routerVectorFormat || m.Version != 1 {
		t.Fatalf("manifest format %q version %d", m.Format, m.Version)
	}
	listed := []string{"README.md", "manifest.json"}
	ran := 0
	for _, e := range m.Files {
		listed = append(listed, e.Name)
		data, err := os.ReadFile(filepath.Join(routerVectorDir, e.Name))
		if err != nil {
			t.Fatal(err)
		}
		if got := fmt.Sprintf("%x", sha256.Sum256(data)); got != e.SHA256 {
			t.Errorf("%s: sha256 %s, manifest says %s", e.Name, got, e.SHA256)
		}
		var f routerVectorFile
		if err := strictDecode(data, &f); err != nil {
			t.Fatalf("%s: %v", e.Name, err)
		}
		if f.Format != routerVectorFormat || f.Version != 1 || f.Op != e.Op || len(f.Cases) != e.Cases {
			t.Fatalf("%s: header disagrees with the manifest", e.Name)
		}
		for _, c := range f.Cases {
			got, err := runRouterCase(c)
			if err != nil {
				t.Errorf("%s: %v", c.Name, err)
				continue
			}
			if !reflect.DeepEqual(got, c.Want) {
				t.Errorf("%s:\n got %s\nwant %s", c.Name, jsonString(got), jsonString(c.Want))
			}
			ran++
		}
	}
	ents, err := os.ReadDir(routerVectorDir)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range ents {
		if !slices.Contains(listed, d.Name()) {
			t.Errorf("%s is not in the manifest", d.Name())
		}
	}
	if ran == 0 {
		t.Fatal("no cases ran")
	}
}

// TestRouterVectorsCurrent checks that the files in testdata are what
// routerVectors encodes, and that every hand value matches the
// implementation. NVL72_CONFORMANCE_OUT=dir writes the files to dir.
func TestRouterVectorsCurrent(t *testing.T) {
	files := encodeRouterVectors(t)
	if dir := os.Getenv("NVL72_CONFORMANCE_OUT"); dir != "" {
		for name, data := range files {
			if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	for name, want := range files {
		got, err := os.ReadFile(filepath.Join(routerVectorDir, name))
		if err != nil {
			t.Error(err)
			continue
		}
		if !bytes.Equal(got, want) {
			t.Errorf("%s differs from routerVectors; regenerate with NVL72_CONFORMANCE_OUT", name)
		}
	}
}

func strictDecode(data []byte, v any) error {
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	return d.Decode(v)
}

func jsonString(v any) string {
	data, err := json.Marshal(v)
	if err != nil {
		return err.Error()
	}
	return string(data)
}
