package servebenchcmd

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"hash"
	"math"
	"math/rand/v2"
	"os"
	"strconv"
	"strings"
)

// A Workload describes the traffic of a run.
//
// Hash is the SHA-256 of the request bodies, with an empty model name,
// that the workload sends at repeat 0: each point's warmup prompts, then
// its measured prompts, in point order. It identifies the workload
// definition (the flags other than -repeat, and the prompt generator), so
// the repeats of one ABBA run share it. The prompts a run actually sent
// are identified per point by Point.PromptSet.
type Workload struct {
	API         string    `json:"api"` // "chat" or "completions"
	Seed        uint64    `json:"seed"`
	Repeat      int       `json:"repeat"`
	N           int       `json:"n"`      // measured requests per point
	Warmup      int       `json:"warmup"` // unmeasured requests before each point
	PromptLen   string    `json:"prompt_len"`
	OutputLen   string    `json:"output_len"`
	Dataset     string    `json:"dataset,omitempty"`
	DatasetHash string    `json:"dataset_sha256,omitempty"`
	Temperature float64   `json:"temperature"`
	TopP        float64   `json:"top_p,omitempty"` // 0 omits top_p from requests
	IgnoreEOS   bool      `json:"ignore_eos"`
	Concurrency []int     `json:"concurrency"`
	Arrival     string    `json:"arrival,omitempty"` // "closed" (default) or "poisson" (open-loop)
	Rate        float64   `json:"rate,omitempty"`
	Rates       []float64 `json:"rates,omitempty"` // per-point open-loop request rates (req/s)
	SLOTTFT     float64   `json:"slo_ttft_s"`
	SLOTPOT     float64   `json:"slo_tpot_s"`
	Hash        string    `json:"sha256"`
}

// A prompt is one request of the workload.
type prompt struct {
	Text      string `json:"prompt"`
	MaxTokens int    `json:"max_tokens"`
	words     int
}

// A dist is a seeded integer distribution.
type dist struct {
	kind string
	a, b float64
}

func parseDist(s string) (dist, error) {
	f := strings.Split(s, ":")
	num := func(t string) (float64, error) {
		v, err := strconv.ParseFloat(t, 64)
		if err != nil || v < 0 {
			return 0, fmt.Errorf("bad length %q in %q", t, s)
		}
		return v, nil
	}
	switch {
	case len(f) == 1:
		v, err := num(f[0])
		return dist{kind: "fixed", a: v}, err
	case len(f) == 3 && (f[0] == "uniform" || f[0] == "normal"):
		a, err := num(f[1])
		if err != nil {
			return dist{}, err
		}
		b, err := num(f[2])
		if err != nil {
			return dist{}, err
		}
		if f[0] == "uniform" && b < a {
			return dist{}, fmt.Errorf("bad range %q", s)
		}
		return dist{kind: f[0], a: a, b: b}, nil
	}
	return dist{}, fmt.Errorf("bad distribution %q: want N, uniform:LO:HI or normal:MEAN:SD", s)
}

func (d dist) draw(r *rand.Rand) int {
	var v float64
	switch d.kind {
	case "fixed":
		v = d.a
	case "uniform":
		v = d.a + r.Float64()*(d.b-d.a+1)
		v = math.Floor(v)
	case "normal":
		v = math.Round(d.a + r.NormFloat64()*d.b)
	}
	return max(1, int(v))
}

// words is the vocabulary of synthetic prompts: common English words,
// each a single token in the Llama 3 and Qwen 2 tokenizers when preceded
// by a space.
var words = strings.Fields(`the of and to in is for on that with as was at by
it from be this are or an have not which but one all can has more were
their will about when there would so been if into other its time some
than only what out new also first two after use like may most over such
these used any many then them made well work part life where world through
just make back each between how year good much state both own long day
even under high same last great water small house city while place found
three right old head point form school power area might home before light
number land side group air line end order still major hand left age word
people high case set name known since child family music game book river`)

// A promptSet is the prompts of one load point.
type promptSet struct {
	warm     []prompt // sent before the point, not measured
	measured []prompt
}

// syntheticSets draws the prompt sets of a run with the given number of
// load points. Each point's warmup and measured prompts come from their
// own generator, seeded by seed, repeat, point index and role, so no two
// sets of one run, or of two repeats, are the same. Each prompt starts
// with a number unique within the run, so no two prompts of a run share a
// prefix longer than that number's leading digits.
func syntheticSets(seed uint64, repeat, points, warmup, n int, plen, olen dist) []promptSet {
	sets := make([]promptSet, points)
	for k := range sets {
		first := k * (n + warmup)
		sets[k] = promptSet{
			measured: syntheticPrompts(setRand(seed, repeat, k, "measured"), first, n, plen, olen),
			warm:     syntheticPrompts(setRand(seed, repeat, k, "warmup"), first+n, warmup, plen, olen),
		}
	}
	return sets
}

// setRand returns the generator of one prompt set.
func setRand(seed uint64, repeat, point int, role string) *rand.Rand {
	sum := sha256.Sum256(fmt.Appendf(nil, "servebench seed=%d repeat=%d point=%d role=%s", seed, repeat, point, role))
	return rand.New(rand.NewPCG(binary.LittleEndian.Uint64(sum[0:]), binary.LittleEndian.Uint64(sum[8:])))
}

// syntheticPrompts draws n prompts from r. Prompt i starts with the
// number first+i.
func syntheticPrompts(r *rand.Rand, first, n int, plen, olen dist) []prompt {
	ps := make([]prompt, n)
	for i := range ps {
		k := plen.draw(r)
		var b strings.Builder
		fmt.Fprintf(&b, "%d", first+i)
		for range k - 1 {
			b.WriteByte(' ')
			b.WriteString(words[r.IntN(len(words))])
		}
		ps[i] = prompt{Text: b.String(), MaxTokens: olen.draw(r), words: k}
	}
	return ps
}

// datasetSets returns the prompt sets of a run over a dataset: at every
// point the first warmup prompts warm the server and the rest are
// measured. Every point sends the same prompts, so an engine's prefix
// cache can serve all points after the first; the prefix-cache check is
// what guards such a run.
func datasetSets(ps []prompt, points, warmup int) ([]promptSet, error) {
	if len(ps) <= warmup {
		return nil, fmt.Errorf("dataset has %d prompts, need more than -warmup %d", len(ps), warmup)
	}
	sets := make([]promptSet, points)
	for k := range sets {
		sets[k] = promptSet{warm: ps[:warmup], measured: ps[warmup:]}
	}
	return sets, nil
}

// distinctSets reports an error if any prompt text appears twice among
// the prompts of sets, warmup and measured.
func distinctSets(sets []promptSet) error {
	type where struct {
		point int
		role  string
		index int
	}
	seen := map[string]where{}
	for k, s := range sets {
		for _, x := range []struct {
			role string
			ps   []prompt
		}{{"warmup", s.warm}, {"measured", s.measured}} {
			for i, p := range x.ps {
				if w, ok := seen[p.Text]; ok {
					return fmt.Errorf("point %d %s prompt %d repeats point %d %s prompt %d", k, x.role, i, w.point, w.role, w.index)
				}
				seen[p.Text] = where{k, x.role, i}
			}
		}
	}
	return nil
}

// readDataset reads JSON Lines prompts and the file's SHA-256.
func readDataset(name string) ([]prompt, string, error) {
	data, err := os.ReadFile(name)
	if err != nil {
		return nil, "", err
	}
	sum := sha256.Sum256(data)
	var ps []prompt
	sc := bufio.NewScanner(bytes.NewReader(data))
	sc.Buffer(nil, 64<<20)
	for line := 1; sc.Scan(); line++ {
		if len(bytes.TrimSpace(sc.Bytes())) == 0 {
			continue
		}
		var p prompt
		if err := json.Unmarshal(sc.Bytes(), &p); err != nil {
			return nil, "", fmt.Errorf("%s:%d: %w", name, line, err)
		}
		if p.Text == "" || p.MaxTokens <= 0 {
			return nil, "", fmt.Errorf("%s:%d: need prompt and positive max_tokens", name, line)
		}
		p.words = len(strings.Fields(p.Text))
		ps = append(ps, p)
	}
	if len(ps) == 0 {
		return nil, "", fmt.Errorf("%s: no prompts", name)
	}
	return ps, hex.EncodeToString(sum[:]), nil
}

// body returns the request body for p. The model field is the only part
// that may differ between engines; it is excluded from the workload hash.
func (w *Workload) body(model string, p prompt) []byte {
	m := map[string]any{
		"model":          model,
		"max_tokens":     p.MaxTokens,
		"temperature":    w.Temperature,
		"stream":         true,
		"stream_options": map[string]any{"include_usage": true},
	}
	if w.TopP > 0 {
		m["top_p"] = w.TopP
	}
	if w.IgnoreEOS {
		m["ignore_eos"] = true
		m["min_tokens"] = p.MaxTokens
	}
	if w.API == "chat" {
		m["messages"] = []map[string]string{{"role": "user", "content": p.Text}}
	} else {
		m["prompt"] = p.Text
	}
	b, err := json.Marshal(m)
	if err != nil {
		panic(err) // map of plain values always marshals
	}
	return b
}

// hash sets w.Hash from the prompt sets of repeat 0.
func (w *Workload) hash(sets []promptSet) {
	h := sha256.New()
	for _, s := range sets {
		w.writeBodies(h, s.warm)
		w.writeBodies(h, s.measured)
	}
	w.Hash = hex.EncodeToString(h.Sum(nil))
}

// setHash returns the SHA-256 of the request bodies of ps, with an empty
// model name.
func (w *Workload) setHash(ps []prompt) string {
	h := sha256.New()
	w.writeBodies(h, ps)
	return hex.EncodeToString(h.Sum(nil))
}

func (w *Workload) writeBodies(h hash.Hash, ps []prompt) {
	for _, p := range ps {
		h.Write(w.body("", p))
		h.Write([]byte{'\n'})
	}
}
