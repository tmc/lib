package stepreproducer

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

// A Row is one token row of a serving step: the token, the slot whose KV
// it reads and writes, its position, and whether it is a prompt row
// rather than a decode row.
type Row struct {
	Token  int32
	Slot   int
	Pos    int
	Prompt bool
}

// unknown marks a shadow position whose token is not known.
const unknown = -1

// A Shadow mirrors a KV cache in tokens: for each slot and position, the
// token whose K and V the cache holds there. The caller writes every
// step's rows to it and forgets positions the cache gets any other way,
// such as a prefix pool restore.
type Shadow struct {
	maxSeq int
	tokens [][]int32
}

// NewShadow returns a shadow of slots slots of maxSeq positions, all
// unknown.
func NewShadow(slots, maxSeq int) *Shadow {
	s := &Shadow{maxSeq: maxSeq, tokens: make([][]int32, slots)}
	for i := range s.tokens {
		s.tokens[i] = slices.Repeat([]int32{unknown}, maxSeq)
	}
	return s
}

// Write records rows as written to the cache. Rows outside the shadow
// are ignored.
func (s *Shadow) Write(rows []Row) {
	for _, r := range rows {
		if r.Slot >= 0 && r.Slot < len(s.tokens) && r.Pos >= 0 && r.Pos < s.maxSeq && r.Token >= 0 {
			s.tokens[r.Slot][r.Pos] = r.Token
		}
	}
}

// Forget marks positions [lo, hi) of slot as unknown.
func (s *Shadow) Forget(slot, lo, hi int) {
	if slot < 0 || slot >= len(s.tokens) {
		return
	}
	for i := max(lo, 0); i < min(hi, s.maxSeq); i++ {
		s.tokens[slot][i] = unknown
	}
}

// Prefix returns a copy of the first n tokens of slot, or an error if
// any of them is unknown.
func (s *Shadow) Prefix(slot, n int) ([]int32, error) {
	if slot < 0 || slot >= len(s.tokens) || n < 0 || n > s.maxSeq {
		return nil, fmt.Errorf("shadow: slot %d prefix %d out of range", slot, n)
	}
	p := s.tokens[slot][:n]
	if i := slices.Index(p, unknown); i >= 0 {
		return nil, fmt.Errorf("shadow: slot %d position %d has unknown contents", slot, i)
	}
	return slices.Clone(p), nil
}

// A group is a run of rows of one slot at consecutive positions: one
// reproducer row.
type group struct {
	slot, first, n int
	prompt, output bool
}

// groups groups rows into reproducer rows and marks those whose last row
// is an output. It refuses what a reproducer cannot describe: a
// multi-token decode run (speculative verify), two runs on one slot, or
// an output that is not the last row of its run.
func groups(rows []Row, outputs []int) ([]group, error) {
	var gs []group
	slots := map[int]bool{}
	for i := 0; i < len(rows); {
		j := i + 1
		for j < len(rows) && rows[j].Slot == rows[i].Slot && rows[j].Pos == rows[j-1].Pos+1 && rows[j].Prompt == rows[i].Prompt {
			j++
		}
		if !rows[i].Prompt && j-i > 1 {
			return nil, fmt.Errorf("%d decode rows on slot %d (speculative verify) are unsupported", j-i, rows[i].Slot)
		}
		if slots[rows[i].Slot] {
			return nil, fmt.Errorf("slot %d has two row runs", rows[i].Slot)
		}
		slots[rows[i].Slot] = true
		gs = append(gs, group{slot: rows[i].Slot, first: i, n: j - i, prompt: rows[i].Prompt})
		i = j
	}
	if !sort.IntsAreSorted(outputs) {
		return nil, errors.New("outputs are not in row order")
	}
	g := 0
	for k, o := range outputs {
		if k > 0 && o == outputs[k-1] {
			return nil, fmt.Errorf("output row %d repeated", o)
		}
		for g < len(gs) && gs[g].first+gs[g].n-1 < o {
			g++
		}
		if g == len(gs) || gs[g].first+gs[g].n-1 != o {
			return nil, fmt.Errorf("output row %d is not the last row of its run", o)
		}
		gs[g].output = true
	}
	return gs, nil
}

// Meta is what a reproducer records besides the batch. Its fields have
// the meaning of the [fr.Reproducer] fields of the same names.
type Meta struct {
	StepID      uint64
	KVSource    string
	KVFile      string
	KVHash      string
	GraphKey    uint64
	Eager       bool
	Kernels     []iket.ReproducerKernel
	WeightsHash string
	DType       string
	Settings    json.RawMessage
	StepTimeNs  int64
	Cause       string
	Tracing     bool
}

// Build returns the sealed reproducer of a step of rows with outputs,
// which index rows, and the slot each reproducer row ran on. Reproducer
// row i has Seq i, so a replay that runs row i on slot i lays the step
// out the same way. With fr.KVPrefill, each row's prefix is read from
// shadow.
func Build(rows []Row, outputs []int, shadow *Shadow, m Meta) (*iket.Reproducer, []int, error) {
	gs, err := groups(rows, outputs)
	if err != nil {
		return nil, nil, fmt.Errorf("reproducer: %w", err)
	}
	slots := make([]int, len(gs))
	r := &iket.Reproducer{
		Version:     iket.ReproducerVersion,
		StepID:      m.StepID,
		KVSource:    m.KVSource,
		KVFile:      m.KVFile,
		KVHash:      m.KVHash,
		GraphKey:    m.GraphKey,
		Eager:       m.Eager,
		Kernels:     m.Kernels,
		WeightsHash: m.WeightsHash,
		DType:       m.DType,
		Settings:    m.Settings,
		StepTimeNs:  m.StepTimeNs,
		Cause:       m.Cause,
		Tracing:     m.Tracing,
	}
	if m.Eager {
		r.GraphKey = 0
	}
	for i, g := range gs {
		slots[i] = g.slot
		row := iket.ReproducerRow{
			Kind:   iket.RowDecode,
			Seq:    uint32(i),
			Pos:    int32(rows[g.first].Pos),
			SeqLen: int32(rows[g.first].Pos + g.n),
			Output: g.output,
		}
		if g.prompt {
			row.Kind = iket.RowPrompt
		}
		for _, x := range rows[g.first : g.first+g.n] {
			row.Tokens = append(row.Tokens, x.Token)
		}
		if m.KVSource == iket.KVPrefill {
			if row.Prefix, err = shadow.Prefix(g.slot, int(row.Pos)); err != nil {
				return nil, nil, fmt.Errorf("reproducer: %w", err)
			}
		}
		r.Rows = append(r.Rows, row)
	}
	if r.InputHash, err = r.Digest(); err != nil {
		return nil, nil, err
	}
	return r, slots, nil
}

// A KVSpan is the KV a reproducer row reads before its step writes:
// positions [0, N) of Slot.
type KVSpan struct{ Slot, N int }

// Spans returns the KV span of each of r's rows, where row i runs on
// slot slots[i].
func Spans(r *iket.Reproducer, slots []int) []KVSpan {
	spans := make([]KVSpan, len(r.Rows))
	for i, row := range r.Rows {
		spans[i] = KVSpan{Slot: slots[i], N: int(row.Pos)}
	}
	return spans
}

// A KVRange is a run of N elements at offset Off of the K cache, and the
// same run of the V cache.
type KVRange struct{ Off, N int }

// KVRanges returns the cache ranges of spans in reproducer byte order:
// for each span, for each layer, positions [0, N) of the slot, in a cache
// of layout l, which must be bf16. The bytes of a range are its K elements,
// then its V elements, each a little-endian uint16.
func KVRanges(spans []KVSpan, l cudakv.Layout) ([]KVRange, error) {
	if err := l.Check(); err != nil {
		return nil, fmt.Errorf("kv ranges: %w", err)
	}
	if l.Codec != cudakv.BF16 {
		return nil, fmt.Errorf("kv ranges: %v cache, want bf16", l.Codec)
	}
	_, _, token, _ := l.Strides()
	var rs []KVRange
	for _, sp := range spans {
		if sp.N == 0 {
			continue
		}
		if sp.N < 0 || sp.N > l.Tokens {
			return nil, fmt.Errorf("kv ranges: slot %d span of %d positions, cache holds %d", sp.Slot, sp.N, l.Tokens)
		}
		for layer := range l.Layers {
			off, err := l.Index(sp.Slot, layer, 0, 0)
			if err != nil {
				return nil, fmt.Errorf("kv ranges: %w", err)
			}
			rs = append(rs, KVRange{Off: int(off), N: sp.N * int(token)})
		}
	}
	return rs, nil
}

// KVBytes returns the number of reproducer KV bytes of ranges.
func KVBytes(ranges []KVRange) int64 {
	var n int64
	for _, r := range ranges {
		n += int64(r.N) * 2 * 2
	}
	return n
}

// AppendKV appends the little-endian bytes of v to b.
func AppendKV(b []byte, v []uint16) []byte {
	for _, x := range v {
		b = binary.LittleEndian.AppendUint16(b, x)
	}
	return b
}

// DecodeKV decodes little-endian uint16 values from b into v and returns
// the rest of b.
func DecodeKV(v []uint16, b []byte) ([]byte, error) {
	if len(b) < 2*len(v) {
		return nil, fmt.Errorf("kv pages: %d bytes left, need %d", len(b), 2*len(v))
	}
	for i := range v {
		v[i] = binary.LittleEndian.Uint16(b[2*i:])
	}
	return b[2*len(v):], nil
}

// A Plan is how a replay runs a reproducer on a fresh step.
type Plan struct {
	// Slots is the replay slot of each reproducer row.
	Slots []int
	// Rebuild holds the prefill steps that rebuild the KV state from the
	// rows' prefixes, for fr.KVPrefill. They have no outputs.
	Rebuild [][]Row
	// Rows and Outputs are the step itself.
	Rows    []Row
	Outputs []int
}

// PlanReplay lays r out on a step of the given number of slots, giving
// row i slot i, and rebuilds its KV in prefill steps of at most chunk
// rows. It refuses a reproducer whose row i does not have Seq i, as
// Build writes them.
func PlanReplay(r *iket.Reproducer, slots, chunk int) (Plan, error) {
	if len(r.Rows) > slots {
		return Plan{}, fmt.Errorf("replay: %d reproducer rows, step has %d slots", len(r.Rows), slots)
	}
	if chunk <= 0 {
		return Plan{}, fmt.Errorf("replay: prefill chunk of %d rows", chunk)
	}
	var p Plan
	var pending []Row
	for i, row := range r.Rows {
		if row.Seq != uint32(i) {
			return Plan{}, fmt.Errorf("replay: row %d has seq %d", i, row.Seq)
		}
		p.Slots = append(p.Slots, i)
		prompt := row.Kind == iket.RowPrompt
		for j, tok := range row.Tokens {
			p.Rows = append(p.Rows, Row{Token: tok, Slot: i, Pos: int(row.Pos) + j, Prompt: prompt})
		}
		if row.Output {
			p.Outputs = append(p.Outputs, len(p.Rows)-1)
		}
		for j, tok := range row.Prefix {
			pending = append(pending, Row{Token: tok, Slot: i, Pos: j, Prompt: true})
			if len(pending) == chunk {
				p.Rebuild = append(p.Rebuild, pending)
				pending = nil
			}
		}
	}
	if len(pending) > 0 {
		p.Rebuild = append(p.Rebuild, pending)
	}
	return p, nil
}

// Load reads the bundle at path and returns its validated reproducer and
// its KV pages, if it carries them. It refuses a bundle whose recorded
// input or KV page hash does not match.
func Load(path string) (*iket.Reproducer, []byte, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	b, err := iket.ReadBundle(bytes.NewReader(data))
	if err != nil {
		return nil, nil, err
	}
	r, err := b.Reproducer()
	if err != nil {
		return nil, nil, err
	}
	var kv []byte
	if r.KVSource == iket.KVPages {
		kv = b.Files[r.KVFile]
	}
	return r, kv, nil
}

// A Report is the result of a replay: the captured step time and two
// blocks of replayed step times, from the same timer.
type Report struct {
	StepID     uint64 `json:"step_id"`
	InputHash  string `json:"input_hash"`
	KVSource   string `json:"kv_source"`
	Cause      string `json:"cause,omitempty"`
	Tracing    bool   `json:"captured_tracing"`
	CapturedNs int64  `json:"captured_ns"`
	// Blocks are the two blocks of replayed step times.
	Blocks [2][]int64 `json:"blocks_ns"`
	// MedianNs is the median of both blocks together, and AASpreadNs
	// the difference between the two blocks' medians.
	MedianNs   int64 `json:"median_ns"`
	AASpreadNs int64 `json:"aa_spread_ns"`
	// Reproduced reports whether the captured time lies within the A/A
	// spread of the replayed median.
	Reproduced bool `json:"reproduced"`
}

// NewReport returns the report of a replay of r, with no timings yet.
func NewReport(r *iket.Reproducer) *Report {
	return &Report{StepID: r.StepID, InputHash: r.InputHash, KVSource: r.KVSource, Cause: r.Cause, Tracing: r.Tracing, CapturedNs: r.StepTimeNs}
}

// Summarize fills rep's medians, spread and verdict from its blocks.
func Summarize(rep *Report) error {
	if len(rep.Blocks[0]) == 0 || len(rep.Blocks[1]) == 0 {
		return errors.New("replay: empty timing block")
	}
	a, b := median(rep.Blocks[0]), median(rep.Blocks[1])
	rep.AASpreadNs = abs(a - b)
	rep.MedianNs = median(append(slices.Clone(rep.Blocks[0]), rep.Blocks[1]...))
	rep.Reproduced = abs(rep.MedianNs-rep.CapturedNs) <= rep.AASpreadNs
	return nil
}

func median(v []int64) int64 {
	s := slices.Sorted(slices.Values(v))
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

func abs(x int64) int64 {
	if x < 0 {
		return -x
	}
	return x
}

// Settings is the settings snapshot a serving reproducer records: what a
// replay needs to build the same step.
type Settings struct {
	Slots       int                    `json:"slots"`
	IKETKernels bool                   `json:"iket_kernels"`
	Snapshot    servesettings.Snapshot `json:"snapshot"`
}

// NewSettings returns the encoded settings of a step of slots slots, with
// or without IKET compiled into its kernels, running snapshot. It drops
// the snapshot's generations, sources and timestamps, which change
// without changing the step.
func NewSettings(slots int, iketKernels bool, snapshot *servesettings.Snapshot) (json.RawMessage, error) {
	if snapshot == nil {
		return nil, errors.New("reproducer settings: nil snapshot")
	}
	s := Settings{Slots: slots, IKETKernels: iketKernels, Snapshot: *snapshot}
	s.Snapshot.Generation, s.Snapshot.ActivationGeneration = 0, 0
	s.Snapshot.Sources = nil
	s.Snapshot.UpdatedAt = time.Time{}
	s.Snapshot.WarmDurationMS = 0
	js, err := json.Marshal(s)
	if err != nil {
		return nil, fmt.Errorf("reproducer settings: %w", err)
	}
	return js, nil
}

// WeightsHash returns a "sha256:" model hash as the bare hex digest a
// reproducer records.
func WeightsHash(modelHash string) (string, error) {
	h, ok := strings.CutPrefix(modelHash, "sha256:")
	if !ok || len(h) != 64 {
		return "", fmt.Errorf("model hash %q is not a sha256 digest", modelHash)
	}
	return h, nil
}

// Diff names the hashed input fields in which got differs from want,
// comma-separated, for a refusal message, or returns "no field".
func Diff(want, got *iket.Reproducer) string {
	var d []string
	js := func(v any) string { b, _ := json.Marshal(v); return string(b) }
	if want.Version != got.Version {
		d = append(d, "version")
	}
	if js(want.Rows) != js(got.Rows) {
		d = append(d, "rows")
	}
	if want.KVHash != got.KVHash {
		d = append(d, "kv_hash")
	}
	if want.GraphKey != got.GraphKey || want.Eager != got.Eager {
		d = append(d, "graph_key")
	}
	if js(want.Kernels) != js(got.Kernels) {
		d = append(d, "kernels")
	}
	if want.WeightsHash != got.WeightsHash {
		d = append(d, "weights_hash")
	}
	if want.DType != got.DType {
		d = append(d, "dtype")
	}
	var a, b bytes.Buffer
	_ = json.Compact(&a, want.Settings)
	_ = json.Compact(&b, got.Settings)
	if a.String() != b.String() {
		d = append(d, "settings")
	}
	if len(d) == 0 {
		return "no field"
	}
	return strings.Join(d, ", ")
}
