package agenttrace

import (
	"encoding/json"
	"fmt"
	"io"
	"math/rand/v2"
)

// A Shape is a synthetic workload shape.
type Shape int

const (
	// DecodeHeavy is one agent per task with long outputs, short new
	// context each turn and no sub-agents.
	DecodeHeavy Shape = iota
	// Dynamic is a main agent that forks sub-agents sharing its prefix,
	// joins them, and compacts its context.
	Dynamic
	// PrefillHeavy is one agent per task that appends a long new context
	// each turn and generates short outputs.
	PrefillHeavy
	// LongSession is one long multi-turn conversation per task: see
	// [LongSessionConfig].
	LongSession
)

var shapeNames = []string{"decode-heavy", "dynamic", "prefill-heavy", "long-session"}

func (s Shape) String() string {
	if int(s) < len(shapeNames) {
		return shapeNames[s]
	}
	return fmt.Sprintf("Shape(%d)", int(s))
}

// ParseShape returns the shape named name.
func ParseShape(name string) (Shape, error) {
	for i, n := range shapeNames {
		if n == name {
			return Shape(i), nil
		}
	}
	return 0, fmt.Errorf("unknown shape %q", name)
}

// A SynthConfig configures [Generate].
type SynthConfig struct {
	Shape     Shape
	Tasks     int
	Seed      uint64
	BlockSize int // tokens per block; 0 means 64, or 16 for LongSession
	// NoParentPrefix starts each sub-agent's prompt without its parent's
	// prefix, as if the fork had no parent link.
	NoParentPrefix bool
	// LongSession sets the LongSession shape's parameters; nil means
	// [DefaultLongSession].
	LongSession *LongSessionConfig
}

type synthEvent struct {
	Type          string     `json:"type"`
	MaxTokens     int        `json:"max_tokens,omitempty"`
	PromptRuns    [][]uint64 `json:"recorded_prompt_block_runs,omitempty"`
	OutputRuns    [][]uint64 `json:"recorded_output_block_runs,omitempty"`
	SourceT       *float64   `json:"source_t_s,omitempty"`
	SourceAPITime *float64   `json:"source_api_time_s,omitempty"`
	Seconds       *float64   `json:"seconds,omitempty"`
	Actor         string     `json:"actor,omitempty"`
}

type synthMeta struct {
	Kind          string  `json:"kind"`
	Parent        *string `json:"parent"`
	BranchVersion int     `json:"branch_version"`
}

type synthTrace struct {
	SchemaVersion int          `json:"schema_version"`
	TraceID       string       `json:"trace_id"`
	Events        []synthEvent `json:"events"`
	Metadata      synthMeta    `json:"metadata"`
}

type synthRef struct {
	TraceID    string `json:"trace_id"`
	EventIndex int    `json:"event_index"`
}

type synthDep struct {
	Before synthRef `json:"before"`
	After  synthRef `json:"after"`
}

type synthBlockSpec struct {
	BlockSize int    `json:"block_size"`
	Seed      uint64 `json:"seed"`
}

type synthTask struct {
	SchemaVersion  int           `json:"schema_version"`
	TraceID        string        `json:"trace_id"`
	CacheSaltScope string        `json:"cache_salt_scope"`
	Traces         []*synthTrace `json:"traces"`
	Dependencies   []synthDep    `json:"dependencies"`
	StartOffset    float64       `json:"start_offset_s"`
	Metadata       struct {
		BlockTokens synthBlockSpec `json:"block_tokens"`
		Shape       string         `json:"synthetic_shape"`
	} `json:"metadata"`
}

// synth builds one task. Block ids are allocated from next, so every
// block of a task is distinct unless deliberately shared.
type synth struct {
	rng  *rand.Rand
	next uint64
	task synthTask
	cfg  SynthConfig
	// prompts holds, per agent, each generate's prompt as block ids, as
	// built rather than as written.
	prompts map[string][][]uint64
	// conv is the conversation plan of a LongSession task.
	conv conversation
}

func (s *synth) blocks(n int) []uint64 {
	ids := make([]uint64, n)
	for i := range ids {
		ids[i] = s.next
		s.next++
	}
	return ids
}

// runs compresses block ids into [first, count] runs.
func runsOf(ids []uint64) [][]uint64 {
	var out [][]uint64
	for _, id := range ids {
		if n := len(out); n > 0 && out[n-1][0]+out[n-1][1] == id {
			out[n-1][1]++
			continue
		}
		out = append(out, []uint64{id, 1})
	}
	return out
}

// agent is a synthetic agent under construction.
type agent struct {
	s       *synth
	tr      *synthTrace
	prompt  []uint64 // current context, as block ids
	t       float64  // recorded clock
	version int
}

func (s *synth) agent(id, kind string, parent *agent, t float64) *agent {
	tr := synthTrace{SchemaVersion: 2, TraceID: id, Metadata: synthMeta{Kind: kind}}
	if parent != nil {
		p := parent.tr.TraceID
		tr.Metadata.Parent = &p
	}
	s.task.Traces = append(s.task.Traces, &tr)
	return &agent{s: s, tr: &tr, t: t}
}

// generate appends a generate of the current context plus extra new blocks
// and returns its event index.
func (a *agent) generate(extra, output int) int {
	a.prompt = append(a.prompt, a.s.blocks(extra)...)
	a.s.prompts[a.tr.TraceID] = append(a.s.prompts[a.tr.TraceID], append([]uint64(nil), a.prompt...))
	bs := a.s.blockSize()
	out := a.s.blocks((output + bs - 1) / bs)
	api := 0.2 + float64(output)/200
	t := a.t
	a.tr.Events = append(a.tr.Events, synthEvent{
		Type: "generate", MaxTokens: output,
		PromptRuns: runsOf(a.prompt), OutputRuns: runsOf(out),
		SourceT: &t, SourceAPITime: &api,
	})
	a.t += api
	// The assistant turn enters the next prompt as fresh blocks, as in
	// the recorded Claude Code traces: outputs never reappear verbatim.
	a.prompt = append(a.prompt, a.s.blocks((output+bs-1)/bs)...)
	return len(a.tr.Events) - 1
}

func (a *agent) wait(seconds float64, actor string) {
	a.tr.Events = append(a.tr.Events, synthEvent{Type: "wait", Seconds: &seconds, Actor: actor})
	a.t += seconds
}

// compact replaces the context by its first keep blocks and a fresh
// summary of summary blocks, and starts a new branch version.
func (a *agent) compact(keep, summary int) {
	a.prompt = append(a.prompt[:keep:keep], a.s.blocks(summary)...)
	a.version++
	a.tr.Metadata.BranchVersion = a.version
}

func (s *synth) blockSize() int { return s.cfg.blockSize() }

func (cfg *SynthConfig) blockSize() int {
	if cfg.BlockSize > 0 {
		return cfg.BlockSize
	}
	if cfg.Shape == LongSession {
		return 16
	}
	return 64
}

func (s *synth) between(lo, hi int) int { return lo + s.rng.IntN(hi-lo+1) }

func (s *synth) build(i int) {
	const system = 8 // shared system-prompt blocks
	s.task.SchemaVersion = 3
	s.task.TraceID = fmt.Sprintf("%s-%04d", s.cfg.Shape, i)
	s.task.CacheSaltScope = "task"
	s.task.Dependencies = []synthDep{}
	s.task.Metadata.BlockTokens = synthBlockSpec{BlockSize: s.blockSize(), Seed: s.rng.Uint64()}
	s.task.Metadata.Shape = s.cfg.Shape.String()
	sys := s.blocks(system)
	switch s.cfg.Shape {
	case DecodeHeavy:
		m := s.agent("main", "main", nil, 0)
		m.prompt = sys
		for turn := range 6 {
			if turn > 0 {
				m.wait(float64(s.between(1, 3)), "tool")
			}
			m.generate(s.between(1, 2), s.between(256, 512))
		}
	case PrefillHeavy:
		m := s.agent("main", "main", nil, 0)
		m.prompt = sys
		for turn := range 6 {
			if turn > 0 {
				m.wait(float64(s.between(1, 3)), "tool")
			}
			m.generate(s.between(6, 10), s.between(16, 32))
		}
	case Dynamic:
		m := s.agent("main", "main", nil, 0)
		m.prompt = sys
		var fork int
		for turn := range 3 {
			if turn > 0 {
				m.wait(1, "tool")
			}
			fork = m.generate(s.between(1, 3), s.between(32, 96))
		}
		// Two sub-agents start after the fork turn and share its prompt.
		forkPrompt := m.tr.Events[fork].PromptRuns
		forkEnd := m.t
		var ends []synthRef
		for c := range 2 {
			ch := s.agent(fmt.Sprintf("sa:%d", c), "subagent", m, forkEnd)
			if !s.cfg.NoParentPrefix {
				for _, r := range forkPrompt {
					for id := r[0]; id < r[0]+r[1]; id++ {
						ch.prompt = append(ch.prompt, id)
					}
				}
			} else {
				ch.prompt = s.blocks(int(RunBlocks(toRuns(forkPrompt))))
			}
			last := 0
			for turn := range 3 {
				if turn > 0 {
					ch.wait(1, "tool")
				}
				last = ch.generate(s.between(1, 2), s.between(32, 64))
			}
			s.task.Dependencies = append(s.task.Dependencies,
				synthDep{Before: synthRef{"main", fork}, After: synthRef{ch.tr.TraceID, 0}})
			ends = append(ends, synthRef{ch.tr.TraceID, last})
			m.t = max(m.t, ch.t)
		}
		// The main agent waits for both, then compacts and goes on.
		m.wait(1, "tool")
		joined := len(m.tr.Events)
		for _, e := range ends {
			s.task.Dependencies = append(s.task.Dependencies, synthDep{Before: e, After: synthRef{"main", joined}})
		}
		m.generate(2, s.between(32, 96))
		m.compact(system, 2)
		for range 2 {
			m.wait(1, "tool")
			m.generate(s.between(1, 3), s.between(32, 96))
		}
	case LongSession:
		s.longSession(sys)
	}
}

// Generate writes cfg.Tasks synthetic tasks of cfg.Shape to w in the
// trace format, one task per line. The same configuration always writes
// the same bytes.
func Generate(w io.Writer, cfg SynthConfig) error {
	if cfg.Shape == LongSession {
		if err := cfg.longSession().validate(); err != nil {
			return err
		}
	}
	for _, s := range synthesize(cfg) {
		b, err := json.Marshal(&s.task)
		if err != nil {
			return err
		}
		if _, err := w.Write(append(b, '\n')); err != nil {
			return err
		}
	}
	return nil
}

func synthesize(cfg SynthConfig) []*synth {
	rng := rand.New(rand.NewPCG(cfg.Seed, uint64(cfg.Shape)))
	var convs []conversation
	if cfg.Shape == LongSession {
		convs = planConversations(rng, cfg.longSession(), cfg.blockSize(), cfg.Tasks)
	}
	var out []*synth
	for i := range cfg.Tasks {
		s := &synth{rng: rng, cfg: cfg, prompts: map[string][][]uint64{}}
		if convs != nil {
			s.conv = convs[i]
		}
		s.build(i)
		out = append(out, s)
	}
	return out
}

func toRuns(raw [][]uint64) []Run {
	out := make([]Run, len(raw))
	for i, r := range raw {
		out[i] = Run{r[0], r[1]}
	}
	return out
}
