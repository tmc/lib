package agenttrace

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
)

// A Kind is the type of an [Event].
type Kind int

const (
	KindGenerate Kind = iota
	KindWait
	KindAppendMessage
	KindReplaceContext
)

var kindNames = map[string]Kind{
	"generate":        KindGenerate,
	"wait":            KindWait,
	"append_message":  KindAppendMessage,
	"replace_context": KindReplaceContext,
}

func (k Kind) String() string {
	for name, v := range kindNames {
		if v == k {
			return name
		}
	}
	return fmt.Sprintf("Kind(%d)", int(k))
}

// A Run is a run of Count consecutive block ids starting at First.
type Run struct {
	First, Count uint64
}

// RunBlocks returns the number of blocks in runs.
func RunBlocks(runs []Run) uint64 {
	var n uint64
	for _, r := range runs {
		n += r.Count
	}
	return n
}

// An Event is one step of an agent.
//
// A generate event is a model request. Its prompt is PromptTokens,
// PromptRuns (expanded by [Blocks]) or, when both are empty, the agent's
// current messages. A wait event is tool or user time. An append_message
// event appends Messages[0] to the agent's messages and a replace_context
// event replaces them with Messages.
type Event struct {
	Kind Kind

	// Generate.
	MaxTokens    int
	PromptTokens []int
	OutputTokens []int
	PromptRuns   []Run
	// PromptLen, when positive, cuts PromptRuns' expansion to that many
	// tokens of the trace's block size, and to the same fraction of the
	// last block when the replay expands blocks to fewer tokens.
	PromptLen     int
	OutputRuns    []Run
	SourceT       float64 // recorded start, seconds; valid if HasSourceT
	SourceAPITime float64 // recorded duration, seconds
	HasSourceT    bool
	Assistant     json.RawMessage // recorded_assistant, or nil
	Images        int             // len(recorded_image_data)

	// Wait.
	Seconds float64
	Actor   string // "user", "tool" or "other"

	// AppendMessage and ReplaceContext.
	Messages []json.RawMessage
	Reason   string
}

// An Agent is one agent of a task: the schema-v2 trace of the format.
type Agent struct {
	ID              string
	Events          []Event
	InitialMessages []json.RawMessage
	Tools           json.RawMessage
	Kind            string // metadata.kind, if any
	Parent          string // metadata.parent, if any
	RoutingKey      string // metadata.routing_key, if any
	ControlOnly     bool   // metadata.control_only

	// Block is the agent's block expansion parameters: its own
	// metadata.block_tokens, else the task's, else nil.
	Block *BlockSpec
}

// An EventRef names event Index of agent Agent.
type EventRef struct {
	Agent string
	Index int
}

// A Dependency holds After's start until Before has completed (When
// "complete") or started (When "start").
type Dependency struct {
	Before, After EventRef
	When          string
}

// A Task is one admission slot's work: concurrent agents joined by
// dependency edges. A schema-v2 row is read as a task of one agent with
// Single set.
type Task struct {
	ID             string
	Agents         []*Agent
	Deps           []Dependency
	StartOffset    float64
	CacheSaltScope string
	Single         bool
	Block          *BlockSpec // metadata.block_tokens of the task
}

// A BlockSpec is a trace's metadata.block_tokens: each block id expands to
// Size token ids drawn from Pool by a mix keyed by Seed. A spec without a
// pool is not bound to a tokenizer; [NewBlocks] then takes one.
type BlockSpec struct {
	Size int
	Seed uint64
	Pool []int
}

const maxTokenID = math.MaxUint32

type rawBlockSpec struct {
	BlockSize *int    `json:"block_size"`
	Seed      *uint64 `json:"seed"`
	Pool      []int64 `json:"pool"`
}

func (r *rawBlockSpec) spec() (*BlockSpec, error) {
	if r.BlockSize == nil || *r.BlockSize <= 0 {
		return nil, errors.New("block_tokens.block_size must be a positive integer")
	}
	if r.Seed == nil {
		return nil, errors.New("block_tokens.seed must be an unsigned 64-bit integer")
	}
	s := &BlockSpec{Size: *r.BlockSize, Seed: *r.Seed}
	if r.Pool != nil {
		if len(r.Pool) < 2 {
			return nil, errors.New("block_tokens.pool must list at least two token ids")
		}
		s.Pool = make([]int, len(r.Pool))
		for i, t := range r.Pool {
			if t < 0 || t > maxTokenID {
				return nil, errors.New("block_tokens.pool must list at least two token ids")
			}
			s.Pool[i] = int(t)
		}
	}
	return s, nil
}

type rawMeta struct {
	BlockTokens json.RawMessage `json:"block_tokens"`
	Kind        string          `json:"kind"`
	Parent      *string         `json:"parent"`
	RoutingKey  string          `json:"routing_key"`
	SessionKey  string          `json:"session_key"`
	ControlOnly bool            `json:"control_only"`
}

type rawEvent struct {
	Type          string            `json:"type"`
	MaxTokens     *int              `json:"max_tokens"`
	PromptIDs     []int64           `json:"recorded_prompt_token_ids"`
	PromptCount   *int              `json:"recorded_prompt_token_count"`
	PromptSHA256  *string           `json:"recorded_prompt_token_ids_sha256"`
	OutputIDs     []int64           `json:"recorded_output_token_ids"`
	PromptRuns    [][]uint64        `json:"recorded_prompt_block_runs"`
	OutputRuns    [][]uint64        `json:"recorded_output_block_runs"`
	SourceT       *float64          `json:"source_t_s"`
	SourceAPITime *float64          `json:"source_api_time_s"`
	Assistant     json.RawMessage   `json:"recorded_assistant"`
	Images        []string          `json:"recorded_image_data"`
	Seconds       *float64          `json:"seconds"`
	Actor         string            `json:"actor"`
	Message       json.RawMessage   `json:"message"`
	Messages      []json.RawMessage `json:"messages"`
	Reason        string            `json:"reason"`
}

type rawTrace struct {
	SchemaVersion   int               `json:"schema_version"`
	TraceID         string            `json:"trace_id"`
	StartOffset     float64           `json:"start_offset_s"`
	InitialMessages []json.RawMessage `json:"initial_messages"`
	Tools           json.RawMessage   `json:"tools"`
	Events          []rawEvent        `json:"events"`
	Metadata        rawMeta           `json:"metadata"`
}

type rawRef struct {
	TraceID    *string `json:"trace_id"`
	EventIndex *int    `json:"event_index"`
}

type rawTask struct {
	SchemaVersion int        `json:"schema_version"`
	TraceID       string     `json:"trace_id"`
	Traces        []rawTrace `json:"traces"`
	Dependencies  []struct {
		Before rawRef `json:"before"`
		After  rawRef `json:"after"`
		When   string `json:"when"`
	} `json:"dependencies"`
	StartOffset    float64 `json:"start_offset_s"`
	CacheSaltScope string  `json:"cache_salt_scope"`
	Metadata       rawMeta `json:"metadata"`
}

// ParseTask parses one line of a trace file.
func ParseTask(line []byte) (*Task, error) {
	var v struct {
		SchemaVersion int `json:"schema_version"`
	}
	if err := json.Unmarshal(line, &v); err != nil {
		return nil, err
	}
	switch v.SchemaVersion {
	case 3:
		var r rawTask
		if err := json.Unmarshal(line, &r); err != nil {
			return nil, err
		}
		return r.task()
	case 2:
		var r rawTrace
		if err := json.Unmarshal(line, &r); err != nil {
			return nil, err
		}
		a, err := r.agent(nil)
		if err != nil {
			return nil, err
		}
		if r.StartOffset < 0 {
			return nil, errors.New("start_offset_s must be non-negative")
		}
		return &Task{ID: r.TraceID, Agents: []*Agent{a}, StartOffset: r.StartOffset, CacheSaltScope: "agent", Single: true, Block: a.Block}, nil
	}
	return nil, fmt.Errorf("unknown schema_version %d", v.SchemaVersion)
}

func (r *rawTask) task() (*Task, error) {
	if r.TraceID == "" || len(r.Traces) == 0 {
		return nil, errors.New("multi-agent task requires a trace_id and agent traces")
	}
	t := &Task{ID: r.TraceID, StartOffset: r.StartOffset, CacheSaltScope: r.CacheSaltScope}
	if t.CacheSaltScope == "" {
		t.CacheSaltScope = "agent"
	}
	if t.CacheSaltScope != "agent" && t.CacheSaltScope != "task" {
		return nil, errors.New("cache_salt_scope must be agent or task")
	}
	if t.StartOffset < 0 {
		return nil, errors.New("start_offset_s must be non-negative")
	}
	if len(r.Metadata.BlockTokens) > 0 && string(r.Metadata.BlockTokens) != "null" {
		var rs rawBlockSpec
		if err := json.Unmarshal(r.Metadata.BlockTokens, &rs); err != nil {
			return nil, fmt.Errorf("metadata.block_tokens: %w", err)
		}
		spec, err := rs.spec()
		if err != nil {
			return nil, err
		}
		t.Block = spec
	}
	seen := map[string]bool{}
	generates := 0
	for i := range r.Traces {
		if r.Traces[i].StartOffset != 0 {
			return nil, errors.New("agents inside a task must have start_offset_s=0")
		}
		a, err := r.Traces[i].agent(t.Block)
		if err != nil {
			return nil, fmt.Errorf("agent %d: %w", i, err)
		}
		if seen[a.ID] {
			return nil, errors.New("multi-agent task trace IDs must be unique")
		}
		seen[a.ID] = true
		for _, e := range a.Events {
			if e.Kind == KindGenerate {
				generates++
			}
		}
		t.Agents = append(t.Agents, a)
	}
	if generates == 0 {
		return nil, errors.New("multi-agent task must contain a generate event")
	}
	for _, d := range r.Dependencies {
		if d.Before.TraceID == nil || d.Before.EventIndex == nil || d.After.TraceID == nil || d.After.EventIndex == nil {
			return nil, errors.New("dependency needs before and after trace_id and event_index")
		}
		when := d.When
		if when == "" {
			when = "complete"
		}
		if when != "complete" && when != "start" {
			return nil, errors.New("dependency when must be complete or start")
		}
		t.Deps = append(t.Deps, Dependency{
			Before: EventRef{*d.Before.TraceID, *d.Before.EventIndex},
			After:  EventRef{*d.After.TraceID, *d.After.EventIndex},
			When:   when,
		})
	}
	if err := t.checkDeps(); err != nil {
		return nil, err
	}
	return t, nil
}

func (r *rawTrace) agent(shared *BlockSpec) (*Agent, error) {
	if r.SchemaVersion != 2 {
		return nil, errors.New("replay trace schema_version must be 2")
	}
	if r.TraceID == "" {
		return nil, errors.New("trace_id must be non-empty")
	}
	a := &Agent{
		ID:              r.TraceID,
		InitialMessages: r.InitialMessages,
		Tools:           r.Tools,
		Kind:            r.Metadata.Kind,
		RoutingKey:      r.Metadata.RoutingKey,
		ControlOnly:     r.Metadata.ControlOnly,
		Block:           shared,
	}
	if a.RoutingKey == "" {
		a.RoutingKey = r.Metadata.SessionKey
	}
	if r.Metadata.Parent != nil {
		a.Parent = *r.Metadata.Parent
	}
	if len(r.Metadata.BlockTokens) > 0 && string(r.Metadata.BlockTokens) != "null" {
		var rs rawBlockSpec
		if err := json.Unmarshal(r.Metadata.BlockTokens, &rs); err != nil {
			return nil, fmt.Errorf("metadata.block_tokens: %w", err)
		}
		spec, err := rs.spec()
		if err != nil {
			return nil, err
		}
		a.Block = spec
	}
	generates, blockEvents := 0, false
	for i := range r.Events {
		e, err := r.Events[i].event()
		if err != nil {
			return nil, fmt.Errorf("trace %q event %d: %w", r.TraceID, i, err)
		}
		if e.Kind == KindGenerate {
			generates++
			blockEvents = blockEvents || e.PromptRuns != nil || e.OutputRuns != nil
		}
		a.Events = append(a.Events, e)
	}
	if a.ControlOnly {
		if generates > 0 || len(a.Events) == 0 {
			return nil, errors.New("control-only traces must contain only wait events")
		}
		for _, e := range a.Events {
			if e.Kind != KindWait {
				return nil, errors.New("control-only traces must contain only wait events")
			}
		}
	} else if generates == 0 {
		return nil, errors.New("replay trace must contain at least one generate event")
	}
	if blockEvents {
		if a.Block == nil {
			return nil, errors.New("metadata.block_tokens must be an object")
		}
		for _, e := range a.Events {
			if e.OutputRuns != nil && RunBlocks(e.OutputRuns)*uint64(a.Block.Size) < uint64(e.MaxTokens) {
				return nil, fmt.Errorf("recorded_output_block_runs hold fewer tokens than max_tokens: trace=%q", a.ID)
			}
		}
	}
	return a, nil
}

func (r *rawEvent) event() (Event, error) {
	k, ok := kindNames[r.Type]
	if !ok {
		return Event{}, fmt.Errorf("unknown replay event type %q", r.Type)
	}
	e := Event{Kind: k}
	var err error
	switch k {
	case KindWait:
		if r.Seconds == nil || *r.Seconds < 0 {
			return e, errors.New("wait seconds must be non-negative")
		}
		e.Seconds = *r.Seconds
		e.Actor = r.Actor
		if e.Actor == "" {
			e.Actor = "other"
		}
		if e.Actor != "user" && e.Actor != "tool" && e.Actor != "other" {
			return e, errors.New("wait actor must be user, tool, or other")
		}
	case KindAppendMessage:
		if len(r.Message) == 0 {
			return e, errors.New("append_message needs a message")
		}
		e.Messages = []json.RawMessage{r.Message}
	case KindReplaceContext:
		e.Messages = r.Messages
		e.Reason = r.Reason
		if e.Reason == "" {
			e.Reason = "other"
		}
	case KindGenerate:
		if r.MaxTokens == nil || *r.MaxTokens <= 0 {
			return e, errors.New("generate max_tokens must be a positive integer")
		}
		e.MaxTokens = *r.MaxTokens
		if r.PromptRuns != nil && r.PromptIDs != nil {
			return e, errors.New("recorded_prompt_block_runs and recorded_prompt_token_ids are mutually exclusive")
		}
		if r.OutputRuns != nil && r.OutputIDs != nil {
			return e, errors.New("recorded_output_block_runs and recorded_output_token_ids are mutually exclusive")
		}
		if e.PromptRuns, err = runs(r.PromptRuns, "recorded_prompt_block_runs"); err != nil {
			return e, err
		}
		if e.OutputRuns, err = runs(r.OutputRuns, "recorded_output_block_runs"); err != nil {
			return e, err
		}
		if r.PromptIDs != nil {
			if len(r.PromptIDs) == 0 {
				return e, errors.New("recorded_prompt_token_ids must be a non-empty list")
			}
			if e.PromptTokens, err = tokenIDs(r.PromptIDs, "recorded_prompt_token_ids"); err != nil {
				return e, err
			}
		}
		if r.PromptCount != nil || r.PromptSHA256 != nil {
			if r.PromptCount == nil || *r.PromptCount <= 0 || r.PromptSHA256 == nil || !isSHA256(*r.PromptSHA256) {
				return e, errors.New("recorded prompt token count and SHA256 must be a positive integer and 64 lowercase hex characters")
			}
			if e.PromptTokens != nil && (len(e.PromptTokens) != *r.PromptCount || TokenIDsSHA256(e.PromptTokens) != *r.PromptSHA256) {
				return e, errors.New("recorded prompt token IDs differ from their count/SHA256 contract")
			}
		}
		if r.OutputIDs != nil {
			if len(r.OutputIDs) != e.MaxTokens {
				return e, errors.New("recorded_output_token_ids length must equal max_tokens")
			}
			if e.OutputTokens, err = tokenIDs(r.OutputIDs, "recorded_output_token_ids"); err != nil {
				return e, err
			}
		}
		if r.SourceT != nil {
			e.SourceT, e.HasSourceT = *r.SourceT, true
		}
		if r.SourceAPITime != nil {
			e.SourceAPITime = *r.SourceAPITime
		}
		if string(r.Assistant) != "null" {
			e.Assistant = r.Assistant
		}
		e.Images = len(r.Images)
	}
	return e, nil
}

func runs(raw [][]uint64, field string) ([]Run, error) {
	if raw == nil {
		return nil, nil
	}
	if len(raw) == 0 {
		return nil, fmt.Errorf("%s must be a non-empty list of [first_id, count] pairs", field)
	}
	out := make([]Run, len(raw))
	for i, r := range raw {
		if len(r) != 2 || r[1] < 1 || r[0] > math.MaxUint64-r[1] {
			return nil, fmt.Errorf("%s must be a non-empty list of [first_id, count] pairs", field)
		}
		out[i] = Run{r[0], r[1]}
	}
	return out, nil
}

func tokenIDs(raw []int64, field string) ([]int, error) {
	out := make([]int, len(raw))
	for i, t := range raw {
		if t < 0 || t > maxTokenID {
			return nil, fmt.Errorf("%s must hold token ids in [0, %d]", field, maxTokenID)
		}
		out[i] = int(t)
	}
	return out, nil
}

// checkDeps checks dependency references and cycles, including each
// agent's implicit sequence, with separate start and complete vertices per
// event as the reference client does.
func (t *Task) checkDeps() error {
	type vertex struct {
		agent    string
		index    int
		complete bool
	}
	n := map[string]int{}
	for _, a := range t.Agents {
		n[a.ID] = len(a.Events)
	}
	succ := map[vertex][]vertex{}
	indeg := map[vertex]int{}
	for _, a := range t.Agents {
		for i := range a.Events {
			indeg[vertex{a.ID, i, false}] += 0
			indeg[vertex{a.ID, i, true}] += 0
		}
	}
	edge := map[[2]vertex]bool{}
	connect := func(b, a vertex) error {
		if _, ok := indeg[b]; !ok {
			return fmt.Errorf("unknown dependency event: %v -> %v", b, a)
		}
		if _, ok := indeg[a]; !ok {
			return fmt.Errorf("unknown dependency event: %v -> %v", b, a)
		}
		if !edge[[2]vertex{b, a}] {
			edge[[2]vertex{b, a}] = true
			succ[b] = append(succ[b], a)
			indeg[a]++
		}
		return nil
	}
	for _, a := range t.Agents {
		for i := range a.Events {
			connect(vertex{a.ID, i, false}, vertex{a.ID, i, true})
			if i > 0 {
				connect(vertex{a.ID, i - 1, true}, vertex{a.ID, i, false})
			}
		}
	}
	seen := map[[2]vertex]bool{}
	for _, d := range t.Deps {
		b := vertex{d.Before.Agent, d.Before.Index, d.When == "complete"}
		a := vertex{d.After.Agent, d.After.Index, false}
		if seen[[2]vertex{b, a}] {
			return fmt.Errorf("duplicate dependency: %v -> %v", b, a)
		}
		seen[[2]vertex{b, a}] = true
		if err := connect(b, a); err != nil {
			return err
		}
	}
	var ready []vertex
	for v, d := range indeg {
		if d == 0 {
			ready = append(ready, v)
		}
	}
	visited := 0
	for len(ready) > 0 {
		v := ready[len(ready)-1]
		ready = ready[:len(ready)-1]
		visited++
		for _, s := range succ[v] {
			indeg[s]--
			if indeg[s] == 0 {
				ready = append(ready, s)
			}
		}
	}
	if visited != len(indeg) {
		return errors.New("multi-agent dependencies contain a cycle")
	}
	return nil
}

// A Reader reads tasks from a trace file, one JSON object per line.
type Reader struct {
	r    *bufio.Reader
	line int
}

// NewReader returns a Reader reading from r.
func NewReader(r io.Reader) *Reader {
	return &Reader{r: bufio.NewReaderSize(r, 1<<20)}
}

// Read returns the next task, or io.EOF at the end of the input.
func (r *Reader) Read() (*Task, error) {
	for {
		line, err := r.r.ReadBytes('\n')
		if len(line) == 0 && err != nil {
			return nil, err
		}
		r.line++
		line = bytes.TrimSpace(line)
		if len(line) == 0 {
			if err != nil {
				return nil, err
			}
			continue
		}
		t, perr := ParseTask(line)
		if perr != nil {
			return nil, fmt.Errorf("line %d: %w", r.line, perr)
		}
		return t, nil
	}
}

// ReadAll reads every task of r.
func ReadAll(r io.Reader) ([]*Task, error) {
	tr := NewReader(r)
	var tasks []*Task
	for {
		t, err := tr.Read()
		if err == io.EOF {
			return tasks, nil
		}
		if err != nil {
			return nil, err
		}
		tasks = append(tasks, t)
	}
}

// Agent returns the agent named id, or nil.
func (t *Task) Agent(id string) *Agent {
	for _, a := range t.Agents {
		if a.ID == id {
			return a
		}
	}
	return nil
}

// TokenIDsSHA256 returns the SHA-256 of the JSON list of ids without
// spaces, the digest the format records for prompts.
func TokenIDsSHA256(ids []int) string {
	h := sha256.New()
	b := make([]byte, 0, 16)
	h.Write([]byte{'['})
	for i, t := range ids {
		b = b[:0]
		if i > 0 {
			b = append(b, ',')
		}
		b = strconv.AppendInt(b, int64(t), 10)
		h.Write(b)
	}
	h.Write([]byte{']'})
	return hex.EncodeToString(h.Sum(nil))
}

func isSHA256(s string) bool {
	if len(s) != 64 {
		return false
	}
	for _, c := range s {
		if !('0' <= c && c <= '9' || 'a' <= c && c <= 'f') {
			return false
		}
	}
	return true
}
