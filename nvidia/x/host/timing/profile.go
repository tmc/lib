package timing

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math/bits"
	"os"
	"path/filepath"
	"slices"
	"time"
)

// Source is the provenance of a step log.
type Source struct {
	Path      string `json:"path,omitempty"` // base name of the file read, if any
	SHA256    string `json:"sha256"`
	Bytes     int64  `json:"bytes"`
	Records   int    `json:"records"`
	FirstStep uint64 `json:"first_step"`
	LastStep  uint64 `json:"last_step"`
	StartNs   int64  `json:"start_unix_ns"` // start of the first step
	EndNs     int64  `json:"end_unix_ns"`   // end of the last step
}

// A Request is one request whose first prompt chunk ran in the log.
type Request struct {
	ID           string    `json:"id"`
	Arrival      time.Time `json:"arrival"`
	PromptTokens int       `json:"prompt_tokens"`
	OutputTokens int       `json:"output_tokens"` // tokens emitted within the log
	// Complete reports whether the request emitted no token in the log's
	// last step, so its output length is final. A request still decoding
	// when the log ends has a truncated OutputTokens.
	Complete bool `json:"complete"`
}

// A Shape is a step composition and the number of steps that had it.
type LoadShape struct {
	DecodeRows int `json:"decode_rows"`
	PromptRows int `json:"prompt_rows"`
	Steps      int `json:"steps"`
}

// A ContextBucket counts the decode rows whose context length, prompt plus
// tokens generated before the step, was in [Lo, Hi).
type ContextBucket struct {
	Lo   int `json:"lo"`
	Hi   int `json:"hi"`
	Rows int `json:"rows"`
}

// Owed is an input the step log does not record.
type Owed struct {
	Input  string `json:"input"`
	Reason string `json:"reason"`
}

// Run identifies the run that wrote a step log. The log does not record
// it; the run's own record does.
type LoadRun struct {
	Commit string `json:"commit"` // engine commit
	Model  string `json:"model"`  // model and revision
	Device string `json:"device"` // GPU, driver and CUDA version
}

// A Profile is the load recorded in one step log.
type LoadProfile struct {
	Source         Source          `json:"source"`
	Run            *LoadRun        `json:"run,omitempty"`
	Requests       []Request       `json:"requests"` // by arrival
	Shapes         []LoadShape     `json:"shapes"`   // most steps first
	DecodeContexts []ContextBucket `json:"decode_contexts"`
	// UnknownContextRows counts decode rows of requests whose prompt ran
	// before the log began, whose context is unknown.
	UnknownContextRows int    `json:"unknown_context_rows"`
	Owed               []Owed `json:"owed"`
}

// record holds the step log fields Read uses.
type record struct {
	StepID       *uint64  `json:"step_id"`
	WallStartNs  *int64   `json:"wall_start_unix_ns"`
	WallEndNs    *int64   `json:"wall_end_unix_ns"`
	DecodeRows   int      `json:"decode_rows"`
	PromptRows   int      `json:"prompt_rows"`
	DecodeReqIDs []string `json:"decode_req_ids"`
	PromptParts  []struct {
		ReqID        string   `json:"req_id"`
		PromptLen    int      `json:"prompt_len"`
		FirstChunk   bool     `json:"first_chunk"`
		QueuedWaitUs *float64 `json:"queued_wait_us"`
		PrefixMatch  *int     `json:"prefix_matched_tokens"`
	} `json:"prompt_parts"`
	EmittedTokens []struct {
		ReqID string `json:"req_id"`
	} `json:"emitted_tokens"`
}

// ReadFile reads the step log in name. The profile's source records the
// file's base name, not its directory.
func ReadFile(name string) (*LoadProfile, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	p, err := Read(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	p.Source.Path = filepath.Base(name)
	return p, nil
}

// Read reads a step log. Every record needs a step ID and wall-clock
// start and end; a malformed line or a repeated step ID is an error.
func Read(r io.Reader) (*LoadProfile, error) {
	h := sha256.New()
	cr := &countReader{r: io.TeeReader(r, h)}
	sc := bufio.NewScanner(cr)
	sc.Buffer(nil, 64<<20)
	p := &LoadProfile{Requests: []Request{}, Shapes: []LoadShape{}, DecodeContexts: []ContextBucket{}, Owed: []Owed{}}
	byID := make(map[string]int) // index into p.Requests
	generated := make(map[string]int)
	shapes := make(map[[2]int]int)
	buckets := make(map[int]int) // by log2 of the bucket's Lo
	seen := make(map[uint64]bool)
	var lastEmit map[string]bool
	waits, firsts, prefixes := 0, 0, 0
	for line := 1; sc.Scan(); line++ {
		if len(sc.Bytes()) == 0 {
			continue
		}
		var rec record
		if err := json.Unmarshal(sc.Bytes(), &rec); err != nil {
			return nil, fmt.Errorf("line %d: %w", line, err)
		}
		if rec.StepID == nil || rec.WallStartNs == nil || rec.WallEndNs == nil {
			return nil, fmt.Errorf("line %d: not a step record: no step_id, wall_start_unix_ns or wall_end_unix_ns", line)
		}
		id := *rec.StepID
		if seen[id] {
			return nil, fmt.Errorf("line %d: step %d appears twice", line, id)
		}
		seen[id] = true
		s := &p.Source
		if s.Records == 0 {
			s.FirstStep, s.StartNs = id, *rec.WallStartNs
		}
		s.Records++
		s.LastStep, s.EndNs = id, max(s.EndNs, *rec.WallEndNs)
		shapes[[2]int{rec.DecodeRows, rec.PromptRows}]++

		for _, req := range rec.DecodeReqIDs {
			i, ok := byID[req]
			if !ok {
				p.UnknownContextRows++
				continue
			}
			ctx := p.Requests[i].PromptTokens + generated[req]
			buckets[bucketOf(ctx)]++
		}
		for _, pt := range rec.PromptParts {
			if !pt.FirstChunk {
				continue
			}
			firsts++
			arrival := *rec.WallStartNs
			if pt.QueuedWaitUs != nil {
				waits++
				arrival -= int64(*pt.QueuedWaitUs * 1e3)
			}
			if pt.PrefixMatch != nil {
				prefixes++
			}
			if _, dup := byID[pt.ReqID]; dup {
				return nil, fmt.Errorf("line %d: request %s has two first prompt chunks", line, pt.ReqID)
			}
			byID[pt.ReqID] = len(p.Requests)
			p.Requests = append(p.Requests, Request{ID: pt.ReqID, Arrival: time.Unix(0, arrival).UTC(), PromptTokens: pt.PromptLen})
		}
		lastEmit = make(map[string]bool)
		for _, e := range rec.EmittedTokens {
			generated[e.ReqID]++
			lastEmit[e.ReqID] = true
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if p.Source.Records == 0 {
		return nil, fmt.Errorf("no step records")
	}
	p.Source.SHA256 = hex.EncodeToString(h.Sum(nil))
	p.Source.Bytes = cr.n
	complete := 0
	for i := range p.Requests {
		q := &p.Requests[i]
		q.OutputTokens = generated[q.ID]
		q.Complete = !lastEmit[q.ID]
		if q.Complete {
			complete++
		}
	}
	slices.SortStableFunc(p.Requests, func(a, b Request) int { return a.Arrival.Compare(b.Arrival) })
	for k, n := range shapes {
		p.Shapes = append(p.Shapes, LoadShape{k[0], k[1], n})
	}
	slices.SortFunc(p.Shapes, func(a, b LoadShape) int {
		if a.Steps != b.Steps {
			return b.Steps - a.Steps
		}
		if a.DecodeRows != b.DecodeRows {
			return a.DecodeRows - b.DecodeRows
		}
		return a.PromptRows - b.PromptRows
	})
	for b, n := range buckets {
		lo := 0
		if b > 0 {
			lo = 1 << (b - 1)
		}
		p.DecodeContexts = append(p.DecodeContexts, ContextBucket{lo, 1 << b, n})
	}
	slices.SortFunc(p.DecodeContexts, func(a, b ContextBucket) int { return a.Lo - b.Lo })

	owe := func(input, reason string) { p.Owed = append(p.Owed, Owed{input, reason}) }
	if prefixes == 0 {
		owe("prefix_hit_rate", "the step log does not record prefix-cache matched tokens")
	} else {
		owe("prefix_hit_rate", "the step log records prefix_matched_tokens, which loadprofile does not read yet")
	}
	owe("contention", "the step log does not record other work on the GPU")
	owe("run_identity", "the step log does not record the commit, model or device; take them from the run's own record")
	switch {
	case firsts == 0:
		owe("arrivals", "no request's first prompt chunk is in the log")
	case waits == 0:
		owe("queue_wait", "no first prompt chunk records queued_wait_us, so arrivals are admission times")
	case waits < firsts:
		owe("queue_wait", fmt.Sprintf("%d of %d first prompt chunks do not record queued_wait_us, so their arrivals are admission times", firsts-waits, firsts))
	}
	if firsts > 0 && complete == 0 {
		owe("output_tokens", "no request whose prompt is in the log completed within it")
	}
	if len(buckets) == 0 && p.UnknownContextRows > 0 {
		owe("decode_context", "every decode row belongs to a request whose prompt ran before the log began")
	}
	return p, nil
}

// Identify records the run that wrote the log. If r names the commit,
// model and device, run_identity is no longer owed.
func (p *LoadProfile) Identify(r LoadRun) {
	p.Run = &r
	if r.Commit == "" || r.Model == "" || r.Device == "" {
		return
	}
	p.Owed = slices.DeleteFunc(p.Owed, func(o Owed) bool { return o.Input == "run_identity" })
}

// bucketOf returns the index of the power-of-two bucket holding n: 0 for
// [0, 1), b for [2^(b-1), 2^b).
func bucketOf(n int) int { return bits.Len(uint(n)) }

type countReader struct {
	r io.Reader
	n int64
}

func (c *countReader) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	c.n += int64(n)
	return n, err
}

// Features are the load features of one window.
type Features struct {
	Start        time.Time `json:"start"`
	End          time.Time `json:"end"`
	Arrivals     int       `json:"arrivals"`
	ArrivalRate  float64   `json:"arrival_rate"`  // per second
	PromptTokens float64   `json:"prompt_tokens"` // mean over arrivals
	OutputTokens float64   `json:"output_tokens"` // mean over complete arrivals
	Complete     int       `json:"complete"`      // arrivals with a final output length
}

// Windows splits the run, from its first arrival to the end of its last
// step, into consecutive windows of the given span and returns the
// features of each; a last partial window is dropped, so every rate is
// over a full span. It returns nil if span is not positive.
func (p *LoadProfile) Windows(span time.Duration) []Features {
	if span <= 0 || len(p.Requests) == 0 {
		return nil
	}
	start := p.Requests[0].Arrival
	end := time.Unix(0, p.Source.EndNs).UTC()
	var out []Features
	i := 0
	for t := start; !t.Add(span).After(end); t = t.Add(span) {
		f := Features{Start: t, End: t.Add(span)}
		var prompt, output float64
		for ; i < len(p.Requests) && p.Requests[i].Arrival.Before(f.End); i++ {
			q := p.Requests[i]
			f.Arrivals++
			prompt += float64(q.PromptTokens)
			if q.Complete {
				f.Complete++
				output += float64(q.OutputTokens)
			}
		}
		f.ArrivalRate = float64(f.Arrivals) / span.Seconds()
		if f.Arrivals > 0 {
			f.PromptTokens = prompt / float64(f.Arrivals)
		}
		if f.Complete > 0 {
			f.OutputTokens = output / float64(f.Complete)
		}
		out = append(out, f)
	}
	return out
}
