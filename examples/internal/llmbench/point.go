package llmbench

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

// A Point is one serving load point measured in one fresh engine process:
// a set of distinct prompts, sent with up to Concurrency requests in
// flight. Where a [Process] repeats one prompt, a Point holds one
// [Request] per prompt, each timed at the same boundary as a [Run].
type Point struct {
	Arm         string `json:"arm"`
	Concurrency int    `json:"concurrency"`
	// Effective is the most requests that were in flight at once. It is
	// less than Concurrency when there are fewer requests than that.
	Effective int       `json:"effective_concurrency"`
	Requests  []Request `json:"requests"`
}

// A Request is one measured request of a [Point].
type Request struct {
	PromptSHA256 string        `json:"prompt_sha256"` // HashPrompt(InputIDs)
	InputIDs     []int         `json:"input_ids"`
	Start        time.Duration `json:"start_ns"` // send time, from the point's first send
	Run
	// Logprobs holds the log-probability of each emitted token, if the
	// engine reported them.
	Logprobs []float64 `json:"logprobs,omitempty"`
}

// HashPrompt returns the SHA-256 of prompt token IDs written as
// little-endian uint32 values, in hex.
func HashPrompt(ids []int) string {
	h := sha256.New()
	var b [4]byte
	for _, id := range ids {
		binary.LittleEndian.PutUint32(b[:], uint32(id))
		h.Write(b[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

// Validate reports whether p has at least one request, an effective
// concurrency between 1 and min(Concurrency, len(Requests)), and valid
// requests whose prompt hashes match their input IDs.
func (p *Point) Validate() error {
	if len(p.Requests) == 0 {
		return errors.New("point: no requests")
	}
	if p.Effective < 1 || p.Effective > min(p.Concurrency, len(p.Requests)) {
		return fmt.Errorf("point: effective concurrency %d, want 1 to %d", p.Effective, min(p.Concurrency, len(p.Requests)))
	}
	for i := range p.Requests {
		r := &p.Requests[i]
		if len(r.InputIDs) == 0 {
			return fmt.Errorf("point: request %d: no input IDs", i)
		}
		if r.PromptSHA256 != HashPrompt(r.InputIDs) {
			return fmt.Errorf("point: request %d: prompt hash does not match its input IDs", i)
		}
		if err := r.Validate(); err != nil {
			return fmt.Errorf("point: request %d: %w", i, err)
		}
		if r.Logprobs != nil && len(r.Logprobs) != len(r.Tokens) {
			return fmt.Errorf("point: request %d: %d logprobs for %d tokens", i, len(r.Logprobs), len(r.Tokens))
		}
	}
	return nil
}

// PromptSet returns the SHA-256 of p's prompt hashes in request order.
// Two points measure the same work only if their prompt sets are equal.
func (p *Point) PromptSet() string {
	h := sha256.New()
	for _, r := range p.Requests {
		h.Write([]byte(r.PromptSHA256))
		h.Write([]byte{'\n'})
	}
	return hex.EncodeToString(h.Sum(nil))
}

// TTFT returns the median TTFT over p's requests, or 0 if p has none.
func (p *Point) TTFT() time.Duration {
	return p.median(func(r *Request) time.Duration { return r.TTFT() })
}

// TPOT returns the median TPOT over p's requests, or 0 if p has none.
func (p *Point) TPOT() time.Duration {
	return p.median(func(r *Request) time.Duration { return r.TPOT() })
}

func (p *Point) median(f func(*Request) time.Duration) time.Duration {
	if len(p.Requests) == 0 {
		return 0
	}
	xs := make([]time.Duration, len(p.Requests))
	for i := range p.Requests {
		xs[i] = f(&p.Requests[i])
	}
	slices.Sort(xs)
	n := len(xs)
	if n%2 == 1 {
		return xs[n/2]
	}
	return (xs[n/2-1] + xs[n/2]) / 2
}

// A PointMetric selects the per-point value to compare, such as
// (*Point).TPOT or (*Point).TTFT.
type PointMetric func(*Point) time.Duration

// ComparePoints pairs the points of baseline a and candidate b, measured
// in processes started in the order [Schedule] returns, exactly as
// [Compare] pairs processes, and returns the same [Result]. It refuses
// fewer than [MinBlocks] blocks, any invalid point, and points that differ in
// concurrency or prompt set, since those did not measure the same work.
func ComparePoints(a, b []*Point, m PointMetric) (Result, error) {
	if len(a) != len(b) || len(a) == 0 || len(a)%2 != 0 {
		return Result{}, fmt.Errorf("compare points: %d baseline and %d candidate points, want equal nonzero even counts", len(a), len(b))
	}
	if n := len(a) / 2; n < MinBlocks {
		return Result{}, fmt.Errorf("compare points: %d blocks can cover at most %.1f%%, below the %.0f%% interval; need at least %d",
			n, 100*AttainableCoverage(n), 100*Level, MinBlocks)
	}
	ref := a[0]
	for i, p := range slices.Concat(a, b) {
		if err := p.Validate(); err != nil {
			return Result{}, fmt.Errorf("compare points: point %d: %w", i, err)
		}
		if p.Concurrency != ref.Concurrency {
			return Result{}, fmt.Errorf("compare points: point %d: concurrency %d, point 0 has %d", i, p.Concurrency, ref.Concurrency)
		}
		if p.PromptSet() != ref.PromptSet() {
			return Result{}, fmt.Errorf("compare points: point %d: prompt set differs from point 0", i)
		}
	}
	blocks := make([]timing.Block, len(a)/2)
	for i := range blocks {
		blocks[i] = timing.Block{
			A1: seconds(m(a[2*i])),
			B1: seconds(m(b[2*i])),
			B2: seconds(m(b[2*i+1])),
			A2: seconds(m(a[2*i+1])),
		}
	}
	s, err := timing.Analyze(blocks, 0)
	if err != nil {
		return Result{}, fmt.Errorf("compare points: %w", err)
	}
	iv, err := timing.Bootstrap([]timing.Series{{Name: "compare", Load: "compare", Weight: 1, Blocks: blocks}}, timing.Geometric, bootstrapDraws, bootstrapSeed)
	if err != nil {
		return Result{}, fmt.Errorf("compare points: %w", err)
	}
	return Result{Ratio: s.Ratio, Interval: iv, Blocks: len(blocks), Wins: s.Wins, Losses: s.Losses}, nil
}

// PointsFile is the name under which an arm writes its points as JSON in
// its output directory, one [Point] per load point of the process.
const PointsFile = "llmbench-points.json"

// ReadPoints reads points written by [WritePoints] and validates them.
func ReadPoints(r io.Reader) ([]*Point, error) {
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	var ps []*Point
	if err := dec.Decode(&ps); err != nil {
		return nil, fmt.Errorf("read points: %w", err)
	}
	if len(ps) == 0 {
		return nil, errors.New("read points: no points")
	}
	for i, p := range ps {
		if err := p.Validate(); err != nil {
			return nil, fmt.Errorf("read points: point %d: %w", i, err)
		}
	}
	return ps, nil
}

// WritePoints writes ps as JSON.
func WritePoints(w io.Writer, ps []*Point) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", " ")
	if err := enc.Encode(ps); err != nil {
		return fmt.Errorf("write points: %w", err)
	}
	return nil
}
