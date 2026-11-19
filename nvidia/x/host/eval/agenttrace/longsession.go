package agenttrace

import (
	"errors"
	"math"
	"math/rand/v2"
	"time"
)

// A LongSessionConfig sets the parameters of the [LongSession] shape.
//
// LongSession is a scaled synthetic shape modelled on published aggregate
// statistics of long-context agent serving (median, p90 and maximum prompt
// length, and a prefix-cache hit rate near 97%, from
// https://blog.luminal.com/p/how-we-scaled-above-2-t-tokens-in). It is not
// a recording, sample or reconstruction of anyone's traffic.
//
// Each task is one conversation: a single agent whose prompt only grows.
// The prompt lengths of all its requests keep the published per-request
// ratio of median, p90 and maximum, 146:276:550, scaled to MedianTokens:
// final context lengths are spread over the tasks by quantile anchors
// fitted so that this holds for the default Turns and medians of 8192
// tokens and up, with an assumed floor. Other Turns, shorter contexts and
// coarser blocks change the spread within a conversation, and so the
// request-level ratios (by under 10% for a median of 2048 or 64-token
// blocks). A conversation takes Turns turns from its
// opening transcript on, or fewer if more would shrink the opening below a
// quarter of its final length.
// Each turn appends the previous turn's output (16 to 64 tokens, as fresh
// blocks: outputs never reappear verbatim) and new tokens, growing the
// context by 1-3%, so an ideal cache serves about 95-97% of the prompt
// tokens. The waits between turns are user think times of 1-10 s, except
// that a LongGaps fraction of them last 1.25-2 times TTL. A ColdStarts
// fraction of conversations open with their whole opening transcript in
// one request, as a conversation resumed on, or moved to, a server that has
// never seen it; the others open with a short message and paste the rest
// of the opening transcript over up to three quick turns.
type LongSessionConfig struct {
	MedianTokens int           // median prompt length over all requests, in tokens
	Turns        int           // turns from the opening transcript on
	TTL          time.Duration // the idle time a long gap exceeds
	LongGaps     float64       // fraction of the gaps between turns that exceed TTL
	ColdStarts   float64       // fraction of conversations that open cold
}

// DefaultLongSession returns the default LongSession parameters: a median
// prompt of 8192 tokens, so a longest prompt near 30,900 that fits a
// 32768-token context; 40 turns; a TTL of five minutes; 10% long gaps; and
// 25% cold starts.
func DefaultLongSession() LongSessionConfig {
	return LongSessionConfig{MedianTokens: 8192, Turns: 40, TTL: 5 * time.Minute, LongGaps: 0.1, ColdStarts: 0.25}
}

func (c *LongSessionConfig) validate() error {
	switch {
	case c.MedianTokens <= 0:
		return errors.New("long-session median tokens must be positive")
	case c.Turns <= 0:
		return errors.New("long-session turns must be positive")
	case c.TTL <= 0:
		return errors.New("long-session ttl must be positive")
	case !(c.LongGaps >= 0 && c.LongGaps <= 1):
		return errors.New("long-session long-gap fraction must be in [0, 1]")
	case !(c.ColdStarts >= 0 && c.ColdStarts <= 1):
		return errors.New("long-session cold-start fraction must be in [0, 1]")
	}
	return nil
}

func (cfg *SynthConfig) longSession() *LongSessionConfig {
	if cfg.LongSession != nil {
		return cfg.LongSession
	}
	c := DefaultLongSession()
	return &c
}

// lengthAnchors are the quantiles of the final context length over
// conversations, as multiples of MedianTokens, interpolated log-linearly.
// The median and p90 anchors were fitted by simulation (512 tasks, seeds
// 1-4, default parameters) so that the prompt lengths of all requests have
// median 1 and p90 276/146. The longest request is the longest
// conversation's last, so the top anchor is 550/146 itself. The floor, a
// quarter of the median anchor, is assumed: no minimum is published.
var lengthAnchors = [...]struct{ q, x float64 }{
	{0, 0.44},
	{0.5, 1.76},
	{0.9, 2.377},
	{1, 550.0 / 146},
}

// lengthQuantile returns the final context length at quantile u, as a
// multiple of MedianTokens.
func lengthQuantile(u float64) float64 {
	for i := 1; i < len(lengthAnchors); i++ {
		a, b := lengthAnchors[i-1], lengthAnchors[i]
		if u <= b.q {
			f := (u - a.q) / (b.q - a.q)
			return math.Exp(math.Log(a.x) + f*(math.Log(b.x)-math.Log(a.x)))
		}
	}
	return lengthAnchors[len(lengthAnchors)-1].x
}

// A conversation is the plan of one LongSession task.
type conversation struct {
	final int // final context length, in blocks
	cold  bool
}

// planConversations plans n conversations. Lengths are stratified: each
// of n equal quantile bands gets one conversation, in random order, so the
// quantiles hold for small n too. Exactly round(ColdStarts*n) open cold.
func planConversations(rng *rand.Rand, c *LongSessionConfig, blockSize, n int) []conversation {
	band := rng.Perm(n)
	cold := rng.Perm(n)
	ncold := int(math.Round(c.ColdStarts * float64(n)))
	out := make([]conversation, n)
	for i := range out {
		u := (float64(band[i]) + rng.Float64()) / float64(n)
		tokens := lengthQuantile(u) * float64(c.MedianTokens)
		out[i] = conversation{final: max(1, int(math.Round(tokens/float64(blockSize)))), cold: cold[i] < ncold}
	}
	return out
}

// longSession builds the conversation s.conv on top of the system prompt.
func (s *synth) longSession(sys []uint64) {
	c := s.cfg.longSession()
	bs := s.blockSize()
	n := c.Turns
	out := make([]int, n) // output tokens of each turn
	for k := range out {
		out[k] = s.between(16, 64)
	}
	blocksOf := func(tokens int) int { return (tokens + bs - 1) / bs }

	// Plan prompt sizes back from the final one: turn k appends turn k-1's
	// output and enough new blocks to grow by 1-3%.
	size := make([]int, n)
	size[n-1] = max(s.conv.final, len(sys)+1)
	floor := max(len(sys)+1, size[n-1]/4)
	first := 0
	for k := n - 1; k > 0; k-- {
		g := 0.01 + 0.02*s.rng.Float64()
		grow := max(blocksOf(out[k-1])+1, int(math.Round(g*float64(size[k]))))
		if size[k]-grow < floor {
			first = k
			break
		}
		size[k-1] = size[k] - grow
	}

	// Choose which gaps between turns are long.
	gaps := n - first - 1
	long := make([]bool, gaps)
	nlong := int(math.Round(c.LongGaps * float64(gaps)))
	for i, j := range s.rng.Perm(gaps) {
		long[i] = j < nlong
	}

	m := s.agent("main", "main", nil, 0)
	m.prompt = sys
	open := size[first]
	if !s.conv.cold {
		const reply = 16 // output tokens of a paste turn
		for _, part := range []int{8, 4, 2} {
			target := open / part
			if target <= len(m.prompt) || target+blocksOf(reply) >= open {
				continue
			}
			m.generate(target-len(m.prompt), reply)
			m.wait(float64(s.between(1, 3)), "user")
		}
	}
	m.generate(open-len(m.prompt), out[first])
	for k := first + 1; k < n; k++ {
		gap := 1 + 9*s.rng.Float64()
		if long[k-first-1] {
			gap = c.TTL.Seconds() * (1.25 + 0.75*s.rng.Float64())
		}
		m.wait(gap, "user")
		m.generate(size[k]-len(m.prompt), out[k])
	}
}
