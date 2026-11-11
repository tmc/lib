package policysearch

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/examples/internal/pdsim"
)

// GPUTheta is one point of the single-GPU policy space: either unified
// mixed steps with at most Chunk prompt rows beside the decode rows, or a
// static green-context split with DecodeSMs for decode and the rest for
// prefill.
//
// Its encoding, used as the Candidate name, is
//
//	mixed chunk=<rows>
//	green decode_sms=<n>
type GPUTheta struct {
	Green     bool
	Chunk     int
	DecodeSMs int
}

func (t GPUTheta) String() string {
	if t.Green {
		return fmt.Sprintf("green decode_sms=%d", t.DecodeSMs)
	}
	return fmt.Sprintf("mixed chunk=%d", t.Chunk)
}

// ParseGPUTheta parses the encoding written by GPUTheta.String.
func ParseGPUTheta(s string) (GPUTheta, error) {
	var t GPUTheta
	var n int
	switch {
	case strings.HasPrefix(s, "mixed "):
		_, err := fmt.Sscanf(s, "mixed chunk=%d", &n)
		t.Chunk = n
		if err == nil && t.String() == s {
			return t, nil
		}
	case strings.HasPrefix(s, "green "):
		_, err := fmt.Sscanf(s, "green decode_sms=%d", &n)
		t = GPUTheta{Green: true, DecodeSMs: n}
		if err == nil && t.String() == s {
			return t, nil
		}
	}
	return GPUTheta{}, fmt.Errorf("parse gpu theta %q: bad encoding", s)
}

// Candidate returns t as a Candidate for a GPU described by m.
func (t GPUTheta) Candidate(m *pdsim.CostModel) (Candidate, error) {
	c := Candidate{Name: t.String()}
	if t.Green {
		if t.DecodeSMs <= 0 || t.DecodeSMs != m.AlignSMs(t.DecodeSMs) {
			return c, fmt.Errorf("gpu theta %s: decode sms must be a multiple of %d in [%d, %d]",
				t, m.SMGranularity, m.AlignSMs(0), m.AlignSMs(m.TotalSMs))
		}
		c.Policy = pdsim.NewStaticGreenSplitPolicy(t.DecodeSMs)
		return c, nil
	}
	if t.Chunk <= 0 {
		return c, fmt.Errorf("gpu theta %s: chunk must be positive", t)
	}
	c.Policy = chunkPolicy(t.Chunk)
	if t.Chunk > m.MaxStepRows {
		c.MaxStepRows = t.Chunk
	}
	return c, nil
}

// chunkPolicy runs unified mixed steps with at most that many prompt rows.
type chunkPolicy int

func (p chunkPolicy) Name() string { return fmt.Sprintf("mixed(chunk=%d)", int(p)) }

func (p chunkPolicy) Decide(pdsim.ClusterState) pdsim.Allocation {
	return pdsim.Allocation{MaxPrefillRowsPerStep: int(p)}
}

// GPUChunks are the chunk sizes HandGrid sweeps, lane 24's grid included.
// A chunk above the cost model's MaxStepRows raises that cap for its
// candidate. The default L4 model was measured on steps of at most 512
// rows, so a run that takes a larger step is outside its envelope and
// scores no goodput.
var GPUChunks = []int{64, 128, 256, 384, 512, 1024, 2048}

// HandGrid enumerates the single-GPU hand grid for m: mixed steps at every
// chunk in GPUChunks, and a static green split at
// every valid decode SM count. Run in each cell separately, its per-cell
// best (Result.CellBest) is the hand-tuned bar.
func HandGrid(m *pdsim.CostModel) ([]Candidate, error) {
	var thetas []GPUTheta
	for _, ch := range GPUChunks {
		thetas = append(thetas, GPUTheta{Chunk: ch})
	}
	for d := m.AlignSMs(0); d <= m.AlignSMs(m.TotalSMs); d += max(1, m.SMGranularity) {
		thetas = append(thetas, GPUTheta{Green: true, DecodeSMs: d})
	}
	cands := make([]Candidate, 0, len(thetas))
	for _, t := range thetas {
		c, err := t.Candidate(m)
		if err != nil {
			return nil, fmt.Errorf("hand grid: %w", err)
		}
		cands = append(cands, c)
	}
	return cands, nil
}
