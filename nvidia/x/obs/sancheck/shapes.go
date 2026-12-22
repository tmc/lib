package sancheck

import (
	"context"
	"crypto/sha256"
	"fmt"
	"math/rand/v2"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

// ParamBound declares the legal domain of one integer kernel shape parameter
// (for example element count, row/col extent, sequence length, or head dim).
type ParamBound struct {
	Name     string `json:"name"`
	Min      int    `json:"min"`
	Max      int    `json:"max"`
	Align    int    `json:"align,omitempty"`     // required divisibility; <= 1 means 1
	Tile     int    `json:"tile,omitempty"`      // block/tile size for non-multiple edges
	AllowOdd bool   `json:"allow_odd,omitempty"` // explicitly probe odd values (e.g. odd head dims)
}

// Validate checks that b describes a non-empty legal domain.
func (b ParamBound) Validate() error {
	if strings.TrimSpace(b.Name) == "" {
		return fmt.Errorf("sancheck: param bound requires non-empty name")
	}
	if b.Min < 0 || b.Max < b.Min {
		return fmt.Errorf("sancheck: param %q invalid range [%d, %d]", b.Name, b.Min, b.Max)
	}
	if b.Align < 0 {
		return fmt.Errorf("sancheck: param %q negative align %d", b.Name, b.Align)
	}
	return nil
}

// Legal reports whether v satisfies b.
func (b ParamBound) Legal(v int) bool {
	if v < b.Min || v > b.Max {
		return false
	}
	if b.Align > 1 && v%b.Align != 0 {
		return false
	}
	return true
}

// EdgeValues returns deduplicated legal boundary values for b: Min (including 1
// when legal), non-multiples around Tile (tile-1, tile, tile+1, 2*tile-1,
// 2*tile+1), odd values when AllowOdd is set, and Max.
func (b ParamBound) EdgeValues() []int {
	align := max(1, b.Align)
	roundUp := func(v int) int {
		if v <= b.Min {
			v = b.Min
		}
		if rem := v % align; rem != 0 {
			v += align - rem
		}
		return v
	}
	roundDown := func(v int) int {
		if v >= b.Max {
			v = b.Max
		}
		if rem := v % align; rem != 0 {
			v -= rem
		}
		return v
	}

	var raw []int
	add := func(v int) {
		if b.Legal(v) {
			raw = append(raw, v)
		}
	}

	add(roundUp(b.Min))
	add(1)

	if b.Tile > 0 {
		t := b.Tile
		for _, cand := range []int{
			t - 1, t, t + 1,
			2*t - 1, 2*t + 1,
			roundDown(t - 1), roundUp(t + 1),
		} {
			add(cand)
		}
	}

	if b.AllowOdd && align%2 != 0 {
		for _, cand := range []int{1, 3, 5, 7, 17, 31, 33, 63, 65, 127, 129} {
			add(cand)
		}
		if b.Max%2 == 1 {
			add(b.Max)
		} else {
			add(b.Max - 1)
		}
	}

	add(roundDown(b.Max))

	slices.Sort(raw)
	return slices.Compact(raw)
}

// LegalShapeSpec describes a kernel's tested shapes and declared parameter/CTA
// bounds for legal-shape fuzzing.
type LegalShapeSpec struct {
	Kernel string             `json:"kernel"`
	Tested []map[string]int   `json:"tested,omitempty"`
	Params []ParamBound       `json:"params"`
	Block  contract.DimBounds `json:"block,omitzero"`
	Grid   contract.DimBounds `json:"grid,omitzero"`
	Seed   []byte             `json:"-"`
}

// LegalShape is one concrete legal launch shape emitted by [LegalShapeSet].
type LegalShape struct {
	Source string         `json:"source"` // "tested", "edge", or "fuzz"
	Params map[string]int `json:"params"`
}

// Key returns a canonical, deterministic string key for s.Params.
func (s LegalShape) Key() string {
	names := make([]string, 0, len(s.Params))
	for k := range s.Params {
		names = append(names, k)
	}
	sort.Strings(names)
	var b strings.Builder
	for i, k := range names {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(k)
		b.WriteByte('=')
		b.WriteString(strconv.Itoa(s.Params[k]))
	}
	return b.String()
}

// LegalShapeSet enumerates tested shapes, edge shapes (1, non-multiples of
// block/tile, max allowed, odd head dims where legal), and pseudo-random
// legal shapes up to maxCases (0 means no extra fuzz shapes beyond tested +
// edges). The pseudo-random shapes are drawn from a ChaCha8 stream keyed by
// the SHA-256 of spec.Seed (by default, of the kernel name), so a spec always
// yields the same set.
func LegalShapeSet(spec LegalShapeSpec, maxCases int) ([]LegalShape, error) {
	if len(spec.Params) == 0 {
		return nil, fmt.Errorf("sancheck: legal shape set for %q requires at least one ParamBound", spec.Kernel)
	}
	for _, p := range spec.Params {
		if err := p.Validate(); err != nil {
			return nil, err
		}
	}

	seen := make(map[string]bool)
	var out []LegalShape
	emit := func(source string, vals map[string]int) bool {
		for _, p := range spec.Params {
			v, ok := vals[p.Name]
			if !ok || !p.Legal(v) {
				return false
			}
		}
		cp := make(map[string]int, len(vals))
		for k, v := range vals {
			cp[k] = v
		}
		sh := LegalShape{Source: source, Params: cp}
		key := sh.Key()
		if seen[key] {
			return false
		}
		seen[key] = true
		out = append(out, sh)
		return true
	}

	for _, t := range spec.Tested {
		emit("tested", t)
	}

	anchor := make(map[string]int, len(spec.Params))
	for _, p := range spec.Params {
		if len(spec.Tested) > 0 {
			if v, ok := spec.Tested[0][p.Name]; ok && p.Legal(v) {
				anchor[p.Name] = v
				continue
			}
		}
		edges := p.EdgeValues()
		if len(edges) > 0 {
			anchor[p.Name] = edges[0]
		}
	}

	minCorner := make(map[string]int, len(spec.Params))
	maxCorner := make(map[string]int, len(spec.Params))
	for _, p := range spec.Params {
		edges := p.EdgeValues()
		if len(edges) == 0 {
			continue
		}
		minCorner[p.Name] = edges[0]
		maxCorner[p.Name] = edges[len(edges)-1]
		for _, v := range edges {
			cand := make(map[string]int, len(anchor))
			for k, av := range anchor {
				cand[k] = av
			}
			cand[p.Name] = v
			emit("edge", cand)
		}
	}
	emit("edge", minCorner)
	emit("edge", maxCorner)

	if maxCases > len(out) {
		seed := spec.Seed
		if len(seed) == 0 {
			seed = []byte("sancheck-legal-shapes:" + spec.Kernel)
		}
		r := rand.New(rand.NewChaCha8(sha256.Sum256(seed)))
		limit := maxCases * 4
		for i := 0; i < limit && len(out) < maxCases; i++ {
			cand := make(map[string]int, len(spec.Params))
			for _, p := range spec.Params {
				align := max(1, p.Align)
				lo := (p.Min + align - 1) / align
				hi := p.Max / align
				if hi < lo {
					cand[p.Name] = p.Min
					continue
				}
				step := lo + r.IntN(hi-lo+1)
				cand[p.Name] = step * align
			}
			emit("fuzz", cand)
		}
	}

	return out, nil
}

// DefaultSanpatchTimeout bounds a single sanpatch-instrumented launch so an
// early warp exit before an intra-CTA barrier cannot hang the fuzz worker.
const DefaultSanpatchTimeout = 10 * time.Second

// DefaultSanpatchConfig returns a [sanpatch.Config] wired with global bounds,
// shared-memory bounds, and barrier divergence hooks.
func DefaultSanpatchConfig(patchCubin []byte) sanpatch.Config {
	return sanpatch.Config{
		PatchCubin: patchCubin,
		ExtraHooks: sanpatch.SharedAndBarrierHooks(),
	}
}

// RunSanpatchLaunch runs fn under a bounded timeout and verifies fail-closed
// [sanpatch.CheckLiveness] on the returned oracle stats.
func RunSanpatchLaunch(ctx context.Context, timeout time.Duration, oracle *sanpatch.Oracle, fn func(context.Context) error) error {
	if timeout <= 0 {
		timeout = DefaultSanpatchTimeout
	}
	lctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	done := make(chan error, 1)
	go func() {
		done <- fn(lctx)
	}()

	select {
	case err := <-done:
		if err != nil {
			return err
		}
	case <-lctx.Done():
		return fmt.Errorf("sancheck: sanpatch launch timed out after %v (possible barrier hang after warp exit): %w", timeout, lctx.Err())
	}

	if oracle != nil {
		if err := sanpatch.CheckLiveness(oracle.Stats()); err != nil {
			return fmt.Errorf("sancheck: %w", err)
		}
	}
	return nil
}
