package diff

import (
	"fmt"
	"strings"
)

// MatchTierPropFingerprint labels Tier-3 operations aligned by a unique
// 1-to-1 structural property fingerprint across base and candidate snapshots.
const MatchTierPropFingerprint = "prop_fingerprint"

// opClassBucket classifies a measured SASSProfile into one structural op-class
// bucket ("mma", "dp4a", "fastmath", "atomic", or "fma"). It returns "" when
// the profile has no measured math/op-class instruction signal.
func opClassBucket(s SASSProfile) string {
	if s.Status != StatusMeasured {
		return ""
	}
	switch {
	case s.MMA > 0:
		return "mma"
	case s.DP4A > 0:
		return "dp4a"
	case s.FastMath > 0:
		return "fastmath"
	case s.Atomics > 0:
		return "atomic"
	case s.FFMA > 0 || s.HFMA2 > 0:
		return "fma"
	default:
		return ""
	}
}

// opPropFingerprint returns the Tier-3 structural property fingerprint
// (SASS MathPipe + op-class bucket + Launches) for op, or "" when op lacks
// measured SASS or a positive launch count.
func opPropFingerprint(op OpInput) string {
	if op.Launches <= 0 || op.SASS.Status != StatusMeasured {
		return ""
	}
	pipe := strings.ToLower(strings.TrimSpace(op.SASS.MathPipe))
	bucket := opClassBucket(op.SASS)
	if pipe == "" || bucket == "" {
		return ""
	}
	return fmt.Sprintf("prop:%s:%s:L%d", pipe, bucket, op.Launches)
}

// matchPropFingerprints aligns remaining unmatched base and candidate ops that
// share a strictly unique (1-to-1) structural property fingerprint within the
// same phase. Any colliding (>1 on either side) or zero-SASS ops are left
// unmarked so they remain in UnmatchedOps.
func matchPropFingerprints(baseOps []OpInput, baseUsed []bool, candOps []OpInput, candUsed []bool) []OpDelta {
	type indexed struct {
		key string
		idx []int
	}
	index := func(ops []OpInput, used []bool) map[string]*indexed {
		m := make(map[string]*indexed)
		for i, op := range ops {
			if used[i] {
				continue
			}
			fp := opPropFingerprint(op)
			if fp == "" {
				continue
			}
			pk := op.Phase + "\x00" + fp
			if m[pk] == nil {
				m[pk] = &indexed{key: fp}
			}
			m[pk].idx = append(m[pk].idx, i)
		}
		return m
	}

	bMap := index(baseOps, baseUsed)
	cMap := index(candOps, candUsed)

	var out []OpDelta
	for pk, cg := range cMap {
		bg, ok := bMap[pk]
		if !ok || len(cg.idx) != 1 || len(bg.idx) != 1 {
			continue
		}
		bi, ci := bg.idx[0], cg.idx[0]
		bo, co := baseOps[bi], candOps[ci]
		baseUsed[bi], candUsed[ci] = true, true
		out = append(out, OpDelta{
			MatchTier:     MatchTierPropFingerprint,
			Key:           cg.key,
			Phase:         co.Phase,
			BaseKernel:    bo.Kernel,
			CandKernel:    co.Kernel,
			Source:        co.Source,
			BaseWallMS:    bo.WallMS,
			CandWallMS:    co.WallMS,
			DeltaWallMS:   co.WallMS - bo.WallMS,
			BaseLaunches:  bo.Launches,
			CandLaunches:  co.Launches,
			DeltaLaunches: co.Launches - bo.Launches,
			BaseGEMM:      bo.GEMM,
			CandGEMM:      co.GEMM,
			GEMMDiff:      formatGEMMDiff(bo.GEMM, co.GEMM),
			SASS:          diffSASS(bo.SASS, co.SASS),
		})
	}
	return out
}
