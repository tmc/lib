package bwprobe

import (
	"crypto/sha256"
	_ "embed"
	"fmt"
	"slices"
)

//go:embed kernel.cu
var source string

// Source returns the CUDA source of the probe's kernels.
func Source() string { return source }

// SourceSHA256 returns the hex SHA-256 of [Source].
func SourceSHA256() string { return fmt.Sprintf("%x", sha256.Sum256([]byte(source))) }

// Names of the kernels in [Source], and the layout they share. Both take
// (src, dst, chunks, ctl, lead_ns, window_ns, out) and are launched with
// [Threads] threads per block.
const (
	CopyKernel = "bw_copy"
	FMAKernel  = "bw_fma"

	Threads  = 1024
	OutWords = 8 // 64-bit words each block writes

	// ChunkBytes is what one chunk of bw_copy reads, and again what it
	// writes: 32 lanes of 8 vectors of 16 bytes.
	ChunkBytes = 32 * 8 * 16

	// ChunkFLOPs is what one chunk of bw_fma computes: 32 lanes, 64
	// steps of 8 multiply-adds of two FLOPs each.
	ChunkFLOPs = 32 * 64 * 8 * 2
)

// Reasons a launch is discarded.
const (
	DiscardUnwritten = "unwritten" // a block wrote nothing
	DiscardMoved     = "moved"     // a block ended on another SM than it started on
	DiscardPlacement = "placement" // the blocks ran on other SMs than the arm allows
	DiscardLate      = "late"      // a block started after the window opened
	DiscardWork      = "work"      // a block counted no chunk
	DiscardDeadline  = "deadline"  // blocks of launches that share the window saw different deadlines
)

// A Launch is what the blocks of one launch wrote, reduced.
type Launch struct {
	Blocks   int
	SMs      []int  // distinct SMs the blocks ran on, ascending
	Units    uint64 // chunks counted in the window
	Start    uint64 // %globaltimer when the first counted chunk began
	End      uint64 // and when the last ended
	Deadline uint64
	First    uint64 // %globaltimer when the first block started
	Last     uint64 // and when the last block ended
}

// Span returns the device nanoseconds from the first counted chunk's start
// to the last one's end.
func (l Launch) Span() uint64 { return l.End - l.Start }

// Rate returns perUnit times the counted chunks per second of [Launch.Span].
func (l Launch) Rate(perUnit float64) float64 {
	if l.End <= l.Start {
		return 0
	}
	return float64(l.Units) * perUnit / float64(l.Span()) * 1e9
}

// Decode reduces the words a launch's blocks wrote, [OutWords] per block,
// for a window of the given length. It returns the reason to discard the
// launch, or "" if it counts: every block wrote, stayed on one SM, started
// before the window opened and counted at least one chunk, and all saw one
// deadline.
func Decode(words []uint64, window uint64) (Launch, string) {
	var l Launch
	if len(words) == 0 || len(words)%OutWords != 0 {
		return l, DiscardUnwritten
	}
	l.Start, l.First = ^uint64(0), ^uint64(0)
	for b := 0; b < len(words); b += OutWords {
		w := words[b : b+OutWords]
		if w[0] == 0 || w[1] == 0 || w[7] == 0 {
			return Launch{}, DiscardUnwritten
		}
		if w[0] != w[1] {
			return Launch{}, DiscardMoved
		}
		if l.Deadline == 0 {
			l.Deadline = w[7]
		}
		if w[7] != l.Deadline {
			return Launch{}, DiscardDeadline
		}
		if w[7] < window || w[2] > w[7]-window {
			return Launch{}, DiscardLate
		}
		if w[4] == 0 || w[6] <= w[5] {
			return Launch{}, DiscardWork
		}
		l.Blocks++
		l.SMs = append(l.SMs, int(w[0])-1)
		l.Units += w[4]
		l.Start, l.End = min(l.Start, w[5]), max(l.End, w[6])
		l.First, l.Last = min(l.First, w[2]), max(l.Last, w[3])
	}
	slices.Sort(l.SMs)
	l.SMs = slices.Compact(l.SMs)
	return l, ""
}

// Overlap returns the share of a window of the given length during which
// every one of the launches was counting chunks.
func Overlap(window uint64, ls ...Launch) float64 {
	if len(ls) == 0 || window == 0 {
		return 0
	}
	lo, hi := ls[0].Start, ls[0].End
	for _, l := range ls[1:] {
		lo, hi = max(lo, l.Start), min(hi, l.End)
	}
	if hi <= lo {
		return 0
	}
	return float64(hi-lo) / float64(window)
}

// Disjoint reports whether no SM ran blocks of both launches.
func Disjoint(a, b Launch) bool {
	for _, sm := range a.SMs {
		if _, ok := slices.BinarySearch(b.SMs, sm); ok {
			return false
		}
	}
	return true
}
