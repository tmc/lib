package astedit

import (
	"bytes"
	"fmt"
	"strings"
)

type diffOpKind byte

const (
	diffEqual  diffOpKind = ' '
	diffDelete diffOpKind = '-'
	diffInsert diffOpKind = '+'
)

type diffLine struct {
	kind diffOpKind
	text string
}

// unifiedDiff produces a standard unified diff with 3 lines of context.
// It returns "" when oldSrc and newSrc are identical.
func unifiedDiff(path string, oldSrc, newSrc []byte) string {
	if bytes.Equal(oldSrc, newSrc) {
		return ""
	}
	oldLines := splitDiffLines(string(oldSrc))
	newLines := splitDiffLines(string(newSrc))
	ops := diffLines(oldLines, newLines)

	const ctxLines = 3
	type hunkRange struct {
		start, end int // indices into ops
	}
	var hunks []hunkRange
	for i := 0; i < len(ops); i++ {
		if ops[i].kind == diffEqual {
			continue
		}
		start := max(0, i-ctxLines)
		j := i
		for j < len(ops) {
			if ops[j].kind != diffEqual {
				j++
				continue
			}
			// Check if another change lies within 2*ctxLines.
			next := j
			for next < len(ops) && ops[next].kind == diffEqual && next-j <= 2*ctxLines {
				next++
			}
			if next < len(ops) && ops[next].kind != diffEqual {
				j = next
				continue
			}
			break
		}
		end := min(len(ops), j+ctxLines)
		hunks = append(hunks, hunkRange{start: start, end: end})
		i = end - 1
	}
	if len(hunks) == 0 {
		return ""
	}

	var b strings.Builder
	fmt.Fprintf(&b, "--- a/%s\n+++ b/%s\n", path, path)

	oldPos, newPos := 1, 1
	opIdx := 0
	for _, h := range hunks {
		for opIdx < h.start {
			switch ops[opIdx].kind {
			case diffEqual:
				oldPos++
				newPos++
			case diffDelete:
				oldPos++
			case diffInsert:
				newPos++
			}
			opIdx++
		}
		oldStart, newStart := oldPos, newPos
		oldCount, newCount := 0, 0
		for k := h.start; k < h.end; k++ {
			switch ops[k].kind {
			case diffEqual:
				oldCount++
				newCount++
			case diffDelete:
				oldCount++
			case diffInsert:
				newCount++
			}
		}
		if oldCount == 0 && oldStart > 0 {
			oldStart--
		}
		if newCount == 0 && newStart > 0 {
			newStart--
		}
		fmt.Fprintf(&b, "@@ -%d,%d +%d,%d @@\n", oldStart, oldCount, newStart, newCount)
		for k := h.start; k < h.end; k++ {
			op := ops[k]
			b.WriteByte(byte(op.kind))
			b.WriteString(op.text)
			if !strings.HasSuffix(op.text, "\n") {
				b.WriteString("\n\\ No newline at end of file\n")
			}
			switch op.kind {
			case diffEqual:
				oldPos++
				newPos++
			case diffDelete:
				oldPos++
			case diffInsert:
				newPos++
			}
		}
		opIdx = h.end
	}
	return b.String()
}

func splitDiffLines(s string) []string {
	if s == "" {
		return nil
	}
	var out []string
	for len(s) > 0 {
		if nl := strings.IndexByte(s, '\n'); nl >= 0 {
			out = append(out, s[:nl+1])
			s = s[nl+1:]
		} else {
			out = append(out, s)
			break
		}
	}
	return out
}

// diffLines computes an edit script between oldLines and newLines, stripping
// common prefix/suffix lines first and using LCS DP on the differing middle.
func diffLines(oldLines, newLines []string) []diffLine {
	prefix := 0
	for prefix < len(oldLines) && prefix < len(newLines) && oldLines[prefix] == newLines[prefix] {
		prefix++
	}
	oldEnd, newEnd := len(oldLines), len(newLines)
	for oldEnd > prefix && newEnd > prefix && oldLines[oldEnd-1] == newLines[newEnd-1] {
		oldEnd--
		newEnd--
	}

	var out []diffLine
	for i := 0; i < prefix; i++ {
		out = append(out, diffLine{kind: diffEqual, text: oldLines[i]})
	}

	a := oldLines[prefix:oldEnd]
	b := newLines[prefix:newEnd]
	m, n := len(a), len(b)

	// Guard against quadratic blowup on huge diffs by falling back to a single
	// replace block when m*n > 4_000_000.
	if m*n > 4_000_000 {
		for _, l := range a {
			out = append(out, diffLine{kind: diffDelete, text: l})
		}
		for _, l := range b {
			out = append(out, diffLine{kind: diffInsert, text: l})
		}
	} else {
		dp := make([]int, (m+1)*(n+1))
		stride := n + 1
		for i := m - 1; i >= 0; i-- {
			for j := n - 1; j >= 0; j-- {
				if a[i] == b[j] {
					dp[i*stride+j] = dp[(i+1)*stride+(j+1)] + 1
				} else if dp[(i+1)*stride+j] >= dp[i*stride+(j+1)] {
					dp[i*stride+j] = dp[(i+1)*stride+j]
				} else {
					dp[i*stride+j] = dp[i*stride+(j+1)]
				}
			}
		}
		i, j := 0, 0
		for i < m && j < n {
			if a[i] == b[j] {
				out = append(out, diffLine{kind: diffEqual, text: a[i]})
				i++
				j++
			} else if dp[(i+1)*stride+j] >= dp[i*stride+(j+1)] {
				out = append(out, diffLine{kind: diffDelete, text: a[i]})
				i++
			} else {
				out = append(out, diffLine{kind: diffInsert, text: b[j]})
				j++
			}
		}
		for ; i < m; i++ {
			out = append(out, diffLine{kind: diffDelete, text: a[i]})
		}
		for ; j < n; j++ {
			out = append(out, diffLine{kind: diffInsert, text: b[j]})
		}
	}

	for i := oldEnd; i < len(oldLines); i++ {
		out = append(out, diffLine{kind: diffEqual, text: oldLines[i]})
	}
	return out
}
