package txtar

import (
	"bytes"
	"fmt"
	"strings"
)

type diffKind uint8

const (
	diffEqual diffKind = iota
	diffDelete
	diffInsert
)

type diffOp struct {
	kind diffKind
	line string // line text without trailing '\n'
	nl   bool   // whether the original line ended with '\n'
}

type linePiece struct {
	text string
	nl   bool
}

// splitLinesWithNL splits b into logical lines, preserving whether the final
// line ended with '\n'. An empty slice returns nil.
func splitLinesWithNL(b []byte) []linePiece {
	if len(b) == 0 {
		return nil
	}
	var out []linePiece
	for len(b) > 0 {
		i := bytes.IndexByte(b, '\n')
		if i < 0 {
			out = append(out, linePiece{text: string(b), nl: false})
			break
		}
		out = append(out, linePiece{text: string(b[:i]), nl: true})
		b = b[i+1:]
	}
	return out
}

// UnifiedDiff returns a unified diff of the named byte sequences.
// It returns an empty string when both sequences are identical.
func UnifiedDiff(oldName, newName string, oldData, newData []byte) string {
	if bytes.Equal(oldData, newData) {
		return ""
	}
	a := splitLinesWithNL(oldData)
	b := splitLinesWithNL(newData)
	ops := myersDiff(a, b)
	return formatUnifiedDiff(oldName, newName, ops, 3)
}

// myersDiff computes a shortest edit script between line slices a and b.
// If the edit distance exceeds maxMyersD, it falls back to a whole-slice
// delete+insert so memory and latency stay bounded on huge generated files.
func myersDiff(a, b []linePiece) []diffOp {
	n, m := len(a), len(b)
	if n == 0 && m == 0 {
		return nil
	}
	if n == 0 {
		ops := make([]diffOp, m)
		for i, lp := range b {
			ops[i] = diffOp{kind: diffInsert, line: lp.text, nl: lp.nl}
		}
		return ops
	}
	if m == 0 {
		ops := make([]diffOp, n)
		for i, lp := range a {
			ops[i] = diffOp{kind: diffDelete, line: lp.text, nl: lp.nl}
		}
		return ops
	}

	const maxMyersD = 2048
	maxD := n + m
	if maxD > maxMyersD {
		maxD = maxMyersD
	}
	offset := maxD
	v := make([]int, 2*maxD+1)
	trace := make([][]int, 0, maxD+1)

	foundD := -1
	for d := 0; d <= maxD; d++ {
		if d == 0 {
			trace = append(trace, nil)
		} else {
			prev := make([]int, 2*(d-1)+1)
			copy(prev, v[offset-(d-1):offset+(d-1)+1])
			trace = append(trace, prev)
		}

		for k := -d; k <= d; k += 2 {
			var x int
			if k == -d || (k != d && v[offset+k-1] < v[offset+k+1]) {
				x = v[offset+k+1]
			} else {
				x = v[offset+k-1] + 1
			}
			y := x - k
			for x < n && y < m && a[x] == b[y] {
				x++
				y++
			}
			v[offset+k] = x
			if x >= n && y >= m {
				foundD = d
				break
			}
		}
		if foundD >= 0 {
			break
		}
	}

	if foundD < 0 {
		// Fallback for very large diffs: emit delete-all then insert-all.
		ops := make([]diffOp, 0, n+m)
		for _, lp := range a {
			ops = append(ops, diffOp{kind: diffDelete, line: lp.text, nl: lp.nl})
		}
		for _, lp := range b {
			ops = append(ops, diffOp{kind: diffInsert, line: lp.text, nl: lp.nl})
		}
		return ops
	}

	// Backtrack from (n, m) to (0, 0).
	var rev []diffOp
	x, y := n, m
	for d := foundD; d > 0; d-- {
		vp := trace[d]
		prevOff := d - 1
		k := x - y

		var prevK int
		if k == -d || (k != d && vp[prevOff+k-1] < vp[prevOff+k+1]) {
			prevK = k + 1
		} else {
			prevK = k - 1
		}
		prevX := vp[prevOff+prevK]
		prevY := prevX - prevK

		for x > prevX && y > prevY {
			x--
			y--
			rev = append(rev, diffOp{kind: diffEqual, line: a[x].text, nl: a[x].nl})
		}
		if x == prevX {
			y--
			rev = append(rev, diffOp{kind: diffInsert, line: b[y].text, nl: b[y].nl})
		} else {
			x--
			rev = append(rev, diffOp{kind: diffDelete, line: a[x].text, nl: a[x].nl})
		}
	}
	for x > 0 && y > 0 {
		x--
		y--
		rev = append(rev, diffOp{kind: diffEqual, line: a[x].text, nl: a[x].nl})
	}

	// Reverse in place.
	for i, j := 0, len(rev)-1; i < j; i, j = i+1, j-1 {
		rev[i], rev[j] = rev[j], rev[i]
	}
	return rev
}

type diffHunk struct {
	oldStart int
	oldCount int
	newStart int
	newCount int
	ops      []diffOp
}

func formatUnifiedDiff(oldName, newName string, ops []diffOp, context int) string {
	// Identify indices of non-equal ops.
	type span struct{ start, end int }
	var spans []span
	for i, op := range ops {
		if op.kind == diffEqual {
			continue
		}
		s := i - context
		if s < 0 {
			s = 0
		}
		e := i + context + 1
		if e > len(ops) {
			e = len(ops)
		}
		if len(spans) > 0 && s <= spans[len(spans)-1].end {
			spans[len(spans)-1].end = e
		} else {
			spans = append(spans, span{start: s, end: e})
		}
	}
	if len(spans) == 0 {
		return ""
	}

	// Precompute 1-based line numbers before each op.
	oldLine := make([]int, len(ops)+1)
	newLine := make([]int, len(ops)+1)
	ol, nl := 1, 1
	for i, op := range ops {
		oldLine[i] = ol
		newLine[i] = nl
		switch op.kind {
		case diffEqual:
			ol++
			nl++
		case diffDelete:
			ol++
		case diffInsert:
			nl++
		}
	}
	oldLine[len(ops)] = ol
	newLine[len(ops)] = nl

	var sb strings.Builder
	fmt.Fprintf(&sb, "--- %s\n+++ %s\n", oldName, newName)

	for _, sp := range spans {
		var h diffHunk
		h.oldStart = oldLine[sp.start]
		h.newStart = newLine[sp.start]
		h.ops = ops[sp.start:sp.end]
		for _, op := range h.ops {
			switch op.kind {
			case diffEqual:
				h.oldCount++
				h.newCount++
			case diffDelete:
				h.oldCount++
			case diffInsert:
				h.newCount++
			}
		}
		if h.oldCount == 0 {
			h.oldStart--
		}
		if h.newCount == 0 {
			h.newStart--
		}
		fmt.Fprintf(&sb, "@@ -%d,%d +%d,%d @@\n", h.oldStart, h.oldCount, h.newStart, h.newCount)
		for _, op := range h.ops {
			var prefix byte
			switch op.kind {
			case diffEqual:
				prefix = ' '
			case diffDelete:
				prefix = '-'
			case diffInsert:
				prefix = '+'
			}
			sb.WriteByte(prefix)
			sb.WriteString(op.line)
			sb.WriteByte('\n')
			if !op.nl {
				sb.WriteString("\\ No newline at end of file\n")
			}
		}
	}
	return sb.String()
}
