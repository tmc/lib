package llmbench

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
)

// A Tolerance bounds the error of one logit: |got - ref| <= Abs + Rel*|ref|.
type Tolerance struct {
	Abs, Rel float64
}

// LuminalTolerance is the bound Luminal's llm_chat validation applies to
// every full-vocabulary FP32 logit row against Hugging Face Transformers.
var LuminalTolerance = Tolerance{Abs: 0.005, Rel: 0.0005}

// A LogitsReport summarizes a comparison of logit rows.
type LogitsReport struct {
	Rows   int
	MaxAbs float64 // largest |got - ref|
	// MaxRatio is the largest error divided by that element's allowed
	// error; at most 1 passes.
	MaxRatio float64
	// FirstFail is the [row, column] of the first element over tolerance,
	// or nil if every element passes.
	FirstFail []int
}

// OK reports whether every element was within tolerance.
func (r *LogitsReport) OK() bool { return r.FirstFail == nil }

// CompareLogits compares got with ref row by row under tol. Rows must have
// equal counts and lengths. Any NaN or infinity in either fails.
func CompareLogits(ref, got [][]float32, tol Tolerance) (*LogitsReport, error) {
	if len(ref) != len(got) {
		return nil, fmt.Errorf("compare logits: %d reference rows, %d rows", len(ref), len(got))
	}
	if len(ref) == 0 {
		return nil, errors.New("compare logits: no rows")
	}
	rep := &LogitsReport{Rows: len(ref)}
	for i := range ref {
		if len(ref[i]) != len(got[i]) {
			return nil, fmt.Errorf("compare logits: row %d: %d reference columns, %d columns", i, len(ref[i]), len(got[i]))
		}
		for j := range ref[i] {
			r, g := float64(ref[i][j]), float64(got[i][j])
			d := math.Abs(g - r)
			ratio := d / (tol.Abs + tol.Rel*math.Abs(r))
			if math.IsNaN(d) || math.IsInf(d, 0) {
				ratio = math.Inf(1)
			}
			rep.MaxAbs = max(rep.MaxAbs, d)
			rep.MaxRatio = max(rep.MaxRatio, ratio)
			if ratio > 1 && rep.FirstFail == nil {
				rep.FirstFail = []int{i, j}
			}
		}
	}
	return rep, nil
}

// ReadLogits reads rows of vocab little-endian float32 values from r until
// EOF. A trailing partial row is an error.
func ReadLogits(r io.Reader, vocab int) ([][]float32, error) {
	if vocab <= 0 {
		return nil, fmt.Errorf("read logits: vocab %d", vocab)
	}
	var rows [][]float32
	buf := make([]byte, 4*vocab)
	for {
		_, err := io.ReadFull(r, buf)
		if err == io.EOF {
			return rows, nil
		}
		if err != nil {
			return nil, fmt.Errorf("read logits: row %d: %w", len(rows), err)
		}
		row := make([]float32, vocab)
		for j := range row {
			row[j] = math.Float32frombits(binary.LittleEndian.Uint32(buf[4*j:]))
		}
		rows = append(rows, row)
	}
}

// WriteLogits writes rows as little-endian float32 values, the format
// [ReadLogits] reads.
func WriteLogits(w io.Writer, rows [][]float32) error {
	for i, row := range rows {
		buf := make([]byte, 4*len(row))
		for j, x := range row {
			binary.LittleEndian.PutUint32(buf[4*j:], math.Float32bits(x))
		}
		if _, err := w.Write(buf); err != nil {
			return fmt.Errorf("write logits: row %d: %w", i, err)
		}
	}
	return nil
}
