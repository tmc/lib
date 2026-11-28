// Package batchargmax defines the deterministic BatchArgmax source recipe.
package batchargmax

import (
	"bytes"
	"errors"
)

// PairedLoad is the identifier of the two-lane-stream scan recipe.
const PairedLoad = "batch-argmax-paired-load-v1"

const declaration = `extern "C" __global__ void BatchArgmax(`

const stockScan = `    float best = -3.402823466e+38F;
    int index = -1;
    for (int i = tid; i < vocab; i += blockDim.x) {
        if (row[i] > best || (row[i] == best && (index < 0 || i < index))) {
            best = row[i]; index = i;
        }
    }
`

const pairedScan = `    float best = -3.402823466e+38F;
    int index = -1;
    float pairedBest = -3.402823466e+38F;
    int pairedIndex = -1;
    for (int i = tid; i < vocab; i += 2 * blockDim.x) {
        const int j = i + blockDim.x;
        const float a = row[i];
        const float next = j < vocab ? row[j] : -3.402823466e+38F;
        if (a > best || (a == best && (index < 0 || i < index))) {
            best = a; index = i;
        }
        if (j < vocab &&
            (next > pairedBest || (next == pairedBest && (pairedIndex < 0 || j < pairedIndex)))) {
            pairedBest = next; pairedIndex = j;
        }
    }
    if (pairedIndex >= 0 &&
        (pairedBest > best || (pairedBest == best && (index < 0 || pairedIndex < index)))) {
        best = pairedBest; index = pairedIndex;
    }
`

// RewritePairedLoad replaces the stock scan with two independent accumulators.
// The second load is guarded at the vocabulary boundary. The per-thread
// results retain the original value and lowest-index ordering and feed the
// unchanged block reduction. Callers must separately pin the original source.
func RewritePairedLoad(source []byte) ([]byte, error) {
	if bytes.Count(source, []byte(declaration)) != 1 || bytes.Count(source, []byte(stockScan)) != 1 {
		return nil, errors.New("expected one stock BatchArgmax declaration and scan")
	}
	entry := bytes.Index(source, []byte(declaration))
	scan := bytes.Index(source, []byte(stockScan))
	const scanPrefix = `    const float* row = logits + b * vocab;
`
	if scan <= entry || !bytes.HasSuffix(source[entry:scan], []byte(scanPrefix)) ||
		bytes.Contains(source[entry:scan], []byte("\n}")) ||
		!bytes.HasPrefix(source[scan+len(stockScan):], []byte("    values[tid] = best; indices[tid] = index;\n")) {
		return nil, errors.New("stock scan is outside the expected BatchArgmax body")
	}
	return bytes.Replace(source, []byte(stockScan), []byte(pairedScan), 1), nil
}
