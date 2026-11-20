// SPDX-License-Identifier: Apache-2.0

package logprob

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"slices"
	"strings"
)

// WeightsDigest identifies the logical tensors of a model: each tensor's
// name, dtype, shape and bytes as the model reads them, independent of
// how they are split across files.
type WeightsDigest struct {
	Algo    string         `json:"algo"`
	Root    string         `json:"root"`
	Tensors []TensorDigest `json:"tensors"`
}

// A TensorDigest is the digest of one logical tensor.
type TensorDigest struct {
	Name   string `json:"name"`
	DType  string `json:"dtype"`
	Shape  []int  `json:"shape"`
	SHA256 string `json:"sha256"`
}

// DigestAlgo is the algorithm [DigestTensors] implements.
const DigestAlgo = "sha256-logical-v0"

// DigestTensor returns the digest of one tensor's bytes.
func DigestTensor(name, dtype string, shape []int, data []byte) TensorDigest {
	sum := sha256.Sum256(data)
	return TensorDigest{Name: name, DType: dtype, Shape: slices.Clone(shape), SHA256: hex.EncodeToString(sum[:])}
}

// DigestTensors returns the digest of a model's tensors. Root is the
// SHA-256 of one line per tensor, sorted by name:
// "name dtype d0,d1,... sha256\n".
func DigestTensors(tensors []TensorDigest) (*WeightsDigest, error) {
	ts := slices.Clone(tensors)
	slices.SortFunc(ts, func(a, b TensorDigest) int { return strings.Compare(a.Name, b.Name) })
	h := sha256.New()
	for i, t := range ts {
		if i > 0 && ts[i-1].Name == t.Name {
			return nil, fmt.Errorf("tensor %q appears twice", t.Name)
		}
		dims := make([]string, len(t.Shape))
		for j, d := range t.Shape {
			dims[j] = fmt.Sprint(d)
		}
		fmt.Fprintf(h, "%s %s %s %s\n", t.Name, t.DType, strings.Join(dims, ","), t.SHA256)
	}
	return &WeightsDigest{Algo: DigestAlgo, Root: hex.EncodeToString(h.Sum(nil)), Tensors: ts}, nil
}
