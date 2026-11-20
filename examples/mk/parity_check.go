package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// checkGreedyParity applies Gate 1's margin rule to the first n tokens
// got generated for reference prompt p: they must equal p's float32
// greedy tokens up to the first divergence, and the float32 top-2 logit
// margin at that divergence must be below limit, a near tie. It returns
// the divergence index, or -1, and why the rule failed, or "".
func checkGreedyParity(p ParityPromptReference, got []int32, n int, limit float64) (int, string) {
	for t := 0; t < n && t < len(p.Float32); t++ {
		if t >= len(got) {
			return t, fmt.Sprintf("generated %d tokens, want %d", len(got), n)
		}
		if got[t] == p.Float32[t] {
			continue
		}
		margin := 1.0
		if t < len(p.Float32Margin) {
			margin = p.Float32Margin[t]
		}
		if margin >= limit {
			return t, fmt.Sprintf("diverged at token %d (got %d, want fp32 %d) where top-2 logit margin %.4f >= %.2f",
				t, got[t], p.Float32[t], margin, limit)
		}
		return t, ""
	}
	return -1, ""
}

// checkReferenceDigests reports whether checkpoint directory dir is the
// one ref was made from: every file ref records a digest for must match
// it, as its source says, and every weight shard the step loads from dir
// must be among them.
func checkReferenceDigests(dir string, ref *ParityReferenceFile) error {
	if len(ref.CheckpointDigests) == 0 {
		return fmt.Errorf("parity reference records no checkpoint digests")
	}
	names := make([]string, 0, len(ref.CheckpointDigests))
	for name := range ref.CheckpointDigests {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		want := strings.ToLower(ref.CheckpointDigests[name])
		got, err := fileDigest(filepath.Join(dir, name), ref.CheckpointDigestSources[name])
		if err != nil {
			return fmt.Errorf("parity reference: %w", err)
		}
		if got != want {
			return fmt.Errorf("parity reference: %s digest %s, reference has %s; it was made from another checkpoint", name, got, want)
		}
	}
	shards, err := discoverSafetensorsFiles(dir)
	if err != nil {
		return err
	}
	for _, path := range shards {
		if _, ok := ref.CheckpointDigests[filepath.Base(path)]; !ok {
			return fmt.Errorf("parity reference has no digest for %s, which the step loads", filepath.Base(path))
		}
	}
	return nil
}

// fileDigest returns the digest of path as ids_reference.py computes it
// for source: the Hugging Face cache blob name a symlink points to, or
// the SHA-256 of the content.
func fileDigest(path, source string) (string, error) {
	switch source {
	case "hf_cache_blob_name":
		target, err := os.Readlink(path)
		if err != nil {
			return "", err
		}
		return strings.ToLower(filepath.Base(target)), nil
	case "sha256_content", "":
		f, err := os.Open(path)
		if err != nil {
			return "", err
		}
		defer f.Close()
		h := sha256.New()
		if _, err := io.Copy(h, f); err != nil {
			return "", err
		}
		return hex.EncodeToString(h.Sum(nil)), nil
	default:
		return "", fmt.Errorf("%s: unknown digest source %q", filepath.Base(path), source)
	}
}
