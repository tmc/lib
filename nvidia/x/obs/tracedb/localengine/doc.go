// Package localengine provides a strictly fail-closed, zero-cgo, pure-Go
// fallback [tracedb.Engine] backed by JSONL files (or in-memory storage).
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package localengine
