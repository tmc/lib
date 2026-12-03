// Package chdbengine provides an isolated, zero-cgo purego adapter for libchdb
// (in-process ClickHouse) with pinned SHA-256 library verification, dedicated
// restricted ClickHouse RBAC user isolation (`tracedb_ro`), ClickHouse C++
// AST classification, and a hard CUDA process isolation guard.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package chdbengine
