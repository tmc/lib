package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

// captureModuleJoin reports how much of a capture's kernel work is joined to
// the exact code that ran. Kernels is the denominator: every kernel record.
// WithModule counts those the producer followed back to a module, and
// WithDigest those whose module image was stored and hashed, so
// WithDigest/Kernels is the share of kernel work a reader can tie to bytes.
//
// The remaining counts say why a kernel with a module has no digest: its
// image was not stored (over budget, or not written), the module id named
// two different images in one process, or the stored file could not be read.
// Resolution is the producer's account of the handles it had to ask the
// driver about, present when the producer reported one.
type captureModuleJoin struct {
	Kernels      uint64                   `json:"kernels"`
	WithModule   uint64                   `json:"with_module"`
	WithDigest   uint64                   `json:"with_digest"`
	Unstored     uint64                   `json:"unstored,omitempty"`
	Ambiguous    uint64                   `json:"ambiguous,omitempty"`
	Unreadable   uint64                   `json:"unreadable,omitempty"`
	Resolution   *captureModuleResolution `json:"resolution,omitempty"`
	GraphModules *captureGraphModules     `json:"graph_modules,omitempty"`
}

// captureModuleResolution is the agent's module_resolution object from its
// finalized record. Attempts are code handles the agent's tables missed and
// it asked the driver about, once each; the outcomes partition them. Seeded
// counts launches that loaded a module and bound its image, and SeedFailed
// those whose image the driver could not name.
type captureModuleResolution struct {
	Attempts      uint64 `json:"attempts"`
	Resolved      uint64 `json:"resolved"`
	NoDriver      uint64 `json:"no_driver"`
	NoRuntime     uint64 `json:"no_runtime"`
	RuntimeError  uint64 `json:"runtime_error"`
	DriverError   uint64 `json:"driver_error"`
	UnknownModule uint64 `json:"unknown_module"`
	TableFull     uint64 `json:"table_full"`
	Unclassified  uint64 `json:"unclassified"`
	Seeded        uint64 `json:"seeded"`
	SeedFailed    uint64 `json:"seed_failed"`
}

// captureGraphModules partitions kernel activity lookups by the recorded
// node binding. TableFull counts rejected bindings, not activity records.
type captureGraphModules struct {
	Matched   uint64 `json:"matched"`
	Unbound   uint64 `json:"unbound"`
	Missing   uint64 `json:"missing"`
	TableFull uint64 `json:"table_full"`
}

// add accumulates o into j, for a capture merged from several processes.
func (j *captureModuleJoin) add(o *captureModuleJoin) {
	if o == nil {
		return
	}
	j.Kernels += o.Kernels
	j.WithModule += o.WithModule
	j.WithDigest += o.WithDigest
	j.Unstored += o.Unstored
	j.Ambiguous += o.Ambiguous
	j.Unreadable += o.Unreadable
	if g := o.GraphModules; g != nil {
		if j.GraphModules == nil {
			j.GraphModules = new(captureGraphModules)
		}
		j.GraphModules.Matched += g.Matched
		j.GraphModules.Unbound += g.Unbound
		j.GraphModules.Missing += g.Missing
		j.GraphModules.TableFull += g.TableFull
	}
	if r := o.Resolution; r != nil {
		if j.Resolution == nil {
			j.Resolution = new(captureModuleResolution)
		}
		j.Resolution.Attempts += r.Attempts
		j.Resolution.Resolved += r.Resolved
		j.Resolution.NoDriver += r.NoDriver
		j.Resolution.NoRuntime += r.NoRuntime
		j.Resolution.RuntimeError += r.RuntimeError
		j.Resolution.DriverError += r.DriverError
		j.Resolution.UnknownModule += r.UnknownModule
		j.Resolution.TableFull += r.TableFull
		j.Resolution.Unclassified += r.Unclassified
		j.Resolution.Seeded += r.Seeded
		j.Resolution.SeedFailed += r.SeedFailed
	}
}

// stampModuleDigests hashes the module images one producer wrote under dir
// and stamps each kernel record that names a module with the sha256 of that
// module's image, recording the digest on the module too. It runs once the
// journal is read, never while the target runs.
//
// A module id is the driver's number within one process, so the join is
// keyed by it and by nothing else: two modules holding kernels of the same
// name get the digests of their own images. An id whose stored images differ
// is left undigested and counted, because the record cannot say which ran.
func stampModuleDigests(dir string, modules []captureModule, activities []captureActivity) captureModuleJoin {
	var join captureModuleJoin
	digests := make(map[uint32]string)
	ambiguous := make(map[uint32]bool)
	unreadable := make(map[uint32]bool)
	for i := range modules {
		m := &modules[i]
		if !m.Stored || m.File == "" || m.ID == 0 {
			continue
		}
		sum, err := moduleDigest(filepath.Join(dir, "modules", m.File))
		if err != nil {
			unreadable[m.ID] = true
			continue
		}
		m.SHA256 = sum
		if prev, ok := digests[m.ID]; ok && prev != sum {
			ambiguous[m.ID] = true
		}
		digests[m.ID] = sum
	}
	for i := range activities {
		a := &activities[i]
		if a.Subtype != "kernel" {
			continue
		}
		join.Kernels++
		if a.ModuleID == 0 {
			continue
		}
		join.WithModule++
		sum, ok := digests[a.ModuleID]
		switch {
		case ambiguous[a.ModuleID]:
			join.Ambiguous++
		case ok:
			a.ModuleSHA256 = sum
			join.WithDigest++
		case unreadable[a.ModuleID]:
			join.Unreadable++
		default:
			join.Unstored++
		}
	}
	return join
}

// moduleDigest returns the hex sha256 of the file at path.
func moduleDigest(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("open module image: %w", err)
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", fmt.Errorf("hash module image: %w", err)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
