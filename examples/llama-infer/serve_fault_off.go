//go:build !faultbench && !tpu

package main

import "github.com/tmc/lib/nvidia/x/cuda"

// serveFaults plants nothing outside a faultbench build. Its methods are
// constants the compiler removes, so the default build holds no hook.
type serveFaults struct{}

func loadServeFaults() (*serveFaults, error)      { return nil, nil }
func serveFaultSource(src string) (string, error) { return src, nil }
func (*serveFaults) setHold(*cuda.Module) error   { return nil }
func (*serveFaults) recapture(int) bool           { return false }
func (*serveFaults) syncDue() bool                { return false }
func (*serveFaults) promptRows(limit int) int     { return limit }
