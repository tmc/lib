//go:build !linux

package parity

const procSupported = false

func readProcSample(int) (*float64, *float64, *int64) { return nil, nil, nil }
