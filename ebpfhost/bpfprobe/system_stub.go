//go:build !linux || (!amd64 && !arm64)

package bpfprobe

import "github.com/tmc/lib/ebpfhost/bpfload"

func newSystemBackend(SystemConfig) (*Probe, systemBackend, error) {
	return nil, nil, bpfload.ErrUnsupported
}
