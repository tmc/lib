package cuda

import (
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
)

// PeerLink describes direct peer-to-peer capabilities between two CUDA devices.
type PeerLink struct {
	CanAccessPeer bool // cuDeviceCanAccessPeer
	P2PPerfRank   int  // cuDeviceGetP2PAttribute(PerformanceRank)
	AtomicSupport bool // cuDeviceGetP2PAttribute(NativeAtomicSupported)
}

// PeerTopology queries pairwise peer-to-peer link capabilities across devs.
// It returns an N×N matrix where result[i][j] describes direct access from
// devs[i] to devs[j]. Diagonal entries (i == j) are zero-valued.
//
// For a nil or empty slice, PeerTopology returns nil, nil.
func PeerTopology(devs []*Device) ([][]PeerLink, error) {
	return peerTopologyFrom(
		devs,
		func(src, dst *Device) (bool, error) {
			v, err := src.raw.CanAccessPeer(dst.raw)
			if err != nil {
				return false, err
			}
			return v != 0, nil
		},
		func(src *Device, attr driver.DeviceP2pattribute, dst *Device) (int, error) {
			v, err := src.raw.P2PAttribute(attr, dst.raw)
			if err != nil {
				return 0, err
			}
			return int(v), nil
		},
	)
}

func peerTopologyFrom(
	devs []*Device,
	canAccess func(src, dst *Device) (bool, error),
	p2pAttr func(src *Device, attr driver.DeviceP2pattribute, dst *Device) (int, error),
) ([][]PeerLink, error) {
	n := len(devs)
	if n == 0 {
		return nil, nil
	}
	for i, d := range devs {
		if d == nil {
			return nil, fmt.Errorf("cuda: peer topology: nil device at index %d", i)
		}
	}

	matrix := make([][]PeerLink, n)
	for i := range matrix {
		matrix[i] = make([]PeerLink, n)
	}
	if n == 1 {
		return matrix, nil
	}

	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if i == j {
				continue
			}
			ok, err := canAccess(devs[i], devs[j])
			if err != nil {
				return nil, fmt.Errorf("cuda: peer topology device %d->%d can access peer: %w", devs[i].ordinal, devs[j].ordinal, err)
			}
			if !ok {
				continue
			}
			rank, err := p2pAttr(devs[i], driver.DeviceP2PAttributePerformanceRank, devs[j])
			if err != nil {
				return nil, fmt.Errorf("cuda: peer topology device %d->%d performance rank: %w", devs[i].ordinal, devs[j].ordinal, err)
			}
			atomic, err := p2pAttr(devs[i], driver.DeviceP2PAttributeNativeAtomicSupported, devs[j])
			if err != nil {
				return nil, fmt.Errorf("cuda: peer topology device %d->%d native atomic support: %w", devs[i].ordinal, devs[j].ordinal, err)
			}
			matrix[i][j] = PeerLink{
				CanAccessPeer: true,
				P2PPerfRank:   rank,
				AtomicSupport: atomic != 0,
			}
		}
	}
	return matrix, nil
}
