package cuda

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

func TestPeerTopologyEdgeCases(t *testing.T) {
	if got, err := PeerTopology(nil); err != nil || got != nil {
		t.Fatalf("PeerTopology(nil) = (%v, %v), want (nil, nil)", got, err)
	}
	if got, err := PeerTopology([]*Device{}); err != nil || got != nil {
		t.Fatalf("PeerTopology(empty) = (%v, %v), want (nil, nil)", got, err)
	}

	single := []*Device{{ordinal: 0}}
	got, err := PeerTopology(single)
	if err != nil {
		t.Fatalf("PeerTopology(single): %v", err)
	}
	if len(got) != 1 || len(got[0]) != 1 || got[0][0] != (PeerLink{}) {
		t.Fatalf("PeerTopology(single) = %+v, want 1x1 zero matrix", got)
	}

	if _, err := PeerTopology([]*Device{{ordinal: 0}, nil}); err == nil {
		t.Fatal("PeerTopology with nil element = nil error, want error")
	}
}

func TestPeerTopologyMatrix(t *testing.T) {
	devs := []*Device{{ordinal: 0}, {ordinal: 1}, {ordinal: 2}}

	// 0 <-> 1 connected over NVLink (rank 0, native atomics); 2 isolated.
	canAccess := func(src, dst *Device) (bool, error) {
		return (src.ordinal == 0 && dst.ordinal == 1) || (src.ordinal == 1 && dst.ordinal == 0), nil
	}
	p2pAttr := func(src *Device, attr driver.DeviceP2pattribute, dst *Device) (int, error) {
		switch attr {
		case driver.DeviceP2PAttributePerformanceRank:
			return 0, nil
		case driver.DeviceP2PAttributeNativeAtomicSupported:
			return 1, nil
		default:
			t.Fatalf("unexpected P2P attribute %v", attr)
			return 0, nil
		}
	}

	got, err := peerTopologyFrom(devs, canAccess, p2pAttr)
	if err != nil {
		t.Fatalf("peerTopologyFrom: %v", err)
	}
	if len(got) != 3 {
		t.Fatalf("len(matrix) = %d, want 3", len(got))
	}

	wantConnected := PeerLink{CanAccessPeer: true, P2PPerfRank: 0, AtomicSupport: true}
	if got[0][1] != wantConnected || got[1][0] != wantConnected {
		t.Errorf("0<->1 links = (%+v, %+v), want %+v", got[0][1], got[1][0], wantConnected)
	}
	for i := 0; i < 3; i++ {
		if got[i][i] != (PeerLink{}) {
			t.Errorf("diagonal [%d][%d] = %+v, want zero", i, i, got[i][i])
		}
	}
	if got[0][2].CanAccessPeer || got[2][0].CanAccessPeer || got[1][2].CanAccessPeer || got[2][1].CanAccessPeer {
		t.Errorf("isolated device 2 links unexpectedly connected: %+v", got)
	}
}

func TestPeerTopologyErrors(t *testing.T) {
	devs := []*Device{{ordinal: 0}, {ordinal: 1}}
	boom := errors.New("p2p failed")

	if _, err := peerTopologyFrom(
		devs,
		func(src, dst *Device) (bool, error) { return false, boom },
		nil,
	); !errors.Is(err, boom) {
		t.Errorf("canAccess error = %v, want %v", err, boom)
	}

	if _, err := peerTopologyFrom(
		devs,
		func(src, dst *Device) (bool, error) { return true, nil },
		func(src *Device, attr driver.DeviceP2pattribute, dst *Device) (int, error) {
			if attr == driver.DeviceP2PAttributePerformanceRank {
				return 0, boom
			}
			return 0, nil
		},
	); !errors.Is(err, boom) {
		t.Errorf("perfRank error = %v, want %v", err, boom)
	}

	if _, err := peerTopologyFrom(
		devs,
		func(src, dst *Device) (bool, error) { return true, nil },
		func(src *Device, attr driver.DeviceP2pattribute, dst *Device) (int, error) {
			if attr == driver.DeviceP2PAttributeNativeAtomicSupported {
				return 0, boom
			}
			return 0, nil
		},
	); !errors.Is(err, boom) {
		t.Errorf("atomic error = %v, want %v", err, boom)
	}
}
