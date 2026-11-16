package devicetable_test

import (
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// TestGB10Measured20261116 checks the profile a GB10 record taken with
// L2, cluster-size and copy instruments gives: each value the record
// measured must arrive in the profile as probed, through its instrument,
// with the value the device reported.
func TestGB10Measured20261116(t *testing.T) {
	data, err := os.ReadFile("testdata/facts-gb10-20261116.json")
	if err != nil {
		t.Fatal(err)
	}
	f, err := devicetable.DecodeFacts(data)
	if err != nil {
		t.Fatal(err)
	}
	p, err := f.Profile()
	if err != nil {
		t.Fatal(err)
	}
	if p.Product != "GB10" {
		t.Fatalf("product %q, want GB10", p.Product)
	}
	tests := []struct {
		name       string
		got        devicetable.Value
		value      int64
		instrument string
	}{
		{"SMs", p.SMs, 48, "DevAttrMultiprocessorCount"},
		{"L2Bytes", p.L2Bytes, 24 << 20, "DevAttrL2CacheSize"},
		{"ClusterSize", p.ClusterSize, 8, "cuOccupancyMaxPotentialClusterSize"},
		{"ClusterSizeOptin", p.ClusterSizeOptin, 12, "cuOccupancyMaxPotentialClusterSize"},
		{"MemoryBytes", p.MemoryBytes, 130662936576, "cuDeviceTotalMem"},
		{"MemoryReadGBps", p.MemoryReadGBps, 236, "streamread.Run"},
		{"HostToDeviceGBps", p.HostToDeviceGBps, 59, "cuMemcpyHtoDAsync"},
	}
	for _, tt := range tests {
		if tt.got.Value != tt.value || tt.got.Source != devicetable.Probed || tt.got.Instrument != tt.instrument {
			t.Errorf("%s = %d %s %q, want %d probed %q", tt.name, tt.got.Value, tt.got.Source, tt.got.Instrument, tt.value, tt.instrument)
		}
	}
	// The measured read rate never replaces the cited peak.
	if m := p.MemoryGBps; m.Value != 273 || m.Source != devicetable.Unverified {
		t.Errorf("MemoryGBps = %d %s, want the cited peak 273 unverified", m.Value, m.Source)
	}
	// A single-node, single-GPU host measures neither of these.
	for name, v := range map[string]devicetable.Value{"HostToDeviceRemoteGBps": p.HostToDeviceRemoteGBps, "PeerGBps": p.PeerGBps} {
		if v.Source == devicetable.Probed {
			t.Errorf("%s is probed: %+v", name, v)
		}
	}
}
