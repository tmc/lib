package telemetry

import (
	"encoding/binary"
	"errors"
	"math"
	"runtime"
	"testing"
	"testing/fstest"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestParseIBRate(t *testing.T) {
	bps, ok := parseIBRateBytesPerSec("400 Gb/sec (4X HDR)\n")
	if !ok {
		t.Fatal("parseIBRateBytesPerSec(400 Gb/sec) = false, want true")
	}
	want := 50e9
	if math.Abs(bps-want) > 1 {
		t.Fatalf("bps = %v, want %v", bps, want)
	}
	for _, bad := range []string{"", "0 Gb/sec", "-10 Gb/sec", "unknown"} {
		if got, ok := parseIBRateBytesPerSec(bad); ok {
			t.Errorf("parseIBRateBytesPerSec(%q) = (%v, true), want (_, false)", bad, got)
		}
	}
}

func TestIBPortSamplerSysfs(t *testing.T) {
	// 400 Gb/sec = 50e9 bytes/sec.
	// Over 2s, 25e9 bytes = 6.25e9 4-octet words -> 25% utilization.
	fsys := fstest.MapFS{
		"mlx5_0/ports/1/rate":                    {Data: []byte("400 Gb/sec (4X NDR)\n")},
		"mlx5_0/ports/1/counters/port_xmit_data": {Data: []byte("1000000000\n")},
		"mlx5_0/ports/1/counters/port_rcv_data":  {Data: []byte("2000000000\n")},
	}
	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)

	s, err := NewIBPortSampler("mlx5_0", 1,
		WithIBSysfsRoot(fsys),
		WithIBClock(func() time.Time { return now }),
	)
	if err != nil {
		t.Fatalf("NewIBPortSampler: %v", err)
	}

	// First sample establishes baseline -> (0, false, nil), never spoofs 0.0 idle.
	if u, ok, err := s.Sample(); err != nil || ok || u != 0 {
		t.Fatalf("first Sample() = (%v, %v, %v), want (0, false, nil)", u, ok, err)
	}

	// Advance 2s and increment xmit by 6_250_000_000 4-octet words (= 25e9 bytes -> 12.5e9 B/s -> 0.25 util).
	now = now.Add(2 * time.Second)
	fsys["mlx5_0/ports/1/counters/port_xmit_data"] = &fstest.MapFile{Data: []byte("7250000000\n")}
	fsys["mlx5_0/ports/1/counters/port_rcv_data"] = &fstest.MapFile{Data: []byte("2000000000\n")}

	u, ok, err := s.Sample()
	if err != nil || !ok {
		t.Fatalf("second Sample() = (%v, %v, %v), want (0.25, true, nil)", u, ok, err)
	}
	if math.Abs(u-0.25) > 1e-6 {
		t.Fatalf("second Sample() util = %v, want 0.25", u)
	}

	// Counter reset/wrap clamps delta to 0 rather than underflowing uint64.
	now = now.Add(1 * time.Second)
	fsys["mlx5_0/ports/1/counters/port_xmit_data"] = &fstest.MapFile{Data: []byte("100\n")}
	u, ok, err = s.Sample()
	if err != nil || !ok || u != 0 {
		t.Fatalf("wrap Sample() = (%v, %v, %v), want (0, true, nil)", u, ok, err)
	}
}

func TestIBPortSamplerNetlink(t *testing.T) {
	// Synthetic sysfs with rate but NO counters/ directory (SR-IOV VF pod).
	fsys := fstest.MapFS{
		"mlx5_0/ports/1/rate": {Data: []byte("400 Gb/sec (4X NDR)\n")},
	}
	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)

	// Build real NETLINK_RDMA stat payload bytes and parse through parseNetlinkStatPayload.
	buildPayload := func(txBytes, rxBytes uint64) []byte {
		var txVal, rxVal [8]byte
		binary.LittleEndian.PutUint64(txVal[:], txBytes)
		binary.LittleEndian.PutUint64(rxVal[:], rxBytes)

		var entryTX, entryRX []byte
		entryTX = appendNLAttr(entryTX, rdmaNLAHwCounterName, append([]byte(rdmaNLOptionalTxBytes), 0))
		entryTX = appendNLAttr(entryTX, rdmaNLAHwCounterValue, txVal[:])
		entryRX = appendNLAttr(entryRX, rdmaNLAHwCounterName, append([]byte(rdmaNLOptionalRxBytes), 0))
		entryRX = appendNLAttr(entryRX, rdmaNLAHwCounterValue, rxVal[:])

		var nest []byte
		nest = appendNLAttr(nest, rdmaNLAHwCounterEntry, entryTX)
		nest = appendNLAttr(nest, rdmaNLAHwCounterEntry, entryRX)

		var payload []byte
		payload = appendNLAttr(payload, rdmaNLAHwCounters, nest)
		return payload
	}

	curTX := uint64(1_000_000)
	curRX := uint64(2_000_000)
	s, err := NewIBPortSampler("mlx5_0", 1,
		WithIBSysfsRoot(fsys),
		WithIBClock(func() time.Time { return now }),
		WithIBNetlinkCounters(func(device string, port int) (map[string]uint64, error) {
			out := make(map[string]uint64)
			parseNetlinkStatPayload(buildPayload(curTX, curRX), out)
			return out, nil
		}),
	)
	if err != nil {
		t.Fatalf("NewIBPortSampler: %v", err)
	}

	if _, ok, err := s.Sample(); err != nil || ok {
		t.Fatalf("netlink baseline Sample() = (_, %v, %v), want (_, false, nil)", ok, err)
	}

	// Netlink counters are ALREADY raw bytes (NOT 4-octet words).
	// +10e9 bytes over 1s on 50e9 B/s link = 0.20 utilization (if mistakenly *4 would be 0.80).
	now = now.Add(1 * time.Second)
	curRX += 10_000_000_000
	u, ok, err := s.Sample()
	if err != nil || !ok {
		t.Fatalf("netlink Sample() = (%v, %v, %v), want (0.20, true, nil)", u, ok, err)
	}
	if math.Abs(u-0.20) > 1e-6 {
		t.Fatalf("netlink util = %v, want 0.20 (netlink bytes must not be scaled by 4)", u)
	}
}

func TestIBPortSamplerNonLinuxUnsupported(t *testing.T) {
	if runtime.GOOS == "linux" {
		t.Skip("non-Linux refusal check only applies on non-Linux hosts")
	}
	s, err := NewIBPortSampler("mlx5_0", 1)
	if err != nil {
		t.Fatalf("NewIBPortSampler: %v", err)
	}
	_, _, err = s.Sample()
	if !errors.Is(err, cuda.ErrUnsupported) {
		t.Fatalf("Sample() on %s err = %v, want cuda.ErrUnsupported", runtime.GOOS, err)
	}
}
