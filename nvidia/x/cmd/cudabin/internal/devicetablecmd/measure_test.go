package devicetablecmd

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/mmap"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// fakeMeter is a device that reports fixed facts and records what measure
// asked of it.
type fakeMeter struct {
	name         string
	major, minor int
	attrs        map[driver.DeviceAttribute]int
	total, free  uint64
	points       []devicetable.ReadPoint
	streamErr    error
	probe        []mapResult

	streamBytes uint64
	probePath   string
	probeSum    uint64
	probeLayout *mmap.LayoutReport
	probeErr    error

	portable, optin int
	clusterErr      error
	clusterCalls    int

	h2dRates  []float64
	h2dBytes  uint64
	peerName  string
	peerRates []float64
	peerErr   error
	peerAsked int // ordinal PeerCopy was asked for; -1 if it was not called
}

func newFake() *fakeMeter {
	return &fakeMeter{
		name: "NVIDIA Test Device", major: 13, minor: 9,
		attrs: map[driver.DeviceAttribute]int{
			driver.DevAttrMultiprocessorCount:              40,
			driver.DevAttrMaxSharedMemoryPerBlock:          48 << 10,
			driver.DevAttrMaxSharedMemoryPerBlockOptin:     99 << 10,
			driver.DevAttrMaxSharedMemoryPerMultiprocessor: 100 << 10,
			driver.DevAttrMaxThreadsPerMultiprocessor:      1536,
			driver.DevAttrMaxBlocksPerMultiprocessor:       24,
			driver.DevAttrL2CacheSize:                      24 << 20,
			driver.DevAttrClusterLaunch:                    1,
		},
		total: 64 << 30, free: 32 << 30,
		points: []devicetable.ReadPoint{
			{SMs: 40, BytesInFlightPerSM: 16 << 10, Runs: 3, MedianGBps: 100, MinGBps: 99, MaxGBps: 101},
			{SMs: 40, BytesInFlightPerSM: 64 << 10, Runs: 3, MedianGBps: 120, MinGBps: 118, MaxGBps: 121},
		},
		probe: []mapResult{{
			Mode: devicetable.ModeRegistered, Method: "fake",
			Read: &devicetable.ReadPoint{SMs: 40, BytesInFlightPerSM: 64 << 10, Runs: 3, MedianGBps: 80, MinGBps: 79, MaxGBps: 81},
		}, {
			Mode: devicetable.ModePageable, Method: "fake", Stage: devicetable.StageGate, Err: errors.New("device lacks pageable access"),
		}},
		portable: 8, optin: 16,
		h2dRates:  []float64{52, 50, 51},
		peerName:  "NVIDIA Peer Device (device 1)",
		peerRates: []float64{300, 310, 305},
		peerAsked: -1,
	}
}

func (m *fakeMeter) Identity() (string, int, int, error) { return m.name, m.major, m.minor, nil }

func (m *fakeMeter) Attribute(a driver.DeviceAttribute) (int, error) {
	v, ok := m.attrs[a]
	if !ok {
		return 0, fmt.Errorf("attribute %v: not supported", a)
	}
	return v, nil
}

func (m *fakeMeter) Memory() (uint64, uint64, error) { return m.total, m.free, nil }

func (m *fakeMeter) Versions() (int, string, error) { return 13000, "fake compiler", nil }

func (m *fakeMeter) StreamRead(bytes uint64, runs int) (string, []devicetable.ReadPoint, error) {
	m.streamBytes = bytes
	return "fake stream read", m.points, m.streamErr
}

// MapProbe checks the file measure wrote the way the real probe would use
// it: cudammap must be able to lay it out, and its words must sum to sum.
func (m *fakeMeter) MapProbe(path string, sum uint64, runs int) []mapResult {
	m.probePath, m.probeSum = path, sum
	m.probeLayout, m.probeErr = mmap.InspectLayout(path)
	return m.probe
}

func (m *fakeMeter) ClusterSizes() (int, int, string, error) {
	m.clusterCalls++
	return m.portable, m.optin, "fake cluster query", m.clusterErr
}

func (m *fakeMeter) HostToDevice(bytes uint64, runs int) (string, []float64, error) {
	m.h2dBytes = bytes
	return "fake host copy", m.h2dRates, nil
}

func (m *fakeMeter) PeerCopy(peer int, bytes uint64, runs int) (string, string, []float64, error) {
	m.peerAsked = peer
	return m.peerName, "fake peer copy", m.peerRates, m.peerErr
}

func testOptions(t *testing.T) measureOptions {
	return measureOptions{
		Host: "test-host", Commit: "abc123", Date: time.Date(2026, 11, 11, 12, 0, 0, 0, time.UTC),
		Bytes: 1 << 30, Runs: 3, MapBytes: 1 << 20, MapDir: t.TempDir(),
		CopyBytes: 256 << 20, HostLocality: devicetable.LocalityRemote, Peer: 1,
		Log: io.Discard,
	}
}

func TestMeasure(t *testing.T) {
	m := newFake()
	opt := testOptions(t)
	f, err := measure(m, opt)
	if err != nil {
		t.Fatal(err)
	}
	if f.Device.Name != "NVIDIA Test Device" || f.Device.ComputeCapability != "13.9" || f.Device.Architecture != "sm_139" {
		t.Errorf("identity = %+v", f.Device)
	}
	if f.SMs() != 40 {
		t.Errorf("SMs = %d, want 40", f.SMs())
	}
	// The fake reports seven of the attributes in probes, and the cluster
	// query two more; the rest must be absent, not zero.
	if len(f.Attributes) != 9 {
		t.Errorf("%d attributes recorded, want the 7 the device reported and 2 cluster sizes", len(f.Attributes))
	}
	if v := f.Attributes["l2CacheSize"]; v.Value != 24<<20 || v.Source != devicetable.Probed || v.Instrument != "DevAttrL2CacheSize" {
		t.Errorf("l2CacheSize = %+v, want 24 MiB through DevAttrL2CacheSize", v)
	}
	for name, want := range map[string]int64{"clusterSize": 8, "clusterSizeOptin": 16} {
		if v := f.Attributes[name]; v.Value != want || v.Source != devicetable.Probed || v.Instrument != "cuOccupancyMaxPotentialClusterSize" || !strings.HasPrefix(v.Note, "fake cluster query") {
			t.Errorf("%s = %+v, want %d through cuOccupancyMaxPotentialClusterSize", name, v, want)
		}
	}
	if !strings.Contains(f.Attributes["clusterSizeOptin"].Note, "non-portable") {
		t.Errorf("clusterSizeOptin note %q does not say non-portable sizes were allowed", f.Attributes["clusterSizeOptin"].Note)
	}
	if m.h2dBytes != 256<<20 || m.peerAsked != 1 {
		t.Errorf("copies asked for %d bytes, peer %d; want %d bytes, peer 1", m.h2dBytes, m.peerAsked, 256<<20)
	}
	wantCopies := []devicetable.Copy{
		{Kind: devicetable.CopyHostToDevice, Locality: devicetable.LocalityRemote, Method: "fake host copy", Bytes: 256 << 20, Runs: 3, MedianGBps: 51, MinGBps: 50, MaxGBps: 52},
		{Kind: devicetable.CopyPeer, Peer: "NVIDIA Peer Device (device 1)", Method: "fake peer copy", Bytes: 256 << 20, Runs: 3, MedianGBps: 305, MinGBps: 300, MaxGBps: 310},
	}
	if !reflect.DeepEqual(f.Copies, wantCopies) {
		t.Errorf("copies = %+v\nwant %+v", f.Copies, wantCopies)
	}
	if p, err := f.Profile(); err != nil || p.HostToDeviceRemoteGBps.Value != 51 || p.PeerGBps.Value != 305 || p.HostToDeviceGBps.Known() || p.ClusterSizeOptin.Value != 16 || p.L2Bytes.Value != 24<<20 || p.MemoryBytes.Value != 64<<30 {
		t.Errorf("profile = %+v, %v; want the record's copy rates, cluster and L2 sizes, and no local copy rate", p, err)
	}
	if v, ok := f.Attributes["warpSize"]; ok {
		t.Errorf("warpSize = %+v, want it absent: the device did not report it", v)
	}
	if got := f.Attributes["multiprocessorCount"].Instrument; got != "DevAttrMultiprocessorCount" {
		t.Errorf("SM count instrument = %q", got)
	}
	if f.Memory == nil || f.Memory.TotalBytes != 64<<30 || f.Memory.FreeBytes == nil || *f.Memory.FreeBytes != 32<<30 {
		t.Errorf("memory = %+v", f.Memory)
	}
	if m.streamBytes != 1<<30 {
		t.Errorf("stream read asked for %d bytes, want %d", m.streamBytes, 1<<30)
	}
	if s := f.StreamRead; s == nil || s.GBps != 120 || s.BufferBytes != 1<<30 || s.Residency != "device" || s.Method != "fake stream read" {
		t.Errorf("stream read = %+v, want the best full-device median, 120", s)
	}
	h, ok := f.Mapping(devicetable.ModeRegistered)
	if !ok || !h.Works || h.Stage != "" || h.Status != "" || h.Read == nil || h.Read.MedianGBps != 80 {
		t.Fatalf("registered host mapping = %+v", h)
	}
	if p, ok := f.Mapping(devicetable.ModePageable); !ok || p.Works || p.Stage != devicetable.StageGate || p.Status != "device lacks pageable access" || p.Bytes != h.Bytes {
		t.Errorf("pageable host mapping = %+v, want the refusal the device gave", p)
	}
	if h.Bytes != probeHeaderBytes+1<<20 {
		t.Errorf("host mapping bytes = %d, want the file's size %d", h.Bytes, probeHeaderBytes+1<<20)
	}
	if c := f.Conditions; c.Host != "test-host" || c.Commit != "abc123" || c.CUDADriver != 13000 || c.Tool != measureTool || !c.Date.Equal(opt.Date) {
		t.Errorf("conditions = %+v", c)
	}

	// The probe file was a container cudammap lays out, page-aligned, and
	// it is gone, with its directory.
	if m.probeErr != nil {
		t.Fatalf("cudammap cannot lay out the probe file: %v", m.probeErr)
	}
	span, ok := m.probeLayout.Tensor("probe")
	if !ok || span.FileOffset != probeHeaderBytes || span.ByteLen != 1<<20 {
		t.Errorf("probe tensor = %+v, want %d bytes at %d", span, 1<<20, probeHeaderBytes)
	}
	if _, err := os.Stat(m.probePath); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("probe file still exists after measure: %v", err)
	}
	if left, _ := os.ReadDir(opt.MapDir); len(left) != 0 {
		t.Errorf("measure left %d entries in the map directory", len(left))
	}

	data, err := f.Encode()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := devicetable.DecodeFacts(data); err != nil {
		t.Errorf("the record measure built does not decode: %v", err)
	}
}

func TestMeasureSkips(t *testing.T) {
	m := newFake()
	opt := testOptions(t)
	opt.Bytes, opt.MapBytes, opt.CopyBytes = 0, 0, 0
	f, err := measure(m, opt)
	if err != nil {
		t.Fatal(err)
	}
	if f.StreamRead != nil || f.HostMappings != nil || f.Copies != nil {
		t.Errorf("skipped sections are present: stream %+v, mapping %+v, copies %+v", f.StreamRead, f.HostMappings, f.Copies)
	}
	if m.streamBytes != 0 || m.probePath != "" || m.h2dBytes != 0 || m.peerAsked != -1 {
		t.Error("measure ran a section it was told to skip")
	}
	data, err := f.Encode()
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"stream_read", "host_mappings", "copies"} {
		if bytes.Contains(data, []byte(key)) {
			t.Errorf("encoded record mentions %s, which was not measured", key)
		}
	}
}

// TestMeasureLeavesOutWhatTheDeviceLacks checks that a device without
// cluster launch records no cluster size, and a peer without peer access
// no peer copy: absent, not zero.
func TestMeasureLeavesOutWhatTheDeviceLacks(t *testing.T) {
	for _, tt := range []struct {
		name string
		edit func(*fakeMeter, *measureOptions)
	}{
		{"no cluster launch", func(m *fakeMeter, _ *measureOptions) { m.attrs[driver.DevAttrClusterLaunch] = 0 }},
		{"no cluster launch attribute", func(m *fakeMeter, _ *measureOptions) { delete(m.attrs, driver.DevAttrClusterLaunch) }},
		{"no peer access", func(m *fakeMeter, _ *measureOptions) { m.peerErr = fmt.Errorf("%w: devices 0 and 1", errNoPeerAccess) }},
		{"no peer asked for", func(_ *fakeMeter, o *measureOptions) { o.Peer = -1 }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m := newFake()
			opt := testOptions(t)
			var log bytes.Buffer
			opt.Log = &log
			tt.edit(m, &opt)
			f, err := measure(m, opt)
			if err != nil {
				t.Fatal(err)
			}
			_, portable := f.Attributes["clusterSize"]
			_, optin := f.Attributes["clusterSizeOptin"]
			_, peer := f.Copy(devicetable.CopyPeer, "")
			_, host := f.Copy(devicetable.CopyHostToDevice, devicetable.LocalityRemote)
			wantCluster := m.attrs[driver.DevAttrClusterLaunch] != 0
			wantPeer := m.peerErr == nil && opt.Peer >= 0
			if portable != wantCluster || optin != wantCluster || (m.clusterCalls > 0) != wantCluster {
				t.Errorf("cluster sizes recorded %v/%v after %d queries, want %v", portable, optin, m.clusterCalls, wantCluster)
			}
			if peer != wantPeer || !host {
				t.Errorf("peer copy recorded %v, host copy %v; want %v, true", peer, host, wantPeer)
			}
			if !wantCluster && !strings.Contains(log.String(), "cluster sizes not measured") {
				t.Errorf("log %q does not say why the cluster sizes are absent", log.String())
			}
			if m.peerErr != nil && !strings.Contains(log.String(), "no peer access: devices 0 and 1") {
				t.Errorf("log %q does not say why the peer copy is absent", log.String())
			}
			if _, err := f.Encode(); err != nil {
				t.Error(err)
			}
		})
	}
}

func TestMeasureRecordsAFailedProbe(t *testing.T) {
	for _, tt := range []struct {
		name  string
		res   mapResult
		code  int
		coded bool
	}{
		{"gate", mapResult{Mode: devicetable.ModeRegistered, Method: "fake", Stage: devicetable.StageGate, Err: errors.New("device lacks host registration")}, 0, false},
		{"register", mapResult{Mode: devicetable.ModeRegistered, Method: "fake", Stage: devicetable.StageRegister, Err: fmt.Errorf("cuMemHostRegister: %w", driver.Result(801))}, 801, true},
		{"map", mapResult{Mode: devicetable.ModeRegistered, Method: "fake", Stage: devicetable.StageMap, Err: fmt.Errorf("mmap: %w", syscall.ENOMEM)}, int(syscall.ENOMEM), true},
		{"readback", mapResult{Mode: devicetable.ModeRegistered, Method: "fake", Stage: devicetable.StageReadback, Err: errors.New("sums differ")}, 0, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m := newFake()
			m.probe = []mapResult{tt.res}
			opt := testOptions(t)
			f, err := measure(m, opt)
			if err != nil {
				t.Fatalf("a failed probe is a fact to record, not an error: %v", err)
			}
			h, ok := f.Mapping(devicetable.ModeRegistered)
			if !ok || h.Works || h.Stage != tt.res.Stage || h.Status != tt.res.Err.Error() || h.Read != nil {
				t.Fatalf("host mapping = %+v", h)
			}
			if (h.Code != nil) != tt.coded || (tt.coded && *h.Code != tt.code) {
				t.Errorf("code = %v, want %d (present %v)", h.Code, tt.code, tt.coded)
			}
			if left, _ := os.ReadDir(opt.MapDir); len(left) != 0 {
				t.Errorf("a failed probe left %d entries in the map directory", len(left))
			}
		})
	}
}

func TestMeasureRefuses(t *testing.T) {
	for _, tt := range []struct {
		name string
		edit func(*fakeMeter, *measureOptions)
		want string
	}{
		{"no SM count", func(m *fakeMeter, _ *measureOptions) { delete(m.attrs, driver.DevAttrMultiprocessorCount) }, "0 SMs"},
		{"buffer larger than free memory", func(m *fakeMeter, _ *measureOptions) { m.free = 1 << 20 }, "does not fit"},
		{"stream read fails", func(m *fakeMeter, _ *measureOptions) { m.streamErr = errors.New("launch failed") }, "launch failed"},
		{"no full-device point", func(m *fakeMeter, _ *measureOptions) { m.points = m.points[:1]; m.points[0].SMs = 8 }, "no point on all 40 SMs"},
		{"no commit", func(_ *fakeMeter, o *measureOptions) { o.Commit = "" }, "commit"},
		{"no runs", func(_ *fakeMeter, o *measureOptions) { o.Runs = 0 }, "0 runs"},
		{"probe tries nothing", func(m *fakeMeter, _ *measureOptions) { m.probe = nil }, "tried no mode"},
		{"probe repeats a mode", func(m *fakeMeter, _ *measureOptions) { m.probe = append(m.probe, m.probe[0]) }, "two registered"},
		{"cluster query fails", func(m *fakeMeter, _ *measureOptions) { m.clusterErr = errors.New("no occupancy") }, "no occupancy"},
		{"a zero cluster size", func(m *fakeMeter, _ *measureOptions) { m.portable, m.optin = 0, 0 }, "portable size 0"},
		{"opt-in below portable", func(m *fakeMeter, _ *measureOptions) { m.optin = 4 }, "non-portable 4"},
		{"an unknown host locality", func(_ *fakeMeter, o *measureOptions) { o.HostLocality = "near" }, `host locality "near"`},
		{"copy buffer larger than free memory", func(_ *fakeMeter, o *measureOptions) { o.CopyBytes = 33 << 30 }, "pass a smaller -copy-bytes"},
		{"a zero copy rate", func(m *fakeMeter, _ *measureOptions) { m.h2dRates[1] = 0 }, "sample 0"},
		{"an infinite copy rate", func(m *fakeMeter, _ *measureOptions) { m.peerRates[0] = math.Inf(1) }, "sample +Inf"},
		{"a negative copy rate", func(m *fakeMeter, _ *measureOptions) { m.h2dRates[2] = -1 }, "sample -1"},
		{"fewer rates than copies", func(m *fakeMeter, _ *measureOptions) { m.h2dRates = m.h2dRates[:2] }, "2 rates of 3 copies"},
		{"peer copy fails", func(m *fakeMeter, _ *measureOptions) { m.peerErr = errors.New("copy failed") }, "peer copy: copy failed"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m := newFake()
			opt := testOptions(t)
			tt.edit(m, &opt)
			_, err := measure(m, opt)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("measure error = %v, want one mentioning %q", err, tt.want)
			}
		})
	}
}

func TestWriteProbeFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "probe.safetensors")
	size, sum, err := writeProbeFile(path, 3<<20+12345)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if size != probeHeaderBytes+3<<20 || uint64(len(data)) != size {
		t.Fatalf("size = %d, file holds %d, want %d", size, len(data), probeHeaderBytes+3<<20)
	}
	var want uint64
	words := data[probeHeaderBytes:]
	seen := map[uint32]bool{}
	for i := 0; i < len(words); i += 4 {
		w := binary.LittleEndian.Uint32(words[i:])
		want += uint64(w)
		if i < 4096 {
			seen[w] = true
		}
	}
	if sum != want {
		t.Errorf("sum = %#x, the file's words sum to %#x", sum, want)
	}
	if len(seen) != 1024 {
		t.Errorf("the first 1024 words hold %d distinct values, want 1024", len(seen))
	}
}

func TestParseKernelDriver(t *testing.T) {
	for _, tt := range []struct{ text, want string }{
		{"NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  580.95.05  Release Build  (dvs-builder@U22-I3-AE18-23-3)  Tue Sep 23 09:42:01 UTC 2025\nGCC version:  gcc version 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04)\n", "580.95.05"},
		{"NVRM version: NVIDIA UNIX x86_64 Kernel Module  570.86  Fri Jan 24 2025\n", "570.86"},
		{"GCC version:  gcc version 13.3.0\n", ""},
		{"", ""},
	} {
		if got := parseKernelDriver(tt.text); got != tt.want {
			t.Errorf("parseKernelDriver(%q) = %q, want %q", tt.text, got, tt.want)
		}
	}
}

// TestMeasureRecordsNoHostName checks that a record carries only the label
// its caller gives, never the machine's host name.
func TestMeasureRecordsNoHostName(t *testing.T) {
	opt := testOptions(t)
	opt.Host = ""
	f, err := measure(newFake(), opt)
	if err != nil {
		t.Fatal(err)
	}
	if f.Conditions.Host != "" {
		t.Errorf("record host = %q, want none", f.Conditions.Host)
	}
	if err := f.Validate(); err != nil {
		t.Errorf("a record with no host label: %v", err)
	}
	b, err := json.Marshal(f)
	if err != nil {
		t.Fatal(err)
	}
	if name, err := os.Hostname(); err == nil && name != "" && strings.Contains(string(b), name) {
		t.Errorf("record names the host %q", name)
	}
}
