package ncclx

import (
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"testing/fstest"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

func TestEncodeTable(t *testing.T) {
	two := []Window{
		{Handle: 0x10, Base: 0x1000, Size: 4096, Lsa: []driver.DevicePtr{0xa0, 0xa1}, Peers: []driver.DevicePtr{0xb0, 0xb1, 0xb2}},
		{Handle: 0x20, Base: 0x2000, Size: 8192, Multimem: 0xc0, Lsa: []driver.DevicePtr{0xa2}},
	}
	tests := []struct {
		name                         string
		rank, nranks, lsaRank, lsaSz int32
		windows                      []Window
		want                         map[int]uint64 // word index after the header -> value
	}{
		{name: "empty", rank: 0, nranks: 1, lsaRank: 0, lsaSz: 1},
		{
			name: "one rank", rank: 0, nranks: 1, lsaRank: 0, lsaSz: 1,
			windows: []Window{{Handle: 7, Base: 0x100, Size: 64, Lsa: []driver.DevicePtr{0x200}, Peers: []driver.DevicePtr{0x200}}},
			want:    map[int]uint64{0: 7, 1: 0x100, 2: 64, 3: 0, 4: 0x200, 5: 0x200},
		},
		{
			// Stride is 4 + lsaSize + nranks = 9 words; missing
			// addresses are zero.
			name: "short slices", rank: 1, nranks: 3, lsaRank: 1, lsaSz: 2, windows: two,
			want: map[int]uint64{
				0: 0x10, 1: 0x1000, 2: 4096, 3: 0, 4: 0xa0, 5: 0xa1, 6: 0xb0, 7: 0xb1, 8: 0xb2,
				9: 0x20, 10: 0x2000, 11: 8192, 12: 0xc0, 13: 0xa2, 14: 0, 15: 0, 16: 0, 17: 0,
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := encodeTable(tt.rank, tt.nranks, tt.lsaRank, tt.lsaSz, tt.windows)
			stride := 4 + int(tt.lsaSz) + int(tt.nranks)
			if want := 32 + 8*stride*len(tt.windows); len(b) != want {
				t.Fatalf("length %d, want %d", len(b), want)
			}
			hdr := make([]uint32, 8)
			for i := range hdr {
				hdr[i] = binary.LittleEndian.Uint32(b[4*i:])
			}
			wantHdr := []uint32{TableMagic, 1, uint32(tt.rank), uint32(tt.nranks), uint32(tt.lsaRank), uint32(tt.lsaSz), uint32(len(tt.windows)), 0}
			for i := range hdr {
				if hdr[i] != wantHdr[i] {
					t.Errorf("header word %d = %#x, want %#x", i, hdr[i], wantHdr[i])
				}
			}
			for i, v := range tt.want {
				if got := binary.LittleEndian.Uint64(b[32+8*i:]); got != v {
					t.Errorf("word %d = %#x, want %#x", i, got, v)
				}
			}
		})
	}
}

func TestRequirementsValidate(t *testing.T) {
	tests := []struct {
		r        Requirements
		ok       bool
		needsGin bool
	}{
		{Requirements{}, true, false},
		{Requirements{LsaBarriers: 4}, true, false},
		{Requirements{LLA2ABlocks: 1, LLA2ASlots: 64}, true, false},
		{Requirements{Barriers: 2, GinBarriers: 2, GinSignals: 4, GinCounters: 2, GinContexts: 2, GinQueueDepth: 64}, true, true},
		{Requirements{WorldGinBarriers: 1, RailGinBarriers: 1, GinForceEnable: true, GinConnection: nccl.GinConnectionRail, GinType: nccl.GinTypeProxy}, true, true},
		{Requirements{LsaBarriers: -1}, false, false},
		{Requirements{Barriers: -1}, false, false},
		{Requirements{LLA2ABlocks: 1}, false, false},
		{Requirements{LLA2ASlots: 8}, false, false},
		{Requirements{LLA2ABlocks: -1, LLA2ASlots: -1}, false, false},
		{Requirements{GinContexts: -1}, false, false},
		{Requirements{GinSignals: -1}, false, false},
		{Requirements{GinCounters: -1}, false, false},
		{Requirements{GinQueueDepth: -1}, false, false},
		{Requirements{GinBarriers: -1}, false, false},
		{Requirements{WorldGinBarriers: -1}, false, false},
		{Requirements{RailGinBarriers: -1}, false, false},
		{Requirements{GinConnection: -1}, false, true},
		{Requirements{GinConnection: nccl.GinConnectionCustomStride + 1}, false, true},
		{Requirements{GinType: -1}, false, true},
		{Requirements{GinType: 1}, false, true},
		{Requirements{GinType: nccl.GinMaxTypes}, false, true},
	}
	for _, tt := range tests {
		if err := tt.r.validate(); (err == nil) != tt.ok {
			t.Errorf("%+v: validate() = %v, want ok %t", tt.r, err, tt.ok)
		}
		if got := tt.r.needsGin(); got != tt.needsGin {
			t.Errorf("%+v: needsGin() = %t, want %t", tt.r, got, tt.needsGin)
		}
	}
}

func TestGinCapabilityFromProperties(t *testing.T) {
	props := nccl.NewCommProperties()
	cap0 := GinCapabilityFromProperties(props)
	if cap0.Supported() || cap0.HostRMASupport {
		t.Fatalf("empty properties reported Supported=%t HostRMA=%t, want false", cap0.Supported(), cap0.HostRMASupport)
	}

	props.GinType = nccl.GinTypeGdaki
	props.RailedGinType = nccl.GinTypeProxy
	props.GinConnectionType = nccl.GinConnectionFull
	props.GinMinStride = 1
	props.HostRmaSupport = true
	props.GinSupport[nccl.GinTypeProxy] = true
	props.GinSupport[nccl.GinTypeGdaki] = true

	got := GinCapabilityFromProperties(props)
	if !got.Supported() || !got.HostRMASupport || !got.ProxySupported || !got.GDAKISupported || got.GPISupported || got.EFAGDASupported {
		t.Fatalf("GinCapabilityFromProperties = %+v, unexpected flags", got)
	}
	if got.GinType != nccl.GinTypeGdaki || got.RailedGinType != nccl.GinTypeProxy || got.ConnectionType != nccl.GinConnectionFull || got.MinStride != 1 {
		t.Fatalf("GinCapabilityFromProperties = %+v, unexpected types", got)
	}
	if !(GinCapability{GinType: nccl.GinTypeProxy}).Supported() {
		t.Fatal("GinCapability{GinType: GinTypeProxy}.Supported() = false, want true")
	}
}

func TestDataTypeSize(t *testing.T) {
	tests := []struct {
		dt   nccl.DataType
		want int
		ok   bool
	}{
		{nccl.Int8, 1, true},
		{nccl.Uint8, 1, true},
		{nccl.Float8e4m3, 1, true},
		{nccl.Float8e5m2, 1, true},
		{nccl.Float16, 2, true},
		{nccl.Bfloat16, 2, true},
		{nccl.Int32, 4, true},
		{nccl.Uint32, 4, true},
		{nccl.Float32, 4, true},
		{nccl.Int64, 8, true},
		{nccl.Uint64, 8, true},
		{nccl.Float64, 8, true},
		{nccl.DataType(-1), 0, false},
		{nccl.NumTypes, 0, false},
		{nccl.DataType(99), 0, false},
	}
	for _, tt := range tests {
		got, err := DataTypeSize(tt.dt)
		if (err == nil) != tt.ok || got != tt.want {
			t.Errorf("DataTypeSize(%v) = (%d, %v), want (%d, ok=%t)", tt.dt, got, err, tt.want, tt.ok)
		}
	}
}

func TestGinDescriptor(t *testing.T) {
	var nilSess *DevCommSession
	if _, err := nilSess.GinDescriptor(0, 0); err == nil {
		t.Error("nil DevCommSession.GinDescriptor succeeded")
	}
	sess := &DevCommSession{
		GinSignal0:  4,
		GinCounter0: 8,
		GinBarrier:  nccl.GinBarrierHandle{Signal0: 12},
		LsaBarrier:  nccl.LsaBarrierHandle{NBarriers: 2},
		reqs: nccl.DevCommRequirements{
			GinSignalCount:  6,
			GinCounterCount: 3,
		},
	}
	if _, err := sess.GinDescriptor(-1, 0); err == nil {
		t.Error("negative windowIndex accepted")
	}
	if _, err := sess.GinDescriptor(0, -1); err == nil {
		t.Error("negative contextIndex accepted")
	}
	desc, err := sess.GinDescriptor(1, 2)
	if err != nil {
		t.Fatal(err)
	}
	b, err := desc.Bytes()
	if err != nil {
		t.Fatal(err)
	}
	if len(b) != GinDescriptorSize {
		t.Fatalf("len(Bytes()) = %d, want %d", len(b), GinDescriptorSize)
	}
	got, err := DecodeGinDescriptor(b)
	if err != nil {
		t.Fatal(err)
	}
	if got != desc {
		t.Fatalf("DecodeGinDescriptor = %+v, want exact round-trip %+v", got, desc)
	}

	for _, bad := range []GinDescriptor{
		{WindowIndex: -1},
		{Context: -1},
		{SignalCount: -1},
		{CounterCount: -1},
	} {
		if _, err := bad.Bytes(); err == nil {
			t.Errorf("(%+v).Bytes() succeeded, want error", bad)
		}
	}
	if _, err := DecodeGinDescriptor(b[:31]); err == nil {
		t.Error("short GinDescriptor slice accepted")
	}
	badMagic := append([]byte(nil), b...)
	binary.LittleEndian.PutUint32(badMagic[0:4], 0xdeadbeef)
	if _, err := DecodeGinDescriptor(badMagic); err == nil || !strings.Contains(err.Error(), "magic") {
		t.Errorf("bad magic: err = %v, want magic error", err)
	}
}

func TestWindowTableRMAValidation(t *testing.T) {
	var nilTab *WindowTable
	if err := nilTab.PutSignal(0, 0x1000, 1, nccl.Uint64, 0, 0, 0, 0, 0); err == nil {
		t.Error("nil WindowTable.PutSignal succeeded")
	}
	if err := nilTab.Signal(0, 0, 0, 0); err == nil {
		t.Error("nil WindowTable.Signal succeeded")
	}
	if err := nilTab.WaitSignal([]nccl.WaitSignalDesc{{OpCnt: 1}}, 0); err == nil {
		t.Error("nil WindowTable.WaitSignal succeeded")
	}

	tab := &WindowTable{
		Props:   nccl.CommProperties{NRanks: 2},
		Windows: []Window{{Size: 4096}},
	}
	tab.BindSession(&DevCommSession{
		GinSignal0: 4,
		reqs: nccl.DevCommRequirements{
			GinSignalCount:  2,
			GinContextCount: 2,
		},
	})
	if err := tab.PutSignal(-1, 0x1000, 1, nccl.Uint64, 0, 0, 4, 0, 0); err == nil {
		t.Error("negative window index accepted")
	}
	if err := tab.PutSignal(1, 0x1000, 1, nccl.Uint64, 0, 0, 4, 0, 0); err == nil {
		t.Error("out-of-range window index accepted")
	}
	if err := tab.PutSignal(0, 0x1000, 1, nccl.NumTypes, 0, 0, 4, 0, 0); err == nil || !strings.Contains(err.Error(), "unsupported data type") {
		t.Errorf("invalid data type: err = %v, want unsupported data type", err)
	}
	if err := tab.PutSignal(0, 0, 1, nccl.Uint64, 0, 0, 4, 0, 0); err == nil {
		t.Error("nil src device pointer accepted")
	}
	if err := tab.PutSignal(0, 0x1000, 1, nccl.Uint64, -1, 0, 4, 0, 0); err == nil {
		t.Error("negative peer accepted")
	}
	if err := tab.PutSignal(0, 0x1000, 1, nccl.Uint64, 2, 0, 4, 0, 0); err == nil {
		t.Error("out-of-range peer accepted")
	}
	spanTests := []struct {
		name       string
		peerOffset uint
		count      uint
		dt         nccl.DataType
		wantSpanOk bool
	}{
		{"offset past window", 4097, 1, nccl.Uint8, false},
		{"exact end uint32 count 1", 4092, 1, nccl.Uint32, true},
		{"overflow end uint32 count 2", 4092, 2, nccl.Uint32, false},
		{"exact full window float64", 0, 512, nccl.Float64, true},
		{"one element past window float64", 0, 513, nccl.Float64, false},
		{"zero count at end", 4096, 0, nccl.Uint64, true},
		{"uint64 multiply overflow", 0, math.MaxUint, nccl.Uint64, false},
	}
	for _, st := range spanTests {
		err := tab.PutSignal(0, 0x1000, st.count, st.dt, 0, st.peerOffset, 4, 0, 0)
		if !st.wantSpanOk {
			if err == nil || !strings.Contains(err.Error(), "exceeds window size") {
				t.Errorf("%s: err = %v, want exceeds window size", st.name, err)
			}
		} else if err == nil || strings.Contains(err.Error(), "exceeds window size") {
			t.Errorf("%s: err = %v, expected to pass span validation", st.name, err)
		}
	}
	if err := tab.PutSignal(0, 0x1000, 1, nccl.Uint64, 0, 0, -1, 0, 0); err == nil || !strings.Contains(err.Error(), "negative signal index") {
		t.Errorf("negative sigIdx: err = %v, want negative signal index", err)
	}
	if err := tab.PutSignal(0, 0x1000, 1, nccl.Uint64, 0, 0, 4, -1, 0); err == nil || !strings.Contains(err.Error(), "negative context index") {
		t.Errorf("negative ctx: err = %v, want negative context index", err)
	}
	if err := tab.Signal(2, 4, 0, 0); err == nil {
		t.Error("Signal out-of-range peer accepted")
	}
	if err := tab.Signal(0, -1, 0, 0); err == nil {
		t.Error("Signal negative sigIdx accepted")
	}
	if err := tab.Signal(0, 4, -1, 0); err == nil {
		t.Error("Signal negative ctx accepted")
	}
	if err := tab.WaitSignal(nil, 0); err == nil {
		t.Error("WaitSignal empty slice accepted")
	}
	if err := tab.WaitSignal([]nccl.WaitSignalDesc{{OpCnt: 0, Peer: 0, SigIdx: 4}}, 0); err == nil {
		t.Error("WaitSignal zero OpCnt accepted")
	}
	if err := tab.WaitSignal([]nccl.WaitSignalDesc{{OpCnt: 1, Peer: 2, SigIdx: 4}}, 0); err == nil {
		t.Error("WaitSignal out-of-range peer accepted")
	}
	if err := tab.WaitSignal([]nccl.WaitSignalDesc{{OpCnt: 1, Peer: 0, SigIdx: -1}}, 0); err == nil {
		t.Error("WaitSignal negative sigIdx accepted")
	}
	if err := tab.WaitSignal([]nccl.WaitSignalDesc{{OpCnt: 1, Peer: 0, SigIdx: 4, Ctx: -1}}, 0); err == nil {
		t.Error("WaitSignal negative ctx accepted")
	}

	t.Run("signal_ctx_bounds_and_alignment", func(t *testing.T) {
		putTests := []struct {
			name       string
			peerOffset uint
			dt         nccl.DataType
			sigIdx     int32
			ctx        int32
			wantSubstr string
		}{
			{"sigIdx below Signal0", 0, nccl.Uint64, 0, 0, "signal index"},
			{"sigIdx at Signal0+SignalCount", 0, nccl.Uint64, 6, 0, "signal index"},
			{"ctx at ContextCount", 0, nccl.Uint64, 4, 2, "context index"},
			{"unaligned peerOffset uint32", 2, nccl.Uint32, 4, 0, "not aligned"},
			{"unaligned peerOffset uint64", 4, nccl.Uint64, 4, 0, "not aligned"},
		}
		for _, tc := range putTests {
			err := tab.PutSignal(0, 0x1000, 1, tc.dt, 0, tc.peerOffset, tc.sigIdx, tc.ctx, 0)
			if err == nil || !strings.Contains(err.Error(), tc.wantSubstr) {
				t.Errorf("%s: PutSignal err = %v, want substring %q", tc.name, err, tc.wantSubstr)
			}
		}
		sigTests := []struct {
			name       string
			sigIdx     int32
			ctx        int32
			wantSubstr string
		}{
			{"Signal sigIdx below Signal0", 0, 0, "signal index"},
			{"Signal sigIdx at Signal0+SignalCount", 6, 0, "signal index"},
			{"Signal ctx at ContextCount", 4, 2, "context index"},
		}
		for _, tc := range sigTests {
			err := tab.Signal(0, tc.sigIdx, tc.ctx, 0)
			if err == nil || !strings.Contains(err.Error(), tc.wantSubstr) {
				t.Errorf("%s: Signal err = %v, want substring %q", tc.name, err, tc.wantSubstr)
			}
		}
	})
}

func TestPlanGreenComm(t *testing.T) {
	coscheduled := graph.Granularity{Min: 8, Alignment: 8, Groups: 4}
	ignoring := graph.Granularity{Min: 8, Alignment: 8, Groups: 6, IgnoreCoscheduling: true}
	tests := []struct {
		name          string
		total, comm   int
		g             graph.Granularity
		kernel, coll  int
		wantErrSubstr string
	}{
		{name: "gb10 coscheduled", total: 48, comm: 8, g: coscheduled, kernel: 24, coll: 8},
		{name: "gb10 ignoring coscheduling", total: 48, comm: 8, g: ignoring, kernel: 40, coll: 8},
		{name: "gb10 two groups for collectives", total: 48, comm: 16, g: ignoring, kernel: 32, coll: 16},
		{name: "l4 58 SMs granule 4", total: 58, comm: 8, g: graph.Granularity{Min: 4, Alignment: 4, Groups: 14, IgnoreCoscheduling: true}, kernel: 48, coll: 8},
		{name: "unlimited groups", total: 132, comm: 8, g: graph.Granularity{Min: 8, Alignment: 8}, kernel: 120, coll: 8},
		{name: "no collective SMs", total: 48, comm: 0, g: ignoring, wantErrSubstr: "collective SMs"},
		{name: "every SM collective", total: 48, comm: 48, g: ignoring, wantErrSubstr: "collective SMs"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := PlanGreenComm("sm_121a", tt.total, tt.comm, tt.g)
			if tt.wantErrSubstr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErrSubstr) {
					t.Fatalf("err = %v, want %q", err, tt.wantErrSubstr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if err := graph.VerifyPlan(p); err != nil {
				t.Fatal(err)
			}
			if p.Partitions[0].SMs != tt.kernel || p.Partitions[1].SMs != tt.coll {
				t.Errorf("kernel %d + collective %d SMs, want %d + %d", p.Partitions[0].SMs, p.Partitions[1].SMs, tt.kernel, tt.coll)
			}
		})
	}
}

func TestReadHeaders(t *testing.T) {
	base := fstest.MapFS{
		"nccl.h":                           {Data: []byte("// nccl\n")},
		"nccl_device_wrapper.h":            {Data: []byte("#include \"nccl_device/core.h\"\n")},
		"nccl_device/core.h":               {Data: []byte("#include \"impl/core__types.h\"\n")},
		"nccl_device/impl/core__types.h":   {Data: []byte("#include \"../utility.h\"\n  #  include \"vector__types.h\"\n")},
		"nccl_device/impl/vector__types.h": {Data: []byte("// vector\n")},
		"nccl_device/utility.h":            {Data: []byte("#include <stdint.h>\n")},
		"nccl_device/README":               {Data: []byte("not a header\n")},
	}
	h, err := readHeaders(base)
	if err != nil {
		t.Fatal(err)
	}
	for spelled, file := range map[string]string{
		"nccl_device/core.h":    "nccl_device/core.h",
		"impl/core__types.h":    "nccl_device/impl/core__types.h",
		"../utility.h":          "nccl_device/utility.h",
		"vector__types.h":       "nccl_device/impl/vector__types.h",
		"nccl_device/utility.h": "nccl_device/utility.h",
	} {
		if h[spelled] != string(base[file].Data) {
			t.Errorf("header %q = %q, want the content of %s", spelled, h[spelled], file)
		}
	}
	if _, ok := h["nccl_device/README"]; ok {
		t.Error("non-header file read as a header")
	}
	if _, ok := h["stdint.h"]; ok {
		t.Error("angle-bracket include aliased")
	}

	// Two includers spelling one name for different files.
	conflict := fstest.MapFS{}
	for k, v := range base {
		conflict[k] = v
	}
	conflict["nccl_device/gin/core__types.h"] = &fstest.MapFile{Data: []byte("// gin\n")}
	conflict["nccl_device/gin/gin.h"] = &fstest.MapFile{Data: []byte("#include \"core__types.h\"\n")}
	conflict["nccl_device/impl/x.h"] = &fstest.MapFile{Data: []byte("#include \"core__types.h\"\n")}
	if _, err := readHeaders(conflict); err == nil || !strings.Contains(err.Error(), "names both") {
		t.Errorf("conflicting spellings: err = %v, want names both", err)
	}

	if _, err := readHeaders(fstest.MapFS{}); err == nil {
		t.Error("empty include directory accepted")
	}

	// Verify NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE is rewritten to NCCL_IR_EXTERN_C __device__
	// and uint64_t in nccl_device/gin.h is rewritten to unsigned long so
	// bodyless declarations in core.h and gin.h link against LP64 libnccl_device.ltoir.
	ginFS := fstest.MapFS{
		"nccl.h":                {Data: []byte("// nccl\n")},
		"nccl_device_wrapper.h": {Data: []byte("#include \"nccl_device/gin.h\"\n")},
		"nccl_device/gin.h":     {Data: []byte("NCCL_IR_EXTERN_C NCCL_DEVICE_INLINE void ncclGinWaitSignal(ncclGin_C* net, uint64_t least);\n")},
	}
	gh, err := readHeaders(ginFS)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(gh["nccl_device/gin.h"], "NCCL_IR_EXTERN_C __device__ void ncclGinWaitSignal(ncclGin_C* net, unsigned long least)") {
		t.Errorf("gin.h = %q, want NCCL_IR_EXTERN_C __device__ and unsigned long rewrite", gh["nccl_device/gin.h"])
	}
}

func TestCompileAndLinkArch(t *testing.T) {
	for _, arch := range []string{"", "121a", "compute_121a", "sm_"} {
		if _, err := (Toolchain{}).CompileAndLink("", arch); err == nil || !strings.Contains(err.Error(), "is not sm_") {
			t.Errorf("CompileAndLink(%q) err = %v, want architecture error", arch, err)
		}
	}
}

func TestFormatComputeArch(t *testing.T) {
	tests := []struct {
		major, minor int
		want         string
	}{
		{8, 0, "sm_80"},
		{8, 9, "sm_89"},
		{9, 0, "sm_90a"},
		{10, 0, "sm_100a"},
		{12, 1, "sm_121a"},
	}
	for _, tt := range tests {
		if got := FormatComputeArch(tt.major, tt.minor); got != tt.want {
			t.Errorf("FormatComputeArch(%d, %d) = %q, want %q", tt.major, tt.minor, got, tt.want)
		}
	}
}

func TestFindToolchainUnsupported(t *testing.T) {
	if runtime.GOOS == "linux" {
		t.Skip("the NCCL development package may be installed on linux")
	}
	if _, err := FindToolchain(); !errors.Is(err, cuda.ErrUnsupported) {
		t.Errorf("FindToolchain on %s: %v, want ErrUnsupported", runtime.GOOS, err)
	}
}

func TestFindToolchainLTOIROverride(t *testing.T) {
	dir := t.TempDir()
	incDir := filepath.Join(dir, "include")
	libDir := filepath.Join(dir, "lib", "x86_64-linux-gnu")
	if err := os.MkdirAll(incDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(libDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(incDir, "nccl_device_wrapper.h"), []byte("// wrapper\n"), 0644); err != nil {
		t.Fatal(err)
	}
	defaultLTOIR := filepath.Join(libDir, "libnccl_device.ltoir")
	if err := os.WriteFile(defaultLTOIR, []byte("default-ltoir"), 0644); err != nil {
		t.Fatal(err)
	}
	customPath := filepath.Join(dir, "custom_nccl_device.ltoir")
	if err := os.WriteFile(customPath, []byte("custom-sm89-ltoir"), 0644); err != nil {
		t.Fatal(err)
	}

	t.Setenv("NCCLDEV_LTOIR", customPath)
	tc, err := findToolchainIn("linux", "amd64", dir)
	if err != nil {
		t.Fatalf("findToolchainIn with valid NCCLDEV_LTOIR: %v", err)
	}
	if tc.LTOIR != customPath {
		t.Errorf("tc.LTOIR = %q, want %q", tc.LTOIR, customPath)
	}

	missingPath := filepath.Join(dir, "does_not_exist.ltoir")
	t.Setenv("NCCLDEV_LTOIR", missingPath)
	if _, err := findToolchainIn("linux", "amd64", dir); err == nil || !errors.Is(err, cuda.ErrUnsupported) {
		t.Errorf("findToolchainIn with missing NCCLDEV_LTOIR = %v, want ErrUnsupported", err)
	}
}

func TestFindToolchainInclude(t *testing.T) {
	const wrapper = "nccl_device_wrapper.h"
	write := func(t *testing.T, path string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte("//\n"), 0644); err != nil {
			t.Fatal(err)
		}
	}
	tests := []struct {
		name    string
		env     bool     // set NCCLDEV_INCLUDE to <root>/envinc
		files   []string // files to create under root
		ltoir   string   // NCCLDEV_LTOIR relative to root, or ""
		want    string   // expected Include relative to root
		wantErr []string
	}{
		{
			name:  "env",
			env:   true,
			files: []string{"usr/lib/x86_64-linux-gnu/libnccl_device.ltoir", "envinc/" + wrapper, "usr/include/" + wrapper},
			want:  "envinc",
		},
		{
			name:  "next to device library",
			files: []string{"pip/lib/libnccl_device.bc", "pip/include/" + wrapper, "usr/include/" + wrapper},
			ltoir: "pip/lib/libnccl_device.bc",
			want:  "pip/include",
		},
		{
			name:  "usr fallback",
			files: []string{"pip/lib/libnccl_device.bc", "usr/include/" + wrapper},
			ltoir: "pip/lib/libnccl_device.bc",
			want:  "usr/include",
		},
		{
			name:    "not found",
			files:   []string{"pip/lib/libnccl_device.bc"},
			ltoir:   "pip/lib/libnccl_device.bc",
			wantErr: []string{"pip/lib/include", "pip/include", "usr/include", "NCCLDEV_INCLUDE"},
		},
		{
			name:    "env wins but missing",
			env:     true,
			files:   []string{"pip/lib/libnccl_device.bc", "pip/include/" + wrapper},
			ltoir:   "pip/lib/libnccl_device.bc",
			wantErr: []string{"envinc", "NCCLDEV_INCLUDE"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			root := t.TempDir()
			for _, f := range tt.files {
				write(t, filepath.Join(root, f))
			}
			ltoir := ""
			if tt.ltoir != "" {
				ltoir = filepath.Join(root, tt.ltoir)
			}
			t.Setenv("NCCLDEV_LTOIR", ltoir)
			inc := ""
			if tt.env {
				inc = filepath.Join(root, "envinc")
			}
			t.Setenv("NCCLDEV_INCLUDE", inc)
			tc, err := findToolchainIn("linux", "amd64", filepath.Join(root, "usr"))
			if tt.wantErr != nil {
				if !errors.Is(err, cuda.ErrUnsupported) {
					t.Fatalf("err = %v, want ErrUnsupported", err)
				}
				for _, w := range tt.wantErr {
					if !strings.Contains(err.Error(), filepath.FromSlash(w)) {
						t.Errorf("error %q does not name %q", err, w)
					}
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if want := filepath.Join(root, tt.want); filepath.Clean(tc.Include) != want {
				t.Errorf("Include = %q, want %q", tc.Include, want)
			}
		})
	}
}

type cStructFieldSpec struct {
	name   string
	offset int
	size   int
}

var wantGinDescABI = []cStructFieldSpec{
	{"magic", GinDescOffsetMagic, GinDescFieldSize},
	{"windowIndex", GinDescOffsetWindowIndex, GinDescFieldSize},
	{"contextIndex", GinDescOffsetContextIndex, GinDescFieldSize},
	{"signal0", GinDescOffsetSignal0, GinDescFieldSize},
	{"signalCount", GinDescOffsetSignalCount, GinDescFieldSize},
	{"counter0", GinDescOffsetCounter0, GinDescFieldSize},
	{"counterCount", GinDescOffsetCounterCount, GinDescFieldSize},
	{"ginBarrierHandle", GinDescOffsetGinBarrierHandle, GinDescFieldSize},
}

var wantTableABI = []cStructFieldSpec{
	{"magic", TableOffsetMagic, 4},
	{"version", TableOffsetVersion, 4},
	{"rank", TableOffsetRank, 4},
	{"nranks", TableOffsetNRanks, 4},
	{"lsaRank", TableOffsetLsaRank, 4},
	{"lsaSize", TableOffsetLsaSize, 4},
	{"nwindows", TableOffsetNWindows, 4},
	{"pad", TableOffsetPad, 4},
	{"words", TableOffsetWords, 8},
}

func parseCStructFields(src, structName string) ([]cStructFieldSpec, error) {
	header := "struct " + structName + " {"
	start := strings.Index(src, header)
	if start < 0 {
		return nil, errors.New("missing " + header)
	}
	body := src[start+len(header):]
	end := strings.Index(body, "};")
	if end < 0 {
		return nil, errors.New("unterminated " + header)
	}
	body = body[:end]
	var fields []cStructFieldSpec
	offset := 0
	for _, decl := range strings.Split(body, ";") {
		decl = strings.TrimSpace(decl)
		if decl == "" {
			continue
		}
		var elemSize int
		var rest string
		switch {
		case strings.HasPrefix(decl, "unsigned long long "):
			elemSize = 8
			rest = strings.TrimPrefix(decl, "unsigned long long ")
		case strings.HasPrefix(decl, "unsigned int "):
			elemSize = 4
			rest = strings.TrimPrefix(decl, "unsigned int ")
		case strings.HasPrefix(decl, "int "):
			elemSize = 4
			rest = strings.TrimPrefix(decl, "int ")
		default:
			return nil, errors.New("unrecognized C field declaration: " + decl)
		}
		for _, name := range strings.Split(rest, ",") {
			name = strings.TrimSpace(name)
			if bracket := strings.IndexByte(name, '['); bracket >= 0 {
				name = name[:bracket]
			}
			fields = append(fields, cStructFieldSpec{
				name:   name,
				offset: offset,
				size:   elemSize,
			})
			offset += elemSize
		}
	}
	return fields, nil
}

func verifyTableSourceABI(src string) error {
	ginFields, err := parseCStructFields(src, "nccldevGinDesc")
	if err != nil {
		return err
	}
	if len(ginFields) != len(wantGinDescABI) {
		return errors.New("nccldevGinDesc field count mismatch")
	}
	totalGin := 0
	for i, want := range wantGinDescABI {
		got := ginFields[i]
		if got != want {
			return errors.New("nccldevGinDesc field mismatch at " + got.name)
		}
		totalGin += got.size
	}
	if totalGin != GinDescriptorSize {
		return errors.New("nccldevGinDesc total size mismatch")
	}

	tabFields, err := parseCStructFields(src, "nccldevTable")
	if err != nil {
		return err
	}
	if len(tabFields) != len(wantTableABI) {
		return errors.New("nccldevTable field count mismatch")
	}
	for i, want := range wantTableABI {
		got := tabFields[i]
		if got != want {
			return errors.New("nccldevTable field mismatch at " + got.name)
		}
	}
	return nil
}

func TestDescriptorABI(t *testing.T) {
	if err := verifyTableSourceABI(TableSource); err != nil {
		t.Fatalf("verifyTableSourceABI(TableSource): %v", err)
	}
	// Mutation check: swap signal0 and signalCount in nccldevGinDesc and
	// confirm verifyTableSourceABI rejects the mutated C struct.
	swappedGin := strings.Replace(TableSource, "signal0, signalCount", "signalCount, signal0", 1)
	if swappedGin == TableSource {
		t.Fatal("failed to construct swappedGin mutant")
	}
	if err := verifyTableSourceABI(swappedGin); err == nil {
		t.Fatal("verifyTableSourceABI accepted swapped signal0/signalCount in nccldevGinDesc")
	}
	// Mutation check: swap rank and nranks in nccldevTable and confirm
	// verifyTableSourceABI rejects the mutated C struct.
	swappedTab := strings.Replace(TableSource, "rank, nranks", "nranks, rank", 1)
	if swappedTab == TableSource {
		t.Fatal("failed to construct swappedTab mutant")
	}
	if err := verifyTableSourceABI(swappedTab); err == nil {
		t.Fatal("verifyTableSourceABI accepted swapped rank/nranks in nccldevTable")
	}
}

func TestCheckGreenSMs(t *testing.T) {
	// The H200 split: 120 kernel SMs and 8 collective SMs, with %smid
	// values running past 127 into the mask's third word.
	const kernelSMs, collSMs = 120, 8
	coll := graph.Range(124, collSMs)
	with := func(m graph.Mask, sm int) graph.Mask {
		m[sm/64] |= 1 << (sm % 64)
		return m
	}
	tests := []struct {
		name         string
		kernel, coll graph.Mask
		want         string // substring of the error, or "" for none
	}{
		{"every SM", graph.Range(0, kernelSMs), coll, ""},
		{"116 of 120", graph.Range(0, 116), coll, "ran on 116 SMs"},
		{"one block on a collective SM", with(graph.Range(0, 116), 124), coll, "both ran on SMs [124]"},
		{"one block on the last collective SM", with(graph.Range(0, 116), 131), coll, "both ran on SMs [131]"},
		{"half the partition", graph.Range(0, kernelSMs/2), coll, "ran on 60 SMs"},
		{"more than the partition", graph.Range(0, kernelSMs+1), coll, "ran on 121 SMs"},
		{"no collective SMs observed", graph.Range(0, kernelSMs), graph.Mask{}, "collective partition ran on 0 SMs"},
		{"collective outgrew its partition", graph.Range(0, 116), graph.Range(120, collSMs+1), "collective partition ran on 9 SMs"},
	}
	for _, tt := range tests {
		err := checkGreenSMs(tt.kernel, tt.coll, kernelSMs, collSMs)
		switch {
		case tt.want == "" && err != nil:
			t.Errorf("%s: %v", tt.name, err)
		case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
			t.Errorf("%s: error %v, want one containing %q", tt.name, err, tt.want)
		}
	}
}
