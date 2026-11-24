package telemetry

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
)

const (
	ibDefaultSysfsRoot = "/sys/class/infiniband"
	ibCounterWordBytes = 4

	// NETLINK_RDMA constants from <rdma/rdma_netlink.h>.
	netlinkRDMA           = 20
	rdmaNLMsgDevGet       = (5 << 10) | 1
	rdmaNLMsgStatGet      = (5 << 10) | 17
	rdmaNLADevIndex       = 1
	rdmaNLADevName        = 2
	rdmaNLAPortIndex      = 3
	rdmaNLAHwCounters     = 80
	rdmaNLAHwCounterEntry = 81
	rdmaNLAHwCounterName  = 82
	rdmaNLAHwCounterValue = 83
	rdmaNLMFRequest       = 0x01
	rdmaNLMFAck           = 0x04
	rdmaNLMFDump          = 0x300
	rdmaNLMsgError        = 2
	rdmaNLMsgDone         = 3
	rdmaNLOptionalTxBytes = "rdma_tx_bytes"
	rdmaNLOptionalRxBytes = "rdma_rx_bytes"
)

var ibRateRegexp = regexp.MustCompile(`([+-]?[0-9]+(?:\.[0-9]+)?)\s*Gb/sec`)

// IBSamplerOption configures [NewIBPortSampler].
type IBSamplerOption func(*IBPortSampler)

// WithIBSysfsRoot injects an [fs.FS] rooted at the InfiniBand sysfs directory
// (equivalent to /sys/class/infiniband).
func WithIBSysfsRoot(root fs.FS) IBSamplerOption {
	return func(s *IBPortSampler) {
		s.sysfs = root
		s.injected = true
	}
}

// WithIBClock injects the monotonic clock used to compute counter deltas.
func WithIBClock(clock func() time.Time) IBSamplerOption {
	return func(s *IBPortSampler) {
		if clock != nil {
			s.clock = clock
		}
	}
}

// WithIBLinkBytesPerSec overrides the link capacity (bytes/sec per direction)
// instead of reading <device>/ports/<port>/rate from sysfs.
func WithIBLinkBytesPerSec(bps float64) IBSamplerOption {
	return func(s *IBPortSampler) {
		s.linkBPS = bps
		s.linkBPSSet = true
	}
}

// WithIBNetlinkCounters injects a custom NETLINK_RDMA hardware counter reader.
func WithIBNetlinkCounters(fn func(device string, port int) (map[string]uint64, error)) IBSamplerOption {
	return func(s *IBPortSampler) {
		s.nlReader = fn
		s.injected = true
	}
}

// IBPortSampler samples rolling InfiniBand/RoCE port utilization in [0, 1]
// from Linux sysfs counters (port_xmit_data, port_rcv_data, 4-octet words)
// with NETLINK_RDMA fallback (rdma_tx_bytes, rdma_rx_bytes) for SR-IOV VF pods.
//
// On non-Linux hosts without injected test sources, [IBPortSampler.Sample]
// returns [cuda.ErrUnsupported]. When establishing the initial baseline or
// when no byte counters are exposed, Sample returns (0, false, nil) so callers
// never spoof 0.0 idle utilization.
type IBPortSampler struct {
	device     string
	port       int
	sysfs      fs.FS
	clock      func() time.Time
	nlReader   func(device string, port int) (map[string]uint64, error)
	injected   bool
	linkBPS    float64
	linkBPSSet bool

	mu       sync.Mutex
	hasPrev  bool
	prevTime time.Time
	prevTx   uint64
	prevRx   uint64
}

// NewIBPortSampler constructs an [IBPortSampler] for the given IB device and
// 1-based port number.
func NewIBPortSampler(device string, port int, opts ...IBSamplerOption) (*IBPortSampler, error) {
	if device == "" || strings.Contains(device, "/") || strings.Contains(device, "..") {
		return nil, fmt.Errorf("invalid infiniband device name %q", device)
	}
	if port <= 0 {
		return nil, fmt.Errorf("infiniband port must be positive, got %d", port)
	}
	s := &IBPortSampler{
		device:   device,
		port:     port,
		clock:    time.Now,
		nlReader: readRDMAHardwareCounters,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(s)
		}
	}
	if s.sysfs == nil && runtime.GOOS == "linux" {
		s.sysfs = os.DirFS(ibDefaultSysfsRoot)
	}
	return s, nil
}

// Sample reads the current port byte counters and returns the busier of TX/RX
// utilization in [0, 1] over the elapsed interval since the previous sample.
func (s *IBPortSampler) Sample() (util float64, ok bool, err error) {
	if runtime.GOOS != "linux" && !s.injected {
		return 0, false, fmt.Errorf("infiniband port sampler on %s: %w", runtime.GOOS, cuda.ErrUnsupported)
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	linkBPS := s.linkBPS
	if !s.linkBPSSet {
		var rateOK bool
		linkBPS, rateOK = s.readLinkBytesPerSec()
		if !rateOK {
			return 0, false, nil
		}
		s.linkBPS = linkBPS
		s.linkBPSSet = true
	}
	if linkBPS <= 0 || math.IsNaN(linkBPS) || math.IsInf(linkBPS, 0) {
		return 0, false, nil
	}

	now := s.clock()
	txBytes, rxBytes, ok, err := s.readByteCounters()
	if err != nil {
		return 0, false, err
	}
	if !ok {
		return 0, false, nil
	}

	if !s.hasPrev {
		s.hasPrev = true
		s.prevTime = now
		s.prevTx = txBytes
		s.prevRx = rxBytes
		return 0, false, nil
	}

	dt := now.Sub(s.prevTime).Seconds()
	prevTx, prevRx := s.prevTx, s.prevRx
	s.prevTime = now
	s.prevTx = txBytes
	s.prevRx = rxBytes

	if dt <= 0 {
		return 0, false, nil
	}

	var txDelta, rxDelta uint64
	if txBytes >= prevTx {
		txDelta = txBytes - prevTx
	}
	if rxBytes >= prevRx {
		rxDelta = rxBytes - prevRx
	}

	txRate := float64(txDelta) / dt
	rxRate := float64(rxDelta) / dt
	u := max(txRate, rxRate) / linkBPS
	if u < 0 {
		u = 0
	} else if u > 1 {
		u = 1
	}
	return u, true, nil
}

func (s *IBPortSampler) portBase() string {
	return path.Join(s.device, "ports", strconv.Itoa(s.port))
}

func (s *IBPortSampler) readLinkBytesPerSec() (float64, bool) {
	if s.sysfs == nil {
		return 0, false
	}
	data, err := fs.ReadFile(s.sysfs, path.Join(s.portBase(), "rate"))
	if err != nil {
		return 0, false
	}
	return parseIBRateBytesPerSec(string(data))
}

func (s *IBPortSampler) readSysfsUint64(relPath string) (uint64, bool) {
	if s.sysfs == nil {
		return 0, false
	}
	data, err := fs.ReadFile(s.sysfs, relPath)
	if err != nil {
		return 0, false
	}
	v, err := strconv.ParseUint(strings.TrimSpace(string(data)), 10, 64)
	if err != nil {
		return 0, false
	}
	return v, true
}

func (s *IBPortSampler) readByteCounters() (txBytes, rxBytes uint64, ok bool, err error) {
	countersDir := path.Join(s.portBase(), "counters")
	txWords, txOK := s.readSysfsUint64(path.Join(countersDir, "port_xmit_data"))
	rxWords, rxOK := s.readSysfsUint64(path.Join(countersDir, "port_rcv_data"))
	if txOK && rxOK {
		return txWords * ibCounterWordBytes, rxWords * ibCounterWordBytes, true, nil
	}
	if s.nlReader == nil {
		return 0, 0, false, nil
	}
	counters, nlErr := s.nlReader(s.device, s.port)
	if nlErr != nil {
		if errors.Is(nlErr, cuda.ErrUnsupported) {
			return 0, 0, false, nlErr
		}
		return 0, 0, false, nil
	}
	tx, hasTX := counters[rdmaNLOptionalTxBytes]
	rx, hasRX := counters[rdmaNLOptionalRxBytes]
	if !hasTX || !hasRX {
		return 0, 0, false, nil
	}
	return tx, rx, true, nil
}

// parseIBRateBytesPerSec parses an IB sysfs rate string such as
// "400 Gb/sec (4X HDR)" into full-duplex per-direction bytes/sec.
func parseIBRateBytesPerSec(rateStr string) (float64, bool) {
	m := ibRateRegexp.FindStringSubmatch(rateStr)
	if len(m) < 2 {
		return 0, false
	}
	gbps, err := strconv.ParseFloat(m[1], 64)
	if err != nil || gbps <= 0 || math.IsNaN(gbps) || math.IsInf(gbps, 0) {
		return 0, false
	}
	return gbps * 1e9 / 8.0, true
}

func nlAlign(n int) int {
	return (n + 3) &^ 3
}

func appendNLAttr(dst []byte, attrType uint16, payload []byte) []byte {
	length := 4 + len(payload)
	aligned := nlAlign(length)
	start := len(dst)
	dst = append(dst, make([]byte, aligned)...)
	binary.LittleEndian.PutUint16(dst[start:start+2], uint16(length))
	binary.LittleEndian.PutUint16(dst[start+2:start+4], attrType)
	copy(dst[start+4:start+4+len(payload)], payload)
	return dst
}

func parseNetlinkAttrs(buf []byte) map[uint16][][]byte {
	out := make(map[uint16][][]byte)
	off := 0
	for off+4 <= len(buf) {
		alen := int(binary.LittleEndian.Uint16(buf[off : off+2]))
		atype := binary.LittleEndian.Uint16(buf[off+2:off+4]) & 0x3fff
		if alen < 4 || off+alen > len(buf) {
			break
		}
		out[atype] = append(out[atype], buf[off+4:off+alen])
		off += nlAlign(alen)
	}
	return out
}

func parseNetlinkStatPayload(payload []byte, dst map[string]uint64) {
	attrs := parseNetlinkAttrs(payload)
	for _, nest := range attrs[rdmaNLAHwCounters] {
		entries := parseNetlinkAttrs(nest)[rdmaNLAHwCounterEntry]
		for _, entry := range entries {
			fields := parseNetlinkAttrs(entry)
			names := fields[rdmaNLAHwCounterName]
			vals := fields[rdmaNLAHwCounterValue]
			if len(names) == 0 || len(vals) == 0 || len(vals[0]) < 8 {
				continue
			}
			name := strings.TrimRight(string(names[0]), "\x00")
			if name == "" {
				continue
			}
			dst[name] = binary.LittleEndian.Uint64(vals[0][:8])
		}
	}
}
