package devicetablecmd

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"runtime/debug"
	"strings"
	"syscall"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/obs/diag/streamread"
)

// measureTool is the tool a measured record names.
const measureTool = "cmd/cudadevicetable -measure"

// A meter is the device measure reads. The real one is a CUDA device;
// tests use a fake.
type meter interface {
	// Identity returns the device's name and compute capability.
	Identity() (name string, major, minor int, err error)

	// Attribute reads one driver attribute.
	Attribute(driver.DeviceAttribute) (int, error)

	// Memory returns the device's total memory and what is free of it.
	Memory() (total, free uint64, err error)

	// Versions returns cuDriverGetVersion and a description of the
	// compiler that builds the measuring kernels.
	Versions() (cudaDriver int, compiler string, err error)

	// StreamRead times a streaming read of bytes device-resident bytes on
	// every SM, runs launches per launch geometry, and says how.
	StreamRead(bytes uint64, runs int) (method string, points []devicetable.ReadPoint, err error)

	// MapProbe maps the file at path read-only and, in each mode it can
	// try, sums the file's data from a kernel, compares with sum, and
	// times a streaming read through the mapping. It leaves nothing
	// registered or mapped.
	MapProbe(path string, sum uint64, runs int) []mapResult

	// ClusterSizes returns the largest thread block cluster a kernel with
	// no compile-time cluster dims may launch with, portable and with
	// non-portable sizes allowed, and says how it asked.
	ClusterSizes() (portable, optin int, method string, err error)

	// HostToDevice times runs copies of bytes bytes from pinned host
	// memory to device memory, and says how. It returns each copy's rate
	// in GB/s.
	HostToDevice(bytes uint64, runs int) (method string, gbps []float64, err error)

	// PeerCopy times runs copies of bytes bytes from the device to the
	// device of ordinal peer, names that device, and says how. It
	// returns each copy's rate in GB/s, or an error wrapping
	// errNoPeerAccess if the two devices cannot access each other's
	// memory.
	PeerCopy(peer int, bytes uint64, runs int) (name, method string, gbps []float64, err error)
}

// errNoPeerAccess means two devices cannot access each other's memory, so
// a copy between them is not a peer copy and is not timed.
var errNoPeerAccess = errors.New("no peer access")

// A mapResult is the outcome of a host-mapping probe in one mode. A nil
// Err means the kernel's sum matched; otherwise Stage is the
// cudadevicetable stage the probe stopped at.
type mapResult struct {
	Mode   string
	Method string
	Stage  string
	Err    error
	Read   *devicetable.ReadPoint
}

// measureOptions says what measure measures and stamps the record with.
type measureOptions struct {
	Host     string
	Commit   string
	Date     time.Time
	Bytes    uint64 // stream-read buffer; 0 skips the stream read
	Runs     int    // timed launches per point
	MapBytes uint64 // host-mapping file size; 0 skips the probe
	MapDir   string // directory to make the probe file's directory in

	CopyBytes    uint64 // bytes per timed copy; 0 skips the copies
	HostLocality string // devicetable.LocalityLocal or LocalityRemote
	Peer         int    // ordinal of the device to time peer copies to; negative skips them

	Log io.Writer
}

// measure reads every fact m can give and returns the record. A driver
// attribute the driver does not know is left out, and so are the cluster
// sizes of a device without cluster launch and a peer copy between devices
// without peer access. A stream read, cluster query, copy or host-mapping
// probe that cannot run is an error, except that a probe the device
// refuses or fails is itself the fact recorded.
func measure(m meter, opt measureOptions) (devicetable.Facts, error) {
	var zero devicetable.Facts
	if opt.Runs <= 0 {
		return zero, fmt.Errorf("measure: %d runs", opt.Runs)
	}
	if opt.Commit == "" {
		return zero, errors.New("measure: a record needs the commit of the measuring code")
	}
	if opt.CopyBytes > 0 && opt.HostLocality != devicetable.LocalityLocal && opt.HostLocality != devicetable.LocalityRemote {
		return zero, fmt.Errorf("measure: host locality %q, want %s or %s", opt.HostLocality, devicetable.LocalityLocal, devicetable.LocalityRemote)
	}
	name, major, minor, err := m.Identity()
	if err != nil {
		return zero, fmt.Errorf("measure: identity: %w", err)
	}
	cudaDriver, compiler, err := m.Versions()
	if err != nil {
		return zero, fmt.Errorf("measure: versions: %w", err)
	}
	f := devicetable.Facts{
		Version: devicetable.FactsVersion,
		Device: devicetable.Identity{
			Name:              name,
			ComputeCapability: fmt.Sprintf("%d.%d", major, minor),
			Architecture:      fmt.Sprintf("sm_%d%d", major, minor),
		},
		Conditions: devicetable.Conditions{
			Host:         opt.Host,
			Date:         opt.Date.UTC().Truncate(time.Second),
			Tool:         measureTool,
			Commit:       opt.Commit,
			CUDADriver:   cudaDriver,
			KernelDriver: kernelDriver(),
			Compiler:     compiler,
			Platform:     runtime.GOOS + "/" + runtime.GOARCH,
		},
		Attributes: map[string]devicetable.Value{},
	}
	if s, err := timing.Sample(); err == nil && s.CPUs > 0 {
		f.Conditions.Load = &devicetable.HostLoad{Load1: s.Load1, CPUs: s.CPUs}
	}
	for _, p := range probes {
		v, err := m.Attribute(p.attr)
		if err != nil {
			fmt.Fprintf(opt.Log, "cudadevicetable: %s unavailable: %v\n", p.name, err)
			continue
		}
		f.Attributes[p.name] = devicetable.Value{Value: int64(v), Source: devicetable.Probed, Instrument: attrName(p.attr)}
	}
	sms := f.SMs()
	if sms <= 0 {
		return zero, fmt.Errorf("measure: the driver reports %d SMs", sms)
	}

	if err := measureClusters(m, f.Attributes, opt.Log); err != nil {
		return zero, fmt.Errorf("measure: cluster sizes: %w", err)
	}

	total, free, err := m.Memory()
	if err != nil {
		return zero, fmt.Errorf("measure: memory: %w", err)
	}
	f.Memory = &devicetable.Memory{TotalBytes: total, Instrument: "cuDeviceTotalMem", FreeBytes: &free}

	if opt.Bytes > 0 {
		if opt.Bytes > free {
			return zero, fmt.Errorf("measure: a %d byte stream-read buffer does not fit the %d bytes free; pass a smaller -bytes", opt.Bytes, free)
		}
		method, points, err := m.StreamRead(opt.Bytes, opt.Runs)
		if err != nil {
			return zero, fmt.Errorf("measure: stream read: %w", err)
		}
		s := &devicetable.StreamRead{Method: method, Residency: "device", BufferBytes: opt.Bytes, Sweep: points}
		for _, p := range points {
			if p.SMs == sms {
				s.GBps = max(s.GBps, p.MedianGBps)
			}
		}
		f.StreamRead = s
	}

	if opt.CopyBytes > 0 {
		if opt.CopyBytes > free {
			return zero, fmt.Errorf("measure: a %d byte copy buffer does not fit the %d bytes free; pass a smaller -copy-bytes", opt.CopyBytes, free)
		}
		method, gbps, err := m.HostToDevice(opt.CopyBytes, opt.Runs)
		if err != nil {
			return zero, fmt.Errorf("measure: host-to-device copy: %w", err)
		}
		c, err := copyRates(devicetable.Copy{Kind: devicetable.CopyHostToDevice, Locality: opt.HostLocality, Method: method, Bytes: opt.CopyBytes, Runs: opt.Runs}, gbps)
		if err != nil {
			return zero, fmt.Errorf("measure: host-to-device copy: %w", err)
		}
		f.Copies = append(f.Copies, c)
	}
	if opt.CopyBytes > 0 && opt.Peer >= 0 {
		name, method, gbps, err := m.PeerCopy(opt.Peer, opt.CopyBytes, opt.Runs)
		switch {
		case errors.Is(err, errNoPeerAccess):
			fmt.Fprintf(opt.Log, "cudadevicetable: peer copy to device %d not measured: %v\n", opt.Peer, err)
		case err != nil:
			return zero, fmt.Errorf("measure: peer copy: %w", err)
		default:
			c, err := copyRates(devicetable.Copy{Kind: devicetable.CopyPeer, Peer: name, Method: method, Bytes: opt.CopyBytes, Runs: opt.Runs}, gbps)
			if err != nil {
				return zero, fmt.Errorf("measure: peer copy: %w", err)
			}
			f.Copies = append(f.Copies, c)
		}
	}

	if opt.MapBytes > 0 {
		hs, err := mapProbe(m, opt)
		if err != nil {
			return zero, fmt.Errorf("measure: host mapping: %w", err)
		}
		f.HostMappings = hs
	}
	if err := f.Validate(); err != nil {
		return zero, fmt.Errorf("measure: %w", err)
	}
	return f, nil
}

// measureClusters records in attrs the cluster sizes m reports, if the
// device can launch clusters. A device that cannot, or a driver that does
// not say, records neither size: absent, never 0.
func measureClusters(m meter, attrs map[string]devicetable.Value, log io.Writer) error {
	launch, err := m.Attribute(driver.DevAttrClusterLaunch)
	switch {
	case err != nil:
		fmt.Fprintf(log, "cudadevicetable: cluster sizes not measured: %v unavailable: %v\n", driver.DevAttrClusterLaunch, err)
		return nil
	case launch == 0:
		fmt.Fprintf(log, "cudadevicetable: cluster sizes not measured: the device reports %v 0\n", driver.DevAttrClusterLaunch)
		return nil
	}
	portable, optin, method, err := m.ClusterSizes()
	if err != nil {
		return err
	}
	if portable <= 0 || optin < portable {
		return fmt.Errorf("portable size %d, non-portable %d", portable, optin)
	}
	const instrument = "cuOccupancyMaxPotentialClusterSize"
	attrs["clusterSize"] = devicetable.Value{Value: int64(portable), Source: devicetable.Probed, Instrument: instrument, Note: method}
	attrs["clusterSizeOptin"] = devicetable.Value{Value: int64(optin), Source: devicetable.Probed, Instrument: instrument,
		Note: method + "; with non-portable cluster sizes allowed"}
	return nil
}

// copyRates returns c with the minimum, median and maximum of gbps, the
// rates of its c.Runs copies. A rate that is not finite and above zero is
// an error, not a point.
func copyRates(c devicetable.Copy, gbps []float64) (devicetable.Copy, error) {
	if len(gbps) != c.Runs {
		return c, fmt.Errorf("%d rates of %d copies", len(gbps), c.Runs)
	}
	lo, med, hi, err := streamread.Summary(gbps)
	if err != nil {
		return c, err
	}
	c.MinGBps, c.MedianGBps, c.MaxGBps = lo, med, hi
	return c, nil
}

// mapProbe writes the probe file in a directory of its own, runs the
// probe and removes the directory, whatever the probe did.
func mapProbe(m meter, opt measureOptions) (_ []devicetable.HostMapping, err error) {
	dir, err := os.MkdirTemp(opt.MapDir, "cudadevicetable-measure-")
	if err != nil {
		return nil, err
	}
	defer func() {
		if rerr := os.RemoveAll(dir); rerr != nil && err == nil {
			err = fmt.Errorf("remove probe file: %w", rerr)
		}
	}()
	path := filepath.Join(dir, "probe.safetensors")
	size, sum, err := writeProbeFile(path, opt.MapBytes)
	if err != nil {
		return nil, err
	}
	var out []devicetable.HostMapping
	for _, r := range m.MapProbe(path, sum, opt.Runs) {
		h := devicetable.HostMapping{Mode: r.Mode, Method: r.Method, Works: r.Err == nil, Bytes: size}
		if r.Err != nil {
			h.Stage, h.Status, h.Code = r.Stage, r.Err.Error(), statusCode(r.Err)
		} else {
			h.Read = r.Read
		}
		out = append(out, h)
	}
	if len(out) == 0 {
		return nil, errors.New("the probe tried no mode")
	}
	return out, nil
}

// statusCode returns the CUresult or errno in err's chain, if there is one.
func statusCode(err error) *int {
	var res driver.Result
	if errors.As(err, &res) {
		c := int(res.Code())
		return &c
	}
	var errno syscall.Errno
	if errors.As(err, &errno) {
		c := int(errno)
		return &c
	}
	return nil
}

// probeHeaderBytes is where the data of a probe file begins: a multiple of
// every page size in use, so the data is page-aligned in the mapping.
const probeHeaderBytes = 64 << 10

// probeWord returns the i'th 32-bit word of a probe file's data. The words
// differ from one another and from zero, so a read that returns another
// page, or no page, does not sum to the same value.
func probeWord(i uint64) uint32 {
	return uint32(i)*2654435761 + 0x9e3779b9
}

// writeProbeFile writes a file x/cudammap can map: a safetensors container
// holding one byte tensor named "probe" of about bytes bytes, rounded down
// to a whole number of mebibytes and at least one. It returns the file's
// size and the sum of the data's little-endian 32-bit words.
func writeProbeFile(path string, bytes uint64) (size, sum uint64, err error) {
	n := max(bytes>>20, 1) << 20
	header := fmt.Sprintf(`{"probe":{"dtype":"U8","shape":[%d],"data_offsets":[0,%d]}}`, n, n)
	pad := probeHeaderBytes - 8 - len(header)
	if pad < 0 {
		return 0, 0, errors.New("probe header too long")
	}
	f, err := os.Create(path)
	if err != nil {
		return 0, 0, err
	}
	defer func() {
		if cerr := f.Close(); cerr != nil && err == nil {
			err = cerr
		}
	}()
	w := bufio.NewWriterSize(f, 4<<20)
	var word [8]byte
	binary.LittleEndian.PutUint64(word[:], uint64(len(header)+pad))
	w.Write(word[:])
	w.WriteString(header)
	for i := 0; i < pad; i++ {
		w.WriteByte(' ')
	}
	for i := uint64(0); i < n/4; i++ {
		v := probeWord(i)
		sum += uint64(v)
		binary.LittleEndian.PutUint32(word[:4], v)
		w.Write(word[:4])
	}
	if err := w.Flush(); err != nil {
		return 0, 0, err
	}
	return probeHeaderBytes + n, sum, nil
}

var versionPattern = regexp.MustCompile(`\b\d+\.\d+(\.\d+)?\b`)

// kernelDriver returns the NVIDIA kernel module's version, or "" where it
// cannot be read. An empty string leaves the field out of the record.
func kernelDriver() string {
	if b, err := os.ReadFile("/proc/driver/nvidia/version"); err == nil {
		if v := parseKernelDriver(string(b)); v != "" {
			return v
		}
	}
	return driverVersion()
}

// parseKernelDriver returns the version in the text of
// /proc/driver/nvidia/version, whose first line names the module and then
// its version.
func parseKernelDriver(text string) string {
	for _, line := range strings.Split(text, "\n") {
		if strings.HasPrefix(line, "NVRM version:") {
			return versionPattern.FindString(line)
		}
	}
	return ""
}

// vcsCommit returns the binary's VCS revision, marked +dirty when the tree
// it was built from had uncommitted changes, or "" when the binary was
// built without VCS stamping.
func vcsCommit() string {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		return ""
	}
	var rev string
	dirty := false
	for _, s := range bi.Settings {
		switch s.Key {
		case "vcs.revision":
			rev = s.Value
		case "vcs.modified":
			dirty = s.Value == "true"
		}
	}
	if rev != "" && dirty {
		rev += "+dirty"
	}
	return rev
}

// runMeasure measures device ordinal and writes the record to out, or to
// standard output when out is empty. It then logs every value the record
// measured that the built-in table holds differently.
func runMeasure(ordinal int, out string, opt measureOptions) error {
	if opt.Commit == "" {
		opt.Commit = vcsCommit()
	}
	if opt.Commit == "" {
		return errors.New("no -commit and no VCS stamp in the binary: a record must name the revision of the code that measured it")
	}
	opt.Date, opt.Log = time.Now(), os.Stderr
	m, err := openMeter(ordinal)
	if err != nil {
		return err
	}
	f, err := measure(m, opt)
	if cerr := m.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	data, err := f.Encode()
	if err != nil {
		return err
	}
	if out == "" {
		_, err = os.Stdout.Write(data)
	} else {
		err = os.WriteFile(out, data, 0o644)
	}
	if err != nil {
		return err
	}
	summarize(os.Stderr, f)
	return nil
}

// summarize logs what f measured and where it differs from the built-in
// table.
func summarize(w io.Writer, f devicetable.Facts) {
	fmt.Fprintf(w, "cudadevicetable: %s (%s): %d SMs", f.Device.Name, f.Device.Architecture, f.SMs())
	if f.Memory != nil {
		fmt.Fprintf(w, ", %d bytes", f.Memory.TotalBytes)
	}
	fmt.Fprintln(w)
	if s := f.StreamRead; s != nil {
		fmt.Fprintf(w, "cudadevicetable: stream read %.1f GB/s (best full-device median, %d MiB buffer)\n", s.GBps, s.BufferBytes>>20)
	}
	for _, c := range f.Copies {
		what := c.Locality + " " + c.Kind
		if c.Kind == devicetable.CopyPeer {
			what = "peer copy to " + c.Peer
		}
		fmt.Fprintf(w, "cudadevicetable: %s %.1f GB/s (median of %d copies of %d MiB; min %.1f, max %.1f)\n", what, c.MedianGBps, c.Runs, c.Bytes>>20, c.MinGBps, c.MaxGBps)
	}
	for _, h := range f.HostMappings {
		switch {
		case !h.Works:
			fmt.Fprintf(w, "cudadevicetable: %s host mapping failed at %s: %s\n", h.Mode, h.Stage, h.Status)
		case h.Read != nil:
			fmt.Fprintf(w, "cudadevicetable: %s host mapping works; read through it %.1f GB/s (min %.1f, max %.1f)\n", h.Mode, h.Read.MedianGBps, h.Read.MinGBps, h.Read.MaxGBps)
		default:
			fmt.Fprintf(w, "cudadevicetable: %s host mapping works\n", h.Mode)
		}
	}
	diffs := f.Compare()
	for _, d := range diffs {
		fmt.Fprintf(w, "cudadevicetable: differs from the built-in table: %v\n", d)
	}
	if len(diffs) == 0 {
		fmt.Fprintln(w, "cudadevicetable: no measured value differs from a built-in value for this device")
	}
}
