package main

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
	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/hoststate"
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
	StreamRead(bytes uint64, runs int) (method string, points []cudadevicetable.ReadPoint, err error)

	// MapProbe maps the file at path read-only and, in each mode it can
	// try, sums the file's data from a kernel, compares with sum, and
	// times a streaming read through the mapping. It leaves nothing
	// registered or mapped.
	MapProbe(path string, sum uint64, runs int) []mapResult
}

// A mapResult is the outcome of a host-mapping probe in one mode. A nil
// Err means the kernel's sum matched; otherwise Stage is the
// cudadevicetable stage the probe stopped at.
type mapResult struct {
	Mode   string
	Method string
	Stage  string
	Err    error
	Read   *cudadevicetable.ReadPoint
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
	Log      io.Writer
}

// measure reads every fact m can give and returns the record. A driver
// attribute the driver does not know is left out. A stream read or
// host-mapping probe that cannot run is an error, except that a probe the
// device refuses or fails is itself the fact recorded.
func measure(m meter, opt measureOptions) (cudadevicetable.Facts, error) {
	var zero cudadevicetable.Facts
	if opt.Runs <= 0 {
		return zero, fmt.Errorf("measure: %d runs", opt.Runs)
	}
	if opt.Host == "" || opt.Commit == "" {
		return zero, errors.New("measure: a record needs a host label and the commit of the measuring code")
	}
	name, major, minor, err := m.Identity()
	if err != nil {
		return zero, fmt.Errorf("measure: identity: %w", err)
	}
	cudaDriver, compiler, err := m.Versions()
	if err != nil {
		return zero, fmt.Errorf("measure: versions: %w", err)
	}
	f := cudadevicetable.Facts{
		Version: cudadevicetable.FactsVersion,
		Device: cudadevicetable.Identity{
			Name:              name,
			ComputeCapability: fmt.Sprintf("%d.%d", major, minor),
			Architecture:      fmt.Sprintf("sm_%d%d", major, minor),
		},
		Conditions: cudadevicetable.Conditions{
			Host:         opt.Host,
			Date:         opt.Date.UTC().Truncate(time.Second),
			Tool:         measureTool,
			Commit:       opt.Commit,
			CUDADriver:   cudaDriver,
			KernelDriver: kernelDriver(),
			Compiler:     compiler,
			Platform:     runtime.GOOS + "/" + runtime.GOARCH,
		},
		Attributes: map[string]cudadevicetable.Value{},
	}
	if s, err := hoststate.Sample(); err == nil && s.CPUs > 0 {
		f.Conditions.Load = &cudadevicetable.HostLoad{Load1: s.Load1, CPUs: s.CPUs}
	}
	for _, p := range probes {
		v, err := m.Attribute(p.attr)
		if err != nil {
			fmt.Fprintf(opt.Log, "cudadevicetable: %s unavailable: %v\n", p.name, err)
			continue
		}
		f.Attributes[p.name] = cudadevicetable.Value{Value: int64(v), Source: cudadevicetable.Probed, Instrument: attrName(p.attr)}
	}
	sms := f.SMs()
	if sms <= 0 {
		return zero, fmt.Errorf("measure: the driver reports %d SMs", sms)
	}

	total, free, err := m.Memory()
	if err != nil {
		return zero, fmt.Errorf("measure: memory: %w", err)
	}
	f.Memory = &cudadevicetable.Memory{TotalBytes: total, Instrument: "cuDeviceTotalMem", FreeBytes: &free}

	if opt.Bytes > 0 {
		if opt.Bytes > free {
			return zero, fmt.Errorf("measure: a %d byte stream-read buffer does not fit the %d bytes free; pass a smaller -bytes", opt.Bytes, free)
		}
		method, points, err := m.StreamRead(opt.Bytes, opt.Runs)
		if err != nil {
			return zero, fmt.Errorf("measure: stream read: %w", err)
		}
		s := &cudadevicetable.StreamRead{Method: method, Residency: "device", BufferBytes: opt.Bytes, Sweep: points}
		for _, p := range points {
			if p.SMs == sms {
				s.GBps = max(s.GBps, p.MedianGBps)
			}
		}
		f.StreamRead = s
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

// mapProbe writes the probe file in a directory of its own, runs the
// probe and removes the directory, whatever the probe did.
func mapProbe(m meter, opt measureOptions) (_ []cudadevicetable.HostMapping, err error) {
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
	var out []cudadevicetable.HostMapping
	for _, r := range m.MapProbe(path, sum, opt.Runs) {
		h := cudadevicetable.HostMapping{Mode: r.Mode, Method: r.Method, Works: r.Err == nil, Bytes: size}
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
	if opt.Host == "" {
		opt.Host, _ = os.Hostname()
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
func summarize(w io.Writer, f cudadevicetable.Facts) {
	fmt.Fprintf(w, "cudadevicetable: %s (%s): %d SMs", f.Device.Name, f.Device.Architecture, f.SMs())
	if f.Memory != nil {
		fmt.Fprintf(w, ", %d bytes", f.Memory.TotalBytes)
	}
	fmt.Fprintln(w)
	if s := f.StreamRead; s != nil {
		fmt.Fprintf(w, "cudadevicetable: stream read %.1f GB/s (best full-device median, %d MiB buffer)\n", s.GBps, s.BufferBytes>>20)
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
