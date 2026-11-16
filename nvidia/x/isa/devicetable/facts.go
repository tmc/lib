package devicetable

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

// FactsVersion is the version of the encoded [Facts]. Decoding refuses any
// other version: a later version may change what a field means.
const FactsVersion = 1

// Facts is one measurement of one device: what the driver reported, what
// was timed on it, and the conditions it was taken under. cmd/cudadevicetable
// -measure writes one, and [Register] or $CUDADEVICETABLE_FACTS supplies
// one to the lookups of this package at run time, which is how a device
// the table does not list becomes usable without a change to this module.
//
// A Facts holds measurements only. Every value says how it was read, and a
// value that was not measured is absent: a nil section, or a missing
// attribute. Zero never stands for "not measured", and [Facts.Validate]
// refuses a section that is present and empty.
type Facts struct {
	Version    int        `json:"version"`
	Device     Identity   `json:"device"`
	Conditions Conditions `json:"conditions"`

	// Attributes holds driver device attributes under the names
	// devices.json uses, such as "multiprocessorCount". Every value is
	// [Probed] and names the driver.DevAttr constant it was read through,
	// or, for a value no attribute reports, the driver function that
	// answered it, as cuOccupancyMaxPotentialClusterSize answers
	// "clusterSize". multiprocessorCount, the SM count, is required.
	Attributes map[string]Value `json:"attributes"`

	Memory     *Memory     `json:"memory,omitempty"`
	StreamRead *StreamRead `json:"stream_read,omitempty"`

	// HostMappings holds the outcome of each way of reading a read-only
	// file mapping from a kernel that was tried, at most one per mode.
	HostMappings []HostMapping `json:"host_mappings,omitempty"`

	// Copies holds the copy rates that were timed, at most one per kind
	// and locality.
	Copies []Copy `json:"copies,omitempty"`
}

// Identity names a device as the driver reports it.
type Identity struct {
	Name              string `json:"name"`               // cuDeviceGetName, such as "NVIDIA GB10"
	ComputeCapability string `json:"compute_capability"` // "major.minor", such as "12.1"
	Architecture      string `json:"architecture"`       // "sm_" + major + minor, such as "sm_121"
}

// Conditions records what a measurement was taken with and under, so a
// reader can tell whether it still applies.
type Conditions struct {
	// Host is a label the measurer chose for the machine, or empty. It is
	// never filled in from the host name: a record is committed and
	// shared, and the name of the machine it came from is not its to say.
	Host string    `json:"host,omitempty"`
	Date time.Time `json:"date"`
	Tool string    `json:"tool"` // the command that measured, such as "cmd/cudadevicetable -measure"

	// Commit is the revision of the measuring code. It is required when
	// the record holds a timed or executed section, because those depend
	// on a kernel only the commit identifies.
	Commit string `json:"commit,omitempty"`

	CUDADriver   int    `json:"cuda_driver,omitempty"`   // cuDriverGetVersion, such as 13000; required as Commit is
	KernelDriver string `json:"kernel_driver,omitempty"` // NVIDIA kernel module version, such as "580.95.05"
	Compiler     string `json:"compiler,omitempty"`      // what compiled the measuring kernels, such as "NVRTC 13.0"
	Platform     string `json:"platform,omitempty"`      // GOOS/GOARCH of the measuring process

	// Load is the host's load when the measurement began, where it could
	// be read.
	Load *HostLoad `json:"load,omitempty"`
}

// HostLoad is the host's one-minute load average and CPU count.
type HostLoad struct {
	Load1 float64 `json:"load1"`
	CPUs  int     `json:"cpus"`
}

// Memory is the device's memory as the driver reports it. On a device that
// shares memory with the host it is the memory the driver will let CUDA
// use, not the size of a separate pool.
type Memory struct {
	TotalBytes uint64 `json:"total_bytes"`
	Instrument string `json:"instrument"` // such as "cuDeviceTotalMem"

	// FreeBytes is what cuMemGetInfo reported free before anything was
	// allocated. It is a condition of the measurement, not a device fact.
	FreeBytes *uint64 `json:"free_bytes,omitempty"`
}

// StreamRead is a measured streaming-read rate: the bytes per second a
// kernel sustains reading a buffer far larger than any cache once, in
// order, with nothing else to do. A rate is in GB/s, 10⁹ bytes per second.
//
// GBps is not an input. It is the highest median among the Sweep points
// that ran on every SM, and [Facts.Validate] refuses anything else.
type StreamRead struct {
	Method      string      `json:"method"`       // kernel, buffer, timing and statistic
	Residency   string      `json:"residency"`    // where the bytes were: "device" for a device allocation
	BufferBytes uint64      `json:"buffer_bytes"` // bytes read per timed launch
	GBps        float64     `json:"gbps"`
	Sweep       []ReadPoint `json:"sweep"`
}

// A ReadPoint is the rate of one launch geometry over Runs timed launches.
type ReadPoint struct {
	SMs                int     `json:"sms"`
	BytesInFlightPerSM int     `json:"bytes_in_flight_per_sm"`
	Runs               int     `json:"runs"`
	MedianGBps         float64 `json:"median_gbps"`
	MinGBps            float64 `json:"min_gbps"`
	MaxGBps            float64 `json:"max_gbps"`
}

// Modes of the host-mapping probe, for [HostMapping.Mode]. Both map a file
// with PROT_READ, as x/cudammap does, and read it from a kernel without
// copying it.
const (
	// ModeRegistered registers the mapping with cuMemHostRegister and
	// reads it through the device pointer the driver returns: what
	// x/cudammap's MappedFile.Register does.
	ModeRegistered = "registered"

	// ModePageable registers nothing and reads the mapping through its
	// host address, which a device with the pageableMemoryAccess
	// attribute allows.
	ModePageable = "pageable"
)

// Stages of the host-mapping probe, for [HostMapping.Stage].
const (
	StageGate     = "gate"     // the device's attributes do not allow it; nothing was tried
	StageMap      = "map"      // the file could not be mapped into the process
	StageRegister = "register" // cuMemHostRegister, cuMemHostGetDevicePointer or cuMemHostUnregister failed
	StageReadback = "readback" // a kernel read the mapping and got other bytes, or failed
)

// HostMapping is the outcome of reading a read-only file mapping from a
// kernel in one [HostMapping.Mode].
//
// Works means all of it happened: the file was mapped, registered if the
// mode registers, a kernel summed every word of it, and the sum equalled
// the host's. Otherwise Stage says how far the probe got and Status holds
// what stopped it.
type HostMapping struct {
	Mode   string `json:"mode"`
	Method string `json:"method"`
	Works  bool   `json:"works"`
	Bytes  uint64 `json:"bytes"` // size of the file mapped

	Stage  string `json:"stage,omitempty"`  // empty when Works
	Status string `json:"status,omitempty"` // the error, when not Works
	Code   *int   `json:"code,omitempty"`   // the CUresult or errno behind Status, where there was one

	// Read is the streaming-read rate through the mapping, where the
	// probe timed it. Its SMs is the device's SM count.
	Read *ReadPoint `json:"read,omitempty"`
}

// Kinds of copy, for [Copy.Kind].
const (
	CopyHostToDevice = "host-to-device" // from pinned host memory to device memory
	CopyPeer         = "peer"           // from this device's memory to another device's
)

// Localities of a host-to-device copy, for [Copy.Locality]. The measurer
// states which one a copy had; nothing in the measurement checks it.
const (
	LocalityLocal  = "local"  // the host buffer is on the GPU's own NUMA node
	LocalityRemote = "remote" // the host buffer is on another NUMA node
)

// A Copy is the rate of one kind of copy over Runs timed copies of Bytes
// bytes each. A rate is in GB/s, 10⁹ bytes per second.
type Copy struct {
	Kind string `json:"kind"` // CopyHostToDevice or CopyPeer

	// Locality says, for a host-to-device copy, where the pinned host
	// buffer was relative to the GPU: LocalityLocal or LocalityRemote, as
	// the measurer stated it. It is empty for a peer copy.
	Locality string `json:"locality,omitempty"`

	// Peer names, for a peer copy, the device copied to: its name and
	// ordinal, such as "NVIDIA GB300 (device 1)". It is empty for a
	// host-to-device copy.
	Peer string `json:"peer,omitempty"`

	Method     string  `json:"method"` // the copy call, buffers, timing and statistic
	Bytes      uint64  `json:"bytes"`  // bytes per timed copy
	Runs       int     `json:"runs"`
	MedianGBps float64 `json:"median_gbps"`
	MinGBps    float64 `json:"min_gbps"`
	MaxGBps    float64 `json:"max_gbps"`
}

// Copy returns the copy f records of kind and locality, and false if f
// timed none. A peer copy has the empty locality.
func (f Facts) Copy(kind, locality string) (Copy, bool) {
	for _, c := range f.Copies {
		if c.Kind == kind && c.Locality == locality {
			return c, true
		}
	}
	return Copy{}, false
}

// Mapping returns the outcome f records for mode, and false if f did not
// probe it.
func (f Facts) Mapping(mode string) (HostMapping, bool) {
	for _, h := range f.HostMappings {
		if h.Mode == mode {
			return h, true
		}
	}
	return HostMapping{}, false
}

// SMs returns the device's SM count.
func (f Facts) SMs() int {
	return int(f.Attributes["multiprocessorCount"].Value)
}

// ComputeCapability returns the device's compute capability.
func (f Facts) ComputeCapability() (major, minor int, err error) {
	maj, min, ok := strings.Cut(f.Device.ComputeCapability, ".")
	if ok {
		if major, err = strconv.Atoi(maj); err == nil {
			minor, err = strconv.Atoi(min)
		}
	}
	if !ok || err != nil || major <= 0 || minor < 0 {
		return 0, 0, fmt.Errorf("cudadevicetable: facts: compute capability %q", f.Device.ComputeCapability)
	}
	return major, minor, nil
}

// Validate reports whether f is a complete, self-consistent record of this
// version.
func (f Facts) Validate() error {
	fail := func(format string, args ...any) error {
		return fmt.Errorf("cudadevicetable: facts: "+format, args...)
	}
	if f.Version != FactsVersion {
		return fail("version %d, want %d", f.Version, FactsVersion)
	}
	if strings.TrimSpace(f.Device.Name) == "" {
		return fail("no device name")
	}
	major, minor, err := f.ComputeCapability()
	if err != nil {
		return err
	}
	if want := fmt.Sprintf("sm_%d%d", major, minor); f.Device.Architecture != want {
		return fail("architecture %q is not compute capability %s (%s)", f.Device.Architecture, f.Device.ComputeCapability, want)
	}
	c := f.Conditions
	if strings.TrimSpace(c.Tool) == "" {
		return fail("no tool")
	}
	if c.Date.IsZero() {
		return fail("no date")
	}
	if c.CUDADriver < 0 {
		return fail("cuda driver %d", c.CUDADriver)
	}
	if f.StreamRead != nil || f.HostMappings != nil || f.Copies != nil {
		if c.Commit == "" || c.CUDADriver == 0 {
			return fail("a timed or executed section needs the commit and CUDA driver version it ran with")
		}
	}
	if l := c.Load; l != nil && (l.CPUs <= 0 || l.Load1 < 0 || math.IsNaN(l.Load1) || math.IsInf(l.Load1, 0)) {
		return fail("load %v on %d CPUs", l.Load1, l.CPUs)
	}

	for name, v := range f.Attributes {
		if v.Source != Probed {
			return fail("%s is %q: a record holds only what was read from the device", name, v.Source)
		}
		if !attributeInstrument(v.Instrument) {
			return fail("%s names instrument %q, want a driver.DevAttr constant or one of %s", name, v.Instrument, driverInstrumentNames())
		}
		if v.Value < 0 {
			return fail("%s is %d", name, v.Value)
		}
	}
	if _, ok := f.Attributes["multiprocessorCount"]; !ok {
		return fail("no multiprocessorCount: the SM count is required")
	}
	sms := f.SMs()
	if sms <= 0 {
		return fail("%d SMs", sms)
	}

	if m := f.Memory; m != nil {
		if m.TotalBytes == 0 {
			return fail("memory section with no total: omit the section if memory was not read")
		}
		if m.Instrument == "" {
			return fail("memory names no instrument")
		}
		if m.FreeBytes != nil && *m.FreeBytes > m.TotalBytes {
			return fail("%d bytes free of %d", *m.FreeBytes, m.TotalBytes)
		}
	}
	if s := f.StreamRead; s != nil {
		if s.Method == "" || s.Residency == "" {
			return fail("stream read names no method or residency")
		}
		if s.BufferBytes == 0 || s.BufferBytes%16 != 0 {
			return fail("stream read buffer of %d bytes", s.BufferBytes)
		}
		if f.Memory != nil && s.BufferBytes > f.Memory.TotalBytes {
			return fail("stream read buffer of %d bytes on a device with %d: the units disagree", s.BufferBytes, f.Memory.TotalBytes)
		}
		if len(s.Sweep) == 0 {
			return fail("stream read with an empty sweep")
		}
		best := 0.0
		for i, p := range s.Sweep {
			if err := p.validate(sms); err != nil {
				return fail("stream read point %d: %v", i, err)
			}
			if p.SMs == sms {
				best = max(best, p.MedianGBps)
			}
		}
		if best == 0 {
			return fail("stream read has no point on all %d SMs", sms)
		}
		if s.GBps != best {
			return fail("stream read gbps %v is not the best full-device median %v", s.GBps, best)
		}
	}
	if f.HostMappings != nil && len(f.HostMappings) == 0 {
		return fail("host mappings section with no probe: omit the section if nothing was probed")
	}
	seen := map[string]bool{}
	for _, h := range f.HostMappings {
		switch h.Mode {
		case ModeRegistered, ModePageable:
		default:
			return fail("host mapping mode %q", h.Mode)
		}
		if seen[h.Mode] {
			return fail("two %s host mappings", h.Mode)
		}
		seen[h.Mode] = true
		if h.Method == "" {
			return fail("%s host mapping names no method", h.Mode)
		}
		if h.Bytes == 0 {
			return fail("%s host mapping of 0 bytes", h.Mode)
		}
		switch {
		case h.Works:
			if h.Stage != "" || h.Status != "" || h.Code != nil {
				return fail("%s host mapping works but records a failure at %q: %s", h.Mode, h.Stage, h.Status)
			}
		default:
			switch h.Stage {
			case StageGate, StageMap, StageRegister, StageReadback:
			default:
				return fail("%s host mapping failed at stage %q", h.Mode, h.Stage)
			}
			if h.Status == "" {
				return fail("%s host mapping failed at %s with no status", h.Mode, h.Stage)
			}
			if h.Read != nil {
				return fail("%s host mapping failed at %s but records a read rate", h.Mode, h.Stage)
			}
		}
		if h.Read != nil {
			if err := h.Read.validate(sms); err != nil {
				return fail("%s host mapping read: %v", h.Mode, err)
			}
			if h.Read.SMs != sms {
				return fail("%s host mapping read on %d of %d SMs", h.Mode, h.Read.SMs, sms)
			}
		}
	}
	if f.Copies != nil && len(f.Copies) == 0 {
		return fail("copies section with no copy: omit the section if nothing was timed")
	}
	copies := map[[2]string]bool{}
	for _, c := range f.Copies {
		switch {
		case c.Kind == CopyHostToDevice && (c.Locality == LocalityLocal || c.Locality == LocalityRemote) && c.Peer == "":
		case c.Kind == CopyPeer && c.Locality == "" && c.Peer != "":
		default:
			return fail("copy of kind %q, locality %q, peer %q", c.Kind, c.Locality, c.Peer)
		}
		key := [2]string{c.Kind, c.Locality}
		if copies[key] {
			return fail("two %s %s copies", c.Locality, c.Kind)
		}
		copies[key] = true
		if c.Method == "" {
			return fail("%s copy names no method", c.Kind)
		}
		if c.Bytes == 0 || c.Runs <= 0 {
			return fail("%s copy of %d bytes over %d runs", c.Kind, c.Bytes, c.Runs)
		}
		if err := checkRates(c.MinGBps, c.MedianGBps, c.MaxGBps); err != nil {
			return fail("%s copy: %v", c.Kind, err)
		}
	}
	return nil
}

// attributeInstrument reports whether s may be the instrument of a
// record's attribute: a driver.DevAttr constant, or a driver function
// named in [driverInstruments].
func attributeInstrument(s string) bool {
	return driverInstruments[s] || strings.HasPrefix(s, "DevAttr") && len(s) > len("DevAttr")
}

// checkRates reports whether lo, median and hi are rates, finite and
// above zero, in that order.
func checkRates(lo, median, hi float64) error {
	for _, v := range []float64{lo, median, hi} {
		if !(v > 0) || math.IsInf(v, 0) {
			return fmt.Errorf("rate %v GB/s", v)
		}
	}
	if lo > median || median > hi {
		return fmt.Errorf("min %v, median %v, max %v GB/s out of order", lo, median, hi)
	}
	return nil
}

func (p ReadPoint) validate(sms int) error {
	if p.SMs <= 0 || p.SMs > sms || p.BytesInFlightPerSM <= 0 || p.Runs <= 0 {
		return fmt.Errorf("%d SMs of %d, %d bytes in flight per SM, %d runs", p.SMs, sms, p.BytesInFlightPerSM, p.Runs)
	}
	return checkRates(p.MinGBps, p.MedianGBps, p.MaxGBps)
}

// Encode returns f as indented JSON with a trailing newline. It refuses a
// record that does not validate.
func (f Facts) Encode() ([]byte, error) {
	if err := f.Validate(); err != nil {
		return nil, err
	}
	b, err := json.MarshalIndent(f, "", "\t")
	if err != nil {
		return nil, fmt.Errorf("cudadevicetable: encode facts: %w", err)
	}
	return append(b, '\n'), nil
}

// DecodeFacts decodes and validates one record. An unknown field is an
// error, since a field this version does not know may change what the
// others mean.
func DecodeFacts(data []byte) (Facts, error) {
	var f Facts
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&f); err != nil {
		return Facts{}, fmt.Errorf("cudadevicetable: decode facts: %w", err)
	}
	if dec.More() {
		return Facts{}, errors.New("cudadevicetable: decode facts: data after the record")
	}
	if err := f.Validate(); err != nil {
		return Facts{}, err
	}
	return f, nil
}

// ReadFacts decodes the record in the file at path, or every *.json record
// in the directory at path, in name order.
func ReadFacts(path string) ([]Facts, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("cudadevicetable: read facts: %w", err)
	}
	names := []string{path}
	if info.IsDir() {
		if names, err = filepath.Glob(filepath.Join(path, "*.json")); err != nil {
			return nil, fmt.Errorf("cudadevicetable: read facts: %w", err)
		}
		sort.Strings(names)
	}
	var out []Facts
	for _, name := range names {
		data, err := os.ReadFile(name)
		if err != nil {
			return nil, fmt.Errorf("cudadevicetable: read facts: %w", err)
		}
		f, err := DecodeFacts(data)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		out = append(out, f)
	}
	return out, nil
}

// BuiltinFacts returns the probes embedded in this package as records, in
// architecture order: what a built-in row is, written the way a supplied
// one is. A record holds the probed attributes only. The embedded probes
// timed nothing and mapped nothing, so the records have no memory,
// stream-read, host-mapping or copy section.
func BuiltinFacts() []Facts {
	var out []Facts
	for _, key := range Architectures() {
		a := table.Architectures[key]
		if a.Probe == nil {
			continue
		}
		date, err := time.Parse("2006-01-02", a.Probe.ProbedAt)
		if err != nil {
			continue
		}
		f := Facts{
			Version: FactsVersion,
			Device:  Identity{Name: a.Probe.Device, ComputeCapability: a.Probe.ComputeCapability, Architecture: a.Architecture},
			Conditions: Conditions{
				Host: a.Probe.Host, Date: date, Tool: a.Probe.Tool, KernelDriver: a.Probe.DriverVersion,
			},
			Attributes: map[string]Value{},
		}
		for name, v := range a.Attributes {
			if v.Source == Probed && attributeInstrument(v.Instrument) {
				f.Attributes[name] = Value{Value: v.Value, Source: Probed, Instrument: v.Instrument}
			}
		}
		if f.Validate() == nil {
			out = append(out, f)
		}
	}
	return out
}

// sameDevice reports whether f and g describe the same device model: the
// same name, ignoring case and spacing, at the same compute capability.
func (f Facts) sameDevice(name, cc string) bool {
	return f.Device.ComputeCapability == cc && strings.Join(nameWords(f.Device.Name), " ") == strings.Join(nameWords(name), " ")
}
