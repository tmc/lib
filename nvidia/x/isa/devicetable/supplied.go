package devicetable

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// FactsEnv names the environment variable that supplies records to this
// package's lookups: a list of record files, or directories of *.json
// records, separated as $PATH is. It is read once, at the first lookup.
//
// A path that cannot be read, or a record that does not validate, is not
// skipped: [Supplied], [LookupFacts] and every lookup that returns an error
// report it until the process is restarted with the variable fixed, so a
// record an operator supplied is never silently replaced by a built-in row.
const FactsEnv = "CUDADEVICETABLE_FACTS"

// ErrUnknownDevice is wrapped by the errors of [LookupProfile],
// [LookupDevice], [LookupDeviceName] and [LookupFacts] when neither the
// built-in table nor a supplied record describes the device asked for.
// Measuring the device with cmd/cudadevicetable -measure and supplying the
// record is the remedy; using another device's values is not.
var ErrUnknownDevice = errors.New("unknown device")

// streamInstrument is the instrument of a memory bandwidth taken from a
// record's [StreamRead].
const streamInstrument = "streamread.Run"

var supplied struct {
	mu      sync.Mutex
	recs    []Facts // from Register, in registration order
	envRead bool
	env     []Facts
	envErr  error
}

// Register supplies f to the lookups of this package for the rest of the
// process, as a record named by $CUDADEVICETABLE_FACTS is.
//
// A supplied record takes precedence over the built-in table, value by
// value: for the product it names, each value it measured replaces the
// built-in one, probed or datasheet, and every value it did not measure
// stays as built in. A record of a product the table does not list adds
// that product; see [Facts.Profile]. Of two records of one device the one
// with the later date is used. A registered record and one from the
// environment are treated alike.
func Register(f Facts) error {
	if err := f.Validate(); err != nil {
		return err
	}
	supplied.mu.Lock()
	defer supplied.mu.Unlock()
	supplied.recs = append(supplied.recs, f)
	return nil
}

// Unregister removes every record [Register] supplied for f's device. It
// does not remove a record that came from the environment.
func Unregister(f Facts) {
	supplied.mu.Lock()
	defer supplied.mu.Unlock()
	supplied.recs = slicesDelete(supplied.recs, func(g Facts) bool {
		return g.sameDevice(f.Device.Name, f.Device.ComputeCapability)
	})
}

func slicesDelete(s []Facts, del func(Facts) bool) []Facts {
	var out []Facts
	for _, f := range s {
		if !del(f) {
			out = append(out, f)
		}
	}
	return out
}

// Supplied returns the records supplied to this process, by [Register] and
// by $CUDADEVICETABLE_FACTS, one per device: the newest. The error is the
// one reading the environment's records produced, if any; the registered
// records are returned with it.
func Supplied() ([]Facts, error) {
	supplied.mu.Lock()
	defer supplied.mu.Unlock()
	if !supplied.envRead {
		supplied.envRead = true
		supplied.env, supplied.envErr = readFactsList(os.Getenv(FactsEnv))
	}
	var out []Facts
	for _, f := range append(append([]Facts(nil), supplied.env...), supplied.recs...) {
		i := 0
		for i < len(out) && !out[i].sameDevice(f.Device.Name, f.Device.ComputeCapability) {
			i++
		}
		switch {
		case i == len(out):
			out = append(out, f)
		case !f.Conditions.Date.Before(out[i].Conditions.Date):
			out[i] = f
		}
	}
	return out, supplied.envErr
}

func readFactsList(list string) ([]Facts, error) {
	var out []Facts
	for _, path := range filepath.SplitList(list) {
		fs, err := ReadFacts(path)
		if err != nil {
			return nil, fmt.Errorf("$%s: %w", FactsEnv, err)
		}
		out = append(out, fs...)
	}
	return out, nil
}

// LookupFacts returns the record of the device of compute capability
// major.minor that reports its name as name: the supplied record if there
// is one, and otherwise the built-in probe of that device ([BuiltinFacts]).
// With neither, the error wraps [ErrUnknownDevice].
func LookupFacts(name string, major, minor int) (Facts, error) {
	cc := fmt.Sprintf("%d.%d", major, minor)
	recs, err := Supplied()
	if err != nil {
		return Facts{}, err
	}
	for _, f := range append(recs, BuiltinFacts()...) {
		if f.sameDevice(name, cc) {
			return f, nil
		}
	}
	return Facts{}, fmt.Errorf("cudadevicetable: no record of %q at compute capability %s: %w", name, cc, ErrUnknownDevice)
}

// product returns the name [Profile.Product] gives f's device: its name
// without the vendor.
func (f Facts) product() string {
	name := strings.Join(strings.Fields(f.Device.Name), " ")
	if rest, ok := cutPrefixFold(name, "NVIDIA "); ok {
		name = rest
	}
	return name
}

func cutPrefixFold(s, prefix string) (string, bool) {
	if len(s) >= len(prefix) && strings.EqualFold(s[:len(prefix)], prefix) {
		return s[len(prefix):], true
	}
	return s, false
}

// profileAttrs are the attributes a record must hold to describe a product
// the table does not list: the limits a planner sizes a launch by.
var profileAttrs = []string{
	"multiprocessorCount",
	"maxSharedMemoryPerBlock",
	"maxSharedMemoryPerBlockOptin",
	"maxSharedMemoryPerMultiprocessor",
	"maxThreadsPerMultiprocessor",
	"maxBlocksPerMultiprocessor",
}

// Profile returns the profile f gives its device.
//
// For a product the built-in table lists, it is that product's profile
// with each value f measured in place of the built-in one: the driver
// attributes, the L2 size and the cluster sizes among them; the memory
// size, if f's [Memory] was read with cuDeviceTotalMem; the achieved
// read rate, MemoryReadGBps, if f holds a device-resident [StreamRead];
// and the copy rates f's [Copy] sections time. Each rate is the median,
// rounded to a whole GB/s. A measured rate never replaces a cited peak:
// MemoryGBps keeps the table's figure.
//
// For any other product it is a profile built from f alone, and f must hold
// the attributes a planner sizes a launch by and a device-resident
// StreamRead; a record without them is an error, not a profile with
// holes. Its MemoryGBps is [Unknown], since a read rate is not a peak.
// Two values no measurement here produces, Tensor Memory and
// NVLink bandwidth, and the cluster sizes where f holds none, take the
// value every listed product of the same target has, marked [Unverified]
// with a note saying so, and are [Unknown] when the target is not listed
// or its products differ. The values [Profile] holds that f does not
// measure, such as the cold-code costs, are Unknown.
func (f Facts) Profile() (Profile, error) {
	if err := f.Validate(); err != nil {
		return Profile{}, err
	}
	major, minor, _ := f.ComputeCapability()
	target := TargetName(major, minor)
	var listed []Profile
	for _, p := range datasheet {
		if p.Target == target {
			listed = append(listed, withProbe(p))
		}
	}
	if named := namedProducts(f.Device.Name, listed); len(named) == 1 {
		p := named[0]
		f.overlay(&p)
		return p, nil
	}

	p := Profile{Target: target, Product: f.product()}
	p.unrecord("not measured: the record holds no value for it")
	for _, name := range profileAttrs {
		if _, ok := f.Attributes[name]; !ok {
			return Profile{}, fmt.Errorf("cudadevicetable: record of %s has no %s, so it cannot describe a product the table does not list", f.Device.Name, name)
		}
	}
	if s := f.StreamRead; s == nil || s.Residency != "device" {
		return Profile{}, fmt.Errorf("cudadevicetable: record of %s has no device-resident stream read, so it gives no memory bandwidth for a product the table does not list", f.Device.Name)
	}
	p.MemoryGBps = Value{Source: Unknown, Note: "no source states the peak: the record gives the achieved read rate, MemoryReadGBps, which is not the peak"}
	for _, name := range []string{"tensorMemoryPerMultiprocessor", "clusterSize", "clusterSizeOptin", "nvlinkBandwidthGBps", "nvlinkGeneration"} {
		*p.values()[name] = sharedValue(name, target, listed)
	}
	f.overlay(&p)
	return p, nil
}

// overlay replaces each value of p that f measured.
func (f Facts) overlay(p *Profile) {
	for name, v := range p.values() {
		if a, ok := f.Attributes[name]; ok {
			*v = a
		}
	}
	if a, ok := f.Attributes["integrated"]; ok && a.Value != 0 {
		p.MemoryModel = cuda.MemoryIntegrated
	} else if pt, ok1 := f.Attributes["pageableMemoryAccessUsesHostPageTables"]; ok1 && pt.Value != 0 {
		if pm, ok2 := f.Attributes["pageableMemoryAccess"]; (ok2 && pm.Value != 0) || (!ok2 && f.Attributes["hostNativeAtomicSupported"].Value != 0) {
			p.MemoryModel = cuda.MemoryCoherentC2C
		}
	}
	if m := f.Memory; m != nil && m.Instrument == "cuDeviceTotalMem" {
		p.MemoryBytes = Value{Value: int64(m.TotalBytes), Source: Probed, Instrument: m.Instrument}
	}
	where := ""
	if f.Conditions.Host != "" {
		where = " on " + f.Conditions.Host
	}
	if s := f.StreamRead; s != nil && s.Residency == "device" {
		p.MemoryReadGBps = Value{
			Value:      int64(math.Round(s.GBps)),
			Source:     Probed,
			Instrument: streamInstrument,
			Note: fmt.Sprintf("%.1f GB/s, the best full-device median of a %d MiB streaming read, measured %s%s; rounded",
				s.GBps, s.BufferBytes>>20, f.Conditions.Date.Format("2006-01-02"), where),
		}
	}
	for _, c := range f.Copies {
		var v *Value
		var instrument, what string
		switch {
		case c.Kind == CopyHostToDevice && c.Locality == LocalityLocal:
			v, instrument, what = &p.HostToDeviceGBps, "cuMemcpyHtoDAsync", "from pinned host memory on the GPU's own NUMA node, as the measurer stated"
		case c.Kind == CopyHostToDevice && c.Locality == LocalityRemote:
			v, instrument, what = &p.HostToDeviceRemoteGBps, "cuMemcpyHtoDAsync", "from pinned host memory on another NUMA node, as the measurer stated"
		case c.Kind == CopyPeer:
			v, instrument, what = &p.PeerGBps, "cuMemcpyPeerAsync", "to "+c.Peer
		default:
			continue
		}
		*v = Value{
			Value:      int64(math.Round(c.MedianGBps)),
			Source:     Probed,
			Instrument: instrument,
			Note: fmt.Sprintf("%.1f GB/s, the median of %d copies of %d MiB %s, measured %s%s; rounded",
				c.MedianGBps, c.Runs, c.Bytes>>20, what, f.Conditions.Date.Format("2006-01-02"), where),
		}
	}
}

// sharedValue returns the value named name that every listed product of
// target has, or an [Unknown] value.
func sharedValue(name, target string, listed []Profile) Value {
	if len(listed) == 0 {
		return Value{Source: Unknown, Note: "not measured, and the table lists no " + target + " product to take it from"}
	}
	var products []string
	first := *listed[0].values()[name]
	for _, p := range listed {
		if p.values()[name].Value != first.Value {
			return Value{Source: Unknown, Note: "not measured, and the listed " + target + " products differ"}
		}
		products = append(products, p.Product)
	}
	return Value{Value: first.Value, Source: Unverified,
		Note: "not measured; the value of every listed " + target + " product (" + strings.Join(products, ", ") + "): " + first.Note}
}

// architecture returns f as an [Architecture] record, carrying across from
// prev, the built-in record of the same device, the attributes f does not
// hold.
func (f Facts) architecture(prev Architecture) Architecture {
	a := Architecture{
		Architecture: f.Device.Architecture,
		Probe: &Probe{
			Device:            f.Device.Name,
			ComputeCapability: f.Device.ComputeCapability,
			DriverVersion:     f.Conditions.KernelDriver,
			Host:              f.Conditions.Host,
			ProbedAt:          f.Conditions.Date.Format("2006-01-02"),
			Tool:              f.Conditions.Tool,
		},
		Attributes: map[string]Value{},
	}
	for name, v := range prev.Attributes {
		a.Attributes[name] = v
	}
	for name, v := range f.Attributes {
		a.Attributes[name] = v
	}
	return a
}

// suppliedArchitecture returns the supplied record that stands for the
// architecture key: the newest one of that architecture, unless the table
// has a built-in probe of a different device, which keeps the key.
func suppliedArchitecture(key string, builtin Architecture, ok bool) (Facts, bool) {
	recs, _ := Supplied()
	var best Facts
	found := false
	for _, f := range recs {
		if f.Device.Architecture != key {
			continue
		}
		if ok && builtin.Probe != nil && !f.sameDevice(builtin.Probe.Device, builtin.Probe.ComputeCapability) {
			continue
		}
		if !found || f.Conditions.Date.After(best.Conditions.Date) {
			best, found = f, true
		}
	}
	return best, found
}

// profiles returns every profile the lookups search: the listed products in
// table order, each with its probe and its supplied record applied, then
// the products only a supplied record describes, by name. refused holds,
// by product name in lower case, why a supplied record gave no profile.
func profiles() (ps []Profile, refused map[string]error, err error) {
	recs, err := Supplied()
	ps = make([]Profile, len(datasheet))
	for i, p := range datasheet {
		ps[i] = withProbe(p)
	}
	var extra []Profile
	for _, f := range recs {
		p, perr := f.Profile()
		if perr != nil {
			if refused == nil {
				refused = map[string]error{}
			}
			refused[strings.ToLower(f.product())] = perr
			continue
		}
		i := 0
		for i < len(ps) && (ps[i].Target != p.Target || !strings.EqualFold(ps[i].Product, p.Product)) {
			i++
		}
		if i < len(ps) {
			ps[i] = p
		} else {
			extra = append(extra, p)
		}
	}
	sort.Slice(extra, func(i, j int) bool { return extra[i].Product < extra[j].Product })
	return append(ps, extra...), refused, err
}

// A Difference is one value on which a record and the built-in table
// disagree.
type Difference struct {
	Name     string // the value's name, as devices.json spells it
	Supplied Value
	Builtin  Value
}

func (d Difference) String() string {
	return fmt.Sprintf("%s: record %d (%s), built-in %d (%s)", d.Name, d.Supplied.Value, d.Supplied.Source, d.Builtin.Value, d.Builtin.Source)
}

// Compare returns each value f measured that differs from the built-in
// table's value for the same device, ignoring every supplied record, in
// name order: the driver attributes against the built-in probe of the
// device, and the profile values against the device's listed product. A
// device the table does not hold has nothing to differ from, and neither
// has a value the table holds as [Unknown].
func (f Facts) Compare() []Difference {
	builtin := map[string]Value{}
	if a, ok := table.Architectures[f.Device.Architecture]; ok && a.Probe != nil && f.sameDevice(a.Probe.Device, a.Probe.ComputeCapability) {
		for name, v := range a.Attributes {
			builtin[name] = v
		}
	}
	measured := map[string]Value{}
	for name, v := range f.Attributes {
		measured[name] = v
	}
	if major, minor, err := f.ComputeCapability(); err == nil {
		var listed []Profile
		for _, p := range datasheet {
			if p.Target == TargetName(major, minor) {
				listed = append(listed, withProbe(p))
			}
		}
		if named := namedProducts(f.Device.Name, listed); len(named) == 1 {
			was := named[0]
			now := was
			f.overlay(&now)
			for name, v := range was.values() {
				if _, ok := builtin[name]; !ok {
					builtin[name] = *v
				}
				if _, ok := measured[name]; !ok && *now.values()[name] != *v {
					measured[name] = *now.values()[name]
				}
			}
		}
	}
	var out []Difference
	for name, v := range measured {
		// An unknown built-in value is not a value to differ from.
		if b, ok := builtin[name]; ok && b.Known() && b.Value != v.Value {
			out = append(out, Difference{Name: name, Supplied: v, Builtin: b})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}
