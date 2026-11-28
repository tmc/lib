package devicetable

import (
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/driver"
)

// Attribute names under which [Facts] records a device's locality domains.
const (
	AttrLocalityDomainCount = "localityDomainCount"
	AttrLocalityDomainSMs   = "localityDomainMultiprocessorCount"
)

// LocalityDomains describes how a device divides its SMs and memory into
// CUDA locality domains, as the driver reports them through
// [driver.DevAttrLocalityDomainCount] and
// [driver.DevAttrLocalityDomainMultiprocessorCount].
//
// A driver that does not know the attributes reports neither, and
// Reported is false: the device may or may not be divided, and nothing
// here can say which. A driver that knows them reports a count of 1 (or
// 0) for an undivided device. B200-, GB200- and GB300-class parts are the
// devices expected to report more than one.
type LocalityDomains struct {
	// Reported is whether the driver reported a domain count.
	Reported bool
	// Count is the number of domains, as read. It is 0 when not Reported.
	Count int
	// SMsPerDomain is the number of SMs in each domain, not counting
	// supplemental SMs, or 0 when the driver does not report it.
	SMsPerDomain int
}

// Divided reports whether the driver reported more than one domain.
func (l LocalityDomains) Divided() bool { return l.Count > 1 }

func (l LocalityDomains) String() string {
	switch {
	case !l.Reported:
		return "locality domains unreported"
	case l.Count <= 1:
		return "1 locality domain"
	case l.SMsPerDomain == 0:
		return fmt.Sprintf("%d locality domains", l.Count)
	}
	return fmt.Sprintf("%d locality domains of %d SMs", l.Count, l.SMsPerDomain)
}

// An AttributeReader reads a device attribute. [driver.Device] is one.
type AttributeReader interface {
	Attribute(driver.DeviceAttribute) (int32, error)
}

// ReadLocalityDomains reads dev's locality domains. An attribute the
// driver refuses as an invalid value, as a driver older than the
// attribute does, is unreported; any other error is returned.
func ReadLocalityDomains(dev AttributeReader) (LocalityDomains, error) {
	read := func(a driver.DeviceAttribute) (int, bool, error) {
		v, err := dev.Attribute(a)
		if errors.Is(err, driver.ErrInvalidValue) {
			return 0, false, nil
		}
		if err != nil {
			return 0, false, fmt.Errorf("cudadevicetable: read %v: %w", a, err)
		}
		if v < 0 {
			return 0, false, fmt.Errorf("cudadevicetable: %v is %d", a, v)
		}
		return int(v), true, nil
	}
	var l LocalityDomains
	n, ok, err := read(driver.DevAttrLocalityDomainCount)
	if err != nil || !ok {
		return l, err
	}
	l.Reported, l.Count = true, n
	if l.SMsPerDomain, _, err = read(driver.DevAttrLocalityDomainMultiprocessorCount); err != nil {
		return LocalityDomains{}, err
	}
	return l, nil
}

// LocalityDomains returns the locality domains f records, under
// [AttrLocalityDomainCount] and [AttrLocalityDomainSMs]. A record taken
// with a driver that did not report them has neither attribute, and the
// result is unreported.
func (f Facts) LocalityDomains() LocalityDomains {
	n, ok := f.Attributes[AttrLocalityDomainCount]
	if !ok {
		return LocalityDomains{}
	}
	return LocalityDomains{
		Reported:     true,
		Count:        int(n.Value),
		SMsPerDomain: int(f.Attributes[AttrLocalityDomainSMs].Value),
	}
}

// LocalityLatency records dependent access latency in nanoseconds.
// A zero field means the corresponding access was not measured.
type LocalityLatency struct {
	NearReadNs  float64 `json:"near_read_ns,omitempty"`
	FarReadNs   float64 `json:"far_read_ns,omitempty"`
	NearWriteNs float64 `json:"near_write_ns,omitempty"`
	FarWriteNs  float64 `json:"far_write_ns,omitempty"`
}

// LocalityProfile holds measurements for a single allocation domain.
// Empty and zero measurement fields are unmeasured. Domain is an ordinal;
// zero is the first domain.
type LocalityProfile struct {
	Domain       int             `json:"domain"`
	SMs          int             `json:"sms,omitempty"`
	SMIDs        []uint32        `json:"sm_ids,omitempty"`
	L2Bytes      uint64          `json:"l2_bytes,omitempty"`
	HBMReadGBps  float64         `json:"hbm_read_gbps,omitempty"`
	HBMWriteGBps float64         `json:"hbm_write_gbps,omitempty"`
	L2           LocalityLatency `json:"l2"`
	HBM          LocalityLatency `json:"hbm"`
}

// LocalityProfileSet contains the domain measurements taken in one probe run.
type LocalityProfileSet struct {
	Conditions Conditions        `json:"conditions"`
	Domains    []LocalityProfile `json:"domains"`
}

// LocalityHBMBandwidth returns a measured bandwidth in GB/s. A nil domain
// sums the separate domain rates for an evenly serviced streaming workload.
// Zero means the requested rate is unmeasured.
func LocalityHBMBandwidth(domains []LocalityProfile, domain *int, writeFraction float64) float64 {
	if len(domains) < 2 || writeFraction < 0 || writeFraction > 1 || math.IsNaN(writeFraction) {
		return 0
	}
	var total float64
	for _, d := range domains {
		if domain != nil && d.Domain != *domain {
			continue
		}
		var time float64
		if writeFraction < 1 {
			if !measuredRate(d.HBMReadGBps) {
				return 0
			}
			time += (1 - writeFraction) / d.HBMReadGBps
		}
		if writeFraction > 0 {
			if !measuredRate(d.HBMWriteGBps) {
				return 0
			}
			time += writeFraction / d.HBMWriteGBps
		}
		if domain != nil {
			return 1 / time
		}
		total += 1 / time
	}
	return total
}

func measuredRate(v float64) bool { return v > 0 && !math.IsInf(v, 0) }
