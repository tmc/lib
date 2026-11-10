package memplan

import (
	"fmt"
	"math"
	"math/bits"
	"strings"
)

// A Source says where a component's bytes come from.
type Source int

const (
	// Exact bytes follow from the formulas of the allocation sites.
	Exact Source = iota
	// Derived bytes are an estimate that no measurement has checked.
	Derived
	// Measured bytes are a calibrated constant; the component's note names
	// the device, driver and date of the measurement.
	Measured
)

func (s Source) String() string {
	switch s {
	case Exact:
		return "exact"
	case Derived:
		return "derived"
	case Measured:
		return "measured"
	}
	return fmt.Sprintf("Source(%d)", int(s))
}

// An Alloc is Count device allocations of Bytes each.
type Alloc struct {
	Name  string
	Bytes uint64
	Count int
}

// A Component is one part of a serving start, such as the weights or the
// KV cache, and the allocations it makes.
type Component struct {
	Name   string
	Source Source
	// Note says where the formulas come from, or how and when a measured
	// constant was measured.
	Note   string
	Allocs []Alloc
}

// Bytes returns the component's bytes with each allocation rounded up to a
// multiple of granularity. A granularity of zero or one rounds nothing.
// A sum that overflows saturates at math.MaxUint64.
func (c Component) Bytes(granularity uint64) uint64 {
	var n uint64
	for _, a := range c.Allocs {
		n = addSat(n, mulSat(roundUp(a.Bytes, granularity), uint64(max(a.Count, 0))))
	}
	return n
}

// A Device describes the device a plan must fit.
type Device struct {
	Name string
	// TotalBytes is the device memory the driver reports.
	TotalBytes uint64
	// MarginBytes is held back from the plan.
	MarginBytes uint64
	// Granularity is the multiple each allocation is rounded up to.
	Granularity uint64
	// Context is the CUDA context's own memory and the modules it loads,
	// which no allocation site in the plan makes. It is per device and
	// driver, so it should be Measured; an error reports a context with
	// no allocations as not stated.
	Context Component
}

// Capacity returns the bytes a plan may use: the total less the margin.
func (d Device) Capacity() uint64 {
	if d.MarginBytes >= d.TotalBytes {
		return 0
	}
	return d.TotalBytes - d.MarginBytes
}

// A Plan is the device memory of a serving start, by component.
type Plan struct {
	Device     Device
	Components []Component
}

// New returns a plan of components on d.
func New(d Device, components ...Component) *Plan {
	return &Plan{Device: d, Components: components}
}

// Bound returns the plan's peak device memory: the context and every
// component, each allocation rounded up to the device granularity.
// A bound that overflows saturates at math.MaxUint64.
func (p *Plan) Bound() uint64 {
	n := p.Device.Context.Bytes(p.Device.Granularity)
	for _, c := range p.Components {
		n = addSat(n, c.Bytes(p.Device.Granularity))
	}
	return n
}

// Check returns an *OverflowError if the plan's bound exceeds the device's
// capacity.
func (p *Plan) Check() error {
	if b, c := p.Bound(), p.Device.Capacity(); b > c {
		return &OverflowError{Plan: p, Bound: b, Capacity: c}
	}
	return nil
}

// An Allocator makes one device allocation.
type Allocator interface {
	Alloc(name string, bytes uint64) error
}

// Allocate checks the plan and, if it fits, makes every allocation of
// every component through a, in order. A plan that does not fit makes no
// call to a.
func (p *Plan) Allocate(a Allocator) error {
	if err := p.Check(); err != nil {
		return err
	}
	for _, c := range p.Components {
		for _, al := range c.Allocs {
			for range al.Count {
				if err := a.Alloc(al.Name, al.Bytes); err != nil {
					return fmt.Errorf("memplan: %s: allocate %s: %w", c.Name, al.Name, err)
				}
			}
		}
	}
	return nil
}

// An OverflowError reports a plan whose bound exceeds its device's
// capacity. Its message lists every component.
type OverflowError struct {
	Plan     *Plan
	Bound    uint64
	Capacity uint64
}

func (e *OverflowError) Error() string {
	d := e.Plan.Device
	var b strings.Builder
	fmt.Fprintf(&b, "memplan: plan needs %s but %s has %s (%s total less %s margin)",
		formatBytes(e.Bound), d.Name, formatBytes(e.Capacity), formatBytes(d.TotalBytes), formatBytes(d.MarginBytes))
	if len(d.Context.Allocs) == 0 {
		b.WriteString("; context not stated")
	} else {
		fmt.Fprintf(&b, "; context %s (%s)", formatBytes(d.Context.Bytes(d.Granularity)), d.Context.Source)
	}
	for _, c := range e.Plan.Components {
		fmt.Fprintf(&b, "; %s %s (%s)", c.Name, formatBytes(c.Bytes(d.Granularity)), c.Source)
	}
	return b.String()
}

// formatBytes formats n in MiB, or GiB from 1 GiB up.
func formatBytes(n uint64) string {
	if n == math.MaxUint64 {
		return "overflow"
	}
	if n >= 1<<30 {
		return fmt.Sprintf("%.2f GiB", float64(n)/(1<<30))
	}
	return fmt.Sprintf("%.1f MiB", float64(n)/(1<<20))
}

func roundUp(n, g uint64) uint64 {
	if g <= 1 || n%g == 0 {
		return n
	}
	return addSat(n-n%g, g)
}

func addSat(a, b uint64) uint64 {
	s, carry := bits.Add64(a, b, 0)
	if carry != 0 {
		return math.MaxUint64
	}
	return s
}

func mulSat(a, b uint64) uint64 {
	hi, lo := bits.Mul64(a, b)
	if hi != 0 {
		return math.MaxUint64
	}
	return lo
}
