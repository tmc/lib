package sass

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
	"text/tabwriter"

	"reflect"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// HierarchySchema is the version of the JSON form of [Hierarchy]. It
// changes whenever a field changes meaning.
const HierarchySchema = 1

// A Basis says where the value of a [Cell] came from.
type Basis string

// The bases, strongest first. A value computed from several inputs takes
// the weakest of their bases.
const (
	// Measured is a hardware counter read from a run of the kernel.
	Measured Basis = "measured"
	// Probed is a device attribute read from a live device of the
	// architecture, as cudadevicetable records it.
	Probed Basis = "probed"
	// Compiled is read from the kernel's CUBIN or its SASS.
	Compiled Basis = "compiled"
	// Planned comes from a plan or launch configuration the caller
	// supplied: a cudashared plan, Tensor Memory allocations, or the
	// launch's block size and dynamic shared bytes.
	Planned Basis = "planned"
	// Table is a datasheet value no device has confirmed.
	Table Basis = "table"
	// Unavailable means the value is not known. The cell's Value is zero
	// and is not a measurement; its Reason says why.
	Unavailable Basis = "unavailable"
)

var basisRank = map[Basis]int{Measured: 0, Probed: 1, Compiled: 2, Planned: 3, Table: 4, Unavailable: 5}

// weaker returns the weaker of a and b.
func weaker(a, b Basis) Basis {
	if basisRank[a] >= basisRank[b] {
		return a
	}
	return b
}

// A Cell is one value of a [HierarchyLevel] with its basis.
type Cell struct {
	Name   string  `json:"name,omitempty"`   // set on detail cells
	Value  float64 `json:"value"`            // zero when Basis is Unavailable
	Unit   string  `json:"unit,omitempty"`   // "registers", "bytes", "columns", "instructions", "percent", "GB/s"
	Basis  Basis   `json:"basis"`            // where Value came from
	Source string  `json:"source,omitempty"` // the counter, section, attribute or plan Value was read from
	Reason string  `json:"reason,omitempty"` // why the value is unavailable
}

func unavailable(reason string) Cell { return Cell{Basis: Unavailable, Reason: reason} }

func (c Cell) validate() error {
	if _, ok := basisRank[c.Basis]; !ok {
		return fmt.Errorf("unknown basis %q", c.Basis)
	}
	if c.Basis == Unavailable {
		if c.Value != 0 || c.Reason == "" {
			return fmt.Errorf("unavailable cell must have zero value and a reason")
		}
		return nil
	}
	if c.Source == "" {
		return fmt.Errorf("%s cell has no source", c.Basis)
	}
	if math.IsNaN(c.Value) || math.IsInf(c.Value, 0) || c.Value < 0 {
		return fmt.Errorf("%s cell has invalid value %v", c.Basis, c.Value)
	}
	return nil
}

// Known reports whether the cell holds a value.
func (c Cell) Known() bool { return c.Basis != Unavailable && c.Basis != "" }

// A HierarchyRegion is one named range of a level's declared storage: a
// shared memory region of a cudashared plan, or a Tensor Memory allocation.
type HierarchyRegion struct {
	Name       string `json:"name"`
	Offset     int64  `json:"offset"`
	Size       int64  `json:"size"`
	Unit       string `json:"unit"`
	FirstStage int    `json:"first_stage,omitempty"`
	LastStage  int    `json:"last_stage,omitempty"`
	Dynamic    bool   `json:"dynamic,omitempty"`
	Basis      Basis  `json:"basis"`
}

// A HierarchyLevel is one row of a [Hierarchy]: how much of a level an SM or
// device has, how much one CTA of the kernel declares, and how many bytes
// the kernel moved through it.
type HierarchyLevel struct {
	Level    string `json:"level"` // the cudalayout.StorageLevel name
	Capacity Cell   `json:"capacity"`
	Declared Cell   `json:"declared"`
	Moved    Cell   `json:"moved"`

	// Use is "used" or "unused" when the SASS says whether the kernel
	// touches the level, and empty when nothing says. It is set only for
	// Tensor Memory, which a kernel can use without declaring a size.
	Use string `json:"use,omitempty"`

	Details []Cell            `json:"details,omitempty"`
	Regions []HierarchyRegion `json:"regions,omitempty"`
}

// A Hierarchy records how one kernel uses each level of the memory
// hierarchy: registers, shared memory, Tensor Memory, L2 and device memory,
// in that order. Every value carries its [Basis]; none is defaulted.
type Hierarchy struct {
	Schema int              `json:"schema"`
	Kernel string           `json:"kernel"`
	Arch   string           `json:"arch"`
	Levels []HierarchyLevel `json:"levels"`
}

// hierarchyLevels is the order of the rows of a Hierarchy: the SM-local
// levels, then L2 and device memory.
var hierarchyLevels = []string{
	"Register",
	"Shared",
	"TensorMemory",
	"L2",
	"DRAM",
}

// Level returns the row for level, or nil if h has none.
func (h *Hierarchy) Level(level fmt.Stringer) *HierarchyLevel {
	if level == nil {
		return nil
	}
	want := level.String()
	for i := range h.Levels {
		if h.Levels[i].Level == want {
			return &h.Levels[i]
		}
	}
	return nil
}

// Validate reports whether h has every level once, in order, and whether
// every cell names its basis: a known value names its source and an
// unavailable one its reason.
func (h *Hierarchy) Validate() error {
	if h.Schema != HierarchySchema {
		return fmt.Errorf("hierarchy schema %d, want %d", h.Schema, HierarchySchema)
	}
	if len(h.Levels) != len(hierarchyLevels) {
		return fmt.Errorf("hierarchy has %d levels, want %d", len(h.Levels), len(hierarchyLevels))
	}
	for i, want := range hierarchyLevels {
		l := h.Levels[i]
		if l.Level != want {
			return fmt.Errorf("hierarchy level %d is %q, want %q", i, l.Level, want)
		}
		for _, c := range append([]Cell{l.Capacity, l.Declared, l.Moved}, l.Details...) {
			if err := c.validate(); err != nil {
				return fmt.Errorf("%s %s: %w", l.Level, c.Name, err)
			}
		}
	}
	return nil
}

// A Launch is the launch configuration of the kernel.
type Launch struct {
	Threads       int    // threads per block
	DynamicShared int    // dynamic shared memory bytes per block
	Source        string // where the configuration was read, such as "occupancy_config"
}

// A TMEMRegion is one Tensor Memory allocation a CTA holds, as
// cudatmem.Allocation reports it: TMEMRegion{"acc", a.Offset(), a.Columns()}.
type TMEMRegion struct {
	Name    string `json:"name"`
	Offset  uint32 `json:"offset"`
	Columns uint32 `json:"columns"`
}

// A MemoryCeiling is a device-memory bandwidth measured on the device the
// kernel ran on.
type MemoryCeiling struct {
	GBps   float64
	Source string
}

// HierarchyInput is what [BuildHierarchy] reads. Each field is optional
// except Arch and Name; a level whose input is absent reports its cells
// unavailable rather than assuming a value.
type HierarchyInput struct {
	Name string // kernel name
	Arch string // target architecture, such as "sm_121" or "sm_100a"

	// Kernel holds the resources read from the kernel's CUBIN by
	// InspectCubin. Nil means no CUBIN was read.
	Kernel *KernelResource

	Launch     *Launch
	SharedPlan any
	TMEM       []TMEMRegion

	// SASS is the kernel's disassembly. Its tcgen05 instructions say
	// whether the kernel uses Tensor Memory.
	SASS *Function

	// Counters are the hardware counters of one launch, keyed by their
	// Nsight Compute names. Nil means none were collected.
	Counters   map[string]float64
	DurationNs float64

	// MemoryCeiling, when set, is the bandwidth device-memory traffic is
	// compared to; otherwise the cudadevicetable value is.
	MemoryCeiling *MemoryCeiling
}

// BuildHierarchy joins the CUBIN, SASS, plans, counters and device tables
// of one kernel into a [Hierarchy].
func BuildHierarchy(in HierarchyInput) (*Hierarchy, error) {
	if strings.TrimSpace(in.Name) == "" {
		return nil, fmt.Errorf("hierarchy: kernel name is empty")
	}
	if in.Kernel != nil && in.Kernel.Name != in.Name {
		return nil, fmt.Errorf("hierarchy: CUBIN resources are for %q, not %q", in.Kernel.Name, in.Name)
	}
	if in.Launch != nil && (in.Launch.Threads <= 0 || in.Launch.DynamicShared < 0) {
		return nil, fmt.Errorf("hierarchy: invalid launch: %d threads, %d dynamic shared bytes", in.Launch.Threads, in.Launch.DynamicShared)
	}
	planOK, _, planDyn, _, _ := extractSharedPlan(in.SharedPlan)
	if planOK && in.Launch != nil && int64(in.Launch.DynamicShared) != planDyn {
		return nil, fmt.Errorf("hierarchy: launch has %d dynamic shared bytes, plan has %d", in.Launch.DynamicShared, planDyn)
	}
	d := deviceFacts(in.Arch)
	h := &Hierarchy{Schema: HierarchySchema, Kernel: in.Name, Arch: in.Arch}
	h.Levels = []HierarchyLevel{
		registerLevel(in, d),
		sharedLevel(in, d),
		tensorMemoryLevel(in, d),
		l2Level(in, d),
		dramLevel(in, d),
	}
	if err := h.Validate(); err != nil {
		return nil, fmt.Errorf("hierarchy: %w", err)
	}
	return h, nil
}

// A device holds the per-architecture tables a Hierarchy reads: the
// cudaoccupancy properties, the cudadevicetable record where a device was
// probed, and the cudadevicetable profile.
type device struct {
	arch       string
	err        error
	dev        DeviceProperties
	rec        devicetable.Architecture
	haveRec    bool
	profile    devicetable.Profile
	profileErr error
}

func deviceFacts(arch string) device {
	d := device{arch: arch}
	d.dev, d.err = LookupDevice(arch)
	if d.err != nil {
		return d
	}
	d.rec, d.haveRec = devicetable.Lookup(d.dev.Architecture)
	d.profile, d.profileErr = devicetable.LookupProfile(d.dev.Architecture + "a")
	if d.profileErr != nil {
		d.profile, d.profileErr = devicetable.LookupProfile(d.dev.Architecture)
	}
	return d
}

// attr returns the device record's attribute name as a cell, or ok false
// if the record lacks it.
func (d device) attr(name, unit string) (Cell, bool) {
	if !d.haveRec {
		return Cell{}, false
	}
	v, ok := d.rec.Attr(name)
	if !ok {
		return Cell{}, false
	}
	return valueCell(v, name, unit, d.rec.Probe), true
}

// profileCell returns a cudadevicetable profile value as a cell.
func (d device) profileCell(v devicetable.Value, name, unit string, scale float64) Cell {
	c := valueCell(v, name, unit, nil)
	c.Value = float64(v.Value) / scale
	if d.haveRec && d.rec.Probe != nil && c.Basis == Probed {
		c.Source += " on " + probeName(d.rec.Probe)
	}
	return c
}

func valueCell(v devicetable.Value, name, unit string, probe *devicetable.Probe) Cell {
	c := Cell{Value: float64(v.Value), Unit: unit}
	switch v.Source {
	case devicetable.Probed:
		c.Basis = Probed
		c.Source = name + " (" + v.Instrument + ")"
		if probe != nil {
			c.Source += " on " + probeName(probe)
		}
	case devicetable.Derived:
		c.Basis = Probed
		c.Source = name + " (derived from probed values: " + v.Note + ")"
	default:
		c.Basis = Table
		c.Source = name + " (" + string(v.Source) + ": " + v.Note + ")"
	}
	return c
}

func probeName(p *devicetable.Probe) string {
	return fmt.Sprintf("%s, %s, %s", p.Device, p.Host, p.ProbedAt)
}

func (d device) unknown() Cell {
	return unavailable(fmt.Sprintf("no device table entry for %q: %v", d.arch, d.err))
}

func registerLevel(in HierarchyInput, d device) HierarchyLevel {
	l := HierarchyLevel{Level: "Register"}
	gran := d.dev.RegAllocationUnit
	switch {
	case d.err != nil:
		l.Capacity = d.unknown()
	default:
		if c, ok := d.attr("maxRegistersPerMultiprocessor", "registers"); ok {
			l.Capacity = c
		} else {
			l.Capacity = Cell{Value: float64(d.dev.MaxRegistersPerSM), Unit: "registers", Basis: Table,
				Source: "cudaoccupancy " + d.dev.Architecture + " MaxRegistersPerSM (hand-entered)"}
		}
		if c, ok := d.attr("regAllocationUnit", "registers"); ok && c.Value > 0 {
			gran = int(c.Value)
		}
	}
	switch {
	case in.Kernel == nil:
		l.Declared = unavailable("no CUBIN supplied")
	case in.Kernel.Registers <= 0:
		l.Declared = unavailable("CUBIN records no register count (EIATTR_REGCOUNT)")
	case in.Launch == nil:
		l.Declared = unavailable("block size unknown: no launch configuration supplied")
	case d.err != nil:
		l.Declared = d.unknown()
	default:
		warps := (in.Launch.Threads + d.dev.WarpSize - 1) / d.dev.WarpSize
		perCTA := warps * roundUp(in.Kernel.Registers*d.dev.WarpSize, gran)
		l.Declared = Cell{Value: float64(perCTA), Unit: "registers", Basis: Compiled,
			Source: fmt.Sprintf("EIATTR_REGCOUNT %d per thread, %d warps, allocated in units of %d", in.Kernel.Registers, warps, gran)}
	}
	l.Moved = unavailable("no counter reports register-file traffic")
	if in.Kernel != nil {
		if in.Kernel.Registers > 0 {
			l.Details = append(l.Details, Cell{Name: "per_thread", Value: float64(in.Kernel.Registers), Unit: "registers", Basis: Compiled, Source: "EIATTR_REGCOUNT"})
		}
		l.Details = append(l.Details, Cell{Name: "stack_frame", Value: float64(in.Kernel.StackFrameBytes), Unit: "bytes", Basis: Compiled, Source: "EIATTR_FRAME_SIZE, per thread"})
	}
	return l
}

func sharedLevel(in HierarchyInput, d device) HierarchyLevel {
	l := HierarchyLevel{Level: "Shared"}
	switch {
	case d.err != nil:
		l.Capacity = d.unknown()
	case d.profileErr != nil:
		l.Capacity = unavailable(d.profileErr.Error())
	default:
		l.Capacity = d.profileCell(d.profile.SharedPerSM, "maxSharedMemoryPerMultiprocessor", "bytes", 1)
	}

	planOK, planStatic, planDyn, planSource, planRegions := extractSharedPlan(in.SharedPlan)
	var static, dynamic Cell
	switch {
	case in.Kernel != nil:
		static = Cell{Name: "static", Value: float64(in.Kernel.StaticSharedMem), Unit: "bytes", Basis: Compiled,
			Source: ".nv.shared section size, as the driver charges it"}
	case planOK:
		static = Cell{Name: "static", Value: float64(planStatic), Unit: "bytes", Basis: Planned,
			Source: "cudashared plan for " + planSource}
	default:
		static = unavailable("no CUBIN or shared plan supplied")
		static.Name = "static"
	}
	switch {
	case planOK:
		dynamic = Cell{Name: "dynamic", Value: float64(planDyn), Unit: "bytes", Basis: Planned,
			Source: "cudashared plan for " + planSource}
	case in.Launch != nil:
		dynamic = Cell{Name: "dynamic", Value: float64(in.Launch.DynamicShared), Unit: "bytes", Basis: Planned,
			Source: "launch configuration " + in.Launch.Source}
	default:
		dynamic = unavailable("no launch configuration or shared plan supplied")
		dynamic.Name = "dynamic"
	}
	l.Details = []Cell{static, dynamic}
	if static.Known() && dynamic.Known() {
		l.Declared = Cell{Value: static.Value + dynamic.Value, Unit: "bytes", Basis: weaker(static.Basis, dynamic.Basis),
			Source: "static + dynamic"}
	} else {
		l.Declared = unavailable("static or dynamic shared bytes unknown")
	}
	l.Moved = unavailable("no shared-memory traffic counter is read")
	l.Regions = append(l.Regions, planRegions...)
	return l
}

func tensorMemoryLevel(in HierarchyInput, d device) HierarchyLevel {
	const columnBytes = 128 * 4
	l := HierarchyLevel{Level: "TensorMemory"}
	switch {
	case d.err != nil:
		l.Capacity = d.unknown()
	case d.profileErr != nil:
		l.Capacity = unavailable(d.profileErr.Error())
	default:
		l.Capacity = d.profileCell(d.profile.TMEMPerSM, "tensorMemoryPerMultiprocessor", "columns", columnBytes)
	}

	// The instructions that read or write Tensor Memory. UTMALDG is a TMA
	// load to shared memory and is not one of them.
	instructions := 0
	if in.SASS != nil {
		s := SummarizeSM100Function(*in.SASS)
		for _, k := range []struct {
			name string
			n    int
		}{
			{"mma", s.UTMMA},
			{"copy_from_shared", s.UTMACP},
			{"store_from_registers", s.STTM},
			{"load_to_registers", s.LDTM},
			{"commit", s.UTMACMDFLUSH},
			{"alloc", s.UTCATOMSWS},
		} {
			l.Details = append(l.Details, Cell{Name: k.name, Value: float64(k.n), Unit: "instructions", Basis: Compiled,
				Source: "SASS " + in.SASS.Name + ", static count"})
			instructions += k.n
		}
		l.Use = "unused"
		if instructions > 0 {
			l.Use = "used"
		}
	}

	switch {
	case len(in.TMEM) > 0:
		var cols int64
		for _, r := range in.TMEM {
			cols += int64(r.Columns)
			l.Regions = append(l.Regions, HierarchyRegion{Name: r.Name, Offset: int64(r.Offset), Size: int64(r.Columns), Unit: "columns", Basis: Planned})
		}
		l.Declared = Cell{Value: float64(cols), Unit: "columns", Basis: Planned, Source: "tensor-memory allocations"}
	case in.Kernel != nil && in.Kernel.TMEMColumns > 0:
		l.Declared = Cell{Value: float64(in.Kernel.TMEMColumns), Unit: "columns", Basis: Compiled, Source: "tcgen05.alloc columns from the PTX"}
	case l.Use == "used":
		l.Declared = unavailable(fmt.Sprintf("used, size unavailable: the SASS has %d tensor-memory instructions and no allocation was supplied", instructions))
	case l.Use == "unused":
		l.Declared = Cell{Value: 0, Unit: "columns", Basis: Compiled, Source: "SASS " + in.SASS.Name + " has no tcgen05 instructions"}
	default:
		l.Declared = unavailable("no SASS or tensor-memory allocation supplied")
	}
	if l.Capacity.Known() && l.Capacity.Value == 0 {
		l.Moved = unavailable("the device has no tensor memory")
	} else {
		l.Moved = unavailable("no PM counter for tensor-memory traffic is read")
	}
	return l
}

// counter returns the named counter and whether it was collected.
func hierarchyCounter(counters map[string]float64, name string) (float64, bool) {
	v, ok := counters[name]
	return v, ok && !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0
}

func noCounters(in HierarchyInput, what string) Cell {
	if in.Counters == nil {
		return unavailable("no counters supplied")
	}
	return unavailable("the counters hold no " + what)
}

func l2Level(in HierarchyInput, d device) HierarchyLevel {
	l := HierarchyLevel{Level: "L2"}
	switch {
	case d.err != nil:
		l.Capacity = d.unknown()
	default:
		if c, ok := d.attr("l2CacheSize", "bytes"); ok {
			l.Capacity = c
		} else {
			l.Capacity = unavailable("cudadevicetable records no L2 size for " + d.dev.Architecture)
		}
	}
	l.Declared = unavailable("a kernel declares no L2 storage")
	if v, ok := hierarchyCounter(in.Counters, "lts__t_bytes.sum"); ok {
		l.Moved = Cell{Value: v, Unit: "bytes", Basis: Measured, Source: "lts__t_bytes.sum"}
	} else if v, ok := hierarchyCounter(in.Counters, "lts__t_sectors.sum"); ok {
		l.Moved = Cell{Value: v * 32, Unit: "bytes", Basis: Measured, Source: "lts__t_sectors.sum × 32 B"}
	} else {
		l.Moved = noCounters(in, "L2 traffic counter")
	}
	hit := Cell{Name: "hit_rate", Unit: "percent"}
	if v, ok := hierarchyCounter(in.Counters, "lts__t_sector_hit_rate.pct"); ok {
		hit.Value, hit.Basis, hit.Source = v, Measured, "lts__t_sector_hit_rate.pct"
	} else {
		hit = noCounters(in, "L2 hit rate counter")
		hit.Name = "hit_rate"
	}
	l.Details = []Cell{hit}
	return l
}

func dramLevel(in HierarchyInput, d device) HierarchyLevel {
	l := HierarchyLevel{Level: "DRAM"}
	if d.err != nil {
		l.Capacity = d.unknown()
	} else {
		l.Capacity = unavailable("cudadevicetable records no device-memory size")
	}
	l.Declared = unavailable("a kernel declares no device-memory storage")

	total, haveTotal := hierarchyCounter(in.Counters, "dram__bytes.sum")
	read, haveRead := hierarchyCounter(in.Counters, "dram__bytes_read.sum")
	write, haveWrite := hierarchyCounter(in.Counters, "dram__bytes_write.sum")
	// A unified-memory part such as GB10 reports no dram__ counters; its
	// device-memory traffic is the L2's misses.
	miss, haveMiss := hierarchyCounter(in.Counters, "lts__t_sectors_srcunit_tex_lookup_miss.sum")
	switch {
	case haveTotal:
		l.Moved = Cell{Value: total, Unit: "bytes", Basis: Measured, Source: "dram__bytes.sum"}
	case haveRead && haveWrite:
		l.Moved = Cell{Value: read + write, Unit: "bytes", Basis: Measured, Source: "dram__bytes_read.sum + dram__bytes_write.sum"}
	case haveMiss:
		l.Moved = Cell{Value: miss * 32, Unit: "bytes", Basis: Measured, Source: "lts__t_sectors_srcunit_tex_lookup_miss.sum × 32 B (L2 misses; no dram__ counter)"}
	default:
		l.Moved = noCounters(in, "device-memory traffic counter")
	}

	var ceiling Cell
	switch {
	case in.MemoryCeiling != nil && in.MemoryCeiling.GBps > 0:
		ceiling = Cell{Value: in.MemoryCeiling.GBps, Unit: "GB/s", Basis: Measured, Source: in.MemoryCeiling.Source}
	case d.err != nil:
		ceiling = d.unknown()
	case d.profileErr != nil:
		ceiling = unavailable(d.profileErr.Error())
	default:
		ceiling = d.profileCell(d.profile.MemoryGBps, "memoryBandwidthGBps", "GB/s", 1)
	}
	ceiling.Name = "ceiling"
	duration := in.DurationNs
	durationSource := "duration supplied"
	if duration <= 0 {
		if v, ok := hierarchyCounter(in.Counters, "gpu__time_duration.sum"); ok && v > 0 {
			duration, durationSource = v, "gpu__time_duration.sum"
		}
	}
	pct := Cell{Name: "ceiling_pct", Unit: "percent"}
	switch {
	case !l.Moved.Known():
		pct = unavailable("device-memory bytes unknown")
	case duration <= 0:
		pct = unavailable("kernel duration unknown")
	case !ceiling.Known() || ceiling.Value <= 0:
		pct = unavailable("bandwidth ceiling unknown")
	default:
		pct.Value = l.Moved.Value / duration / ceiling.Value * 100
		pct.Basis = weaker(l.Moved.Basis, ceiling.Basis)
		pct.Source = fmt.Sprintf("%s / %s / %s ceiling", l.Moved.Source, durationSource, ceiling.Basis)
	}
	pct.Name = "ceiling_pct"
	l.Details = []Cell{ceiling, pct}
	return l
}

// MarshalJSON is ordinary JSON marshaling; it exists so that a Hierarchy
// that fails Validate cannot be written.
func (h *Hierarchy) MarshalJSON() ([]byte, error) {
	if err := h.Validate(); err != nil {
		return nil, err
	}
	type plain Hierarchy
	return json.Marshal((*plain)(h))
}

// UnmarshalJSON decodes h and validates it.
func (h *Hierarchy) UnmarshalJSON(data []byte) error {
	type plain Hierarchy
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	*h = Hierarchy(p)
	return h.Validate()
}

// WriteText writes h as a fixed-width table, one row per level. An
// unavailable cell is printed as "unavailable" with a numbered note giving
// its reason, and every other cell names its basis.
func (h *Hierarchy) WriteText(w io.Writer) error {
	var buf bytes.Buffer
	fmt.Fprintf(&buf, "kernel %s on %s\n", h.Kernel, h.Arch)
	tw := tabwriter.NewWriter(&buf, 0, 4, 2, ' ', 0)
	var notes []string
	cell := func(level string, c Cell) string {
		if !c.Known() {
			notes = append(notes, fmt.Sprintf("[%d] %s %s: %s", len(notes)+1, level, c.Name, c.Reason))
			return fmt.Sprintf("unavailable [%d]", len(notes))
		}
		return fmt.Sprintf("%s %s (%s)", formatValue(c.Value), c.Unit, c.Basis)
	}
	fmt.Fprintf(tw, "LEVEL\tCAPACITY\tDECLARED\tMOVED\n")
	for _, l := range h.Levels {
		capacity := l.Capacity
		capacity.Name = "capacity"
		declared := l.Declared
		declared.Name = "declared"
		moved := l.Moved
		moved.Name = "moved"
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\n", l.Level, cell(l.Level, capacity), cell(l.Level, declared), cell(l.Level, moved))
		if l.Use != "" {
			fmt.Fprintf(tw, "  use\t%s\n", l.Use)
		}
		for _, c := range l.Details {
			fmt.Fprintf(tw, "  %s\t%s\n", c.Name, cell(l.Level, c))
		}
		for _, r := range l.Regions {
			stages := ""
			if r.FirstStage != 0 || r.LastStage != 0 {
				stages = fmt.Sprintf(" stages %d-%d", r.FirstStage, r.LastStage)
			}
			fmt.Fprintf(tw, "  region %s\t%s %s at %d%s (%s)\n", r.Name, formatValue(float64(r.Size)), r.Unit, r.Offset, stages, r.Basis)
		}
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	for _, n := range notes {
		fmt.Fprintln(&buf, n)
	}
	_, err := w.Write(buf.Bytes())
	return err
}

func formatValue(v float64) string {
	if v == math.Trunc(v) && math.Abs(v) < 1e15 {
		return strconv.FormatInt(int64(v), 10)
	}
	return strconv.FormatFloat(v, 'f', 2, 64)
}

func extractSharedPlan(plan any) (ok bool, staticBytes, dynamicBytes int64, limitsSource string, regions []HierarchyRegion) {
	if plan == nil {
		return false, 0, 0, "", nil
	}
	rv := reflect.ValueOf(plan)
	if !rv.IsValid() || (rv.Kind() == reflect.Pointer && rv.IsNil()) {
		return false, 0, 0, "", nil
	}
	mStatic := rv.MethodByName("StaticBytes")
	mDynamic := rv.MethodByName("DynamicBytes")
	mLimits := rv.MethodByName("Limits")
	mRegions := rv.MethodByName("Regions")
	if !mStatic.IsValid() || !mDynamic.IsValid() || !mLimits.IsValid() || !mRegions.IsValid() {
		return false, 0, 0, "", nil
	}
	staticBytes = mStatic.Call(nil)[0].Int()
	dynamicBytes = mDynamic.Call(nil)[0].Int()
	lim := mLimits.Call(nil)[0]
	if sf := lim.FieldByName("Source"); sf.IsValid() {
		limitsSource = sf.String()
	}
	regs := mRegions.Call(nil)[0]
	for i := 0; i < regs.Len(); i++ {
		r := regs.Index(i)
		regions = append(regions, HierarchyRegion{
			Name:       r.FieldByName("Name").String(),
			Offset:     r.FieldByName("Offset").Int(),
			Size:       r.FieldByName("Size").Int(),
			Unit:       "bytes",
			FirstStage: int(r.FieldByName("FirstStage").Int()),
			LastStage:  int(r.FieldByName("LastStage").Int()),
			Dynamic:    r.FieldByName("Dynamic").Bool(),
			Basis:      Planned,
		})
	}
	return true, staticBytes, dynamicBytes, limitsSource, regions
}
