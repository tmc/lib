package main

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"sync"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/isa/lineinfo"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

// pcSampleType is the dimension the agent's program-counter samples are
// counted in. It is the name the in-process sampler uses for the same
// quantity, so one capture reads the same way whichever collector produced
// it.
const pcSampleType = "pc_samples"

// pcOffsetLabel is the numeric label carrying the offset of a sample's
// instruction from the start of its function, as CUPTI reported it.
const pcOffsetLabel = "pc_offset"

// Tile IR debug files may be named only by a digest. Retain the embedded
// source line alongside the frame so it is readable without a source tree.
const tileSourceLabel = "tileir_source"

// projectPCSamples adds the agent's program-counter samples to the capture's
// profile as a sample type of their own, with the stack shape the profiler
// writes: a leaf frame named <kernel>.SASS whose line is the instruction's
// 1-based position in the kernel's disassembly, any PTX and Tile IR
// coordinates recorded for that PC, then the kernel's own frame
// carrying the program file and line that instruction came from. There are no
// host frames above it, because the agent samples the device from a drain
// thread and has no host stack to attribute the sample to.
//
// A sample CUPTI reported against a function the capture cannot disassemble
// is still projected, with no ordinal and no source line. Such a sample reads
// as unresolved rather than disappearing: the device did the work either way,
// and a total that silently omits it is wrong in the direction that matters.
// Every sample also carries the offset CUPTI reported, as the numeric label
// pc_offset, so its instruction can be found without the ordinal.
//
// Each module whose samples were resolved gains an instruction table, which
// a reader with no disassembler uses in place of the image.
func projectPCSamples(c *cudaprof.Capture, samples []capturePCSample, attachments map[string][]byte) error {
	if len(samples) == 0 || c == nil || c.Profile == nil {
		return nil
	}
	counts := make([]deviceCount, 0, len(samples))
	reasonNames := make(map[string]struct{})
	for _, s := range samples {
		counts = append(counts, deviceCount{ModuleID: s.ModuleID, Function: s.Function, Offset: s.Offset, Value: int64(s.Samples)})
		for name := range s.Reasons {
			reasonNames[name] = struct{}{}
		}
	}
	code := buildModuleCodes(c.Modules, counts, attachments)
	projectCountsWithCode(c, pcSampleType, "samples", counts, code)
	if err := attachInstructionTables(c, code); err != nil {
		return err
	}
	if len(reasonNames) == 0 {
		return nil
	}
	var inv cuptix.ReasonInventory
	for name := range reasonNames {
		inv.Reasons = append(inv.Reasons, cuptix.StallReason{Index: uint32(len(inv.Reasons) + 1), Name: name})
	}
	routing := inv.Routing()
	byType := make(map[string][]deviceCount)
	for _, s := range samples {
		if len(s.Reasons) == 0 {
			continue
		}
		perPC := make(map[string]int64)
		for name, count := range s.Reasons {
			if count == 0 {
				continue
			}
			target := routing[name]
			switch target {
			case "", "companion":
				continue
			case "unmapped":
				target = "stall_other"
			}
			perPC[target] += int64(count)
		}
		for dim, val := range perPC {
			if val > 0 {
				byType[dim] = append(byType[dim], deviceCount{
					ModuleID: s.ModuleID,
					Function: s.Function,
					Offset:   s.Offset,
					Value:    val,
				})
			}
		}
	}
	dimensions := append([]string{"inst_executed"}, cuptix.StallSampleTypes()...)
	for _, dim := range dimensions {
		if dimCounts := byType[dim]; len(dimCounts) > 0 {
			projectCountsWithCode(c, dim, "samples", dimCounts, code)
		}
	}
	return nil
}

// attachInstructionTables adds to c, for each module with a digest whose
// samples resolved against its disassembly, the table of the functions
// those samples landed in.
func attachInstructionTables(c *cudaprof.Capture, code map[uint32]*moduleCode) error {
	for i := range c.Modules {
		m := &c.Modules[i]
		mc := code[m.DriverID]
		if m.DriverID == 0 || m.ImageSHA256 == "" || mc == nil || mc.dis == nil || len(mc.sampled) == 0 {
			continue
		}
		table := cudaprof.NewInstructionTable(m.ImageSHA256, mc.dis, func(name string) bool { return mc.sampled[name] })
		data, err := json.Marshal(table)
		if err != nil {
			return fmt.Errorf("module %s instruction table: %w", m.ID, err)
		}
		name := m.ID + ".instructions.json"
		if c.Files == nil {
			c.Files = make(map[string][]byte)
		}
		c.Files[name] = data
		m.Code.Instructions = name
	}
	return nil
}

// A deviceCount is a quantity one instruction of one module accounted for:
// samples the hardware took there, or instructions it executed there. Both
// are measured per program counter and read the same way once projected, so
// they are projected by the same code.
type deviceCount struct {
	ModuleID uint32
	Function string
	Offset   uint64
	Value    int64
}

func buildModuleCodes(modules []cudaprof.Module, samples []deviceCount, attachments map[string][]byte) map[uint32]*moduleCode {
	needed := make(map[uint32]bool, len(modules))
	for _, s := range samples {
		if s.ModuleID != 0 && s.Value != 0 {
			needed[s.ModuleID] = true
		}
	}
	// A driver ID can recur in different processes or module generations.
	// A sample carrying only that ID cannot choose between them.
	ids := moduleIDCounts(modules)
	code := make(map[uint32]*moduleCode, len(modules))
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, m := range modules {
		if m.DriverID == 0 || ids[m.DriverID] != 1 {
			continue
		}
		if !needed[m.DriverID] {
			mu.Lock()
			code[m.DriverID] = &moduleCode{name: m.ID}
			mu.Unlock()
			continue
		}
		m := m
		cubin := attachments[m.Code.CUBIN]
		wg.Add(1)
		go func() {
			defer wg.Done()
			mc := newModuleCode(m, cubin)
			mu.Lock()
			code[m.DriverID] = mc
			mu.Unlock()
		}()
	}
	wg.Wait()
	return code
}

// projectCounts adds per-instruction counts to the capture's profile as a
// sample type of their own, in the stack shape described above.
func projectCounts(c *cudaprof.Capture, dimension, unit string, samples []deviceCount, attachments map[string][]byte) {
	if len(samples) == 0 || c.Profile == nil {
		return
	}
	code := buildModuleCodes(c.Modules, samples, attachments)
	projectCountsWithCode(c, dimension, unit, samples, code)
}

func projectCountsWithCode(c *cudaprof.Capture, dimension, unit string, samples []deviceCount, code map[uint32]*moduleCode) {
	if len(samples) == 0 || c.Profile == nil {
		return
	}
	// Every existing sample gains a zero in the new dimension: a kernel's
	// wall time is not a PC sample count.
	c.Profile.SampleType = append(c.Profile.SampleType, &profile.ValueType{Type: dimension, Unit: unit})
	width := len(c.Profile.SampleType)
	for _, s := range c.Profile.Sample {
		for len(s.Value) < width {
			s.Value = append(s.Value, 0)
		}
	}
	b := &pcBuilder{p: c.Profile, width: width, functions: map[string]*profile.Function{}, locations: map[string]*profile.Location{}}
	for _, f := range c.Profile.Function {
		b.nextFunction = max(b.nextFunction, f.ID)
	}
	for _, l := range c.Profile.Location {
		b.nextLocation = max(b.nextLocation, l.ID)
	}
	sort.Slice(samples, func(i, j int) bool {
		if samples[i].ModuleID != samples[j].ModuleID {
			return samples[i].ModuleID < samples[j].ModuleID
		}
		if samples[i].Function != samples[j].Function {
			return samples[i].Function < samples[j].Function
		}
		return samples[i].Offset < samples[j].Offset
	})
	for _, s := range samples {
		if s.Value == 0 {
			continue
		}
		b.add(s, code[s.ModuleID])
	}
}

type pcResolveKey struct {
	function string
	offset   uint64
}

type pcResolved struct {
	name    string
	ordinal int
	file    string
	line    int
}

// moduleCode is one module's disassembly, or the absence of one. A module
// whose image the capture did not keep, and a module nvdisasm could not be
// run on, are the same thing here: the offsets cannot be named, and the
// samples are projected without them. sampled names the functions a sample
// resolved in, which are the ones its instruction table keeps.
type moduleCode struct {
	name      string
	dis       *sass.Disassembly
	cache     map[pcResolveKey]pcResolved
	sampled   map[string]bool
	functions map[string]*sass.Function
	resolver  cuptix.CodeResolver
}

// disassembleModule disassembles one module image with nvdisasm. Tests on
// hosts without nvdisasm replace it with the disassembly a GPU host would
// produce.
var disassembleModule = func(cubin []byte) (*sass.Disassembly, error) {
	out, err := sass.Disassembler{}.Disassemble(context.Background(), cubin, sass.Options{PrintCode: true, SourceLines: true, PTXLines: true})
	if err != nil {
		return nil, err
	}
	return sass.ParseString(string(out.Stdout))
}

func newModuleCode(m cudaprof.Module, cubin []byte) *moduleCode {
	c := &moduleCode{name: m.ID, cache: make(map[pcResolveKey]pcResolved)}
	if len(cubin) == 0 {
		return c
	}
	dis, err := disassembleModule(cubin)
	if err != nil {
		return c
	}
	c.dis = dis
	// Malformed or missing optional line tables must not hide directly
	// observed SASS instructions and their own source annotations.
	a := lineinfo.Attribute(lineinfo.Unit{Name: m.ID}, "", dis)
	if resolver, err := lineinfo.NewResolver(a, cubin); err == nil {
		c.resolver = resolver
	}
	return c
}

// resolve names the sampled PC in the module's disassembly: the function as
// the disassembly spells it, the instruction's 1-based ordinal, and the
// program site it was compiled from. CUPTI reports the mangled name, which is
// what nvdisasm prints, so the match is normally exact.
func (c *moduleCode) resolve(function string, offset uint64) (name string, ordinal int, file string, line int) {
	if c == nil || c.dis == nil {
		return function, 0, "", 0
	}
	if c.cache == nil {
		c.cache = make(map[pcResolveKey]pcResolved)
	}
	key := pcResolveKey{function: function, offset: offset}
	if hit, ok := c.cache[key]; ok {
		return hit.name, hit.ordinal, hit.file, hit.line
	}
	// Unlike a CLI filter, a measured symbol must match exactly. Repeated
	// names or offsets cannot identify which source location was sampled.
	if c.functions == nil {
		c.functions = make(map[string]*sass.Function)
		for _, fn := range c.dis.Functions {
			if _, exists := c.functions[fn.Name]; exists {
				c.functions[fn.Name] = nil
			} else if fn.Name != "" {
				c.functions[fn.Name] = fn
			}
		}
	}
	res := pcResolved{name: function}
	if fn := c.functions[function]; fn != nil {
		for i, in := range fn.Instructions {
			if in.Address != offset {
				continue
			}
			if res.ordinal != 0 {
				res = pcResolved{name: function}
				break
			}
			res.ordinal = i + 1
			if in.SourceFile != "" && in.SourceLine > 0 {
				res.file, res.line = in.SourceFile, in.SourceLine
			}
		}
	}
	if res.ordinal != 0 {
		if c.sampled == nil {
			c.sampled = make(map[string]bool)
		}
		c.sampled[function] = true
	}
	c.cache[key] = res
	return res.name, res.ordinal, res.file, res.line
}

// pcBuilder appends samples to a profile, reusing a function and a location
// per distinct frame so a profile with many samples of one instruction stays
// the size of its distinct instructions.
type pcBuilder struct {
	p            *profile.Profile
	width        int
	functions    map[string]*profile.Function
	locations    map[string]*profile.Location
	nextFunction uint64
	nextLocation uint64
}

func (b *pcBuilder) add(s deviceCount, code *moduleCode) {
	name, ordinal, file, line := code.resolve(s.Function, s.Offset)
	unit := "module"
	if code != nil && code.name != "" {
		unit = code.name
	}
	locs := []*profile.Location{b.location(name+".SASS", unit+".sass", int64(ordinal))}
	var tileSource string
	if ordinal > 0 && code.resolver != nil {
		loc := code.resolver.ResolvePC(cuptix.ModuleID{}, name, s.Offset)
		if loc.Resolved && loc.SASSLine == int64(ordinal) {
			if loc.PTXLine > 0 && loc.PTXFile != "" {
				locs = append(locs, b.location(name+".PTX", loc.PTXFile, loc.PTXLine))
			}
			if loc.TileLine > 0 && loc.TileFile != "" {
				locs = append(locs, b.location(name+".TileIR", loc.TileFile, loc.TileLine))
				tileSource = loc.TileSource
			}
		}
	}
	locs = append(locs, b.location(name, file, int64(line)))
	sample := &profile.Sample{Location: locs, Value: make([]int64, b.width)}
	sample.Value[b.width-1] = s.Value
	sample.NumLabel = map[string][]int64{pcOffsetLabel: {int64(s.Offset)}}
	sample.NumUnit = map[string][]string{pcOffsetLabel: {"bytes"}}
	if s.ModuleID != 0 {
		sample.Label = map[string][]string{"module_id": {strconv.FormatUint(uint64(s.ModuleID), 10)}}
	}
	if tileSource != "" {
		if sample.Label == nil {
			sample.Label = make(map[string][]string)
		}
		sample.Label[tileSourceLabel] = []string{tileSource}
	}
	b.p.Sample = append(b.p.Sample, sample)
}

func (b *pcBuilder) location(name, file string, line int64) *profile.Location {
	key := name + "\x00" + file + "\x00" + strconv.FormatInt(line, 10)
	if loc, ok := b.locations[key]; ok {
		return loc
	}
	fn, ok := b.functions[name+"\x00"+file]
	if !ok {
		b.nextFunction++
		fn = &profile.Function{ID: b.nextFunction, Name: name, SystemName: name, Filename: file}
		b.functions[name+"\x00"+file] = fn
		b.p.Function = append(b.p.Function, fn)
	}
	b.nextLocation++
	loc := &profile.Location{ID: b.nextLocation, Line: []profile.Line{{Function: fn, Line: line}}}
	b.p.Location = append(b.p.Location, loc)
	b.locations[key] = loc
	return loc
}
