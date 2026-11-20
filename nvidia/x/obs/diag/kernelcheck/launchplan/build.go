package launchplan

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
)

// A Sidecar names the tensors the producer's harness passed in and read
// out, by their device addresses in the captured run.
type Sidecar struct {
	Tensors []Tensor `json:"tensors"`
}

// A Tensor is one named input or output of the captured run. File, if set,
// holds its bytes as the run wrote or read them, relative to the sidecar.
type Tensor struct {
	Name  string `json:"name"`
	Ptr   uint64 `json:"ptr"`
	Bytes int64  `json:"bytes"`
	Role  string `json:"role"`
	Dtype string `json:"dtype,omitempty"`
	File  string `json:"file,omitempty"`
}

// ReadSidecar reads a sidecar JSON file.
func ReadSidecar(path string) (*Sidecar, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var s Sidecar
	if err := json.Unmarshal(b, &s); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &s, nil
}

// A Built plan carries, beside the plan, what [Compare] needs from the
// capture: the captured base address of each buffer.
type Built struct {
	Plan    *Plan
	Bases   map[string]uint64
	Modules []string // digests the plan launches, in first-use order
	Notes   []string
}

// Launch attribute ids (CUlaunchAttributeID) the builder interprets.
const (
	attrCooperative = 2
	attrCluster     = 4
	attrPriority    = 8
)

type alloc struct {
	seq   int64
	base  uint64
	bytes uint64
	kind  string
}

// Build makes the plan for the one profiler range in a capture. Each buffer
// is one allocation the range's steps touch. A sidecar tensor whose address
// is an allocation's base names that buffer and gives its role; every other
// buffer is workspace. Build fails on anything it cannot represent; a plan
// it can represent but cannot show to be replayable is returned with
// Replayable false and its reasons.
func Build(c *Capture, sc *Sidecar, id string) (*Built, error) {
	start, stop := int64(-1), int64(-1)
	for _, l := range c.Lines {
		if l.Op != "mark" {
			continue
		}
		switch {
		case l.What == "start" && start < 0:
			start = l.Seq
		case l.What == "stop" && start >= 0 && stop < 0:
			stop = l.Seq
		default:
			return nil, fmt.Errorf("line %d: profiler %s: want exactly one start then one stop", l.Seq, l.What)
		}
	}
	if start < 0 || stop < 0 {
		return nil, errors.New("capture has no profiler range")
	}

	b := &builder{
		c:       c,
		plan:    &Plan{ID: id},
		bufs:    map[int64]string{},
		bases:   map[string]uint64{},
		why:     map[string]bool{},
		streams: map[uint64]bool{},
		tensors: map[uint64]Tensor{},
	}
	if sc != nil {
		for _, t := range sc.Tensors {
			if t.Role != RoleInput && t.Role != RoleOutput {
				return nil, fmt.Errorf("sidecar tensor %s: role %q", t.Name, t.Role)
			}
			b.tensors[t.Ptr] = t
		}
	}
	readback := false
	for _, l := range c.Lines {
		in := l.Seq > start && l.Seq < stop
		switch l.Op {
		case "alloc":
			b.live = append(b.live, alloc{seq: l.Seq, base: l.Ptr, bytes: l.Bytes, kind: l.Kind})
		case "free":
			b.free(l.Ptr)
		case "attr":
			// Replay derives the attributes a launch needs from its
			// configuration (SPEC §6.2); any other one the program set, in
			// the range or before it, can change the kernel's occupancy or
			// timing, and the plan cannot carry it.
			if l.Seq < stop && !derivedAttr[l.Attr] {
				b.why[fmt.Sprintf("func_attr_%d", l.Attr)] = true
			}
		case "cache":
			// A cache preference is not a function attribute and has no
			// reason of its own in SPEC §6.8, so it fails the capture.
			if l.Seq < stop {
				return nil, fmt.Errorf("line %d: a cache configuration was set; the plan cannot carry it", l.Seq)
			}
		}
		if !in {
			continue
		}
		device := l.Op == "launch" || l.Op == "fill" || (l.Op == "copy" && l.Dir != "d2h")
		if device && readback {
			b.why["readback"] = true
		}
		var err error
		switch l.Op {
		case "launch":
			err = b.launch(l)
		case "fill":
			err = b.fill(l)
		case "copy":
			var rb bool
			rb, err = b.copy(l)
			readback = readback || rb
		case "hazard":
			b.why[l.What] = true
		case "failed":
			b.why["failed_call"] = true
		}
		if err != nil {
			return nil, fmt.Errorf("line %d (%s): %w", l.Seq, l.Op, err)
		}
	}
	if len(b.streams) > 1 {
		b.why["multi_stream"] = true
	}
	for t := range b.tensors {
		if !b.usedTensor[t] {
			b.notes = append(b.notes, fmt.Sprintf("sidecar tensor %s is not used by the plan", b.tensors[t].Name))
		}
	}
	b.plan.Unreplayable = reasons(b.why)
	b.plan.Replayable = len(b.plan.Unreplayable) == 0
	if err := b.plan.Validate(); err != nil {
		return nil, fmt.Errorf("built plan is invalid: %w", err)
	}
	return &Built{Plan: b.plan, Bases: b.bases, Modules: b.modules, Notes: b.notes}, nil
}

// derivedAttr holds the CUfunction_attribute ids replay sets from a
// launch's configuration: MaxDynamicSharedSizeBytes (8) and
// NonPortableClusterSizeAllowed (15).
var derivedAttr = map[int]bool{8: true, 15: true}

type builder struct {
	c          *Capture
	plan       *Plan
	live       []alloc
	bufs       map[int64]string // alloc seq → buffer name
	bases      map[string]uint64
	why        map[string]bool
	streams    map[uint64]bool
	tensors    map[uint64]Tensor
	usedTensor map[uint64]bool
	modules    []string
	notes      []string
	nws        int
}

func (b *builder) free(ptr uint64) {
	for i, a := range b.live {
		if a.base == ptr {
			b.live = append(b.live[:i], b.live[i+1:]...)
			return
		}
	}
}

// resolve maps a device address to a live allocation and an offset. An
// address one past an allocation's end resolves to that end only when no
// other allocation starts there.
func (b *builder) resolve(v uint64) (alloc, uint64, bool) {
	for _, a := range b.live {
		if v >= a.base && v < a.base+a.bytes {
			return a, v - a.base, true
		}
	}
	for _, a := range b.live {
		if v == a.base+a.bytes && a.bytes > 0 {
			return a, a.bytes, true
		}
	}
	return alloc{}, 0, false
}

// buffer returns the plan buffer for an allocation, adding it on first use.
func (b *builder) buffer(a alloc) (string, error) {
	if name, ok := b.bufs[a.seq]; ok {
		return name, nil
	}
	switch a.kind {
	case "device", "pitch", "async", "pool":
	default:
		b.why[a.kind] = true
	}
	buf := Buffer{Bytes: int64(a.bytes), AlignBytes: 256, Role: RoleWorkspace}
	if t, ok := b.tensors[a.base]; ok {
		if t.Bytes > int64(a.bytes) {
			return "", fmt.Errorf("sidecar tensor %s (%d bytes) is larger than its allocation (%d)", t.Name, t.Bytes, a.bytes)
		}
		buf.Name, buf.Role, buf.Tensor, buf.TensorBytes = t.Name, t.Role, t.Name, t.Bytes
		if b.usedTensor == nil {
			b.usedTensor = map[uint64]bool{}
		}
		b.usedTensor[a.base] = true
	} else {
		for p, t := range b.tensors {
			if p > a.base && p < a.base+a.bytes {
				return "", fmt.Errorf("sidecar tensor %s is inside an allocation, not at its base; capture without a caching allocator (PYTORCH_NO_CUDA_MEMORY_CACHING=1)", t.Name)
			}
		}
		buf.Name = fmt.Sprintf("ws%d", b.nws)
		b.nws++
	}
	b.bufs[a.seq] = buf.Name
	b.bases[buf.Name] = a.base
	b.plan.Buffers = append(b.plan.Buffers, buf)
	return buf.Name, nil
}

func (b *builder) launch(l Line) error {
	b.streams[l.Stream] = true
	args, ok := b.c.Args[l.Correlation]
	if !ok {
		b.why["arg_loss"] = true
		return nil
	}
	if args.Absent != "" {
		b.why["arg_loss"] = true
		return nil
	}
	name := b.c.Kernels[l.Correlation]
	if name == "" {
		return fmt.Errorf("correlation %d: no kernel record names the launch", l.Correlation)
	}
	mods := b.c.Entries[name]
	if len(mods) == 0 {
		return fmt.Errorf("entry %s: no captured module declares it", name)
	}
	if len(mods) > 1 {
		return fmt.Errorf("entry %s: declared by %d captured modules", name, len(mods))
	}
	mod := mods[0]
	layout := mod.Layout[name]
	if !sameLayout(layout, args.Params) {
		return fmt.Errorf("entry %s: driver parameter layout %v, module declares %v", name, args.Params, layout)
	}
	ps := &Params{SizeBytes: len(args.Image)}
	for _, span := range layout {
		run := -1 // start of the current literal run
		flush := func(end int) {
			if run >= 0 && end > run {
				ps.Fields = append(ps.Fields, Field{Offset: run, Kind: KindBytes, Hex: hex.EncodeToString(args.Image[run:end])})
			}
			run = -1
		}
		for o := span.Offset; o < span.Offset+span.Size; {
			if o%8 == 0 && o+8 <= span.Offset+span.Size {
				if a, off, ok := b.resolve(le64(args.Image[o:])); ok {
					flush(o)
					name, err := b.buffer(a)
					if err != nil {
						return err
					}
					ps.Fields = append(ps.Fields, Field{Offset: o, Kind: KindPtr, Buffer: name, BufferOffset: int64(off)})
					o += 8
					continue
				}
			}
			if run < 0 {
				run = o
			}
			o++
		}
		flush(span.Offset + span.Size)
	}
	if err := checkPadding(args.Image, layout); err != nil {
		return fmt.Errorf("entry %s: %w", name, err)
	}
	grid, block := l.Grid, l.Block
	s := Step{Op: OpLaunch, Module: mod.SHA256, Entry: name, Grid: &grid, Block: &block, SharedMemBytes: l.Smem, Params: ps}
	if l.CBID == cbidCooperative || l.CBID == cbidCooperativePtsz {
		s.Cooperative = true
	}
	for _, at := range l.Attrs {
		v, err := hex.DecodeString(at.Hex)
		if err != nil || len(v) < 12 {
			return fmt.Errorf("launch attribute %d: bad value", at.ID)
		}
		switch at.ID {
		case attrCooperative:
			s.Cooperative = binary.LittleEndian.Uint32(v) != 0
		case attrCluster:
			cl := [3]uint32{binary.LittleEndian.Uint32(v), binary.LittleEndian.Uint32(v[4:]), binary.LittleEndian.Uint32(v[8:])}
			s.Cluster = &cl
		case attrPriority:
		default:
			b.why[fmt.Sprintf("launch_attr_%d", at.ID)] = true
		}
	}
	b.addModule(mod.SHA256)
	b.plan.Steps = append(b.plan.Steps, s)
	return nil
}

func (b *builder) addModule(d string) {
	for _, m := range b.modules {
		if m == d {
			return
		}
	}
	b.modules = append(b.modules, d)
}

func (b *builder) fill(l Line) error {
	b.streams[l.Stream] = true
	a, off, ok := b.resolve(l.Dst)
	if !ok {
		b.why["unresolved_fill"] = true
		return nil
	}
	n := l.Count * uint64(l.Width)
	if off+n > a.bytes {
		return fmt.Errorf("fill of %d bytes at offset %d overruns a %d-byte allocation", n, off, a.bytes)
	}
	pat := make([]byte, l.Width)
	for i := range pat {
		pat[i] = byte(uint64(l.Value) >> (8 * i))
	}
	name, err := b.buffer(a)
	if err != nil {
		return err
	}
	b.plan.Steps = append(b.plan.Steps, Step{Op: OpFill, Buffer: name, Offset: int64(off), Bytes: int64(n), Pattern: hex.EncodeToString(pat)})
	return nil
}

// copy adds a copy or write step, and reports a copy back to the host.
func (b *builder) copy(l Line) (readback bool, err error) {
	b.streams[l.Stream] = true
	da, doff, dok := b.resolve(l.Dst)
	sa, soff, sok := b.resolve(l.Src)
	dir := l.Dir
	if dir == "any" {
		switch {
		case dok && sok:
			dir = "d2d"
		case dok:
			dir = "h2d"
		case sok:
			dir = "d2h"
		default:
			b.why["unresolved_copy"] = true
			return false, nil
		}
	}
	switch dir {
	case "d2h":
		return true, nil
	case "h2d":
		if !dok {
			b.why["unresolved_copy"] = true
			return false, nil
		}
		if l.Hex == "" || l.Host == "absent" || l.Bytes > MaxWriteBytes {
			b.why["h2d_bytes"] = true
			return false, nil
		}
		if doff+l.Bytes > da.bytes || uint64(len(l.Hex)) != 2*l.Bytes {
			return false, fmt.Errorf("write of %d bytes at %d does not fit its allocation", l.Bytes, doff)
		}
		name, err := b.buffer(da)
		if err != nil {
			return false, err
		}
		b.plan.Steps = append(b.plan.Steps, Step{Op: OpWrite, Buffer: name, Offset: int64(doff), Hex: l.Hex})
	case "d2d":
		if !dok || !sok {
			b.why["unresolved_copy"] = true
			return false, nil
		}
		if doff+l.Bytes > da.bytes || soff+l.Bytes > sa.bytes {
			return false, fmt.Errorf("copy of %d bytes overruns an allocation", l.Bytes)
		}
		dst, err := b.buffer(da)
		if err != nil {
			return false, err
		}
		src, err := b.buffer(sa)
		if err != nil {
			return false, err
		}
		b.plan.Steps = append(b.plan.Steps, Step{Op: OpCopy, Src: src, Dst: dst, SrcOffset: int64(soff), DstOffset: int64(doff), Bytes: int64(l.Bytes)})
	}
	return false, nil
}

// Driver callback ids of the cooperative launches (cupti_driver_cbid.h).
const (
	cbidCooperative     = 477
	cbidCooperativePtsz = 478
)

func sameLayout(a, b []ParamSpan) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func checkPadding(img []byte, layout []ParamSpan) error {
	covered := make([]bool, len(img))
	for _, s := range layout {
		for i := s.Offset; i < s.Offset+s.Size && i < len(img); i++ {
			covered[i] = true
		}
	}
	for i, c := range covered {
		if !c && img[i] != 0 {
			return fmt.Errorf("padding byte %d is %#x, not zero", i, img[i])
		}
	}
	return nil
}

func sha256hex(b []byte) string {
	s := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(s[:])
}
