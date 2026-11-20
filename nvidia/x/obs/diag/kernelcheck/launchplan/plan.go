package launchplan

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"sort"
	"strings"
)

// Buffer roles.
const (
	RoleInput     = "input"
	RoleOutput    = "output"
	RoleWorkspace = "workspace"
)

// Step ops.
const (
	OpFill   = "fill"
	OpCopy   = "copy"
	OpWrite  = "write"
	OpLaunch = "launch"
)

// MaxWriteBytes is the largest write step a plan carries inline.
const MaxWriteBytes = 1 << 20

// Field kinds of a parameter image.
const (
	KindPtr   = "ptr"
	KindBytes = "bytes_hex"
)

// A Plan is an ordered sequence of steps over named buffers, run on one
// stream. Its JSON form is the receipt contract's plan object.
type Plan struct {
	ID      string   `json:"id"`
	Buffers []Buffer `json:"buffers"`
	Steps   []Step   `json:"steps"`

	// Replayable reports whether the capture showed the plan to be
	// replayable from its modules alone. When it is false, Unreplayable
	// lists every reason, sorted.
	Replayable   bool     `json:"replayable"`
	Unreplayable []string `json:"unreplayable,omitempty"`
}

// A Buffer is one device allocation the plan uses.
type Buffer struct {
	Name       string `json:"name"`
	Bytes      int64  `json:"bytes"`
	AlignBytes int64  `json:"align_bytes"`
	Role       string `json:"role"`
	// Tensor names the case tensor an input or output buffer holds, in its
	// first TensorBytes bytes.
	Tensor      string `json:"tensor,omitempty"`
	TensorBytes int64  `json:"tensor_bytes,omitempty"`
}

// A Step is one operation of a plan. Which fields are set depends on Op.
type Step struct {
	Op string `json:"op"`

	// fill: Bytes bytes of Buffer from Offset, repeating Pattern (hex).
	// write: Hex at Offset of Buffer.
	Buffer  string `json:"buffer,omitempty"`
	Offset  int64  `json:"offset,omitempty"`
	Bytes   int64  `json:"bytes,omitempty"`
	Pattern string `json:"pattern_hex,omitempty"`
	Hex     string `json:"hex,omitempty"`

	// copy: Bytes bytes, device to device.
	Src       string `json:"src,omitempty"`
	Dst       string `json:"dst,omitempty"`
	SrcOffset int64  `json:"src_offset,omitempty"`
	DstOffset int64  `json:"dst_offset,omitempty"`

	// launch.
	Module         string     `json:"module,omitempty"`
	Entry          string     `json:"entry,omitempty"`
	Grid           *[3]uint32 `json:"grid,omitempty"`
	Block          *[3]uint32 `json:"block,omitempty"`
	Cluster        *[3]uint32 `json:"cluster,omitempty"`
	Cooperative    bool       `json:"cooperative,omitempty"`
	SharedMemBytes uint32     `json:"shared_mem_bytes,omitempty"`
	Params         *Params    `json:"params,omitempty"`
}

// Params is the complete byte image of a launch's parameter buffer. Bytes
// no field covers are zero.
type Params struct {
	SizeBytes int     `json:"size_bytes"`
	Fields    []Field `json:"fields"`
}

// A Field is a span of the parameter image: a device pointer into a buffer,
// or literal bytes.
type Field struct {
	Offset       int    `json:"offset"`
	Kind         string `json:"kind"`
	Buffer       string `json:"buffer,omitempty"`
	BufferOffset int64  `json:"buffer_offset,omitempty"`
	Hex          string `json:"hex,omitempty"`
}

// Digest returns the sha256 of the plan's JSON encoding, as "sha256:<hex>".
// Field order is fixed by the type, so equal plans have equal digests.
//
// The encoding is provisional: it is encoding/json's, not the receipt
// contract's canonical JSON (JCS), which it becomes when that lands. A
// digest is comparable only with one made by the same version.
func (p *Plan) Digest() string {
	b, err := json.Marshal(p)
	if err != nil {
		panic(err) // the plan types have no unmarshalable fields
	}
	sum := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(sum[:])
}

// Validate checks that a plan is well formed: unique buffer names, steps
// that name existing buffers and stay inside them, and parameter fields that
// are aligned, inside the image, and non-overlapping. It does not check the
// image against a module's parameter layout; [CheckABI] does.
func (p *Plan) Validate() error {
	var errs []error
	bufs := map[string]Buffer{}
	for _, b := range p.Buffers {
		if b.Name == "" {
			errs = append(errs, errors.New("buffer with no name"))
			continue
		}
		if _, dup := bufs[b.Name]; dup {
			errs = append(errs, fmt.Errorf("buffer %s: duplicate name", b.Name))
		}
		if b.Bytes <= 0 {
			errs = append(errs, fmt.Errorf("buffer %s: bytes %d", b.Name, b.Bytes))
		}
		switch b.Role {
		case RoleInput, RoleOutput:
			if b.Tensor == "" || b.TensorBytes <= 0 || b.TensorBytes > b.Bytes {
				errs = append(errs, fmt.Errorf("buffer %s: %s without a tensor that fits", b.Name, b.Role))
			}
		case RoleWorkspace:
			if b.Tensor != "" || b.TensorBytes != 0 {
				errs = append(errs, fmt.Errorf("buffer %s: workspace names a tensor", b.Name))
			}
		default:
			errs = append(errs, fmt.Errorf("buffer %s: unknown role %q", b.Name, b.Role))
		}
		bufs[b.Name] = b
	}
	span := func(i int, name string, off, n int64) {
		b, ok := bufs[name]
		if !ok {
			errs = append(errs, fmt.Errorf("step %d: unknown buffer %q", i, name))
			return
		}
		if off < 0 || n < 0 || off+n > b.Bytes {
			errs = append(errs, fmt.Errorf("step %d: [%d,%d) outside buffer %s of %d bytes", i, off, off+n, name, b.Bytes))
		}
	}
	for i, s := range p.Steps {
		switch s.Op {
		case OpFill:
			pat, err := hex.DecodeString(s.Pattern)
			switch n := int64(len(pat)); {
			case err != nil || (n != 1 && n != 2 && n != 4):
				errs = append(errs, fmt.Errorf("step %d: fill pattern %q is not 1, 2 or 4 bytes", i, s.Pattern))
			case s.Bytes <= 0 || s.Bytes%n != 0:
				errs = append(errs, fmt.Errorf("step %d: fill pattern %q does not tile %d bytes", i, s.Pattern, s.Bytes))
			case s.Offset%n != 0:
				errs = append(errs, fmt.Errorf("step %d: fill offset %d is not %d-byte aligned", i, s.Offset, n))
			}
			span(i, s.Buffer, s.Offset, s.Bytes)
		case OpWrite:
			b, err := hex.DecodeString(s.Hex)
			if err != nil || len(b) == 0 {
				errs = append(errs, fmt.Errorf("step %d: write hex: %v", i, err))
			}
			if len(b) > MaxWriteBytes {
				errs = append(errs, fmt.Errorf("step %d: write of %d bytes exceeds %d", i, len(b), MaxWriteBytes))
			}
			span(i, s.Buffer, s.Offset, int64(len(b)))
		case OpCopy:
			span(i, s.Src, s.SrcOffset, s.Bytes)
			span(i, s.Dst, s.DstOffset, s.Bytes)
		case OpLaunch:
			if s.Module == "" || s.Entry == "" || s.Grid == nil || s.Block == nil || s.Params == nil {
				errs = append(errs, fmt.Errorf("step %d: launch needs module, entry, grid, block and params", i))
				continue
			}
			for _, e := range s.Params.check() {
				errs = append(errs, fmt.Errorf("step %d (%s): %v", i, s.Entry, e))
			}
			for _, f := range s.Params.Fields {
				if f.Kind == KindPtr {
					span(i, f.Buffer, f.BufferOffset, 0)
				}
			}
		default:
			errs = append(errs, fmt.Errorf("step %d: unknown op %q", i, s.Op))
		}
	}
	if p.Replayable && len(p.Unreplayable) > 0 {
		errs = append(errs, errors.New("replayable plan lists unreplayable reasons"))
	}
	if !p.Replayable && len(p.Unreplayable) == 0 {
		errs = append(errs, errors.New("unreplayable plan gives no reason"))
	}
	for i, r := range p.Unreplayable {
		if !knownReason(r) {
			errs = append(errs, fmt.Errorf("unknown unreplayable reason %q", r))
		}
		if i > 0 && p.Unreplayable[i-1] >= r {
			errs = append(errs, errors.New("unreplayable reasons are not sorted and unique"))
		}
	}
	return errors.Join(errs...)
}

func (ps *Params) check() []error {
	var errs []error
	end := 0
	fields := append([]Field(nil), ps.Fields...)
	sort.Slice(fields, func(i, j int) bool { return fields[i].Offset < fields[j].Offset })
	for _, f := range fields {
		n, align := 0, 1
		switch f.Kind {
		case KindPtr:
			n, align = 8, 8
			if f.Buffer == "" {
				errs = append(errs, fmt.Errorf("ptr field at %d names no buffer", f.Offset))
			}
		case KindBytes:
			b, err := hex.DecodeString(f.Hex)
			if err != nil || len(b) == 0 {
				errs = append(errs, fmt.Errorf("bytes field at %d: bad hex", f.Offset))
			}
			n = len(b)
		default:
			errs = append(errs, fmt.Errorf("field at %d: unknown kind %q", f.Offset, f.Kind))
			continue
		}
		if f.Offset < 0 || f.Offset%align != 0 {
			errs = append(errs, fmt.Errorf("field at %d: misaligned %s", f.Offset, f.Kind))
		}
		if f.Offset < end {
			errs = append(errs, fmt.Errorf("field at %d overlaps the field before it", f.Offset))
		}
		if f.Offset+n > ps.SizeBytes {
			errs = append(errs, fmt.Errorf("field at %d runs past size_bytes %d", f.Offset, ps.SizeBytes))
		}
		end = f.Offset + n
	}
	return errs
}

// Image returns the parameter image with each pointer field set by addr,
// which maps a buffer name and offset to a device address.
func (ps *Params) Image(addr func(buffer string, offset int64) (uint64, error)) ([]byte, error) {
	img := make([]byte, ps.SizeBytes)
	for _, f := range ps.Fields {
		switch f.Kind {
		case KindPtr:
			a, err := addr(f.Buffer, f.BufferOffset)
			if err != nil {
				return nil, err
			}
			if f.Offset+8 > len(img) {
				return nil, fmt.Errorf("ptr field at %d past image", f.Offset)
			}
			putLE64(img[f.Offset:], a)
		case KindBytes:
			b, err := hex.DecodeString(f.Hex)
			if err != nil {
				return nil, err
			}
			if f.Offset+len(b) > len(img) {
				return nil, fmt.Errorf("bytes field at %d past image", f.Offset)
			}
			copy(img[f.Offset:], b)
		}
	}
	return img, nil
}

// ParamSpan is one parameter of a kernel's ABI: its offset and size in the
// parameter buffer.
type ParamSpan struct{ Offset, Size int }

// CheckABI checks a launch's parameter image against the entry's parameter
// layout as the module declares it: the image must be exactly as long as the
// layout, and every field must lie inside one parameter.
func (ps *Params) CheckABI(layout []ParamSpan) error {
	want := 0
	for _, p := range layout {
		if e := p.Offset + p.Size; e > want {
			want = e
		}
	}
	if ps.SizeBytes != want {
		return fmt.Errorf("params size_bytes %d, module layout %d", ps.SizeBytes, want)
	}
	for _, f := range ps.Fields {
		n := 8
		if f.Kind == KindBytes {
			n = len(f.Hex) / 2
		}
		ok := false
		for _, p := range layout {
			if f.Offset >= p.Offset && f.Offset+n <= p.Offset+p.Size {
				ok = true
				break
			}
		}
		if !ok {
			return fmt.Errorf("field at %d (%d bytes) crosses a parameter boundary", f.Offset, n)
		}
	}
	return nil
}

func putLE64(b []byte, v uint64) {
	for i := 0; i < 8; i++ {
		b[i] = byte(v >> (8 * i))
	}
}

func le64(b []byte) uint64 {
	var v uint64
	for i := 0; i < 8; i++ {
		v |= uint64(b[i]) << (8 * i)
	}
	return v
}

func reasons(m map[string]bool) []string {
	var r []string
	for k := range m {
		r = append(r, k)
	}
	sort.Strings(r)
	return r
}

func summarize(p *Plan) string {
	var b strings.Builder
	fmt.Fprintf(&b, "plan %s: %d buffers, %d steps, replayable=%v", p.ID, len(p.Buffers), len(p.Steps), p.Replayable)
	if len(p.Unreplayable) > 0 {
		fmt.Fprintf(&b, " (%s)", strings.Join(p.Unreplayable, ", "))
	}
	return b.String()
}

// reasonVocabulary is the closed list of NVIDIA unreplayable reasons
// (SPEC §6.8); launch_attr_N and func_attr_N are matched by knownReason.
var reasonVocabulary = map[string]bool{
	"readback": true, "multi_stream": true, "graph_launch": true, "host_func": true,
	"event_record": true, "wait_event": true, "vmm_map": true, "vmm_reserve": true,
	"managed": true, "host_mapped": true, "copy_2d": true, "fill_2d": true,
	"h2d_bytes": true, "unresolved_copy": true, "unresolved_fill": true,
	"arg_loss": true, "failed_call": true, "pre_window_state": true,
}

var numberedReason = regexp.MustCompile(`^(launch|func)_attr_(0|[1-9][0-9]*)$`)

func knownReason(r string) bool {
	return reasonVocabulary[r] || numberedReason.MatchString(r)
}

// optionalFields are the plan keys that are omitted when zero or false
// (SPEC §6.2). Present with a zero value they would be a second encoding of
// the same plan.
var optionalFields = map[string]bool{
	"offset": true, "buffer_offset": true, "src_offset": true, "dst_offset": true,
	"shared_mem_bytes": true, "cooperative": true, "cluster": true, "unreplayable": true,
}

// ValidateEncoding checks a plan's JSON text for a second encoding: an
// optional field present with its zero value. A field's offset inside
// params is not optional and is exempt.
func ValidateEncoding(raw []byte) error {
	var v any
	d := json.NewDecoder(bytes.NewReader(raw))
	d.UseNumber()
	if err := d.Decode(&v); err != nil {
		return err
	}
	var errs []error
	var walk func(path string, v any, inFields bool)
	walk = func(path string, v any, inFields bool) {
		switch v := v.(type) {
		case map[string]any:
			for k, x := range v {
				if optionalFields[k] && !(inFields && k == "offset") && zeroJSON(x) {
					errs = append(errs, fmt.Errorf("%s.%s is present with its zero value", path, k))
				}
				walk(path+"."+k, x, k == "fields")
			}
		case []any:
			for i, x := range v {
				walk(fmt.Sprintf("%s[%d]", path, i), x, inFields)
			}
		}
	}
	walk("plan", v, false)
	return errors.Join(errs...)
}

func zeroJSON(v any) bool {
	switch v := v.(type) {
	case nil:
		return true
	case bool:
		return !v
	case json.Number:
		return v.String() == "0"
	case []any:
		return len(v) == 0
	}
	return false
}
