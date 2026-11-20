package launchplan

import (
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"os"
	"os/user"
	"path/filepath"
	"strings"
	"testing"
)

// fakeCapture is a capture of a two-kernel program: k1(x, ws, n) and
// k2(ws, y, struct{ptr sum; int32 n}), with x an input and y an output.
func fakeCapture(base uint64, gap uint64) *Capture {
	x, ws, y, sum := base, base+1<<22+gap, base+2<<22+2*gap, base+3<<22+3*gap
	img1 := make([]byte, 20)
	binary.LittleEndian.PutUint64(img1[0:], x)
	binary.LittleEndian.PutUint64(img1[8:], ws+64)
	binary.LittleEndian.PutUint32(img1[16:], 1024)
	img2 := make([]byte, 32)
	binary.LittleEndian.PutUint64(img2[0:], ws)
	binary.LittleEndian.PutUint64(img2[8:], y)
	binary.LittleEndian.PutUint64(img2[16:], sum)
	binary.LittleEndian.PutUint32(img2[24:], 7)
	mod := &Module{SHA256: "sha256:00", Layout: map[string][]ParamSpan{
		"k1": {{0, 8}, {8, 8}, {16, 4}},
		"k2": {{0, 8}, {8, 8}, {16, 16}},
	}}
	return &Capture{
		Lines: []Line{
			{Seq: 0, Op: "alloc", Ptr: x, Bytes: 4096, Kind: "device"},
			{Seq: 1, Op: "alloc", Ptr: ws, Bytes: 4096, Kind: "device"},
			{Seq: 2, Op: "alloc", Ptr: y, Bytes: 4096, Kind: "device"},
			{Seq: 3, Op: "alloc", Ptr: sum, Bytes: 4, Kind: "device"},
			{Seq: 4, Op: "mark", What: "start"},
			{Seq: 5, Op: "fill", Dst: ws, Width: 1, Value: 0, Count: 64},
			{Seq: 6, Op: "launch", Correlation: 10, Grid: [3]uint32{4, 1, 1}, Block: [3]uint32{128, 1, 1}},
			{Seq: 7, Op: "launch", Correlation: 11, Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{32, 1, 1}},
			{Seq: 8, Op: "copy", Dir: "d2h", Src: y, Bytes: 4096},
			{Seq: 9, Op: "mark", What: "stop"},
		},
		Args: map[uint32]*ArgImage{
			10: {Image: img1, Params: mod.Layout["k1"], Size: len(img1)},
			11: {Image: img2, Params: mod.Layout["k2"], Size: len(img2)},
		},
		Kernels: map[uint32]string{10: "k1", 11: "k2"},
		Modules: map[string]*Module{mod.SHA256: mod},
		Entries: map[string][]*Module{"k1": {mod}, "k2": {mod}},
	}
}

func fakeSidecar(base, gap uint64) *Sidecar {
	return &Sidecar{Tensors: []Tensor{
		{Name: "x", Ptr: base, Bytes: 4096, Role: RoleInput},
		{Name: "y", Ptr: base + 2<<22 + 2*gap, Bytes: 4096, Role: RoleOutput},
	}}
}

func TestBuild(t *testing.T) {
	b, err := Build(fakeCapture(1<<32, 0), fakeSidecar(1<<32, 0), "p")
	if err != nil {
		t.Fatal(err)
	}
	p := b.Plan
	if !p.Replayable {
		t.Fatalf("not replayable: %v", p.Unreplayable)
	}
	var names []string
	for _, buf := range p.Buffers {
		names = append(names, buf.Name+":"+buf.Role)
	}
	if got, want := strings.Join(names, " "), "ws0:workspace x:input y:output ws1:workspace"; got != want {
		t.Errorf("buffers %q, want %q", got, want)
	}
	if len(p.Steps) != 3 {
		t.Fatalf("%d steps, want fill and two launches", len(p.Steps))
	}
	k1 := p.Steps[1].Params.Fields
	want := []Field{
		{Offset: 0, Kind: KindPtr, Buffer: "x"},
		{Offset: 8, Kind: KindPtr, Buffer: "ws0", BufferOffset: 64},
		{Offset: 16, Kind: KindBytes, Hex: "00040000"},
	}
	if len(k1) != len(want) {
		t.Fatalf("k1 fields %+v", k1)
	}
	for i := range want {
		if k1[i] != want[i] {
			t.Errorf("k1 field %d: %+v, want %+v", i, k1[i], want[i])
		}
	}
	// The pointer inside k2's by-value struct is found too.
	k2 := p.Steps[2].Params.Fields
	if k2[2].Kind != KindPtr || k2[2].Buffer != "ws1" || k2[2].Offset != 16 {
		t.Errorf("k2 struct pointer: %+v", k2[2])
	}
}

func TestBuildUnreplayable(t *testing.T) {
	tests := []struct {
		name string
		edit func(c *Capture)
		want string
	}{
		{"readback", func(c *Capture) {
			c.Lines[8], c.Lines[7] = c.Lines[7], c.Lines[8]
			c.Lines[7].Seq, c.Lines[8].Seq = 7, 8
		}, "readback"},
		{"multi_stream", func(c *Capture) { c.Lines[7].Stream = 99 }, "multi_stream"},
		{"hazard", func(c *Capture) { c.Lines[5] = Line{Seq: 5, Op: "hazard", What: "host_func"} }, "host_func"},
		{"arg_loss", func(c *Capture) { c.Args[11].Absent = "queue_full" }, "arg_loss"},
		{"managed", func(c *Capture) { c.Lines[1].Kind = "managed" }, "managed"},
		{"h2d without bytes", func(c *Capture) {
			c.Lines[5] = Line{Seq: 5, Op: "copy", Dir: "h2d", Dst: c.Lines[1].Ptr, Bytes: 8, Host: "absent"}
		}, "h2d_bytes"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := fakeCapture(1<<32, 0)
			tt.edit(c)
			b, err := Build(c, fakeSidecar(1<<32, 0), "p")
			if err != nil {
				t.Fatal(err)
			}
			if b.Plan.Replayable || !contains(b.Plan.Unreplayable, tt.want) {
				t.Errorf("replayable=%v reasons=%v, want %s", b.Plan.Replayable, b.Plan.Unreplayable, tt.want)
			}
		})
	}
}

func TestBuildErrors(t *testing.T) {
	tests := []struct {
		name string
		edit func(c *Capture, sc *Sidecar)
		want string
	}{
		{"no range", func(c *Capture, _ *Sidecar) { c.Lines[4].Op, c.Lines[9].Op = "sync", "sync" }, "no profiler range"},
		{"two starts", func(c *Capture, _ *Sidecar) { c.Lines[9].What = "start" }, "exactly one start"},
		{"sub-allocated tensor", func(c *Capture, sc *Sidecar) { sc.Tensors[0].Ptr += 256 }, "inside an allocation"},
		{"layout disagrees", func(c *Capture, _ *Sidecar) { c.Args[10].Params = []ParamSpan{{0, 8}, {8, 12}} }, "parameter layout"},
		{"no module", func(c *Capture, _ *Sidecar) { delete(c.Entries, "k2") }, "no captured module"},
		{"nonzero padding", func(c *Capture, _ *Sidecar) {
			c.Args[11].Params = []ParamSpan{{0, 8}, {8, 8}, {16, 8}, {24, 4}}
			c.Modules["sha256:00"].Layout["k2"] = c.Args[11].Params
			c.Args[11].Image[30] = 1
		}, "padding byte 30"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, sc := fakeCapture(1<<32, 0), fakeSidecar(1<<32, 0)
			tt.edit(c, sc)
			_, err := Build(c, sc, "p")
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("err = %v, want %q", err, tt.want)
			}
		})
	}
}

// A scalar that equals an address in one capture only changes the plan,
// so Compare rejects the pair.
func TestCompare(t *testing.T) {
	bundle := func(base, gap uint64, edit func(*Capture)) *Bundle {
		c := fakeCapture(base, gap)
		if edit != nil {
			edit(c)
		}
		b, err := Build(c, fakeSidecar(base, gap), "p")
		if err != nil {
			t.Fatal(err)
		}
		return &Bundle{Plan: b.Plan, Manifest: Manifest{CaptureBases: b.Bases}}
	}
	if err := Compare(bundle(1<<32, 0, nil), bundle(1<<33, 1<<21, nil)); err != nil {
		t.Errorf("same program at two layouts: %v", err)
	}
	if err := Compare(bundle(1<<32, 0, nil), bundle(1<<33, 0, nil)); err == nil || !strings.Contains(err.Error(), "no effect") {
		t.Errorf("uniform shift: err = %v, want no effect", err)
	}
	// k1's n happens to equal the address of x in the second capture.
	coincide := func(c *Capture) {
		img := c.Args[10].Image
		img = append(img, make([]byte, 4)...)
		binary.LittleEndian.PutUint64(img[16:], c.Lines[0].Ptr)
		c.Args[10].Image, c.Args[10].Size = img, len(img)
		c.Args[10].Params = []ParamSpan{{0, 8}, {8, 8}, {16, 8}}
		c.Modules["sha256:00"].Layout["k1"] = c.Args[10].Params
	}
	other := func(c *Capture) {
		coincide(c)
		binary.LittleEndian.PutUint64(c.Args[10].Image[16:], 12345)
	}
	if err := Compare(bundle(1<<32, 0, other), bundle(1<<33, 1<<21, coincide)); err == nil || !strings.Contains(err.Error(), "plans differ") {
		t.Errorf("coincidental pointer: err = %v, want plans differ", err)
	}
}

func TestValidateAndABI(t *testing.T) {
	b, err := Build(fakeCapture(1<<32, 0), fakeSidecar(1<<32, 0), "p")
	if err != nil {
		t.Fatal(err)
	}
	layout := fakeCapture(1<<32, 0).Modules["sha256:00"].Layout
	for _, s := range b.Plan.Steps[1:] {
		if err := s.Params.CheckABI(layout[s.Entry]); err != nil {
			t.Errorf("%s: %v", s.Entry, err)
		}
	}
	tests := []struct {
		name string
		edit func(p *Plan)
		want string
	}{
		{"overlap", func(p *Plan) { p.Steps[1].Params.Fields[1].Offset = 4 }, "misaligned"},
		{"past end", func(p *Plan) { p.Steps[1].Params.SizeBytes = 18 }, "past size_bytes"},
		{"unknown buffer", func(p *Plan) { p.Steps[1].Params.Fields[0].Buffer = "q" }, "unknown buffer"},
		{"fill overrun", func(p *Plan) { p.Steps[0].Bytes = 1 << 20 }, "outside buffer"},
		{"bad role", func(p *Plan) { p.Buffers[0].Role = "scratch" }, "unknown role"},
		{"unexplained", func(p *Plan) { p.Replayable = false }, "no reason"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, _ := Build(fakeCapture(1<<32, 0), fakeSidecar(1<<32, 0), "p")
			tt.edit(b.Plan)
			if err := b.Plan.Validate(); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("err = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestImage(t *testing.T) {
	ps := &Params{SizeBytes: 16, Fields: []Field{
		{Offset: 0, Kind: KindPtr, Buffer: "a", BufferOffset: 8},
		{Offset: 8, Kind: KindBytes, Hex: "0102"},
	}}
	img, err := ps.Image(func(b string, off int64) (uint64, error) { return 0x1000 + uint64(off), nil })
	if err != nil {
		t.Fatal(err)
	}
	if got, want := hex.EncodeToString(img), "0810000000000000"+"0102000000000000"; got != want {
		t.Errorf("image %s, want %s", got, want)
	}
}

func TestMutate(t *testing.T) {
	for _, m := range []string{"zero-byte", "drop-byte", "swap-binding", "reorder", "tensor-bytes", "no-reason", "bad-reason"} {
		b, err := Build(fakeCapture(1<<32, 0), fakeSidecar(1<<32, 0), "p")
		if err != nil {
			t.Fatal(err)
		}
		before := b.Plan.Digest()
		if _, err := Mutate(b.Plan, m); err != nil {
			t.Errorf("%s: %v", m, err)
			continue
		}
		if b.Plan.Digest() == before {
			t.Errorf("%s: plan unchanged", m)
		}
	}
	b, _ := Build(fakeCapture(1<<32, 0), fakeSidecar(1<<32, 0), "p")
	Mutate(b.Plan, "drop-byte")
	layout := fakeCapture(1<<32, 0).Modules["sha256:00"].Layout
	if err := b.Plan.Steps[1].Params.CheckABI(layout["k1"]); err == nil {
		t.Error("drop-byte passes the ABI check")
	}
}

func contains(s []string, x string) bool {
	for _, v := range s {
		if v == x {
			return true
		}
	}
	return false
}

// TestBundleNamesNoHost checks that a written bundle names nothing about
// the machine or the person that made it: no host name, user name, home
// directory, or the paths the capture and bundle were written at.
func TestBundleNamesNoHost(t *testing.T) {
	c, sc := fakeCapture(1<<32, 0), fakeSidecar(1<<32, 0)
	src := t.TempDir()
	c.Dir = src
	for i := range sc.Tensors {
		sc.Tensors[i].File = sc.Tensors[i].Name + ".bin"
		if err := os.WriteFile(filepath.Join(src, sc.Tensors[i].File), make([]byte, sc.Tensors[i].Bytes), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	mod := c.Modules["sha256:00"]
	mod.Bytes = []byte("module image")
	mod.SHA256 = sha256hex(mod.Bytes)
	c.Modules = map[string]*Module{mod.SHA256: mod}
	b, err := Build(c, sc, "p")
	if err != nil {
		t.Fatal(err)
	}
	bd, err := NewBundle(b, c, sc, src)
	if err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(t.TempDir(), "bundle")
	if err := bd.Write(out); err != nil {
		t.Fatal(err)
	}
	banned := []string{src, out, filepath.Dir(out), os.TempDir()}
	if h, err := os.Hostname(); err == nil && h != "" {
		banned = append(banned, h)
	}
	if u, err := user.Current(); err == nil {
		banned = append(banned, u.Username, u.HomeDir)
	}
	for _, f := range []string{"manifest.json", "plan.json"} {
		raw, err := os.ReadFile(filepath.Join(out, f))
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range banned {
			if len(s) > 1 && strings.Contains(string(raw), s) {
				t.Errorf("%s contains %q", f, s)
			}
		}
	}
	if _, err := ReadBundle(out); err != nil {
		t.Errorf("read back: %v", err)
	}
}

// TestSpec68Mutants covers the mutants of the receipt contract's S1b
// rulings (SPEC §6.2, §6.8) that need no device. Each must be rejected, or,
// for func_attr, marked unreplayable.
func TestSpec68Mutants(t *testing.T) {
	plan := func() *Plan {
		b, err := Build(fakeCapture(1<<32, 0), fakeSidecar(1<<32, 0), "p")
		if err != nil {
			t.Fatal(err)
		}
		return b.Plan
	}
	validate := []struct {
		name string
		edit func(p *Plan)
		want string
	}{
		{"false with no reason", func(p *Plan) { p.Replayable = false }, "no reason"},
		{"true with a reason", func(p *Plan) { p.Unreplayable = []string{"readback"} }, "lists unreplayable"},
		{"unknown reason", func(p *Plan) { p.Replayable, p.Unreplayable = false, []string{"coffee"} }, "unknown unreplayable reason"},
		{"bad attr number", func(p *Plan) { p.Replayable, p.Unreplayable = false, []string{"func_attr_09"} }, "unknown unreplayable reason"},
		{"duplicate reason", func(p *Plan) { p.Replayable, p.Unreplayable = false, []string{"readback", "readback"} }, "sorted and unique"},
		{"tensor_bytes past bytes", func(p *Plan) { p.Buffers[1].TensorBytes = p.Buffers[1].Bytes + 1 }, "without a tensor that fits"},
		{"workspace tensor", func(p *Plan) { p.Buffers[0].TensorBytes = 8 }, "workspace names a tensor"},
		{"fill misaligned", func(p *Plan) { p.Steps[0].Pattern, p.Steps[0].Offset = "00000000", 2 }, "not 4-byte aligned"},
		{"fill not tiled", func(p *Plan) { p.Steps[0].Pattern, p.Steps[0].Bytes = "0000", 63 }, "does not tile"},
		{"fill pattern of 3", func(p *Plan) { p.Steps[0].Pattern = "000000" }, "not 1, 2 or 4"},
		{"write past 1 MiB", func(p *Plan) {
			p.Buffers[0].Bytes = 4 << 20
			p.Steps[0] = Step{Op: OpWrite, Buffer: p.Buffers[0].Name, Hex: strings.Repeat("00", MaxWriteBytes+1)}
		}, "exceeds"},
	}
	for _, tt := range validate {
		t.Run(tt.name, func(t *testing.T) {
			p := plan()
			tt.edit(p)
			if err := p.Validate(); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("err = %v, want %q", err, tt.want)
			}
		})
	}

	t.Run("graded tail", func(t *testing.T) {
		p := plan()
		for i := range p.Buffers {
			if p.Buffers[i].Role == RoleOutput {
				p.Buffers[i].Bytes += 512
			}
		}
		rs := GradedRegions(p)
		if len(rs) != 1 || rs[0].Graded != 4096 || rs[0].Bytes != 4096+512 {
			t.Errorf("regions %+v, want y graded [0,4096) of 4608", rs)
		}
	})

	t.Run("explicit zero field", func(t *testing.T) {
		for _, raw := range []string{
			`{"steps":[{"op":"fill","offset":0}]}`,
			`{"steps":[{"op":"launch","cooperative":false}]}`,
			`{"steps":[{"op":"launch","shared_mem_bytes":0}]}`,
			`{"steps":[{"op":"launch","params":{"fields":[{"offset":0,"kind":"ptr","buffer_offset":0}]}}]}`,
			`{"unreplayable":[]}`,
			`{"steps":[{"op":"launch","cluster":null}]}`,
		} {
			if err := ValidateEncoding([]byte(raw)); err == nil {
				t.Errorf("%s: accepted", raw)
			}
		}
		if err := ValidateEncoding([]byte(`{"steps":[{"op":"launch","params":{"fields":[{"offset":0,"kind":"ptr","buffer":"x"}]}}]}`)); err != nil {
			t.Errorf("a field at offset 0: %v", err)
		}
	})

	t.Run("bundle", func(t *testing.T) {
		tests := []struct {
			name string
			edit func(dir string)
			want string
		}{
			{"forged digest", func(dir string) {
				editJSON(t, filepath.Join(dir, "manifest.json"), func(m map[string]any) { m["plan_sha256"] = "sha256:" + strings.Repeat("0", 64) })
			}, "plan digest"},
			{"explicit zero", func(dir string) {
				editJSON(t, filepath.Join(dir, "plan.json"), func(m map[string]any) { m["steps"].([]any)[0].(map[string]any)["offset"] = 0 })
				repin(t, dir)
			}, "zero value"},
			{"tensor_bytes not the tensor's size", func(dir string) {
				editJSON(t, filepath.Join(dir, "plan.json"), func(m map[string]any) {
					for _, b := range m["buffers"].([]any) {
						if b := b.(map[string]any); b["role"] == "input" {
							b["tensor_bytes"] = 4000
						}
					}
				})
				repin(t, dir)
			}, "tensor_bytes 4000"},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				dir := writeFakeBundle(t)
				tt.edit(dir)
				if _, err := ReadBundle(dir); err == nil || !strings.Contains(err.Error(), tt.want) {
					t.Errorf("err = %v, want %q", err, tt.want)
				}
			})
		}
	})

	t.Run("pointer in a write", func(t *testing.T) {
		// The host table holds the address of x, which moves between the
		// two captures, so the plans differ.
		bundle := func(base, gap uint64) *Bundle {
			c := fakeCapture(base, gap)
			host := make([]byte, 8)
			binary.LittleEndian.PutUint64(host, c.Lines[0].Ptr)
			c.Lines[5] = Line{Seq: 5, Op: "copy", Dir: "h2d", Dst: c.Lines[1].Ptr, Bytes: 8, Hex: hex.EncodeToString(host)}
			b, err := Build(c, fakeSidecar(base, gap), "p")
			if err != nil {
				t.Fatal(err)
			}
			return &Bundle{Plan: b.Plan, Manifest: Manifest{CaptureBases: b.Bases}}
		}
		if err := Compare(bundle(1<<32, 0), bundle(1<<33, 1<<21)); err == nil || !strings.Contains(err.Error(), "plans differ") {
			t.Errorf("err = %v, want plans differ", err)
		}
	})

	t.Run("carveout before the range", func(t *testing.T) {
		c := fakeCapture(1<<32, 0)
		c.Lines = append([]Line{{Seq: -1, Op: "attr", Attr: 9, Value: 50}}, c.Lines...)
		b, err := Build(c, fakeSidecar(1<<32, 0), "p")
		if err != nil {
			t.Fatal(err)
		}
		if b.Plan.Replayable || !contains(b.Plan.Unreplayable, "func_attr_9") {
			t.Errorf("replayable=%v reasons=%v, want func_attr_9", b.Plan.Replayable, b.Plan.Unreplayable)
		}
		c = fakeCapture(1<<32, 0)
		c.Lines = append([]Line{{Seq: -1, Op: "attr", Attr: 8, Value: 65536}}, c.Lines...)
		if b, err := Build(c, fakeSidecar(1<<32, 0), "p"); err != nil || !b.Plan.Replayable {
			t.Errorf("max dynamic shared memory, which replay derives: %v %v", err, b.Plan.Unreplayable)
		}
		c = fakeCapture(1<<32, 0)
		c.Lines = append([]Line{{Seq: -1, Op: "cache"}}, c.Lines...)
		if _, err := Build(c, fakeSidecar(1<<32, 0), "p"); err == nil {
			t.Error("a cache configuration was accepted")
		}
	})

	t.Run("entry in two images", func(t *testing.T) {
		c := fakeCapture(1<<32, 0)
		m := c.Modules["sha256:00"]
		other := &Module{SHA256: "sha256:01", Layout: m.Layout}
		c.Modules[other.SHA256] = other
		c.Entries["k1"] = append(c.Entries["k1"], other)
		if _, err := Build(c, fakeSidecar(1<<32, 0), "p"); err == nil {
			t.Error("an entry two images declare was accepted")
		}
	})
}

func writeFakeBundle(t *testing.T) string {
	t.Helper()
	c, sc := fakeCapture(1<<32, 0), fakeSidecar(1<<32, 0)
	src := t.TempDir()
	for i := range sc.Tensors {
		sc.Tensors[i].File = sc.Tensors[i].Name + ".bin"
		if err := os.WriteFile(filepath.Join(src, sc.Tensors[i].File), make([]byte, sc.Tensors[i].Bytes), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	mod := c.Modules["sha256:00"]
	mod.Bytes = []byte("module image")
	mod.SHA256 = sha256hex(mod.Bytes)
	c.Modules = map[string]*Module{mod.SHA256: mod}
	b, err := Build(c, sc, "p")
	if err != nil {
		t.Fatal(err)
	}
	bd, err := NewBundle(b, c, sc, src)
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(t.TempDir(), "bundle")
	if err := bd.Write(dir); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadBundle(dir); err != nil {
		t.Fatalf("unmutated bundle: %v", err)
	}
	return dir
}

func editJSON(t *testing.T, path string, edit func(map[string]any)) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	edit(m)
	out, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, out, 0o644); err != nil {
		t.Fatal(err)
	}
}

// repin sets the manifest's plan digest to the edited plan's, as a mutant
// that wants to get past the digest check would.
func repin(t *testing.T, dir string) {
	t.Helper()
	var p Plan
	if err := readJSON(filepath.Join(dir, "plan.json"), &p); err != nil {
		t.Fatal(err)
	}
	editJSON(t, filepath.Join(dir, "manifest.json"), func(m map[string]any) { m["plan_sha256"] = p.Digest() })
}

// TestRedactionVector runs SLICE1 §20.5's shared vector against a bundle.
// A bundle records no environment, so the env assertions (values, hashes)
// have nothing to check here; what it must show is that no byte names the
// user, home, host or address, and that a string naming one fails the
// write instead of being written.
func TestRedactionVector(t *testing.T) {
	t.Setenv("HOME", "/home/someone")
	t.Setenv("USER", "someone")
	t.Setenv("LLAMA_MODEL", "/home/someone/models/x.gguf")
	t.Setenv("CUDA_HOME", "/home/someone/cuda-13.5")
	t.Setenv("GPU_LOCK_LABEL", "someone@dgx-someone")
	t.Setenv("LLAMA_URL", "http://someone:pw@10.1.2.3:8080/v1")
	t.Setenv("NSA_DIRECT_MAX_BLOCKS", "16")
	id := Identity{Home: "/home/someone", User: "someone", Host: "dgx-someone.example"}

	bundle := func(note string) (*Bundle, string) {
		c, sc := fakeCapture(1<<32, 0), fakeSidecar(1<<32, 0)
		src := t.TempDir()
		for i := range sc.Tensors {
			sc.Tensors[i].File = sc.Tensors[i].Name + ".bin"
			if err := os.WriteFile(filepath.Join(src, sc.Tensors[i].File), make([]byte, sc.Tensors[i].Bytes), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		mod := c.Modules["sha256:00"]
		mod.Bytes = []byte("module image")
		mod.SHA256 = sha256hex(mod.Bytes)
		c.Modules = map[string]*Module{mod.SHA256: mod}
		c.Dir = "/home/someone/capture"
		b, err := Build(c, sc, "p")
		if err != nil {
			t.Fatal(err)
		}
		if note != "" {
			b.Notes = append(b.Notes, note)
		}
		bd, err := NewBundle(b, c, sc, src)
		if err != nil {
			t.Fatal(err)
		}
		return bd, filepath.Join(t.TempDir(), "bundle")
	}

	bd, dir := bundle("")
	if err := bd.write(dir, id); err != nil {
		t.Fatal(err)
	}
	err := filepath.WalkDir(dir, func(p string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		raw, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		for _, bad := range []string{"someone", "10.1.2.3"} {
			if strings.Contains(string(raw), bad) {
				t.Errorf("%s contains %q", p, bad)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}

	for _, note := range []string{"x-someone-x", "built on DGX-SOMEONE", "from /home/someone/cap"} {
		bd, dir := bundle(note)
		if err := bd.write(dir, id); err == nil || !strings.Contains(err.Error(), "names") {
			t.Errorf("note %q: err = %v, want a refusal", note, err)
		}
		if _, err := os.Stat(dir); !os.IsNotExist(err) {
			t.Errorf("note %q: the refused bundle was left at %s", note, dir)
		}
	}

	for _, f := range []string{"/abs/x.bin", "../x.bin", "tensors/../../x", "~/x.bin", "tensors/./x.bin"} {
		if err := checkFile(f); err == nil {
			t.Errorf("file %q accepted", f)
		}
	}
	if err := checkFile("tensors/x.bin"); err != nil {
		t.Error(err)
	}
}

// TestResidualScope checks what the residual check scans (SLICE1 §20.4):
// a digest is skipped, so a user named in hex letters is not found inside
// one by chance, and a hex payload is decoded, so a path it holds is.
func TestResidualScope(t *testing.T) {
	id := Identity{Home: "/home/fade", User: "fade", Host: "box.example"}
	d := "sha256:00fade" + strings.Repeat("0", 58)
	ok := `{"plan_sha256":"` + d + `","modules":[{"sha256":"` + d + `","file":"modules/` + d[7:] + `.cubin"}],"hex":"0f0a0d0e"}`
	if err := CheckStrings([]byte(ok), id); err != nil {
		t.Errorf("digests holding the user name: %v", err)
	}
	payload := hex.EncodeToString([]byte("/home/someone/x"))
	for _, raw := range []string{
		`{"steps":[{"op":"write","hex":"` + payload + `"}]}`,
		`{"steps":[{"params":{"fields":[{"kind":"bytes_hex","hex":"` + payload + `"}]}}]}`,
	} {
		err := CheckStrings([]byte(raw), Identity{Home: "/home/someone", User: "someone", Host: "dgx-someone.example"})
		if err == nil || !strings.Contains(err.Error(), "names") {
			t.Errorf("%s: err = %v, want a refusal", raw, err)
		}
	}
	if err := CheckStrings([]byte(`{"note":"built by fade"}`), id); err == nil {
		t.Error("a note naming a hex-letter user was accepted")
	}
}
