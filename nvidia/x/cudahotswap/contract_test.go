package cudahotswap

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaadmit"
	"github.com/tmc/lib/nvidia/x/cudagraph"
)

// contractPTX wraps body in an entry taking two pointers and a count.
func contractPTX(body string) string {
	return `.version 8.0
.target sm_89
.address_size 64
.visible .entry entry(.param .u64 entry_param_0, .param .u64 entry_param_1, .param .u32 entry_param_2)
{
	.reg .b32 %r<8>;
	.reg .f32 %f<8>;
	.reg .b64 %rd<16>;
	.reg .f64 %fd<4>;
	ld.param.u64 %rd1, [entry_param_0];
	ld.param.u64 %rd2, [entry_param_1];
	cvta.to.global.u64 %rd3, %rd1;
	cvta.to.global.u64 %rd4, %rd2;
	mov.u32 %r1, %tid.x;
	mul.wide.u32 %rd5, %r1, 16;
	add.s64 %rd6, %rd3, %rd5;
	add.s64 %rd7, %rd4, %rd5;
` + body + `
	ret;
}`
}

// scalarPTX is a baseline that reads param 0 one float at a time.
var scalarPTX = contractPTX(`	ld.global.f32 %f1, [%rd6];
	st.global.f32 [%rd7], %f1;`)

// vectorPTX is the vectorized candidate: same ABI, 16-byte accesses.
var vectorPTX = contractPTX(`	ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];
	st.global.v4.f32 [%rd7], {%f1, %f2, %f3, %f4};`)

func TestDeriveContract(t *testing.T) {
	tests := []struct {
		name string
		body string
		want []AlignmentClause
	}{
		{"scalar f32", `ld.global.f32 %f1, [%rd6];`, []AlignmentClause{{0, 4, true}}},
		{"v4 load and store", `ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];
	st.global.v4.f32 [%rd7], {%f1, %f2, %f3, %f4};`, []AlignmentClause{{0, 16, true}, {1, 16, true}}},
		{"widest access wins", `ld.global.f32 %f1, [%rd6];
	ld.global.v2.f32 {%f2, %f3}, [%rd6+8];`, []AlignmentClause{{0, 8, true}}},
		{"constant offset reduces", `ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6+4];`, []AlignmentClause{{0, 4, true}}},
		{"added constant reduces", `add.s64 %rd8, %rd6, 8;
	ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd8];`, []AlignmentClause{{0, 8, true}}},
		{"subtracted constant reduces", `sub.s64 %rd8, %rd6, 4;
	ld.global.v2.f32 {%f1, %f2}, [%rd8];`, []AlignmentClause{{0, 4, true}}},
		{"aligned offset keeps", `ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6+32];`, []AlignmentClause{{0, 16, true}}},
		{"register on the left", `add.s64 %rd8, %rd5, %rd4;
	st.global.v2.f64 [%rd8], {%fd1, %fd2};`, []AlignmentClause{{1, 16, true}}},
		{"mad base", `mad.wide.u32 %rd8, %r1, 16, %rd3;
	ld.global.b128 %rd9, [%rd8];`, []AlignmentClause{{0, 16, true}}},
		{"cp.async source", `cp.async.cg.shared.global [%r2], [%rd6], 16;`, []AlignmentClause{{0, 16, true}}},
		{"cp.async.ca 8", `cp.async.ca.shared.global [%r2], [%rd7], 8;`, []AlignmentClause{{1, 8, true}}},
		{"bulk store destination", `cp.async.bulk.global.shared::cta.bulk_group [%rd7], [%r2], 256;`, []AlignmentClause{{1, 16, true}}},
		{"shared access ignored", `ld.shared.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];`, nil},
		{"loaded pointer not followed", `ld.global.u64 %rd8, [%rd6];
	ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd8];`, []AlignmentClause{{0, 8, true}}},
		{"redefinition ends trace", `mov.u64 %rd6, %rd5;
	ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];`, nil},
		{"no access", ``, nil},
		{"paths merge their offsets", `@%p1 bra $L_a;
	add.s64 %rd8, %rd6, 4;
	bra.uni $L_b;
$L_a:
	mov.u64 %rd8, %rd6;
$L_b:
	ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd8];`, []AlignmentClause{{0, 4, true}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, err := DeriveContract(contractPTX(tt.body), "entry")
			if err != nil {
				t.Fatal(err)
			}
			if c.Kernel != "entry" || !reflect.DeepEqual(c.Alignment, tt.want) {
				t.Errorf("DeriveContract = %+v, want %+v", c.Alignment, tt.want)
			}
		})
	}
	if _, err := DeriveContract(scalarPTX, "missing"); err == nil {
		t.Error("missing entry derived a contract")
	}
}

// contractSlice is a device sub-slice: an address and an element count.
type contractSlice struct {
	ptr driver.DevicePtr
	n   int
}

func (s contractSlice) Ptr() driver.DevicePtr { return s.ptr }
func (s contractSlice) Len() int              { return s.n }

// The aligned-allocation versus misaligned-sub-slice bug: the allocation
// base is 256-byte aligned, so every check of the allocation passes, but a
// sub-slice starting one float in is only 4-byte aligned.
const allocation = driver.DevicePtr(0x7f0000000100)

// output is a separate allocation for the kernels' second, written pointer.
const output = driver.DevicePtr(0x7f0000100000)

func TestCheckContractMisalignedSubSlice(t *testing.T) {
	c, err := DeriveContract(vectorPTX, "entry")
	if err != nil {
		t.Fatal(err)
	}
	out := contractSlice{output, 1024}
	tests := []struct {
		name string
		in   any
		ok   bool
	}{
		{"aligned allocation", contractSlice{allocation, 1024}, true},
		{"aligned sub-slice", contractSlice{allocation + 64, 512}, true},
		{"misaligned sub-slice", contractSlice{allocation + 4, 512}, false},
		{"8-byte sub-slice", contractSlice{allocation + 8, 512}, false},
		{"empty misaligned sub-slice", contractSlice{allocation + 4, 0}, true},
		{"raw pointer", allocation + 4, false},
		{"raw u64", uint64(allocation + 32), true},
		{"not an address", int32(0), false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := CheckContract(c, []any{tt.in, out, uint32(1024)})
			if (err == nil) != tt.ok {
				t.Fatalf("CheckContract = %v, want ok=%v", err, tt.ok)
			}
		})
	}
	err = CheckContract(c, []any{contractSlice{allocation + 4, 512}, out, uint32(1024)})
	var ce *cudaadmit.Refusal
	if !errors.As(err, &ce) || ce.Kind != "alignment" || ce.Param != 0 || !strings.Contains(ce.Reason, "0x7f0000000104 is not 16-byte aligned (derived") {
		t.Fatalf("refusal = %#v", err)
	}
	if o, ok := Classify(err); o != OutcomeContractViolation || !ok {
		t.Fatalf("Classify = %s, %v", o, ok)
	}
	// The scalar baseline accepts the same sub-slice: the refusal is the
	// candidate's, not the binding's.
	base, err := DeriveContract(scalarPTX, "entry")
	if err != nil {
		t.Fatal(err)
	}
	if err := CheckContract(base, []any{contractSlice{allocation + 4, 512}, out, uint32(1024)}); err != nil {
		t.Fatalf("scalar baseline refused a 4-byte aligned sub-slice: %v", err)
	}
	if err := CheckContract(Contract{Kernel: "k", Alignment: []AlignmentClause{{Param: 3, Bytes: 16}}}, []any{out}); err == nil {
		t.Error("clause outside the arguments accepted")
	}
}

// TestGraphPrepareRefusesContractViolation binds a graph node to a
// misaligned sub-slice under a scalar kernel, then offers the vectorized
// candidate. Prepare must refuse it before any node is patched and leave the
// old generation installed and pinned.
func TestGraphPrepareRefusesContractViolation(t *testing.T) {
	for _, tt := range []struct {
		name string
		in   contractSlice
		ok   bool
	}{
		{"misaligned sub-slice", contractSlice{allocation + 4, 512}, false},
		{"aligned sub-slice", contractSlice{allocation + 16, 512}, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			table := new(generationTable)
			old := contractGeneration(t, 1, scalarPTX)
			if _, err := table.publish("kernel", old, 0); err != nil {
				t.Fatal(err)
			}
			r := newGraphRegistry(table)
			installed := map[*cudagraph.Node]driver.Function{}
			r.ops.patch = func(_ *cudagraph.Exec, n *cudagraph.Node, fn driver.Function, _ driver.Dim3, _ []any) error {
				installed[n] = fn
				return nil
			}
			e, s, n := new(cudagraph.Exec), new(cuda.Stream), new(cudagraph.Node)
			args := []any{tt.in, contractSlice{output, 1024}, uint32(512)}
			if _, err := r.bind("kernel", e, n, s, driver.Dims(1, 1, 1), args); err != nil {
				t.Fatal(err)
			}
			candidate := contractGeneration(t, 2, vectorPTX)
			if err := r.checkContract("kernel", candidate.contract); (err == nil) != tt.ok {
				t.Fatalf("checkContract = %v, want ok=%v", err, tt.ok)
			}
			tx, err := r.prepare("kernel", candidate)
			if tt.ok {
				if err != nil || installed[n] != candidate.function {
					t.Fatalf("aligned candidate refused: %v", err)
				}
				if err := tx.abort(); err != nil {
					t.Fatal(err)
				}
			} else {
				var ce *cudaadmit.Refusal
				if !errors.As(err, &ce) || tx != nil {
					t.Fatalf("prepare = %v, %v; want contract refusal", tx, err)
				}
				if installed[n] != old.function || old.pins.Load() != 1 || candidate.pins.Load() != 0 || r.patch != nil {
					t.Fatalf("refusal changed the graph: installed=%d old pins=%d", installed[n], old.pins.Load())
				}
				if err := candidate.owner.Close(); err != nil {
					t.Fatal(err)
				}
			}
			if err := r.close(); err != nil {
				t.Fatal(err)
			}
			if err := table.close(); err != nil {
				t.Fatal(err)
			}
		})
	}
}

// TestPushRefusesContractBeforeLoad pushes the vectorized candidate over a
// graph bound to a misaligned sub-slice. The refusal must come from the
// host-side check: no GPU lease, no load, no patch.
func TestPushRefusesContractBeforeLoad(t *testing.T) {
	for _, tt := range []struct {
		name string
		in   contractSlice
		ok   bool
	}{
		{"misaligned sub-slice", contractSlice{allocation + 4, 512}, false},
		{"aligned sub-slice", contractSlice{allocation + 16, 512}, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ptx := scalarPTX
			l := &serviceLoader{kernel: &serviceKernel{raw: 1}}
			l.compile = func(context.Context, Source) (*Compilation, error) {
				return &Compilation{Entry: "entry", PTX: ptx}, nil
			}
			s, leases := testService(t, l)
			registerService(t, s)
			if _, err := s.SetCheck("kernel", CheckConfig{Checker: func(context.Context, State) error { return nil }}, "check"); err != nil {
				t.Fatal(err)
			}
			var installed []driver.Function
			s.graphs.ops.patch = func(_ *cudagraph.Exec, _ *cudagraph.Node, fn driver.Function, _ driver.Dim3, _ []any) error {
				installed = append(installed, fn)
				return nil
			}
			args := []any{tt.in, contractSlice{output, 1024}, uint32(512)}
			if _, err := s.RegisterGraph(context.Background(), "kernel", new(cudagraph.Exec), new(cudagraph.Node), new(cuda.Stream), driver.Dims(1, 1, 1), args...); err != nil {
				t.Fatal(err)
			}
			ptx = vectorPTX
			l.kernel = &serviceKernel{raw: 2}
			loads, held := l.loads, len(*leases)
			result, err := s.Push(context.Background(), "kernel", Source{Code: "vectorized", Entry: "entry"}, "v4")
			if tt.ok {
				if err != nil || !result.Published || l.loads != loads+1 || installed[len(installed)-1] != 2 {
					t.Fatalf("aligned push: %v, loads=%d, installed=%v", err, l.loads-loads, installed)
				}
			} else {
				var ce *cudaadmit.Refusal
				if !errors.As(err, &ce) || result.Published || result.Report.Outcome != OutcomeContractViolation {
					t.Fatalf("push = %+v, %v; want contract refusal", result, err)
				}
				if l.loads != loads || len(*leases) != held || !reflect.DeepEqual(installed, []driver.Function{1}) {
					t.Fatalf("refused candidate loaded=%d leased=%d installed=%v", l.loads-loads, len(*leases)-held, installed)
				}
			}
			if err := s.Close(context.Background()); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func contractGeneration(t *testing.T, raw driver.Function, ptx string) *generation {
	t.Helper()
	g, _ := testGeneration(t, raw, ".param .u64 a, .param .u64 b, .param .u32 n")
	c, err := DeriveContract(ptx, "entry")
	if err != nil {
		t.Fatal(err)
	}
	g.contract = c
	return g
}

// TestRetainedContractRefusals checks the contracts kept with published
// generations: RegisterGraph refuses arguments the current kernel's
// contract rejects, and Select refuses a retained vectorized version over a
// binding made after it was pushed.
func TestRetainedContractRefusals(t *testing.T) {
	ptx := scalarPTX
	l := &serviceLoader{kernel: &serviceKernel{raw: 1}}
	l.compile = func(context.Context, Source) (*Compilation, error) {
		return &Compilation{Entry: "entry", PTX: ptx}, nil
	}
	s, _ := testService(t, l)
	registerService(t, s)
	if _, err := s.SetCheck("kernel", CheckConfig{Checker: func(context.Context, State) error { return nil }}, "check"); err != nil {
		t.Fatal(err)
	}
	ptx = vectorPTX
	l.kernel = &serviceKernel{raw: 2}
	pushed, err := s.Push(context.Background(), "kernel", Source{Code: "vectorized", Entry: "entry"}, "v4")
	if err != nil || !pushed.Published {
		t.Fatalf("push: %v", err)
	}
	misaligned := []any{contractSlice{allocation + 4, 512}, contractSlice{output, 1024}, uint32(512)}
	var ce *cudaadmit.Refusal
	if _, err := s.RegisterGraph(context.Background(), "kernel", new(cudagraph.Exec), new(cudagraph.Node), new(cuda.Stream), driver.Dims(1, 1, 1), misaligned...); !errors.As(err, &ce) {
		t.Fatalf("bind under vectorized kernel = %v, want contract refusal", err)
	}
	if _, err := s.Revert(context.Background(), "kernel", "scalar"); err != nil {
		t.Fatal(err)
	}
	var installed []driver.Function
	s.graphs.ops.patch = func(_ *cudagraph.Exec, _ *cudagraph.Node, fn driver.Function, _ driver.Dim3, _ []any) error {
		installed = append(installed, fn)
		return nil
	}
	if _, err := s.RegisterGraph(context.Background(), "kernel", new(cudagraph.Exec), new(cudagraph.Node), new(cuda.Stream), driver.Dims(1, 1, 1), misaligned...); err != nil {
		t.Fatalf("bind under scalar kernel: %v", err)
	}
	if _, err := s.Select(context.Background(), "kernel", pushed.Selected.Version, "v4 again"); !errors.As(err, &ce) {
		t.Fatalf("select vectorized over misaligned binding = %v, want contract refusal", err)
	}
	if !reflect.DeepEqual(installed, []driver.Function{1}) {
		t.Fatalf("installed = %v, want only the scalar kernel", installed)
	}
	if err := s.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
}

func TestRegisterGraphRefusesRegisteredContract(t *testing.T) {
	l := &serviceLoader{kernel: &serviceKernel{raw: 1}}
	l.compile = func(context.Context, Source) (*Compilation, error) {
		return &Compilation{Entry: "entry", PTX: vectorPTX}, nil
	}
	s, _ := testService(t, l)
	registerService(t, s)
	s.graphs.ops.patch = func(*cudagraph.Exec, *cudagraph.Node, driver.Function, driver.Dim3, []any) error { return nil }
	for _, tt := range []struct {
		in contractSlice
		ok bool
	}{
		{contractSlice{allocation + 4, 512}, false},
		{contractSlice{allocation + 16, 512}, true},
	} {
		args := []any{tt.in, contractSlice{output, 1024}, uint32(512)}
		_, err := s.RegisterGraph(context.Background(), "kernel", new(cudagraph.Exec), new(cudagraph.Node), new(cuda.Stream), driver.Dims(1, 1, 1), args...)
		var ce *cudaadmit.Refusal
		if tt.ok && err != nil || !tt.ok && !errors.As(err, &ce) {
			t.Errorf("RegisterGraph(0x%x) = %v, want ok=%v", uint64(tt.in.ptr), err, tt.ok)
		}
	}
	if err := s.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
}

func TestDeriveContractAccess(t *testing.T) {
	tests := []struct {
		name string
		body string
		want []AccessClause
	}{
		{"load and store", `ld.global.f32 %f1, [%rd6];
	st.global.f32 [%rd7], %f1;`, []AccessClause{{Param: 0, Read: true, Derived: true}, {Param: 1, Write: true, Derived: true}}},
		{"atom reads and writes", `atom.global.add.f32 %f1, [%rd7], %f2;`, []AccessClause{{Param: 1, Read: true, Write: true, Derived: true}}},
		{"red writes", `red.global.add.f32 [%rd6], %f1;`, []AccessClause{{Param: 0, Write: true, Derived: true}}},
		{"cp.async source reads", `cp.async.cg.shared.global [%r2], [%rd6], 16;`, []AccessClause{{Param: 0, Read: true, Derived: true}}},
		{"bulk store writes", `cp.async.bulk.global.shared::cta.bulk_group [%rd7], [%r2], 256;`, []AccessClause{{Param: 1, Write: true, Derived: true}}},
		{"byte store", `st.global.u8 [%rd7], %r1;`, []AccessClause{{Param: 1, Write: true, Derived: true}}},
		{"shared ignored", `st.shared.f32 [%rd7], %f1;`, nil},
		{"unsized type", `ld.global.e4m3x2 %rs1, [%rd6+2];`, []AccessClause{{Param: 0, Read: true, Derived: true}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, err := DeriveContract(contractPTX(tt.body), "entry")
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(c.Access, tt.want) {
				t.Errorf("Access = %+v, want %+v", c.Access, tt.want)
			}
		})
	}
}

// sizedSlice is a device sub-slice that reports its extent in bytes.
type sizedSlice struct {
	ptr driver.DevicePtr
	n   int // float32 elements
}

func (s sizedSlice) Ptr() driver.DevicePtr { return s.ptr }
func (s sizedSlice) Len() int              { return s.n }
func (s sizedSlice) SizeBytes() uintptr    { return uintptr(4 * s.n) }

func TestCheckContractAlias(t *testing.T) {
	c, err := DeriveContract(vectorPTX, "entry") // reads param 0, writes param 1
	if err != nil {
		t.Fatal(err)
	}
	inPlace, err := c.declare(Contract{Overlap: []OverlapClause{{A: 1, B: 0}}})
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name    string
		c       Contract
		in, out any
		ok      bool
	}{
		{"disjoint allocations", c, sizedSlice{allocation, 256}, sizedSlice{output, 256}, true},
		{"adjacent sub-slices", c, sizedSlice{allocation, 256}, sizedSlice{allocation + 1024, 256}, true},
		{"in place", c, sizedSlice{allocation, 256}, sizedSlice{allocation, 256}, false},
		{"overlapping sub-slices", c, sizedSlice{allocation, 256}, sizedSlice{allocation + 512, 256}, false},
		{"output inside input", c, sizedSlice{allocation, 1024}, sizedSlice{allocation + 1024, 16}, false},
		{"declared in place", inPlace, sizedSlice{allocation, 256}, sizedSlice{allocation, 256}, true},
		{"raw same base", c, allocation, allocation, false},
		{"raw different base", c, allocation, allocation + 1024, true},
		{"empty output", c, sizedSlice{allocation, 256}, sizedSlice{allocation, 0}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := CheckContract(tt.c, []any{tt.in, tt.out, uint32(256)})
			var ce *cudaadmit.Refusal
			if tt.ok && err != nil || !tt.ok && (!errors.As(err, &ce) || ce.Kind != "alias" || ce.Param != 1) {
				t.Fatalf("CheckContract = %v, want ok=%v", err, tt.ok)
			}
		})
	}
	// Two read-only parameters may overlap.
	reads, err := DeriveContract(contractPTX(`ld.global.f32 %f1, [%rd6];
	ld.global.f32 %f2, [%rd7];`), "entry")
	if err != nil {
		t.Fatal(err)
	}
	if err := CheckContract(reads, []any{sizedSlice{allocation, 256}, sizedSlice{allocation, 256}, uint32(1)}); err != nil {
		t.Fatalf("overlapping reads refused: %v", err)
	}
	bad, _ := c.declare(Contract{Overlap: []OverlapClause{{A: 0, B: 5}}})
	if err := CheckContract(bad, []any{sizedSlice{allocation, 256}, sizedSlice{output, 256}, uint32(1)}); err == nil {
		t.Error("overlap clause outside the arguments accepted")
	}
}

// allocSlice is a buffer that knows its allocation, of 4096 bytes at alloc,
// and its size when bytes is nonzero, as cudamem.Slice does.
type allocSlice struct {
	ptr, alloc driver.DevicePtr
	bytes      uintptr
}

func (s allocSlice) Ptr() driver.DevicePtr                  { return s.ptr }
func (s allocSlice) Allocation() (driver.DevicePtr, uint64) { return s.alloc, 4096 }

// sizedAllocSlice is an allocSlice that also reports its size.
type sizedAllocSlice struct{ allocSlice }

func (s sizedAllocSlice) Len() int           { return int(s.bytes) }
func (s sizedAllocSlice) SizeBytes() uintptr { return s.bytes }

// TestCheckContractAliasAllocation checks the alias clause through
// allocation identity. Before it used cudalaunch.ArgRange, the first three
// cases passed: two pointers into one allocation with unknown extents, or a
// raw address inside a sized argument's allocation, were caught only at an
// identical base address.
func TestCheckContractAliasAllocation(t *testing.T) {
	c, err := DeriveContract(vectorPTX, "entry") // reads param 0, writes param 1
	if err != nil {
		t.Fatal(err)
	}
	sized := func(ptr driver.DevicePtr, bytes uintptr) sizedAllocSlice {
		return sizedAllocSlice{allocSlice{ptr: ptr, alloc: allocation, bytes: bytes}}
	}
	tests := []struct {
		name    string
		in, out any
		ok      bool
	}{
		{"unsized views of one allocation", allocSlice{ptr: allocation, alloc: allocation}, allocSlice{ptr: allocation + 512, alloc: allocation}, false},
		{"raw output inside the input", sized(allocation, 1024), allocation + 512, false},
		{"uint64 output inside the input", sized(allocation, 1024), uint64(allocation + 512), false},
		{"uintptr output inside the input", sized(allocation, 1024), uintptr(allocation + 512), false},
		{"raw input below the output", allocation, sized(allocation+1024, 256), false},
		{"raw output past the input", sized(allocation, 256), allocation + 1024, true},
		{"raw output past the allocation", sized(allocation, 4096), allocation + 4096, true},
		{"unsized views of two allocations", allocSlice{ptr: allocation, alloc: allocation}, allocSlice{ptr: output, alloc: output}, true},
		{"raw outside any allocation", output, output + 512, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := CheckContract(c, []any{tt.in, tt.out, uint32(256)})
			var ce *cudaadmit.Refusal
			if tt.ok && err != nil || !tt.ok && (!errors.As(err, &ce) || ce.Kind != "alias" || ce.Param != 1) {
				t.Fatalf("CheckContract = %v, want ok=%v", err, tt.ok)
			}
		})
	}
}

func TestContractDeclare(t *testing.T) {
	c, err := DeriveContract(vectorPTX, "entry")
	if err != nil {
		t.Fatal(err)
	}
	id := ConfigIdentity{Model: "llama-3.1-8b", DType: "bf16", Bucket: "4"}
	d, err := c.declare(Contract{
		Alignment: []AlignmentClause{{Param: 0, Bytes: 32, Derived: true}},
		Access:    []AccessClause{{Param: 0, Write: true, Derived: true}},
		Identity:  id,
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := d.Alignment[len(d.Alignment)-1]; got != (AlignmentClause{0, 32, false}) {
		t.Errorf("declared alignment = %+v, want Derived false", got)
	}
	if got := d.Access[len(d.Access)-1]; got.Derived {
		t.Errorf("declared access = %+v, want Derived false", got)
	}
	if d.Identity != id || len(c.Alignment) != 2 || c.Identity != (ConfigIdentity{}) {
		t.Fatalf("declare changed its receiver or lost identity: %+v / %+v", c, d)
	}
	if _, err := c.declare(Contract{Kernel: "other"}); err == nil {
		t.Error("clauses for another kernel accepted")
	}
}

func TestCheckIdentity(t *testing.T) {
	id := ConfigIdentity{Model: "llama-3.1-8b", DType: "bf16", Bucket: "4"}
	c := Contract{Kernel: "k", Identity: id}
	tests := []struct {
		name string
		c    Contract
		want ConfigIdentity
		ok   bool
	}{
		{"unnamed binding", c, ConfigIdentity{}, true},
		{"unnamed binding, undeclared kernel", Contract{Kernel: "k"}, ConfigIdentity{}, true},
		{"match", c, id, true},
		{"other bucket", c, ConfigIdentity{Model: id.Model, DType: id.DType, Bucket: "8"}, false},
		{"other dtype", c, ConfigIdentity{Model: id.Model, DType: "fp8", Bucket: id.Bucket}, false},
		{"undeclared kernel", Contract{Kernel: "k"}, id, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := CheckIdentity(tt.c, tt.want)
			var ce *cudaadmit.Refusal
			if tt.ok && err != nil || !tt.ok && (!errors.As(err, &ce) || ce.Kind != "identity") {
				t.Fatalf("CheckIdentity = %v, want ok=%v", err, tt.ok)
			}
		})
	}
}

// TestPushRefusesDeclaredClauses registers a kernel for one configuration,
// binds a graph captured for it, and pushes candidates. A candidate declared
// for another bucket, or one updating its graph in place without declaring
// it, is refused before load; the same candidates with the matching identity
// or the overlap declared are published.
func TestPushRefusesDeclaredClauses(t *testing.T) {
	id := ConfigIdentity{Model: "llama-3.1-8b", DType: "bf16", Bucket: "4"}
	b8 := ConfigIdentity{Model: id.Model, DType: id.DType, Bucket: "8"}
	inPlace := []OverlapClause{{A: 0, B: 1}}
	tests := []struct {
		name     string
		inPlace  bool     // bind the same buffer as input and output
		declared Contract // candidate's declared clauses
		ok       bool
	}{
		{"matching identity", false, Contract{Identity: id}, true},
		{"other bucket", false, Contract{Identity: b8}, false},
		{"undeclared identity", false, Contract{}, false},
		{"in place undeclared", true, Contract{Identity: id}, false},
		{"in place declared", true, Contract{Identity: id, Overlap: inPlace}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			l := &serviceLoader{kernel: &serviceKernel{raw: 1}}
			l.compile = func(context.Context, Source) (*Compilation, error) {
				return &Compilation{Entry: "entry", PTX: vectorPTX}, nil
			}
			s, leases := testService(t, l)
			original := Contract{Identity: id}
			if tt.inPlace {
				original.Overlap = inPlace
			}
			if _, err := s.Register(context.Background(), "kernel", Source{Code: "original", Entry: "entry", Contract: original}, "original"); err != nil {
				t.Fatal(err)
			}
			if _, err := s.SetCheck("kernel", CheckConfig{Checker: func(context.Context, State) error { return nil }}, "check"); err != nil {
				t.Fatal(err)
			}
			s.graphs.ops.patchConfig = func(*cudagraph.Exec, *cudagraph.Node, driver.Function, GraphLaunchConfig, []any) error { return nil }
			out := sizedSlice{output, 256}
			if tt.inPlace {
				out = sizedSlice{allocation, 256}
			}
			cfg := GraphLaunchConfig{Grid: driver.Dims(1, 1, 1), Identity: id}
			if _, err := RegisterGraphWithConfig(context.Background(), s, "kernel", new(cudagraph.Exec), new(cudagraph.Node), new(cuda.Stream), cfg, sizedSlice{allocation, 256}, out, uint32(256)); err != nil {
				t.Fatal(err)
			}
			l.kernel = &serviceKernel{raw: 2}
			loads, held := l.loads, len(*leases)
			result, err := s.Push(context.Background(), "kernel", Source{Code: "candidate", Entry: "entry", Contract: tt.declared}, "candidate")
			if tt.ok {
				if err != nil || !result.Published {
					t.Fatalf("push: %v", err)
				}
			} else {
				var ce *cudaadmit.Refusal
				if !errors.As(err, &ce) || result.Published || result.Report.Outcome != OutcomeContractViolation || l.loads != loads || len(*leases) != held {
					t.Fatalf("push = %v, outcome %s, loads +%d; want refusal before load", err, result.Report.Outcome, l.loads-loads)
				}
			}
			if err := s.Close(context.Background()); err != nil {
				t.Fatal(err)
			}
		})
	}
}
