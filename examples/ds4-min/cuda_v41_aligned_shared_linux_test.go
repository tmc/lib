//go:build linux

package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"sync"
	"testing"

	"github.com/tmc/lib/examples/ds4-min/dsv41"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// This root owns every dependency, including the foundation. On uncertain
// drain, neither child cleanup nor parent cleanup may proceed independently.
type v41AlignedTestRoot struct {
	drain func() error
	steps []func() error
	next  int
}

var v41AlignedRetained struct {
	sync.Mutex
	roots []*v41AlignedTestRoot
}

func (r *v41AlignedTestRoot) Close() error {
	if r.next == len(r.steps) {
		return nil
	}
	if err := r.drain(); err != nil {
		return err
	}
	for r.next < len(r.steps) {
		if err := r.steps[r.next](); err != nil {
			return err
		}
		r.next++
	}
	return nil
}

type v41AlignedTestOperands struct {
	free []func() error
	next int
}

func (o *v41AlignedTestOperands) Close() error {
	for o.next < len(o.free) {
		if err := o.free[o.next](); err != nil {
			return err
		}
		o.next++
	}
	return nil
}

func TestCUDAV41AlignedOperandCustody(t *testing.T) {
	for _, failed := range []int{0, 1, 2} {
		t.Run(fmt.Sprint(failed), func(t *testing.T) {
			fail := true
			var calls [3]int
			o := &v41AlignedTestOperands{}
			for i := range calls {
				i := i
				o.free = append(o.free, func() error {
					if i == failed && fail {
						return errors.New("injected operand free")
					}
					calls[i]++
					if calls[i] != 1 {
						return errors.New("operand freed twice")
					}
					return nil
				})
			}
			drains, parent := 0, 0
			r := &v41AlignedTestRoot{drain: func() error { drains++; return nil }, steps: []func() error{o.Close, func() error { parent++; return nil }}}
			for n := 0; n < 2; n++ {
				if r.Close() == nil || parent != 0 || o.next != failed {
					t.Fatal("partial operand failure lost custody")
				}
			}
			fail = false
			if err := r.Close(); err != nil {
				t.Fatal(err)
			}
			before := drains
			if err := o.Close(); err != nil {
				t.Fatalf("completed operands repeated release: %v", err)
			}
			if o.next != len(o.free) || calls != [3]int{1, 1, 1} {
				t.Fatal("completed operands lost release cursor")
			}
			if err := r.Close(); err != nil {
				t.Fatal(err)
			}
			if drains != before || parent != 1 || calls != [3]int{1, 1, 1} {
				t.Fatal("completed root drained or repeated operand release")
			}
		})
	}
}

func TestCUDAV41AlignedTestRootCustody(t *testing.T) {
	for _, failure := range []string{"drain", "child"} {
		t.Run(failure, func(t *testing.T) {
			fail := true
			child, parent := 0, 0
			r := &v41AlignedTestRoot{drain: func() error {
				if failure == "drain" && fail {
					return errors.New("injected drain")
				}
				return nil
			}}
			r.steps = []func() error{func() error {
				if failure == "child" && fail {
					return errors.New("injected child")
				}
				child++
				return nil
			}, func() error { parent++; return nil }}
			for i := 0; i < 2; i++ {
				if r.Close() == nil || child != 0 || parent != 0 || r.next != 0 {
					t.Fatal("failed dependency released parent custody")
				}
			}
			fail = false
			if err := r.Close(); err != nil {
				t.Fatal(err)
			}
			if err := r.Close(); err != nil {
				t.Fatal(err)
			}
			if child != 1 || parent != 1 || r.next != 2 {
				t.Fatal("custody retry did not release exactly once")
			}
		})
	}
}

func TestCUDAV41AlignedMatrixOwnership(t *testing.T) {
	m := &cudaV41AlignedMatrix{users: 1, ready: true}
	if err := m.Close(); err == nil || m.closing || !m.ready {
		t.Fatal("live evaluator did not preserve matrix admission")
	}
	m.users = 0
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := m.NewEvaluator(); err == nil {
		t.Fatal("closed matrix admitted evaluator")
	}
	var absent *cudaV41AlignedMatrix
	if _, err := absent.NewEvaluator(); err == nil {
		t.Fatal("nil matrix admitted evaluator")
	}
}

// This supplements, rather than replaces, every original full-shape literal-C
// value gate. It checks two real request workspaces over one device artifact.
func TestCUDAV41AlignedMatrixInterleave(t *testing.T) {
	if os.Getenv("DS4_CUDA_V41_OPS_GATE") != "1" {
		t.Skip("opt-in V4.1 CUDA gate")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("gpu-lock required")
	}
	capture := newV41AlignedCapture(t)
	capture.save(t, "compiled-source", []byte(cudaV41AlignedQ8Source))
	var r *cudaFoundation
	var dev *cuda.Device
	var matrix *cudaV41AlignedMatrix
	var a, b *cudaV41AlignedQ8
	var rawDevice cudamem.Slice[byte]
	var floats []cudamem.Slice[float32]
	operands := &v41AlignedTestOperands{}
	root := &v41AlignedTestRoot{drain: func() error {
		if r == nil {
			return nil
		}
		return r.device.WithContext(func() error { return syncStream(r.stream()) })
	}}
	root.steps = []func() error{
		func() error { return a.Close() },
		func() error { return b.Close() },
		func() error { return matrix.Close() },
		operands.Close,
		func() error {
			if r != nil {
				return r.Close()
			}
			if dev != nil {
				return dev.Close()
			}
			return nil
		},
	}
	// Registered before acquisition, including nonnil partial results.
	t.Cleanup(func() {
		if err := root.Close(); err != nil {
			v41AlignedRetained.Lock()
			v41AlignedRetained.roots = append(v41AlignedRetained.roots, root)
			v41AlignedRetained.Unlock()
			t.Error(err)
		}
	})
	var err error
	dev, err = cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	r = &cudaFoundation{device: dev}
	r.name, err = dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	r.major, r.minor, err = dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("synthetic foundation on %q sm_%d%d", r.name, r.major, r.minor)
	const k, m = 5120, 1280
	const blocks = k / 32
	raw := make([]byte, blocks*m*34)
	for row := 0; row < m; row++ {
		for block := 0; block < blocks; block++ {
			p := (row*blocks + block) * 34
			binary.LittleEndian.PutUint16(raw[p:], 0x2400)
			for j := 0; j < 32; j++ {
				raw[p+2+j] = byte(int8((row*3+block*5+j*7)%31 - 15))
			}
		}
	}
	capture.save(t, "input-weight-q8_0", raw)
	rawDevice, err = cudamem.Alloc[byte](r.device, len(raw))
	operands.free = append(operands.free, func() error { return rawDevice.Free() })
	if err != nil {
		t.Fatal(err)
	}
	if err := rawDevice.CopyFromHost(raw); err != nil {
		t.Fatal(err)
	}
	d := dsv41.TensorDescriptor{Name: "blk.0.attn_q_a.weight", Encoding: 8, Bytes: int64(len(raw)), Dimensions: []uint64{k, m}}
	matrix, err = newCUDAV41AlignedMatrix(r, cudaV41Layer0Q8Weight{d, rawDevice})
	if err != nil {
		t.Fatal(err)
	}
	a, err = matrix.NewEvaluator()
	if err != nil {
		t.Fatal(err)
	}
	b, err = matrix.NewEvaluator()
	if err != nil {
		t.Fatal(err)
	}
	if a.module != b.module || a.aligned.Ptr() != b.aligned.Ptr() || a.matrix != matrix || b.matrix != matrix {
		t.Fatal("matrix artifact duplicated")
	}
	if a.activation.Ptr() == b.activation.Ptr() || a.activation.Ptr() == matrix.aligned.Ptr() || b.activation.Ptr() == matrix.aligned.Ptr() {
		t.Fatal("request activation aliases")
	}
	artifact := make([]byte, matrix.aligned.Len())
	if err := matrix.aligned.CopyToHost(artifact); err != nil {
		t.Fatal(err)
	}
	capture.save(t, "shared-artifact", artifact)
	xs := [2][]float32{make([]float32, k), make([]float32, k)}
	var input [2]cudamem.Slice[float32]
	var output [2]cudamem.Slice[float32]
	var refs [2][]float32
	var packs [2][]byte
	for n := range xs {
		for block := 0; block < blocks; block++ {
			for j := 0; j < 32; j++ {
				xs[n][block*32+j] = float32((j*7+block*3+n*11)%31 - 15)
			}
			xs[n][block*32] = 127
			xs[n][block*32+31] = -127
		}
		packs[n], _ = v41AlignedActivationReference(xs[n])
		refs[n], _ = v41AlignedOutputReference(raw, packs[n], k, m)
		capture.save(t, fmt.Sprintf("request-%d-input", n), xs[n])
		capture.save(t, fmt.Sprintf("request-%d-reference-activation", n), packs[n])
		capture.save(t, fmt.Sprintf("request-%d-reference-output", n), refs[n])
		input[n], err = cudamem.Alloc[float32](r.device, k)
		floats = append(floats, input[n])
		i := len(floats) - 1
		operands.free = append(operands.free, func() error { return floats[i].Free() })
		if err != nil {
			t.Fatal(err)
		}
		output[n], err = cudamem.Alloc[float32](r.device, m)
		floats = append(floats, output[n])
		j := len(floats) - 1
		operands.free = append(operands.free, func() error { return floats[j].Free() })
		if err != nil {
			t.Fatal(err)
		}
		if err := input[n].CopyFromHost(xs[n]); err != nil {
			t.Fatal(err)
		}
	}
	evals := [2]*cudaV41AlignedQ8{a, b}
	for round := 0; round < 2; round++ {
		for _, n := range []int{0, 1, 1, 0} {
			if err := evals[n].Eval(output[n], input[n]); err != nil {
				t.Fatal(err)
			}
			got := make([]float32, m)
			if err := output[n].CopyToHost(got); err != nil {
				t.Fatal(err)
			}
			packed := make([]byte, evals[n].activation.Len())
			if err := evals[n].activation.CopyToHost(packed); err != nil {
				t.Fatal(err)
			}
			// Sequence names are unique even for the repeated middle request.
			capture.save(t, fmt.Sprintf("round-%d-request-%d-output-%d", round, n, len(capture.files)), got)
			capture.save(t, fmt.Sprintf("round-%d-request-%d-activation-%d", round, n, len(capture.files)), packed)
			if !bytes.Equal(packed, packs[n]) {
				t.Fatal("request activation differs")
			}
			for i, v := range got {
				if math.Float32bits(v) != math.Float32bits(refs[n][i]) {
					t.Fatalf("interleave output differs at %d", i)
				}
			}
		}
	}
	if err := matrix.Close(); err == nil {
		t.Fatal("matrix freed with live evaluators")
	}
	// A real post-quantizer launch failure must not invalidate B or its matrix.
	f := a.matvec
	a.matvec = 0
	err = a.Eval(output[0], input[0])
	a.matvec = f
	if err == nil || a.valid || !b.valid || !matrix.ready {
		t.Fatal("failure crossed evaluator boundary")
	}
	if err := b.Eval(output[1], input[1]); err != nil {
		t.Fatal(err)
	}
	if err := a.Reset(); err != nil {
		t.Fatal(err)
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	if err := matrix.Close(); err == nil {
		t.Fatal("matrix freed with remaining evaluator")
	}
	if err := b.Eval(output[1], input[1]); err != nil {
		t.Fatal(err)
	}
	final := make([]float32, m)
	if err := output[1].CopyToHost(final); err != nil {
		t.Fatal(err)
	}
	capture.save(t, "remaining-request-output", final)
	for i, v := range final {
		if math.Float32bits(v) != math.Float32bits(refs[1][i]) {
			t.Fatalf("remaining evaluator differs at %d", i)
		}
	}
	if err := b.Close(); err != nil {
		t.Fatal(err)
	}
	after := make([]byte, matrix.aligned.Len())
	if err := matrix.aligned.CopyToHost(after); err != nil {
		t.Fatal(err)
	}
	capture.save(t, "artifact-after-evaluators", after)
	if !bytes.Equal(after, artifact) {
		t.Fatal("immutable artifact changed")
	}
	if err := matrix.Close(); err != nil {
		t.Fatal(err)
	}
	if matrix.module != 0 || matrix.aligned.Ptr() != 0 || matrix.users != 0 {
		t.Fatal("matrix resources retained")
	}
	if _, err := matrix.NewEvaluator(); err == nil {
		t.Fatal("closed matrix reused")
	}
}
