package tileir_test

import (
	"bytes"
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestASTBytecodeFloatArithAndCompare(t *testing.T) {
	ops := []struct {
		op    string
		arity int
		attrs string
		isCmp bool
	}{
		{op: "cuda_tile.absf", arity: 1},
		{op: "cuda_tile.negf", arity: 1},
		{op: "cuda_tile.addf", arity: 2, attrs: "{rounding_mode = nearest_even}"},
		{op: "cuda_tile.subf", arity: 2, attrs: "{rounding_mode = nearest_even}"},
		{op: "cuda_tile.mulf", arity: 2, attrs: "{rounding_mode = nearest_even}"},
		{op: "cuda_tile.divf", arity: 2, attrs: "{rounding_mode = nearest_even}"},
		{op: "cuda_tile.maxf", arity: 2},
		{op: "cuda_tile.minf", arity: 2},
		{op: "cuda_tile.remf", arity: 2},
		{op: "cuda_tile.fma", arity: 3, attrs: "{rounding_mode = nearest_even}"},
		{op: "cuda_tile.cmpf", arity: 2, attrs: "{comparison_predicate = greater_than, comparison_ordering = ordered}", isCmp: true},
	}

	types := []struct {
		name       string
		elem       tileir.Type
		wantReject bool
	}{
		{name: "f16", elem: tileir.Float16},
		{name: "bf16", elem: tileir.BFloat16},
		{name: "f32", elem: tileir.Float32},
		{name: "f64", elem: tileir.Float64},
		{name: "i32", elem: tileir.Int32, wantReject: true},
		{name: "tf32", elem: tileir.TFloat32, wantReject: true},
		{name: "f8E4M3FN", elem: tileir.Float8E4M3, wantReject: true},
		{name: "f8E5M2", elem: tileir.Float8E5M2, wantReject: true},
		{name: "f8E8M0FNU", elem: tileir.Float8E8M0, wantReject: true},
		{name: "f4E2M1FN", elem: tileir.Float4E2M1, wantReject: true},
	}

	shape := []int64{2}
	argNames := []string{"%a", "%b", "%c"}

	for _, spec := range ops {
		for _, typ := range types {
			t.Run(spec.op+"/"+typ.name, func(t *testing.T) {
				inTile := tileir.NewTile(shape, typ.elem)
				resTile := inTile
				if spec.isCmp {
					resTile = tileir.NewTile(shape, tileir.Int1)
				}
				var params []*tileir.Param
				var operands []string
				for i := range spec.arity {
					params = append(params, &tileir.Param{Name: argNames[i], TypeVal: inTile})
					operands = append(operands, argNames[i])
				}
				m := &tileir.Module{
					Functions: []*tileir.Function{{
						Name:    "k",
						Params:  params,
						Returns: []string{resTile.String()},
						Operations: []*tileir.Operation{
							{
								OpCode:     spec.op,
								Results:    []string{"%r"},
								Operands:   operands,
								TypeVal:    resTile,
								Attributes: spec.attrs,
							},
							{OpCode: "cuda_tile.return", Operands: []string{"%r"}},
						},
					}},
				}

				data, err := m.EncodeBytecode()
				if typ.wantReject {
					if data != nil || !errors.Is(err, tileir.ErrUnsupportedASTEncoding) {
						t.Fatalf("encoded %x, err=%v; want ErrUnsupportedASTEncoding", data, err)
					}
					return
				}
				if err != nil {
					t.Fatalf("EncodeBytecode: %v", err)
				}
				dec, err := tileir.DecodeBytecodeBytes(data)
				if err != nil {
					t.Fatalf("DecodeBytecodeBytes: %v", err)
				}
				round, err := dec.ToModule().EncodeBytecode()
				if err != nil || !bytes.Equal(data, round) {
					t.Fatalf("round trip mismatch: err=%v", err)
				}
			})
		}
	}
}
