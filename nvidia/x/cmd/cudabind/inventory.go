package main

import (
	"encoding/json"
	"fmt"
	"io"
	"slices"

	"github.com/tmc/lib/nvidia/internal/libclang"
)

type listing struct {
	File         string
	Line, Column int
	Kind         string
	Name         string
	Signature    string
	Template     bool
	Selected     bool
	Expression   string `json:",omitempty"`
	Alias        string `json:",omitempty"`
}

// listDeclarations runs before binding so declarations with unsupported Go
// types and colliding method names can still be inspected.
func (b *binder) listDeclarations(decls []decl) error {
	for _, d := range decls {
		row, err := b.listing(d.c, d.name)
		if err != nil {
			return err
		}
		switch {
		case d.isVar:
			row.Selected = !b.globalsNone() && (len(b.cfg.globals) == 0 || slices.Contains(b.cfg.globals, d.name))
		case !row.Template:
			row.Selected = !b.kernelsNone() && (len(b.cfg.kernels) == 0 || slices.Contains(b.cfg.kernels, d.name))
		}
		b.m.inventory = append(b.m.inventory, row)
	}
	for i, spec := range b.instSpecs {
		sig := b.instSigs[i]
		if sig == nil {
			return fmt.Errorf("instantiate %s: resolved signature declaration not found", spec.expr)
		}
		tmpl, name, err := b.findTemplate(b.instRefs[i])
		if err != nil {
			return err
		}
		row, err := b.listing(tmpl, name)
		if err != nil {
			return err
		}
		row.Expression, row.Alias = spec.expr, spec.alias
		row.Signature = sig.Type().Canonical().Spelling()
		row.Selected = true
		b.m.inventory = append(b.m.inventory, row)
	}
	return nil
}

func (b *binder) listing(c libclang.Cursor, name string) (listing, error) {
	file, line, col := c.Location()
	file, err := relative(b.cfg.dir, file)
	if err != nil {
		return listing{}, err
	}
	var kind string
	switch {
	case hasAttr(c, libclang.CUDAConstantAttr):
		kind = "__constant__"
	case isTileGlobal(c):
		kind = "__tile_global__"
	case hasAttr(c, libclang.CUDAGlobalAttr):
		kind = "__global__"
	case hasAttr(c, libclang.CUDADeviceAttr):
		kind = "__device__"
	default:
		return listing{}, fmt.Errorf("%s is not a CUDA declaration", name)
	}
	return listing{File: file, Line: line, Column: col, Kind: kind, Name: name, Signature: c.Type().Spelling(), Template: c.Kind() == libclang.FunctionTemplate}, nil
}

func printInventory(w io.Writer, rows []listing, asJSON bool) error {
	if asJSON {
		if rows == nil {
			rows = []listing{}
		}
		enc := json.NewEncoder(w)
		enc.SetEscapeHTML(false)
		return enc.Encode(rows)
	}
	for _, r := range rows {
		status := "excluded"
		if r.Selected {
			status = "selected"
		} else if r.Template {
			status = "template"
		}
		name := r.Name
		if r.Expression != "" {
			name = r.Alias + "=" + r.Expression
		}
		if _, err := fmt.Fprintf(w, "%s:%d:%d\t%s\t%s\t%s\t%s\n", r.File, r.Line, r.Column, status, r.Kind, name, r.Signature); err != nil {
			return err
		}
	}
	return nil
}
