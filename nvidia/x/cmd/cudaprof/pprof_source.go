package main

import (
	"bytes"
	"fmt"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// writeListings gives pprof's source reader the text behind device frames.
// Use private filenames even for debug sections named by a source path.
// SASS lines count instructions within a function, not within a module.
func writeListings(c *cudaprof.Capture, dir string) error {
	type listing struct{ file, function string }
	texts := make(map[listing][]byte)
	add := func(k listing, b []byte) {
		if prev, ok := texts[k]; ok && !bytes.Equal(prev, b) {
			texts[k] = nil
			return
		}
		texts[k] = b
	}
	for _, m := range c.Modules {
		t, err := cudaprof.ModuleInstructions(c, m)
		if err != nil {
			return err
		}
		if t != nil {
			for _, fn := range t.Functions {
				var buf bytes.Buffer
				for _, i := range fn.Instructions {
					fmt.Fprintf(&buf, "/*%04x*/ %s %s %s;\n", i.Address, i.Predicate, i.Opcode, i.Operands)
				}
				add(listing{m.ID + ".sass", fn.Name + ".SASS"}, buf.Bytes())
			}
		}
		image := c.Files[m.Code.CUBIN]
		if len(image) == 0 {
			continue
		}
		f, err := elf.OpenCubin(bytes.NewReader(image))
		if err != nil {
			continue
		}
		for _, s := range f.Sections {
			const prefix = ".nv.tileir.debug_txt."
			if s.Name != ".nv_debug_ptx_txt" && !strings.HasPrefix(s.Name, prefix) {
				continue
			}
			if s.Size > uint64(len(image)) {
				continue
			}
			data, err := s.Data()
			if err != nil {
				return err
			}
			if s.Name == ".nv_debug_ptx_txt" {
				add(listing{m.ID + ".ptx", ""}, bytes.ReplaceAll(data, []byte{0}, []byte{'\n'}))
			} else {
				add(listing{strings.TrimPrefix(s.Name, prefix), ""}, bytes.TrimRight(data, "\x00"))
			}
		}
	}
	paths := make(map[listing]string)
	for _, fn := range c.Profile.Function {
		k := listing{file: fn.Filename}
		ext := ".tileir"
		switch {
		case strings.HasSuffix(fn.Name, ".SASS"):
			k.function = fn.Name
			ext = ".sass"
		case strings.HasSuffix(fn.Name, ".PTX"):
			ext = ".ptx"
		case strings.HasSuffix(fn.Name, ".TileIR"), strings.HasSuffix(fn.Name, ".TILEIR"):
		default:
			continue
		}
		if k.file == "" || len(texts[k]) == 0 {
			continue
		}
		if paths[k] == "" {
			f, err := os.CreateTemp(dir, "device-*"+ext)
			if err != nil {
				return err
			}
			_, err = f.Write(texts[k])
			closeErr := f.Close()
			if err != nil {
				return err
			}
			if closeErr != nil {
				return closeErr
			}
			paths[k] = f.Name()
		}
		fn.Filename = paths[k]
	}
	return nil
}
