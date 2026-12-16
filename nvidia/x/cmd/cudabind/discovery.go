package main

import (
	"crypto/sha256"
	"os"
	"slices"

	"github.com/tmc/lib/nvidia/internal/libclang"
)

type insertion struct {
	pos  int
	text string
}

type projection struct {
	spans      [][2]int
	insertions []insertion
	digest     [32]byte
	text       string
}

// discoverDevice uses a preliminary translation unit to find the local
// include graph and declarations carrying CUDA attributes. Host declarations
// may be ill-formed without the host SDK. Only the second parse, of the
// projected sources, supplies binding types and must be free of errors.
func discoverDevice(lib *libclang.Library, cfg *config, args []string, mainPath, src string) (map[string]projection, error) {
	tu, _, err := parseWithArchFallback(lib, mainPath, args, cfg.arch, nil)
	if err != nil {
		return nil, err
	}
	defer tu.Close()

	device := make(map[string][]int)
	var walk func(libclang.Cursor)
	walk = func(parent libclang.Cursor) {
		for _, c := range parent.Children() {
			switch c.Kind() {
			case libclang.Namespace, libclang.LinkageSpec:
				walk(c)
			case libclang.FunctionDecl, libclang.FunctionTemplate, libclang.VarDecl:
				path, offset := c.Expansion()
				if path == "" {
					continue
				}
				if _, err := relative(cfg.dir, path); err != nil {
					continue
				}
				if hasAttr(c, libclang.CUDAGlobalAttr) || hasAttr(c, libclang.CUDADeviceAttr) || hasAttr(c, libclang.CUDAConstantAttr) {
					device[path] = append(device[path], offset)
				}
			}
		}
	}
	walk(tu.Cursor())
	files := make(map[string]projection)
	for _, path := range append(tu.Files(), mainPath) {
		name, err := relative(cfg.dir, path)
		if err != nil {
			continue
		}
		if _, ok := files[name]; ok {
			continue
		}
		raw := src
		if name != cfg.file {
			data, err := os.ReadFile(path)
			if err != nil {
				return nil, err
			}
			raw = string(data)
		}
		offsets := device[path]
		slices.Sort(offsets)
		p := filterCUDA(raw, offsets)
		p.digest = sha256.Sum256([]byte(raw))
		files[name] = p
	}
	return files, nil
}
