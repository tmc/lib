package main

import (
	"errors"
	"flag"
	"fmt"
	"go/build/constraint"
	"io"
	"log"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/cmd/cudabind/internal/loadinlinecmd"
)

// config is what the flags ask for.
type config struct {
	list, json    bool
	file          string // the CUDA source, relative to dir
	dir           string // the package directory
	output        string // the Go file, relative to dir
	outputKind    string // auto, ptx, cubin, tileir, ptx-tileir
	tile          bool   // enable CUDA 13.5 TileIR compilation
	build         string // normalized Go build constraint
	cuptiTest     bool   // emit companion CUPTI step-attribution test file
	pkg           string
	typeName      string
	prefix        string
	includes      []string // relative to dir
	defines       []string
	nvrtcFlags    []string
	instantiates  []string
	unions        []string
	nullable      []string
	std           string
	defaultDevice bool
	deviceOnly    bool
	kernels       []string
	globals       []string
	macros        []string
	shared        []string
	allowFPAtomic []string
	arch          string
	libclang      string
	args          []string // the command line, for the generated header
}

func main() {
	if len(os.Args) > 1 && os.Args[1] == "loadinline" {
		os.Exit(loadinlinecmd.Run(os.Args[2:]))
	}
	log.SetFlags(0)
	log.SetPrefix("cudabind: ")
	cfg, err := newConfig(os.Args[1:])
	if errors.Is(err, flag.ErrHelp) {
		os.Exit(2)
	}
	if err != nil {
		log.Fatal(err)
	}
	if err := run(cfg); err != nil {
		log.Fatal(err)
	}
}

// newConfig returns the configuration the command line args ask for.
func newConfig(args []string) (*config, error) {
	cfg := &config{args: args}
	fs := flag.NewFlagSet("cudabind", flag.ContinueOnError)
	repeated := func(name, usage string, p *[]string) {
		fs.Func(name, usage, func(s string) error { *p = append(*p, s); return nil })
	}
	list := func(name, usage string, p *[]string) {
		fs.Func(name, usage, func(s string) error {
			items, err := splitCommaList(s)
			if err != nil {
				return fmt.Errorf("-%s: %w", name, err)
			}
			*p = items
			return nil
		})
	}
	fs.Func("build", "Go build constraint for all generated files", func(s string) error {
		if strings.ContainsAny(s, "\r\n") {
			return errors.New("build constraint must fit on one line")
		}
		expr, err := constraint.Parse("//go:build " + s)
		if err != nil {
			return err
		}
		cfg.build = expr.String()
		return nil
	})
	fs.BoolVar(&cfg.list, "list", false, "list CUDA declarations without generating Go files")
	fs.BoolVar(&cfg.json, "json", false, "print -list as JSON")
	fs.StringVar(&cfg.typeName, "type", "", "Go type of the loaded module")
	fs.StringVar(&cfg.prefix, "prefix", "", "prefix of the Go names of C structs")
	fs.StringVar(&cfg.output, "o", "", "output `file` (default file.cu.gen.go)")
	fs.StringVar(&cfg.outputKind, "output", "auto", "NVRTC output `format`: auto, ptx, cubin, tileir, or ptx-tileir")
	fs.BoolVar(&cfg.tile, "tile", false, "enable CUDA 13.5 TileIR compilation (with -output=auto: tileir if only __tile_global__, else ptx-tileir)")
	fs.BoolVar(&cfg.cuptiTest, "cuptitest", false, "emit companion CUPTI step-attribution and graph-node test file")
	repeated("I", "include `dir`, repeatable", &cfg.includes)
	repeated("D", "macro `name[=value]`, repeatable", &cfg.defines)
	repeated("nvrtc-flag", "NVRTC compiler `flag` (such as --use_fast_math), repeatable", &cfg.nvrtcFlags)
	repeated("nullable", "allow a null pointer for `kernel.param`, repeatable", &cfg.nullable)
	repeated("union", "represent a union by a full-size unsigned array `Type.member`, repeatable", &cfg.unions)
	repeated("instantiate", "template specialization `[alias=]tmpl<args>`, repeatable", &cfg.instantiates)
	fs.StringVar(&cfg.std, "std", "", "C++ standard, such as c++20")
	fs.BoolVar(&cfg.defaultDevice, "default-device", false, "compile unannotated functions as device functions")
	fs.BoolVar(&cfg.deviceOnly, "device-only", false, "elide host-only includes, functions, records, and globals in memory before NVRTC compile")
	list("kernels", "comma-separated kernels to bind, or none for only -instantiate (default all)", &cfg.kernels)
	list("globals", "comma-separated variables to bind, or none (default all)", &cfg.globals)
	list("macros", "comma-separated macros to bind, or none (default all that are numbers)", &cfg.macros)
	list("shared", "comma-separated kernels that take dynamic shared memory, *, or auto", &cfg.shared)
	list("allow-fp-atomic", "comma-separated kernels allowlisted for SASS floating-point atomics, or *", &cfg.allowFPAtomic)
	fs.StringVar(&cfg.arch, "arch", "sm_80", "architecture clang parses for")
	fs.StringVar(&cfg.libclang, "libclang", os.Getenv("CUDABIND_LIBCLANG"), "`path` of libclang")
	fs.Usage = func() {
		fmt.Fprintf(fs.Output(), "usage: cudabind (-type name | -list) [flags] file.cu\n")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return nil, err
	}
	if cfg.list && len(cfg.nullable) > 0 {
		return nil, fmt.Errorf("-nullable cannot be used with -list")
	}
	if cfg.json && !cfg.list {
		return nil, fmt.Errorf("-json requires -list")
	}
	if fs.NArg() != 1 || !cfg.list && cfg.typeName == "" {
		fs.Usage()
		return nil, flag.ErrHelp
	}
	switch cfg.outputKind {
	case "auto", "ptx", "cubin", "tileir", "ptx-tileir":
	default:
		return nil, fmt.Errorf("invalid -output %q: want auto, ptx, cubin, tileir, or ptx-tileir", cfg.outputKind)
	}
	if cfg.tile && (cfg.outputKind == "ptx" || cfg.outputKind == "cubin") {
		return nil, fmt.Errorf("-tile cannot combine with -output=%s; use -output=auto, tileir, or ptx-tileir", cfg.outputKind)
	}
	for _, f := range cfg.nvrtcFlags {
		if err := validateNVRTCFlag(f); err != nil {
			return nil, err
		}
	}
	for _, inst := range cfg.instantiates {
		if _, err := parseInstantiateSpec(inst); err != nil {
			return nil, fmt.Errorf("-instantiate: %w", err)
		}
	}
	cfg.file = fs.Arg(0)
	if cfg.output == "" {
		cfg.output = cfg.file + ".gen.go"
	}
	var err error
	if cfg.dir, err = filepath.Abs(filepath.Dir(cfg.output)); err != nil {
		return nil, err
	}
	cfg.output = filepath.Base(cfg.output)
	cfg.pkg = os.Getenv("GOPACKAGE")
	if cfg.pkg == "" {
		cfg.pkg = filepath.Base(cfg.dir)
	}
	return cfg, nil
}

// run parses cfg.file and writes the binding and its test.
func run(cfg *config) error {
	return runTo(cfg, os.Stdout)
}

func runTo(cfg *config, stdout io.Writer) error {
	var err error
	if cfg.file, err = relative(cfg.dir, cfg.file); err != nil {
		return err
	}
	for i, dir := range cfg.includes {
		if cfg.includes[i], err = relative(cfg.dir, dir); err != nil {
			return err
		}
	}
	m, err := parse(cfg)
	if err != nil {
		return err
	}
	if cfg.list {
		return printInventory(stdout, m.inventory, cfg.json)
	}
	if err := validateNullable(cfg, m); err != nil {
		return err
	}
	src, test, err := generate(cfg, m)
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(cfg.dir, cfg.output), src, 0o666); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(cfg.dir, testName(cfg.output)), test, 0o666); err != nil {
		return err
	}
	if cfg.cuptiTest {
		cuptiTest, err := generateCuptiTest(cfg, m)
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(cfg.dir, cuptiTestName(cfg.output)), cuptiTest, 0o666); err != nil {
			return err
		}
	}
	return nil
}

// relative returns path relative to dir, which must contain it, since the
// generated file embeds it.
func relative(dir, path string) (string, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	rel, err := filepath.Rel(dir, abs)
	if err != nil || !filepath.IsLocal(rel) {
		return "", fmt.Errorf("%s is outside %s, so cannot be embedded", path, dir)
	}
	return filepath.ToSlash(rel), nil
}

// testName returns the name of the test file generated beside output.
func testName(output string) string {
	return strings.TrimSuffix(output, ".go") + "_test.go"
}

// cuptiTestName returns the name of the companion CUPTI attribution test file
// generated beside output when -cuptitest is enabled.
func cuptiTestName(output string) string {
	return strings.TrimSuffix(output, ".go") + "_cuptitest_test.go"
}

// resolveOutputKind resolves the NVRTC output format from cfg and the bound
// kernels of m. When -output=auto and either -tile is set or any bound kernel
// is __tile_global__, it resolves to "ptx-tileir" if any SIMT (__global__)
// kernel is also bound, and "tileir" otherwise.
func resolveOutputKind(cfg *config, m *module) (string, error) {
	kind := cfg.outputKind
	if kind == "" {
		kind = "auto"
	}
	switch kind {
	case "auto", "ptx", "cubin", "tileir", "ptx-tileir":
	default:
		return "", fmt.Errorf("invalid -output %q: want auto, ptx, cubin, tileir, or ptx-tileir", kind)
	}
	if cfg.tile && (kind == "ptx" || kind == "cubin") {
		return "", fmt.Errorf("-tile cannot combine with -output=%s; use -output=auto, tileir, or ptx-tileir", kind)
	}
	var hasTile, hasSIMT bool
	for _, k := range m.kernels {
		if k.tile {
			hasTile = true
		} else {
			hasSIMT = true
		}
	}
	if kind == "auto" {
		if cfg.tile || hasTile {
			if hasSIMT {
				return "ptx-tileir", nil
			}
			return "tileir", nil
		}
		return "auto", nil
	}
	if hasTile && (kind == "ptx" || kind == "cubin") {
		for _, k := range m.kernels {
			if k.tile {
				return "", fmt.Errorf("kernel %s is __tile_global__ and requires -output=tileir or -output=ptx-tileir (got -output=%s)", k.name, kind)
			}
		}
	}
	if hasSIMT && kind == "tileir" {
		for _, k := range m.kernels {
			if !k.tile {
				if hasTile {
					return "", fmt.Errorf("kernel %s is SIMT (__global__) and cannot be compiled with -output=tileir; use -output=ptx-tileir or -output=auto", k.name)
				}
				return "", fmt.Errorf("kernel %s is SIMT (__global__) and cannot be compiled with -output=tileir; use -output=ptx, -output=cubin, or -output=auto", k.name)
			}
		}
	}
	return kind, nil
}
