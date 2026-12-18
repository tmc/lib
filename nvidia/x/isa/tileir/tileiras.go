package tileir

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudatool"
)

// Magic header identifying Tile IR bytecode.
var bytecodeMagic = []byte{0x7F, 'T', 'i', 'l', 'e', 'I', 'R', 0x00}

// ErrNotFound is returned when tileiras or tileirdisasm cannot be located in PATH or standard CUDA directories.
var ErrNotFound = errors.New("tileir: executable not found in PATH or standard CUDA directories")

// ErrArchSuffix is returned when a GPU name carries an architecture-specific suffix,
// such as "sm_121a". tileiras --gpu-name rejects the suffixed spelling even though
// ptxas and nvdisasm require it; drop the suffix ("sm_121").
var ErrArchSuffix = errors.New("tileiras: --gpu-name does not accept an architecture-specific suffix")

// archSuffix reports whether name is an "sm_" architecture name carrying a
// trailing feature suffix, e.g. "sm_121a", and returns the unsuffixed name.
// Such names are rejected by tileiras --gpu-name, and their numeric part is
// also what buildFatbinary passes to fatbinary as sm=.
func archSuffix(name string) (base string, ok bool) {
	digits, ok := strings.CutPrefix(name, "sm_")
	if !ok {
		return "", false
	}
	n := 0
	for n < len(digits) && digits[n] >= '0' && digits[n] <= '9' {
		n++
	}
	if n == 0 || n == len(digits) {
		return "", false
	}
	return name[:len("sm_")+n], true
}

// IsBytecode reports whether data starts with the Tile IR bytecode magic number.
func IsBytecode(data []byte) bool {
	return bytes.HasPrefix(data, bytecodeMagic)
}

// Option configures execution of the tileiras assembler.
type Option func(*config)

type config struct {
	gpuName         string
	optLevel        int
	debug           bool
	lineInfo        bool
	remarks         string
	remarksPassed   string
	remarksFailed   string
	remarksMissed   string
	remarksAnalysis string
	tileFatbin      bool
	tileirasPath    string
	assemblerEnv    []string
	disasmPath      string
	fatbinaryPath   string
	extraFlags      []string
	debugInfo       bool
	tempDir         string
}

// WithGPUName specifies the target GPU architecture name, e.g. "sm_90", "sm_100", "sm_121".
//
// The name must be unsuffixed. tileiras rejects the architecture-specific
// spelling "sm_121a" that ptxas and nvdisasm require; Assemble reports
// ErrArchSuffix for such a name rather than invoking the assembler.
func WithGPUName(name string) Option {
	return func(c *config) {
		c.gpuName = name
	}
}

// WithArch specifies the target architecture by major and minor numbers (e.g. 9, 0 -> "sm_90").
func WithArch(major, minor int) Option {
	return func(c *config) {
		c.gpuName = fmt.Sprintf("sm_%d%d", major, minor)
	}
}

// WithOptLevel specifies the optimization level (0 to 3). Default is 3.
func WithOptLevel(level int) Option {
	return func(c *config) {
		c.optLevel = level
	}
}

// WithDebug enables generation of device debug information (-g).
func WithDebug() Option {
	return func(c *config) {
		c.debug = true
	}
}

// WithLineInfo enables line number generation (--lineinfo).
func WithLineInfo() Option {
	return func(c *config) {
		c.lineInfo = true
	}
}

// WithRemarks enables compiler remarks for a category ("all", "memory", "tensorcore", "none").
func WithRemarks(category string) Option {
	return func(c *config) {
		c.remarks = category
	}
}

// WithRemarksPassed enables passed remarks for a category.
func WithRemarksPassed(category string) Option {
	return func(c *config) {
		c.remarksPassed = category
	}
}

// WithRemarksFailed enables failed remarks for a category.
func WithRemarksFailed(category string) Option {
	return func(c *config) {
		c.remarksFailed = category
	}
}

// WithRemarksMissed enables missed remarks for a category.
func WithRemarksMissed(category string) Option {
	return func(c *config) {
		c.remarksMissed = category
	}
}

// WithRemarksAnalysis enables analysis remarks for a category.
func WithRemarksAnalysis(category string) Option {
	return func(c *config) {
		c.remarksAnalysis = category
	}
}

// WithTileFatbin requests output packaged as a CUDA fatbinary (.fatbin) containing both
// the assembled ELF CUBIN and the Tile IR bitcode.
func WithTileFatbin() Option {
	return func(c *config) {
		c.tileFatbin = true
	}
}

// WithPath specifies an explicit path to the tileiras executable.
// WithPath specifies an explicit path to the tileiras or tileirdisasm executable.
func WithPath(path string) Option {
	return func(c *config) {
		c.tileirasPath = path
		c.disasmPath = path
	}
}

// WithAssemblerEnv sets the environment of tileiras subprocesses.
// A nil environment inherits the process environment, with CUDA_HOME
// set to the assembler's toolkit when it includes ptxas.
func WithAssemblerEnv(env []string) Option {
	return func(c *config) {
		c.assemblerEnv = slices.Clone(env)
	}
}

// WithFatbinaryPath specifies an explicit path to the fatbinary packaging executable.
func WithFatbinaryPath(path string) Option {
	return func(c *config) {
		c.fatbinaryPath = path
	}
}

// WithExtraFlags supplies additional command-line flags to tileiras.
func WithExtraFlags(flags ...string) Option {
	return func(c *config) {
		c.extraFlags = append(c.extraFlags, flags...)
	}
}

// Result encapsulates assembled binary outputs and parsed compiler remarks.
type Result struct {
	CUBIN   []byte   // Assembled device CUBIN ELF image
	Fatbin  []byte   // Packaged fatbinary image, if WithTileFatbin was requested
	Remarks []Remark // Compiler optimization remarks
	Log     string   // Raw compiler output (stdout/stderr)
}

// TMAFailures returns all remarks indicating TMA instruction-selection bottlenecks.
func (r *Result) TMAFailures() []Remark {
	if r == nil {
		return nil
	}
	var res []Remark
	for _, rmk := range r.Remarks {
		if rmk.IsTMAFailure() {
			res = append(res, rmk)
		}
	}
	return res
}

// TensorCoreFailures returns all remarks indicating an MMA operation failed to use Tensor Cores.
func (r *Result) TensorCoreFailures() []Remark {
	if r == nil {
		return nil
	}
	var res []Remark
	for _, rmk := range r.Remarks {
		if rmk.IsTensorCoreFailure() {
			res = append(res, rmk)
		}
	}
	return res
}

// BytecodeVersions returns the Tile IR bytecode versions read by the tileiras
// that Assemble would run with opts, as tileiras --list-versions lists them
// ("13.4"). It honors WithPath and WithAssemblerEnv.
func BytecodeVersions(ctx context.Context, opts ...Option) ([]string, error) {
	var cfg config
	for _, opt := range opts {
		opt(&cfg)
	}
	bin := findTileiras(cfg.tileirasPath)
	if bin == "" {
		return nil, ErrNotFound
	}
	cmd := exec.CommandContext(ctx, bin, "--list-versions")
	cmd.Env = cfg.tileirasEnv(cmd.Path)
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("tileiras: listing versions: %w", err)
	}
	versions := strings.Fields(string(out))
	for _, v := range versions {
		major, minor, ok := strings.Cut(v, ".")
		if !ok || !decimal(major) || !decimal(minor) {
			return nil, fmt.Errorf("tileiras: listing versions: unexpected entry %q", v)
		}
	}
	if len(versions) == 0 {
		return nil, errors.New("tileiras: listing versions: none listed")
	}
	return versions, nil
}

func decimal(s string) bool {
	for _, c := range s {
		if c < '0' || c > '9' {
			return false
		}
	}
	return s != ""
}

// Assemble compiles Tile IR input into executable device code.
func Assemble(ctx context.Context, input []byte, opts ...Option) (*Result, error) {
	if len(input) == 0 {
		return nil, errors.New("tileiras: empty input")
	}

	cfg := config{
		gpuName:  "sm_90",
		optLevel: 3,
	}
	for _, opt := range opts {
		opt(&cfg)
	}

	if base, ok := archSuffix(cfg.gpuName); ok {
		return nil, fmt.Errorf("%w: %q; use %q", ErrArchSuffix, cfg.gpuName, base)
	}

	tileirasBin := findTileiras(cfg.tileirasPath)
	if tileirasBin == "" {
		return nil, ErrNotFound
	}

	// Prepare temp working directory
	tmpDir, err := os.MkdirTemp("", "tileiras-*")
	if err != nil {
		return nil, fmt.Errorf("tileiras: creating temp dir: %w", err)
	}
	defer os.RemoveAll(tmpDir)

	inputExt := ".tileir"
	if IsBytecode(input) {
		inputExt = ".tilebc"
	}
	inputPath := filepath.Join(tmpDir, "input"+inputExt)
	if err := os.WriteFile(inputPath, input, 0600); err != nil {
		return nil, fmt.Errorf("tileiras: writing input: %w", err)
	}

	outputPath := filepath.Join(tmpDir, "output.cubin")
	remarksPath := filepath.Join(tmpDir, "remarks.yaml")

	args := []string{
		fmt.Sprintf("--gpu-name=%s", cfg.gpuName),
		fmt.Sprintf("--opt-level=%d", cfg.optLevel),
		"-o", outputPath,
	}

	if cfg.debug {
		args = append(args, "-g")
	}
	if cfg.lineInfo {
		args = append(args, "--lineinfo")
	}

	wantRemarks := cfg.remarks != "" || cfg.remarksPassed != "" || cfg.remarksFailed != "" ||
		cfg.remarksMissed != "" || cfg.remarksAnalysis != ""

	if wantRemarks {
		if cfg.remarks != "" {
			args = append(args, fmt.Sprintf("--remarks=%s", cfg.remarks))
		}
		if cfg.remarksPassed != "" {
			args = append(args, fmt.Sprintf("--remarks-passed=%s", cfg.remarksPassed))
		}
		if cfg.remarksFailed != "" {
			args = append(args, fmt.Sprintf("--remarks-failed=%s", cfg.remarksFailed))
		}
		if cfg.remarksMissed != "" {
			args = append(args, fmt.Sprintf("--remarks-missed=%s", cfg.remarksMissed))
		}
		if cfg.remarksAnalysis != "" {
			args = append(args, fmt.Sprintf("--remarks-analysis=%s", cfg.remarksAnalysis))
		}
		args = append(args, "--remark-format=yaml", fmt.Sprintf("--remarks-output-file=%s", remarksPath))
	}

	args = append(args, cfg.extraFlags...)
	args = append(args, inputPath)

	cmd := exec.CommandContext(ctx, tileirasBin, args...)
	cmd.Env = cfg.tileirasEnv(cmd.Path)
	// Stop waiting for a child that holds the output open soon after a
	// killed tileiras exits.
	cmd.WaitDelay = time.Second
	var outputBuf bytes.Buffer
	cmd.Stdout = &outputBuf
	cmd.Stderr = &outputBuf

	runErr := cmd.Run()
	logOutput := outputBuf.String()

	if runErr != nil {
		return nil, fmt.Errorf("tileiras assembly failed: %w\n%s", runErr, logOutput)
	}

	cubinBytes, err := os.ReadFile(outputPath)
	if err != nil {
		return nil, fmt.Errorf("tileiras: reading cubin output: %w", err)
	}

	res := &Result{
		CUBIN: cubinBytes,
		Log:   logOutput,
	}

	// Parse remarks YAML if produced
	if wantRemarks {
		if remarkData, err := os.ReadFile(remarksPath); err == nil && len(remarkData) > 0 {
			remarks, err := ParseRemarksYAML(remarkData)
			if err != nil {
				return nil, fmt.Errorf("tileiras: parsing compiler remarks: %w\ncompiler output:\n%s\nremarks:\n%s", err, logOutput, remarkData)
			}
			res.Remarks = remarks
		}
	}

	// If fatbinary was requested, package via fatbinary tool
	if cfg.tileFatbin {
		fatbinBytes, err := buildFatbinary(ctx, cfg, tmpDir, cubinBytes, input)
		if err != nil {
			return nil, fmt.Errorf("tileiras: building fatbinary: %w", err)
		}
		res.Fatbin = fatbinBytes
	}

	return res, nil
}

func buildFatbinary(ctx context.Context, cfg config, tmpDir string, cubin, tilebc []byte) ([]byte, error) {
	fatbinTool := findFatbinary(cfg.fatbinaryPath)
	if fatbinTool == "" {
		return nil, errors.New("fatbinary tool not found")
	}

	cubinPath := filepath.Join(tmpDir, "image.cubin")
	tilebcPath := filepath.Join(tmpDir, "image.tilebc")
	fatbinPath := filepath.Join(tmpDir, "output.fatbin")

	if err := os.WriteFile(cubinPath, cubin, 0600); err != nil {
		return nil, err
	}
	if err := os.WriteFile(tilebcPath, tilebc, 0600); err != nil {
		return nil, err
	}

	// Extract numerical arch: e.g. "sm_90" -> "90"
	archNum := strings.TrimPrefix(cfg.gpuName, "sm_")

	args := []string{
		fmt.Sprintf("--create=%s", fatbinPath),
		"-64",
		fmt.Sprintf("--image3=kind=elf,sm=%s,file=%s", archNum, cubinPath),
		fmt.Sprintf("--image3=kind=tileir,sm=%s,file=%s", archNum, tilebcPath),
	}

	cmd := exec.CommandContext(ctx, fatbinTool, args...)
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out

	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("%w: %s", err, out.String())
	}

	return os.ReadFile(fatbinPath)
}

// findTileiras returns the Tile IR assembler to run, or "" when there is
// none. findFatbinary does the same for fatbinary.
//
// Both prefer a CUDA toolkit install over $PATH: a distribution package can
// leave an older build of a tool earlier on PATH than the toolkit's own, and
// an assembler that predates the dialect we emit rejects it as malformed
// rather than as too new. [cudatool.SearchPaths] lists what is tried. A
// non-empty custom path is a decision and is used as given.
// tileiras uses CUDA_HOME to locate companion tools. The selected
// assembler may come from a newer installation than the caller's.
func (c *config) tileirasEnv(path string) []string {
	if c.assemblerEnv != nil {
		return c.assemblerEnv
	}
	dir := filepath.Dir(path)
	if !filepath.IsAbs(dir) || filepath.Base(dir) != "bin" {
		return nil
	}
	if _, err := exec.LookPath(filepath.Join(dir, "ptxas")); err != nil {
		return nil
	}
	return append(os.Environ(), "CUDA_HOME="+filepath.Dir(dir))
}

func findTileiras(custom string) string { return findTool("tileiras", custom) }

func findFatbinary(custom string) string { return findTool("fatbinary", custom) }

func findTool(name, custom string) string {
	p, err := cudatool.LookTool(name, custom)
	if err != nil {
		return ""
	}
	return p
}
