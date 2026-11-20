// Command inferbenchluminal runs one process of Luminal's llm_chat
// benchmark example and records it at the llmbench timing boundary.
//
// Usage:
//
//	inferbenchluminal -bin BENCHMARK -out DIR [-cuda CUDA_ROOT] -- LUMINAL_FLAGS...
//	inferbenchluminal -summarize REPORT.json
//
// The first form starts BENCHMARK (Luminal's examples/llm_chat_cuda
// benchmark binary, built separately from a pinned Luminal checkout) as a
// subprocess, with LUMINAL_FLAGS passed through and --report and
// --plan-report pointing into DIR. It then writes DIR/process.json: the
// binary's SHA-256, the arguments, the pinned CUDA version, the
// configuration Luminal reports, and the warm runs' median TTFT and TPOT.
// process.json names no local paths: a path argument is recorded as
// <path:BASE>, its last element, and the pinned libraries by their
// toolkit's version.
// It also writes DIR/llmbench.json, the warm runs as an llmbench.Process
// for comparison with other engines. Luminal's own report stays in DIR.
//
// -cuda pins the CUDA libraries the subprocess loads, through
// LD_LIBRARY_PATH and CUDARC_CUDA_VERSION. Without the pin, Luminal's
// cudarc can load a newer NVRTC than the driver accepts, and every
// candidate fails with CUDA_ERROR_UNSUPPORTED_PTX_VERSION.
//
// The second form prints the summary of an existing report.
//
// Run one process per invocation. A comparison needs several fresh
// processes per arm in ABBA order; see package
// github.com/tmc/lib/examples/internal/llmbench.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/examples/internal/inferbench"
	"github.com/tmc/lib/examples/internal/llmbench"
)

func main() {
	bin := flag.String("bin", "", "path to Luminal's llm_chat_cuda benchmark binary")
	out := flag.String("out", "", "directory for Luminal's report and process.json")
	cuda := flag.String("cuda", "", "CUDA toolkit root whose libraries the subprocess loads, such as /usr/local/cuda-13.0")
	summarize := flag.String("summarize", "", "print the summary of an existing Luminal report and exit")
	flag.Parse()

	if *summarize != "" {
		s, err := summarizeFile(*summarize)
		if err != nil {
			fail(err)
		}
		fmt.Println(s)
		return
	}
	if *bin == "" || *out == "" {
		fail(errors.New("usage: inferbenchluminal -bin BENCHMARK -out DIR [-cuda CUDA_ROOT] -- LUMINAL_FLAGS..."))
	}
	rec, err := run(*bin, *out, *cuda, flag.Args())
	if err != nil {
		fail(err)
	}
	fmt.Printf("luminal: ttft %.2f ms, tpot %.2f ms, %d warm runs\n", rec.TTFTMillis, rec.TPOTMillis, rec.WarmRuns)
}

// A Record is the process.json the adapter writes for one process.
type Record struct {
	Arm          string                  `json:"arm"`
	BinarySHA256 string                  `json:"binary_sha256"`
	Args         []string                `json:"args"`                   // path arguments redacted; see redactArgs
	CUDAVersion  string                  `json:"cuda_version,omitempty"` // the toolkit -cuda pinned, from its version file
	Config       *llmbench.LuminalConfig `json:"config"`
	PromptTokens int                     `json:"prompt_tokens"`
	OutputTokens int                     `json:"output_tokens"`
	WarmRuns     int                     `json:"warm_runs"`
	TTFTMillis   float64                 `json:"ttft_ms"`
	TPOTMillis   float64                 `json:"tpot_ms"`
	Report       string                  `json:"report"` // Luminal's report, relative to the record
	PlanReport   string                  `json:"plan_report"`
}

const (
	reportName = "luminal-report.json"
	planName   = "luminal-plan.json"
	recordName = "process.json"
)

// reserved are the flags the adapter sets itself.
var reserved = []string{"--report", "--plan-report"}

func run(bin, out, cuda string, luminalArgs []string) (*Record, error) {
	for _, a := range luminalArgs {
		for _, r := range reserved {
			if a == r || strings.HasPrefix(a, r+"=") {
				return nil, fmt.Errorf("flag %s is set by the adapter", r)
			}
		}
	}
	sum, err := fileSHA256(bin)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		return nil, err
	}
	env, cudaVer, err := cudaEnv(cuda)
	if err != nil {
		return nil, err
	}
	args := append(append([]string{}, luminalArgs...),
		"--report", filepath.Join(out, reportName),
		"--plan-report", filepath.Join(out, planName))
	cmd := exec.Command(bin, args...)
	cmd.Env = append(os.Environ(), env...)
	logf, err := os.Create(filepath.Join(out, "luminal.log"))
	if err != nil {
		return nil, err
	}
	defer logf.Close()
	cmd.Stdout, cmd.Stderr = logf, logf
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("run luminal benchmark (log in %s): %w", logf.Name(), err)
	}

	f, err := os.Open(filepath.Join(out, reportName))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	rec, proc, err := record(f)
	if err != nil {
		return nil, err
	}
	pf, err := os.Create(filepath.Join(out, llmbench.ProcessFile))
	if err != nil {
		return nil, err
	}
	if err := llmbench.WriteProcess(pf, proc); err != nil {
		pf.Close()
		return nil, err
	}
	if err := pf.Close(); err != nil {
		return nil, err
	}
	rec.BinarySHA256 = sum
	rec.Args = redactArgs(args)
	rec.CUDAVersion = cudaVer
	rec.Report, rec.PlanReport = reportName, planName
	if err := inferbench.WriteJSONAtomic(filepath.Join(out, recordName), rec); err != nil {
		return nil, err
	}
	return rec, nil
}

func record(r io.Reader) (*Record, *llmbench.Process, error) {
	p, cfg, err := llmbench.ParseLuminal(r)
	if err != nil {
		return nil, nil, err
	}
	return &Record{
		Arm:          p.Arm,
		Config:       cfg,
		PromptTokens: len(p.Prompt),
		OutputTokens: len(p.Warm[0].Tokens),
		WarmRuns:     len(p.Warm),
		TTFTMillis:   float64(p.TTFT().Microseconds()) / 1e3,
		TPOTMillis:   float64(p.TPOT().Microseconds()) / 1e3,
	}, p, nil
}

func summarizeFile(name string) (string, error) {
	f, err := os.Open(name)
	if err != nil {
		return "", err
	}
	defer f.Close()
	rec, _, err := record(f)
	if err != nil {
		return "", err
	}
	b, err := json.MarshalIndent(rec, "", "  ")
	return string(b), err
}

var cudaVersion = regexp.MustCompile(`^CUDA Version (\d+)\.(\d+)`)

// redactArgs returns args with every path replaced by <path:BASE>, BASE
// being its last element, so a record names no local directories, users
// or hosts. A path is an argument, or the value of a --flag=value
// argument, that contains a path separator or starts with ~.
func redactArgs(args []string) []string {
	out := make([]string, len(args))
	for i, a := range args {
		prefix, v := "", a
		if strings.HasPrefix(a, "-") {
			if k, val, ok := strings.Cut(a, "="); ok {
				prefix, v = k+"=", val
			} else {
				out[i] = a
				continue
			}
		}
		if strings.ContainsRune(v, filepath.Separator) || strings.ContainsRune(v, '/') || strings.HasPrefix(v, "~") {
			v = "<path:" + filepath.Base(v) + ">"
		}
		out[i] = prefix + v
	}
	return out
}

// cudaEnv returns the environment that pins the subprocess to the CUDA
// libraries under root, and the toolkit's version. The version comes from
// root's version.json or version.txt, never from the directory name.
func cudaEnv(root string) (env []string, version string, err error) {
	if root == "" {
		return nil, "", nil
	}
	major, minor, err := readCUDAVersion(root)
	if err != nil {
		return nil, "", fmt.Errorf("cuda root %s: %w", root, err)
	}
	libs := []string{filepath.Join(root, "lib64")}
	if t, err := filepath.Glob(filepath.Join(root, "targets", "*", "lib")); err == nil {
		libs = append(libs, t...)
	}
	return []string{
		"LD_LIBRARY_PATH=" + strings.Join(libs, string(os.PathListSeparator)),
		"CUDARC_CUDA_VERSION=" + strconv.Itoa(major*1000+minor*10),
	}, fmt.Sprintf("%d.%d", major, minor), nil
}

func readCUDAVersion(root string) (major, minor int, err error) {
	if b, err := os.ReadFile(filepath.Join(root, "version.json")); err == nil {
		var v struct {
			CUDA struct {
				Version string `json:"version"`
			} `json:"cuda"`
		}
		if err := json.Unmarshal(b, &v); err != nil {
			return 0, 0, fmt.Errorf("parse version.json: %w", err)
		}
		parts := strings.Split(v.CUDA.Version, ".")
		if len(parts) < 2 {
			return 0, 0, fmt.Errorf("version.json: cuda version %q", v.CUDA.Version)
		}
		major, err1 := strconv.Atoi(parts[0])
		minor, err2 := strconv.Atoi(parts[1])
		if err1 != nil || err2 != nil {
			return 0, 0, fmt.Errorf("version.json: cuda version %q", v.CUDA.Version)
		}
		return major, minor, nil
	}
	b, err := os.ReadFile(filepath.Join(root, "version.txt"))
	if err != nil {
		return 0, 0, errors.New("no version.json or version.txt")
	}
	m := cudaVersion.FindStringSubmatch(string(b))
	if m == nil {
		return 0, 0, errors.New("version.txt: no CUDA version")
	}
	major, _ = strconv.Atoi(m[1])
	minor, _ = strconv.Atoi(m[2])
	return major, minor, nil
}

func fileSHA256(name string) (string, error) {
	f, err := os.Open(name)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", fmt.Errorf("hash %s: %w", name, err)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "inferbenchluminal:", err)
	os.Exit(1)
}
