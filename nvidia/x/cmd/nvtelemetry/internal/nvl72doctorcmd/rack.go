package nvl72doctorcmd

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/host/sys"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// A CubinManifest is the cubins.json of one cubin set: every kernel of
// the rack kernel list built for one target, and the checks each passed.
// The set carries SASS only: no PTX, so nothing is JIT-compiled on site,
// and a cubin the device cannot run fails at preflight.
type CubinManifest struct {
	Schema   int          `json:"schema"`
	Target   string       `json:"target"`
	Toolkit  string       `json:"toolkit"` // the ptxas stamp, "Cuda compilation tools, release 13.5, V13.5.37"
	Cubins   []CubinEntry `json:"cubins"`
	NoDevice []NoDevice   `json:"no_device,omitempty"`
	Status   string       `json:"status"` // pass, or fail if any check failed
}

// A CubinEntry is one built kernel.
type CubinEntry struct {
	Kernel        string        `json:"kernel"`
	Source        string        `json:"source"`
	Launched      bool          `json:"launched"` // the first rack run launches it
	File          string        `json:"file"`
	SHA256        string        `json:"sha256"`
	Registers     int           `json:"registers"`
	SpillBytes    int           `json:"spill_bytes"`
	StaticShared  int           `json:"static_shared"`
	DynamicShared int           `json:"dynamic_shared"`
	Checks        []KernelCheck `json:"checks"`
}

// A NoDevice is a kernel of the list that has no device build.
type NoDevice struct {
	Kernel string `json:"kernel"`
	Source string `json:"source"`
	Reason string `json:"reason"`
}

// A KernelCheck is one check of one built kernel. Status is pass, fail,
// declared (a property stated by hand, not derived from the build) or
// not_run, with the reason in Detail. Only fail fails the set.
type KernelCheck struct {
	Name   string `json:"name"`
	Status string `json:"status"`
	Detail string `json:"detail"`
}

// buildCubins compiles the rack kernel list for each arch into
// dir/<arch>, checks every cubin, and writes each set's cubins.json. It
// returns the manifests and whether every check that ran passed.
func buildCubins(ctx context.Context, nvcc, dir string, archs []string, timeout time.Duration) ([]*CubinManifest, error) {
	tmp, err := os.MkdirTemp("", "nvl72doctor")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmp)
	red := sys.NewRedactor(nil, sys.HostValues(), nil)
	dis := sass.Disassembler{Path: filepath.Join(filepath.Dir(nvcc), "nvdisasm")}
	var ms []*CubinManifest
	for _, arch := range archs {
		out := filepath.Join(dir, arch)
		if err := os.MkdirAll(out, 0o755); err != nil {
			return nil, err
		}
		m := &CubinManifest{Schema: 1, Target: arch, Status: "pass"}
		for _, k := range kernels() {
			if k.emit == nil {
				m.NoDevice = append(m.NoDevice, NoDevice{Kernel: k.name, Source: k.source, Reason: k.device})
				continue
			}
			c, b, ok := compileKernel(ctx, nvcc, tmp, k, arch, timeout)
			if !ok {
				continue
			}
			e := CubinEntry{Kernel: k.name, Source: k.source, Launched: k.launched, Registers: c.MaxRegisters,
				SpillBytes: c.SpillBytes, StaticShared: c.StaticShared, DynamicShared: c.DynamicShared}
			e.Checks = checkKernel(ctx, dis, k, arch, c, b, m)
			if len(b.log) > 0 {
				if err := writeScrubbed(filepath.Join(out, k.name+".ptxas.txt"), b.log, tmp, red); err != nil {
					e.Checks = append(e.Checks, KernelCheck{"redaction", "fail", err.Error()})
				}
			}
			if b.cubin != nil {
				if v := holds(b.cubin, red.SiteValues()); v != "" {
					e.Checks = append(e.Checks, KernelCheck{"redaction", "fail", "cubin holds a build-host value (" + v + "); not written"})
				} else {
					e.File = k.name + ".cubin"
					sum := sha256.Sum256(b.cubin)
					e.SHA256 = hex.EncodeToString(sum[:])
					if err := os.WriteFile(filepath.Join(out, e.File), b.cubin, 0o644); err != nil {
						return nil, err
					}
				}
			}
			for _, kc := range e.Checks {
				if kc.Status == "fail" {
					m.Status = "fail"
				}
			}
			m.Cubins = append(m.Cubins, e)
		}
		if err := writeJSONFile(filepath.Join(out, "cubins.json"), m); err != nil {
			return nil, err
		}
		ms = append(ms, m)
	}
	return ms, nil
}

// checkKernel runs the per-kernel checks on one build.
func checkKernel(ctx context.Context, dis sass.Disassembler, k kernel, arch string, c Compile, b build, m *CubinManifest) []KernelCheck {
	var cs []KernelCheck
	add := func(name, status, format string, args ...any) {
		cs = append(cs, KernelCheck{name, status, fmt.Sprintf(format, args...)})
	}
	if c.NotRun != "" {
		add("compile", "not_run", "%s", c.NotRun)
		return cs
	}
	if c.Error != "" {
		add("compile", "fail", "%s", c.Error)
		return cs
	}
	add("compile", "pass", "%d entries, max %d registers, %.1fs", c.Entries, c.MaxRegisters, c.Seconds)
	if c.SpillBytes > 0 {
		add("spills", "fail", "%d bytes spilled (ptxas -v)", c.SpillBytes)
	} else {
		add("spills", "pass", "no spills (ptxas -v)")
	}
	limit := sharedPerBlock[strings.TrimRight(arch, "af")]
	switch {
	case limit == 0:
		add("shared", "not_run", "no per-block shared memory limit recorded for %s", arch)
	case c.StaticShared+c.DynamicShared > limit:
		add("shared", "fail", "%d static + %d dynamic exceeds %d per block", c.StaticShared, c.DynamicShared, limit)
	default:
		add("shared", "pass", "%d static + %d dynamic of %d per block", c.StaticShared, c.DynamicShared, limit)
	}

	if t, err := sass.ReadTarget(bytes.NewReader(b.cubin)); err != nil {
		add("target", "fail", "%v", err)
	} else if t.String() != arch {
		add("target", "fail", "cubin records %s, built for %s", t, arch)
	} else {
		add("target", "pass", "%s (ELF header and .note.nv.tkinfo)", t)
	}
	switch stamps, err := sass.ReadToolchains(bytes.NewReader(b.cubin)); {
	case err != nil:
		add("toolchain", "fail", "%v", err)
	case len(stamps) != 1:
		add("toolchain", "fail", "%d toolchain stamps, want 1", len(stamps))
	case m.Toolkit != "" && m.Toolkit != stamps[0].Version:
		add("toolchain", "fail", "%s, set built by %s", stamps[0].Version, m.Toolkit)
	default:
		m.Toolkit = stamps[0].Version
		add("toolchain", "pass", "%s", stamps[0])
	}

	if out, err := dis.Disassemble(ctx, b.cubin, sass.Options{}); err != nil {
		add("sass", "not_run", "nvdisasm: %v", err)
	} else if d, err := sass.Parse(bytes.NewReader(out.Stdout)); err != nil {
		add("sass", "fail", "cudasass could not parse the %s listing: %v", arch, err)
	} else {
		n := 0
		var utc []string
		for _, fn := range d.Functions {
			n += len(fn.Instructions)
			if s := sass.SummarizeSM100Function(*fn); s.Total > 0 {
				utc = append(utc, fmt.Sprintf("%s: %d sm_100-class instructions (cudasass.SummarizeSM100Function)", fn.Name, s.Total))
			}
		}
		if len(d.Functions) == 0 || n == 0 {
			add("sass", "fail", "listing has %d functions, %d instructions", len(d.Functions), n)
		} else {
			add("sass", "pass", "cudasass decoded %d functions, %d instructions%s", len(d.Functions), n, strings.Join(append([]string{""}, utc...), "; "))
		}
	}

	if k.ptx {
		add("waits", "declared", "%s", k.waits)
	} else if src, _, _, _ := k.emit(arch); mega.CheckWaits(src) != nil {
		add("waits", "fail", "%v", mega.CheckWaits(src))
	} else {
		add("waits", "pass", "no unbounded polling loop in the CUDA source (stepwait.CheckWaits)")
	}
	add("contract", "not_run", "lane 78 effect contracts are not on this branch; every clause would be declared")
	return cs
}

// writeScrubbed writes a compiler log with the build directory replaced
// by ".", refusing it if anything identifying the build host remains.
func writeScrubbed(file string, log []byte, dir string, red *sys.Redactor) error {
	log = bytes.ReplaceAll(log, []byte(dir+string(filepath.Separator)), []byte("./"))
	log = bytes.ReplaceAll(log, []byte(dir), []byte("."))
	if hits := red.Scan(log); len(hits) > 0 {
		return fmt.Errorf("compiler log holds %s; not written", strings.Join(slices.Sorted(maps.Keys(hits)), ", "))
	}
	return os.WriteFile(file, log, 0o644)
}

// rackPlan returns the runbook plan (package x/cmd/runbook) for the cubin
// sets in ms: the first is the rack's set, loaded by a preflight step;
// each other set is a control the preflight must refuse.
func rackPlan(ms []*CubinManifest) map[string]any {
	files := map[string]string{}
	var steps []map[string]any
	for i, m := range ms {
		files["cubin/"+m.Target+"/cubins.json"] = m.Target + "/cubins.json"
		for _, c := range m.Cubins {
			if c.File != "" {
				files["cubin/"+m.Target+"/"+c.File] = m.Target + "/" + c.File
			}
		}
		args := []string{"-load-cubins", "${BUNDLE}/cubin/" + m.Target, "-cubins-json"}
		step := map[string]any{"timeout": "10m", "pass": "exit0", "gpus": 0, "preflight": true, "command": "bin/${PLATFORM}/nvl72doctor"}
		if i == 0 {
			step["name"] = "00-cubins"
			step["args"] = append(args, "../../preflight/cubins.json")
			step["outputs"] = []map[string]string{{"path": "../../preflight/cubins.json", "schema": "json"}}
		} else {
			step["name"] = fmt.Sprintf("%02d-control-%s", i, strings.ReplaceAll(m.Target, "_", ""))
			step["args"] = append(append(args, "cubins.json"), "-expect-refused")
			step["outputs"] = []map[string]string{{"path": "cubins.json", "schema": "json"}}
		}
		steps = append(steps, step)
	}
	return map[string]any{
		"name":           "rack-cubin-preflight",
		"readme":         "Loads the rack kernel cubins on every GPU of this node and checks each cubin's target against the GPU's compute capability. Control sets built for other targets must be refused.",
		"binaries":       []string{"./nvtelemetry/internal/nvl72doctorcmd/nvl72doctor"},
		"files":          files,
		"min_free_bytes": 1 << 30,
		"steps":          steps,
	}
}

func writeJSONFile(file string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(file, append(data, '\n'), 0o644)
}

// holds returns which of the values occurs in b, or "". It names the
// class of the value, not the value.
func holds(b []byte, values []string) string {
	for _, v := range values {
		if bytes.Contains(b, []byte(v)) {
			if strings.Contains(v, "/") {
				return "a path"
			}
			return "a host or user name"
		}
	}
	return ""
}
