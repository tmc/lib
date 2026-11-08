package ginprobe

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

// A Host is the view of the machine [Collect] reads. Tests substitute
// fakes; [LocalHost] is the real one.
type Host struct {
	// Run runs a command and returns its combined output.
	Run func(name string, args ...string) ([]byte, error)
	// ReadFile reads a file.
	ReadFile func(name string) ([]byte, error)
	// Exists reports whether a path exists.
	Exists func(name string) bool
	// Environ is the process environment, as os.Environ returns it.
	Environ []string
	// Hostname is the machine's name.
	Hostname string
}

// LocalHost returns the running machine as a [Host]. Each command it runs
// is killed after 30 seconds.
func LocalHost() Host {
	name, _ := os.Hostname()
	return Host{
		Run: func(name string, args ...string) ([]byte, error) {
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			defer cancel()
			return exec.CommandContext(ctx, name, args...).CombinedOutput()
		},
		ReadFile: os.ReadFile,
		Exists: func(name string) bool {
			_, err := os.Stat(name)
			return err == nil
		},
		Environ:  os.Environ(),
		Hostname: name,
	}
}

// A Command is one command [Collect] ran and what it printed.
type Command struct {
	Command string `json:"command"`
	Output  string `json:"output,omitempty"`
	Err     string `json:"err,omitempty"`
}

// A FileDigest identifies a file's contents.
type FileDigest struct {
	Path   string `json:"path"`
	Size   int    `json:"size"`
	SHA256 string `json:"sha256"`
}

// DigestFile returns the size and SHA-256 of the file at path.
func DigestFile(readFile func(string) ([]byte, error), path string) (FileDigest, error) {
	b, err := readFile(path)
	if err != nil {
		return FileDigest{}, fmt.Errorf("ginprobe: digest: %w", err)
	}
	sum := sha256.Sum256(b)
	return FileDigest{Path: path, Size: len(b), SHA256: hex.EncodeToString(sum[:])}, nil
}

// An IBDevice summarizes one HCA of ibv_devinfo.
type IBDevice struct {
	Name      string   `json:"name"`
	Transport string   `json:"transport,omitempty"`
	Firmware  string   `json:"firmware,omitempty"`
	Ports     []IBPort `json:"ports,omitempty"`
}

// An IBPort is one port of an [IBDevice].
type IBPort struct {
	Port      string `json:"port"`
	State     string `json:"state,omitempty"`
	LinkLayer string `json:"link_layer,omitempty"`
}

// ParseIBVDevinfo summarizes the output of ibv_devinfo: each hca_id with
// its transport, firmware, and each port's state and link layer.
func ParseIBVDevinfo(out string) []IBDevice {
	var devs []IBDevice
	var port *IBPort
	sc := bufio.NewScanner(strings.NewReader(out))
	for sc.Scan() {
		k, v, ok := strings.Cut(strings.TrimSpace(sc.Text()), ":")
		if !ok {
			continue
		}
		k, v = strings.TrimSpace(k), strings.TrimSpace(v)
		if k == "hca_id" {
			devs = append(devs, IBDevice{Name: v})
			port = nil
			continue
		}
		if len(devs) == 0 {
			continue
		}
		d := &devs[len(devs)-1]
		switch k {
		case "transport":
			d.Transport = v
		case "fw_ver":
			d.Firmware = v
		case "port":
			d.Ports = append(d.Ports, IBPort{Port: v})
			port = &d.Ports[len(d.Ports)-1]
		case "state":
			if port != nil {
				port.State = v
			}
		case "link_layer":
			if port != nil {
				port.LinkLayer = v
			}
		}
	}
	return devs
}

// Modules lists the kernel modules [Collect] looks for in lsmod output.
var Modules = []string{"nvidia_peermem", "nv_peer_mem", "mlx5_ib", "mlx5_core", "ib_uverbs", "ib_core", "nvidia", "nvidia_uvm"}

// ParseLsmod returns the names in modules that lsmod output lists as loaded.
func ParseLsmod(out string, modules []string) []string {
	loaded := make(map[string]bool)
	for i, line := range strings.Split(out, "\n") {
		f := strings.Fields(line)
		if i == 0 && len(f) > 0 && f[0] == "Module" || len(f) == 0 {
			continue
		}
		loaded[f[0]] = true
	}
	var got []string
	for _, m := range modules {
		if loaded[m] {
			got = append(got, m)
		}
	}
	return got
}

// Env returns the variables of environ named NCCL_*, NCCLDEV_*, CUDA_*,
// or listed in names.
func Env(environ []string, names ...string) map[string]string {
	env := make(map[string]string)
	for _, kv := range environ {
		k, v, ok := strings.Cut(kv, "=")
		if !ok {
			continue
		}
		if strings.HasPrefix(k, "NCCL_") || strings.HasPrefix(k, "NCCLDEV_") || strings.HasPrefix(k, "CUDA_") || slices.Contains(names, k) {
			env[k] = v
		}
	}
	return env
}

// Provenance is the host state a qualification run was made under.
type Provenance struct {
	Time     string            `json:"time"`
	Hostname string            `json:"hostname"`
	Commands []Command         `json:"commands"`
	IB       []IBDevice        `json:"ib_devices"`
	Modules  []string          `json:"modules_loaded"`
	Peermem  bool              `json:"nvidia_peermem"` // /sys/module/nvidia_peermem exists
	Files    map[string]string `json:"files,omitempty"`
	Env      map[string]string `json:"env"`
	// MissingEnv lists the [RequiredEnv] settings the run lacked.
	MissingEnv []string `json:"missing_env,omitempty"`
}

// commands are what Collect runs. Each is optional: a missing tool is
// recorded as an error, not a failure.
var commands = [][]string{
	{"nvidia-smi", "-L"},
	{"nvidia-smi", "topo", "-m"},
	{"nvidia-smi", "--query-gpu=index,name,pci.bus_id,driver_version", "--format=csv,noheader"},
	{"ibv_devinfo"},
	{"lsmod"},
	{"uname", "-r"},
}

// files are what Collect reads when they exist.
var files = []string{
	"/sys/module/nvidia_peermem/version",
	"/sys/module/nvidia_peermem/initstate",
	"/proc/driver/nvidia/version",
	"/sys/kernel/mm/memory_peers/nv_mem/version",
}

// Collect records h's GPUs, topology, RDMA devices, kernel modules and
// environment at now.
func Collect(h Host, now time.Time) Provenance {
	p := Provenance{
		Time:     now.UTC().Format(time.RFC3339),
		Hostname: h.Hostname,
		Files:    make(map[string]string),
		Env:      Env(h.Environ),
	}
	for _, c := range commands {
		cmd := Command{Command: strings.Join(c, " ")}
		out, err := h.Run(c[0], c[1:]...)
		cmd.Output = string(out)
		if err != nil {
			cmd.Err = err.Error()
		}
		p.Commands = append(p.Commands, cmd)
		switch c[0] {
		case "ibv_devinfo":
			p.IB = ParseIBVDevinfo(cmd.Output)
		case "lsmod":
			p.Modules = ParseLsmod(cmd.Output, Modules)
		}
	}
	p.Peermem = h.Exists("/sys/module/nvidia_peermem")
	for _, f := range files {
		if b, err := h.ReadFile(f); err == nil {
			p.Files[f] = strings.TrimSpace(string(b))
		}
	}
	for _, s := range MissingEnv(func(k string) string { return p.Env[k] }) {
		p.MissingEnv = append(p.MissingEnv, s.Name+"="+s.Value)
	}
	return p
}

// FileName returns the name of a qualification record for host at now.
func FileName(host string, now time.Time) string {
	return fmt.Sprintf("ginqual-%s-%s.json", safeHost(host), now.UTC().Format("20060102T150405Z"))
}

// RankFileName returns the name of the qualification record of one rank
// of a multi-process run, for host at now.
func RankFileName(host string, rank int, now time.Time) string {
	return fmt.Sprintf("ginqual-%s-%s-rank%d.json", safeHost(host), now.UTC().Format("20060102T150405Z"), rank)
}

func safeHost(host string) string {
	return strings.Map(func(r rune) rune {
		if r == '/' || r == ' ' || r == os.PathSeparator {
			return '_'
		}
		return r
	}, host)
}

// WriteRecord writes v as indented JSON to dir/name, creating dir, and
// returns the path written.
func WriteRecord(dir, name string, v any) (string, error) {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return "", fmt.Errorf("ginprobe: encode record: %w", err)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", fmt.Errorf("ginprobe: write record: %w", err)
	}
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, append(b, '\n'), 0o644); err != nil {
		return "", fmt.Errorf("ginprobe: write record: %w", err)
	}
	return path, nil
}
