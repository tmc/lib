package ginprobe

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

const ibvDevinfo = `hca_id:	mlx5_0
	transport:			InfiniBand (0)
	fw_ver:				28.39.1002
	node_guid:			b83f:d203:00a1:0b2c
	phys_port_cnt:			1
		port:	1
			state:			PORT_ACTIVE (4)
			max_mtu:		4096 (5)
			link_layer:		Ethernet

hca_id:	mlx5_1
	transport:			InfiniBand (0)
	fw_ver:				28.39.1002
		port:	1
			state:			PORT_DOWN (1)
			link_layer:		InfiniBand
		port:	2
			state:			PORT_ACTIVE (4)
			link_layer:		InfiniBand
`

func TestParseIBVDevinfo(t *testing.T) {
	want := []IBDevice{
		{Name: "mlx5_0", Transport: "InfiniBand (0)", Firmware: "28.39.1002", Ports: []IBPort{{Port: "1", State: "PORT_ACTIVE (4)", LinkLayer: "Ethernet"}}},
		{Name: "mlx5_1", Transport: "InfiniBand (0)", Firmware: "28.39.1002", Ports: []IBPort{
			{Port: "1", State: "PORT_DOWN (1)", LinkLayer: "InfiniBand"},
			{Port: "2", State: "PORT_ACTIVE (4)", LinkLayer: "InfiniBand"},
		}},
	}
	if got := ParseIBVDevinfo(ibvDevinfo); !reflect.DeepEqual(got, want) {
		t.Errorf("ParseIBVDevinfo =\n%+v\nwant\n%+v", got, want)
	}
	for _, out := range []string{"", "No IB devices found\n", "Failed to get IB devices list: Function not implemented\n"} {
		if got := ParseIBVDevinfo(out); len(got) != 0 {
			t.Errorf("ParseIBVDevinfo(%q) = %+v, want none", out, got)
		}
	}
}

func TestParseLsmod(t *testing.T) {
	const out = `Module                  Size  Used by
nvidia_uvm           2084864  0
nvidia_peermem         16384  0
nvidia              89620480  3 nvidia_uvm,nvidia_peermem
mlx5_ib               450560  0
mlx5_core            2187264  1 mlx5_ib
`
	for _, tt := range []struct {
		out  string
		want []string
	}{
		{out, []string{"nvidia_peermem", "mlx5_ib", "mlx5_core", "nvidia", "nvidia_uvm"}},
		{"Module Size Used by\nnvidia 1 0\n", []string{"nvidia"}},
		{"", nil},
		// A module named only in another's "Used by" column is not loaded.
		{"Module Size Used by\nnvidia 1 1 nvidia_peermem\n", []string{"nvidia"}},
	} {
		if got := ParseLsmod(tt.out, Modules); !reflect.DeepEqual(got, tt.want) {
			t.Errorf("ParseLsmod(%q) = %v, want %v", tt.out, got, tt.want)
		}
	}
}

func TestEnv(t *testing.T) {
	got := Env([]string{"NCCL_P2P_DISABLE=1", "HOME=/root", "NCCLDEV_LTOIR=/x", "CUDA_VISIBLE_DEVICES=0,1", "NCCL_DEBUG=", "PATH=/bin", "bogus", "GOFLAGS=-v"}, "GOFLAGS")
	want := map[string]string{"NCCL_P2P_DISABLE": "1", "NCCLDEV_LTOIR": "/x", "CUDA_VISIBLE_DEVICES": "0,1", "NCCL_DEBUG": "", "GOFLAGS": "-v"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("Env = %v, want %v", got, want)
	}
}

func TestDigestFile(t *testing.T) {
	read := func(name string) ([]byte, error) {
		if name == "a" {
			return []byte("abc"), nil
		}
		return nil, fs.ErrNotExist
	}
	d, err := DigestFile(read, "a")
	if err != nil || d.Size != 3 || d.SHA256 != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" {
		t.Errorf("DigestFile = %+v, %v", d, err)
	}
	if _, err := DigestFile(read, "b"); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("DigestFile(missing) = %v, want ErrNotExist", err)
	}
}

func TestCollect(t *testing.T) {
	var ran []string
	h := Host{
		Run: func(name string, args ...string) ([]byte, error) {
			ran = append(ran, strings.Join(append([]string{name}, args...), " "))
			switch name {
			case "ibv_devinfo":
				return []byte(ibvDevinfo), nil
			case "lsmod":
				return []byte("Module Size Used by\nmlx5_core 1 0\n"), nil
			case "nvidia-smi":
				return []byte("GPU 0: NVIDIA B200\n"), nil
			}
			return nil, errors.New("exec: not found")
		},
		ReadFile: func(name string) ([]byte, error) {
			if name == "/proc/driver/nvidia/version" {
				return []byte("NVRM version: 580\n"), nil
			}
			return nil, fs.ErrNotExist
		},
		Exists:   func(name string) bool { return false },
		Environ:  []string{"NCCL_P2P_DISABLE=1", "NCCL_SHM_DISABLE=1", "HOME=/root"},
		Hostname: "a4-node",
	}
	now := time.Date(2026, 11, 6, 12, 0, 0, 0, time.UTC)
	p := Collect(h, now)
	if len(ran) != len(commands) || ran[0] != "nvidia-smi -L" {
		t.Errorf("ran %q", ran)
	}
	if p.Time != "2026-11-06T12:00:00Z" || p.Hostname != "a4-node" {
		t.Errorf("time %q host %q", p.Time, p.Hostname)
	}
	if len(p.IB) != 2 || p.IB[0].Name != "mlx5_0" {
		t.Errorf("IB = %+v", p.IB)
	}
	if !reflect.DeepEqual(p.Modules, []string{"mlx5_core"}) || p.Peermem {
		t.Errorf("modules %v peermem %t", p.Modules, p.Peermem)
	}
	if p.Files["/proc/driver/nvidia/version"] != "NVRM version: 580" || len(p.Files) != 1 {
		t.Errorf("files %v", p.Files)
	}
	if _, ok := p.Env["HOME"]; ok || p.Env["NCCL_P2P_DISABLE"] != "1" {
		t.Errorf("env %v", p.Env)
	}
	if !reflect.DeepEqual(p.MissingEnv, []string{"NCCL_LSA_TEAM_SIZE=1", "NCCL_MNNVL_ENABLE=0"}) {
		t.Errorf("missing env %v", p.MissingEnv)
	}
	var failed int
	for _, c := range p.Commands {
		if c.Err != "" {
			failed++
		}
	}
	if failed != 1 { // uname
		t.Errorf("%d commands recorded as failed, want 1: %+v", failed, p.Commands)
	}
}

func TestWriteRecord(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "qual")
	now := time.Date(2026, 11, 6, 1, 2, 3, 0, time.UTC)
	name := FileName("a4/node 1", now)
	if name != "ginqual-a4_node_1-20261106T010203Z.json" {
		t.Errorf("FileName = %q", name)
	}
	if got := RankFileName("a4/node 1", 3, now); got != "ginqual-a4_node_1-20261106T010203Z-rank3.json" {
		t.Errorf("RankFileName = %q", got)
	}
	path, err := WriteRecord(dir, name, map[string]any{"outcome": OutcomeTimedOut})
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]string
	if err := json.Unmarshal(b, &got); err != nil || got["outcome"] != "signal-timeout-no-data" {
		t.Errorf("record %s: %v, %v", b, got, err)
	}
}
