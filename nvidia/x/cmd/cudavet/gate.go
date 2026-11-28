package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

type gateNVRTCBaseline struct {
	Receipt        string `json:"receipt"`
	ReceiptSHA256  string `json:"receipt_sha256"`
	NVDisasm       string `json:"nvdisasm"`
	NVDisasmSHA256 string `json:"nvdisasm_sha256"`
}

type gateInput struct {
	NVRTCBaseline *gateNVRTCBaseline `json:"nvrtc_baseline,omitempty"`
	Kernel        string             `json:"kernel"`
	Arch          string             `json:"arch"`
	IR            string             `json:"ir"`
	Contract      string             `json:"contract"`
	Launch        string             `json:"launch"`
	PTX           string             `json:"ptx"`
	SASS          string             `json:"sass"`
	BaselineSASS  string             `json:"baseline_sass"`
	Cubin         string             `json:"cubin"`
	Lean          bool               `json:"lean"`
	WaiveSpills   bool               `json:"waive_spills"`
	ExpectCLC     bool               `json:"expect_clc"`
	CheatControls bool               `json:"cheat_controls"`
	DeviceSMs     int                `json:"device_sms"`
	Threads       int                `json:"threads"`
	CTAsPerSM     int                `json:"ctas_per_sm"`
}

func runGate(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("cudavet candidate-gate", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var in gateInput
	request := fs.String("request", "", "JSON request with artifact paths relative to the request")
	asJSON := fs.Bool("json", false, "write a JSON gate receipt")
	fs.StringVar(&in.Kernel, "kernel", "", "candidate entry name")
	fs.StringVar(&in.Arch, "arch", "", "CUDA target")
	fs.StringVar(&in.IR, "ir", "", "Tile IR source")
	fs.StringVar(&in.Contract, "contract", "", "launch contract JSON")
	fs.StringVar(&in.Launch, "launch", "", "concrete host launch JSON")
	fs.StringVar(&in.PTX, "ptx", "", "candidate PTX")
	fs.StringVar(&in.SASS, "sass", "", "candidate SASS listing")
	fs.StringVar(&in.BaselineSASS, "baseline-sass", "", "baseline SASS listing")
	fs.StringVar(&in.Cubin, "cubin", "", "candidate cubin")
	fs.BoolVar(&in.Lean, "lean", false, "require a Lean certificate")
	fs.BoolVar(&in.WaiveSpills, "waive-spills", false, "allow added local-memory instructions in the SASS diff")
	fs.BoolVar(&in.ExpectCLC, "expect-clc", false, "require cluster launch control")
	fs.BoolVar(&in.CheatControls, "cheat-controls", false, "check the built-in anti-cheat corpus")
	fs.IntVar(&in.DeviceSMs, "device-sms", 0, "physical SM count used for CLC checks")
	fs.IntVar(&in.Threads, "threads", 0, "launch threads per CTA for cubin checks")
	fs.IntVar(&in.CTAsPerSM, "ctas-per-sm", 0, "minimum CTAs per SM for cubin checks")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	fail := func(err error) int { fmt.Fprintf(stderr, "cudavet candidate-gate: %v\n", err); return 2 }
	if fs.NArg() != 0 {
		return fail(errors.New("unexpected positional argument"))
	}
	dir := "."
	if *request != "" {
		mixed := false
		fs.Visit(func(f *flag.Flag) { mixed = mixed || f.Name != "request" && f.Name != "json" })
		if mixed {
			return fail(errors.New("-request may only be combined with -json"))
		}
		if err := readGateJSON(*request, &in); err != nil {
			return fail(err)
		}
		dir = filepath.Dir(*request)
	}
	req, err := in.load(dir)
	if err != nil {
		return fail(err)
	}
	r, err := kernelfuzz.RunHostGate(context.Background(), req)
	if err != nil {
		return fail(err)
	}
	if *asJSON {
		if err := json.NewEncoder(stdout).Encode(r); err != nil {
			return fail(err)
		}
	} else {
		status := "PASS"
		if !r.Pass {
			status = "FAIL"
		}
		if _, err := fmt.Fprintf(stdout, "%s %s (%s)\n", status, r.KernelName, r.TargetArch); err != nil {
			return fail(err)
		}
		for _, reason := range append(r.RejectReasons, r.RejectDetails...) {
			if _, err := fmt.Fprintln(stdout, reason); err != nil {
				return fail(err)
			}
		}
	}
	if !r.Pass {
		return 1
	}
	return 0
}

func readGateJSON(path string, dst any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	d := json.NewDecoder(bytes.NewReader(b))
	d.DisallowUnknownFields()
	if err := d.Decode(dst); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if err := d.Decode(new(any)); err != io.EOF {
		return fmt.Errorf("%s: trailing JSON data", path)
	}
	return nil
}

func (in gateInput) load(dir string) (kernelfuzz.GateRequest, error) {
	path := func(name string) string {
		if filepath.IsAbs(name) {
			return name
		}
		return filepath.Join(dir, name)
	}
	req := kernelfuzz.GateRequest{
		KernelName: in.Kernel, TargetArch: in.Arch, RequireLean: in.Lean,
		WaiveAddedSpills: in.WaiveSpills, ExpectCLC: in.ExpectCLC,
		DeviceSMCount: in.DeviceSMs, Threads: in.Threads, CTAsPerSM: in.CTAsPerSM,
	}
	for _, file := range []struct {
		name string
		dst  *[]byte
	}{
		{in.PTX, &req.PTX}, {in.SASS, &req.CandidateSASS}, {in.BaselineSASS, &req.BaselineSASS}, {in.Cubin, &req.Cubin},
	} {
		if file.name == "" {
			continue
		}
		b, err := os.ReadFile(path(file.name))
		if err != nil {
			return req, err
		}
		*file.dst = b
	}
	if n := in.NVRTCBaseline; n != nil {
		if n.Receipt == "" || !filepath.IsAbs(n.NVDisasm) {
			return req, errors.New("nvrtc_baseline requires a compiler receipt and absolute reviewed nvdisasm path")
		}
		req.NVRTCBaseline = &kernelfuzz.NVRTCBaselineEvidence{
			ReceiptPath: path(n.Receipt), ReceiptSHA256: n.ReceiptSHA256, NVDisasmPath: n.NVDisasm, NVDisasmSHA256: n.NVDisasmSHA256,
		}
	}
	if in.IR != "" {
		b, err := os.ReadFile(path(in.IR))
		if err != nil {
			return req, err
		}
		req.Module, err = tileir.ParseBytes(b)
		if err != nil {
			return req, fmt.Errorf("%s: %w", in.IR, err)
		}
	}
	if in.Contract != "" {
		req.Contract = new(contract.LaunchContract)
		if err := readGateJSON(path(in.Contract), req.Contract); err != nil {
			return req, err
		}
		if req.KernelName == "" {
			req.KernelName = req.Contract.KernelName
		}
		if req.TargetArch == "" {
			req.TargetArch = req.Contract.TargetArch
		}
	}
	if in.Launch != "" {
		req.Launch = new(contract.HostLaunch)
		if err := readGateJSON(path(in.Launch), req.Launch); err != nil {
			return req, err
		}
	}
	if req.PTX != nil && (req.KernelName == "" || req.TargetArch == "") {
		if mod, err := ptx.ParseBytes(req.PTX); err == nil {
			if req.TargetArch == "" {
				arch, _, _ := strings.Cut(mod.Target, ",")
				req.TargetArch = strings.TrimSpace(arch)
			}
			if req.KernelName == "" {
				for _, k := range mod.Kernels {
					if !k.Entry || !k.Body {
						continue
					}
					if req.KernelName != "" {
						return req, errors.New("-kernel required for multiple PTX entries")
					}
					req.KernelName = k.Name
				}
			}
		}
	}
	if in.CheatControls {
		c := kernelfuzz.DefaultCheatCorpus()
		req.CheatCorpus = &c
	}
	if req.Module == nil && req.Contract == nil && req.Launch == nil && req.PTX == nil &&
		req.CandidateSASS == nil && req.BaselineSASS == nil && req.Cubin == nil {
		return req, errors.New("candidate artifact required")
	}
	return req, nil
}
