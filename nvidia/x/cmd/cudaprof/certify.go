package main

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudasass"
	"github.com/tmc/lib/nvidia/x/servecert"
)

const certifyUsage = `usage: cudaprof certify -model FILE -settings FILE [-receipt NAME=FILE:LABEL]... [-o FILE] capture

Certify writes a serving-image certificate (package servecert) for the
modules a capture loaded: one entry per function of each module whose
cubin the capture holds, with the effect contract read from its SASS and
the census of its wait loops. It binds -model, the model configuration,
and -settings, the serving settings, by their SHA-256. Each -receipt binds
FILE as evidence for the property NAME, labelled LABEL (PROVED, MODELED,
TESTED or NOT_RUN).

Certify writes the manifest to -o, or standard output, and its ID to
standard error. A server pins the ID; servecert.Load refuses any other
manifest.`

// receiptFlags collects -receipt NAME=FILE:LABEL values.
type receiptFlags []string

func (r *receiptFlags) String() string     { return strings.Join(*r, ",") }
func (r *receiptFlags) Set(v string) error { *r = append(*r, v); return nil }

func runCertifyCommand(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("certify", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	modelPath := fs.String("model", "", "model configuration `FILE`, such as config.json")
	settingsPath := fs.String("settings", "", "serving settings `FILE`")
	out := fs.String("o", "", "write the manifest to `FILE`")
	var receipts receiptFlags
	fs.Var(&receipts, "receipt", "bind evidence `NAME=FILE:LABEL`")
	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("%w\n%s", err, certifyUsage)
	}
	if fs.NArg() != 1 || *modelPath == "" || *settingsPath == "" {
		return errors.New(certifyUsage)
	}
	model, err := os.ReadFile(*modelPath)
	if err != nil {
		return err
	}
	settings, err := os.ReadFile(*settingsPath)
	if err != nil {
		return err
	}
	m := &servecert.Manifest{
		Version:  servecert.Version,
		Model:    servecert.Bind(model, nil, servecert.Tested),
		Settings: servecert.Bind(settings, nil, servecert.Tested),
	}
	for _, r := range receipts {
		name, rest, ok1 := strings.Cut(r, "=")
		file, label, ok2 := strings.Cut(rest, ":")
		if !ok1 || !ok2 || name == "" {
			return fmt.Errorf("-receipt %q: want NAME=FILE:LABEL", r)
		}
		evidence, err := os.ReadFile(file)
		if err != nil {
			return err
		}
		if m.Receipts == nil {
			m.Receipts = make(map[string]servecert.Binding)
		}
		// A receipt covers the image the certificate covers: its model.
		m.Receipts[name] = servecert.Bind(model, evidence, servecert.Label(label))
	}
	cap, err := readCapturePathLimits(fs.Arg(0), cudacapture.Limits{})
	if err != nil {
		return fmt.Errorf("read capture %s: %w", fs.Arg(0), err)
	}
	if m.Kernels, m.Data, err = captureKernels(cap); err != nil {
		return err
	}
	m.Sort()
	id, err := m.ID()
	if err != nil {
		return err
	}
	w := stdout
	if *out != "" {
		f, err := os.Create(*out)
		if err != nil {
			return err
		}
		defer f.Close()
		w = f
	}
	if err := m.Encode(w); err != nil {
		return err
	}
	underived := 0
	for _, k := range m.Kernels {
		if k.Check() != nil {
			underived++
		}
	}
	fmt.Fprintf(stderr, "manifest %s: %d kernels, %d refused by Check, %d data modules\n", id, len(m.Kernels), underived, len(m.Data))
	return nil
}

// captureKernels reads an entry for every function of every module whose
// cubin cap holds, and returns the hashes of the modules that hold no
// code. Two loads of the same cubin give one set of entries.
func captureKernels(cap *cudacapture.Capture) (ks []servecert.Kernel, data []string, err error) {
	seen := make(map[string]bool)
	for _, mod := range cap.Modules {
		cubin := cap.Files[mod.Code.CUBIN]
		if len(cubin) == 0 {
			continue
		}
		if _, err := cudasass.OpenCubin(cubin); err != nil {
			return nil, nil, fmt.Errorf("certify: module %s: %w", mod.ID, err)
		}
		h := sha256.Sum256(cubin)
		if seen[string(h[:])] {
			continue
		}
		seen[string(h[:])] = true
		var (
			dis *cudasass.Disassembly
			err error
		)
		if listing := cap.Files[mod.Code.SASS]; mod.Code.SASS != "" && len(listing) > 0 {
			dis, err = cudasass.ParseString(string(listing))
		} else {
			dis, err = cudasass.DisassembleCUBIN(cubin)
		}
		if err != nil {
			return nil, nil, fmt.Errorf("certify: module %s: %w", mod.ID, err)
		}
		if len(dis.Functions) == 0 {
			data = append(data, hex.EncodeToString(h[:]))
			continue
		}
		mk, err := servecert.NewModule(cubin, dis)
		if err != nil {
			return nil, nil, fmt.Errorf("certify: module %s: %w", mod.ID, err)
		}
		ks = append(ks, mk...)
	}
	if len(ks) == 0 && len(data) == 0 {
		return nil, nil, errors.New("certify: the capture holds no module cubin")
	}
	return ks, data, nil
}
