package main

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/nn/serve/cert"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

const certifyUsage = `usage: cudaprof certify -model FILE -settings FILE [-receipt NAME=FILE:LABEL]... [-sass FILE] [-o FILE] capture|module.cubin...
       cudaprof certify -verify MANIFEST -id ID [-model FILE] [-settings FILE] [-json] [capture|module.cubin...]

Certify writes a serving-image certificate (package servecert) for the
modules a capture loaded or for standalone .cubin / .cubin.hex / .fatbin
files: one entry per function of each module, with the effect contract read
from its SASS and the census of its wait loops. It binds -model, the model
configuration, and -settings, the serving settings, by their SHA-256. Each
-receipt binds FILE as evidence for the property NAME, labelled LABEL
(PROVED, MODELED, TESTED or NOT_RUN).

Certify writes the manifest to -o, or standard output, and its ID to
standard error. With -verify MANIFEST -id ID, certify checks the pinned
manifest ID, every recorded kernel contract, optional -model and -settings
hashes, and every supplied capture or module cubin against servecert.`

// receiptFlags collects -receipt NAME=FILE:LABEL values.
type receiptFlags []string

func (r *receiptFlags) String() string     { return strings.Join(*r, ",") }
func (r *receiptFlags) Set(v string) error { *r = append(*r, v); return nil }

// CertifyVerifyReport is the JSON output of "cudaprof certify -verify ... -json".
type CertifyVerifyReport struct {
	ManifestID     string   `json:"manifest_id"`
	Kernels        int      `json:"kernels"`
	DataModules    int      `json:"data_modules"`
	ModulesChecked int      `json:"modules_checked"`
	OK             bool     `json:"ok"`
	Errors         []string `json:"errors,omitempty"`
}

func runCertifyCommand(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("certify", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	modelPath := fs.String("model", "", "model configuration `FILE`, such as config.json")
	settingsPath := fs.String("settings", "", "serving settings `FILE`")
	sassPath := fs.String("sass", "", "nvdisasm listing `FILE` when certifying one standalone cubin")
	out := fs.String("o", "", "write the manifest to `FILE`")
	verifyPath := fs.String("verify", "", "verify an existing manifest `FILE`")
	idFlag := fs.String("id", "", "expected manifest SHA-256 `ID` for -verify")
	jsonFlag := fs.Bool("json", false, "write JSON summary in -verify mode")
	var receipts receiptFlags
	fs.Var(&receipts, "receipt", "bind evidence `NAME=FILE:LABEL`")
	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("%w\n%s", err, certifyUsage)
	}
	if *verifyPath != "" {
		if *out != "" || *sassPath != "" || len(receipts) > 0 || *idFlag == "" {
			return errors.New(certifyUsage)
		}
		return verifyCertifyManifest(*verifyPath, *idFlag, *modelPath, *settingsPath, *jsonFlag, fs.Args(), stdout)
	}
	if *idFlag != "" || *jsonFlag {
		return errors.New(certifyUsage)
	}
	if fs.NArg() < 1 || *modelPath == "" || *settingsPath == "" {
		return errors.New(certifyUsage)
	}
	if *sassPath != "" && fs.NArg() != 1 {
		return errors.New("certify: -sass applies only to a single standalone cubin")
	}

	model, err := os.ReadFile(*modelPath)
	if err != nil {
		return err
	}
	settings, err := os.ReadFile(*settingsPath)
	if err != nil {
		return err
	}
	m := &cert.Manifest{
		Version:  cert.Version,
		Model:    cert.Bind(model, nil, cert.Tested),
		Settings: cert.Bind(settings, nil, cert.Tested),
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
			m.Receipts = make(map[string]cert.Binding)
		}
		// A receipt covers the image the certificate covers: its model.
		m.Receipts[name] = cert.Bind(model, evidence, cert.Label(label))
	}

	posArgs := fs.Args()
	if allCubinArgs(posArgs) {
		m.Kernels, m.Data, err = standaloneCubinKernels(posArgs, *sassPath)
		if err != nil {
			return err
		}
	} else {
		if len(posArgs) != 1 || *sassPath != "" || anyCubinArg(posArgs) {
			return errors.New(certifyUsage)
		}
		cap, err := readCapturePathLimits(posArgs[0], cudaprof.Limits{})
		if err != nil {
			return fmt.Errorf("read capture %s: %w", posArgs[0], err)
		}
		if m.Kernels, m.Data, err = captureKernels(cap); err != nil {
			return err
		}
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

func verifyCertifyManifest(manifestPath, wantID, modelPath, settingsPath string, asJSON bool, targets []string, stdout io.Writer) error {
	f, err := os.Open(manifestPath)
	if err != nil {
		return err
	}
	defer f.Close()
	m, err := cert.Load(f, wantID)
	if err != nil {
		if asJSON {
			_ = writeSASSJSON(stdout, CertifyVerifyReport{
				ManifestID: wantID,
				OK:         false,
				Errors:     []string{err.Error()},
			})
		}
		return err
	}

	var errs []string
	for _, k := range m.Kernels {
		if err := k.Check(); err != nil {
			errs = append(errs, err.Error())
		}
	}
	if modelPath != "" {
		model, err := os.ReadFile(modelPath)
		if err != nil {
			return err
		}
		if got := sha256Hex(model); got != m.Model.Covers {
			errs = append(errs, fmt.Sprintf("model configuration hashes to %.12s, the certificate covers %.12s", got, m.Model.Covers))
		}
	}
	if settingsPath != "" {
		settings, err := os.ReadFile(settingsPath)
		if err != nil {
			return err
		}
		if got := sha256Hex(settings); got != m.Settings.Covers {
			errs = append(errs, fmt.Sprintf("settings hash to %.12s, the certificate covers %.12s", got, m.Settings.Covers))
		}
	}

	modules, err := loadVerifyModules(targets)
	if err != nil {
		return err
	}
	clause := m.Clause()
	for _, cubin := range modules {
		if err := clause.Check(kernel.Subject{Point: kernel.Load, Native: cubin}); err != nil {
			errs = append(errs, err.Error())
		}
	}

	rep := CertifyVerifyReport{
		ManifestID:     wantID,
		Kernels:        len(m.Kernels),
		DataModules:    len(m.Data),
		ModulesChecked: len(modules),
		OK:             len(errs) == 0,
		Errors:         errs,
	}
	if asJSON {
		if err := writeSASSJSON(stdout, rep); err != nil {
			return err
		}
	} else if rep.OK {
		fmt.Fprintf(stdout, "verified manifest %s: %d kernels, %d modules checked\n", wantID, rep.Kernels, rep.ModulesChecked)
	}
	if !rep.OK {
		return fmt.Errorf("certify: verification failed: %s", strings.Join(errs, "; "))
	}
	return nil
}

func loadVerifyModules(targets []string) ([][]byte, error) {
	if len(targets) == 0 {
		return nil, nil
	}
	if allCubinArgs(targets) {
		out := make([][]byte, 0, len(targets))
		for _, p := range targets {
			cubins, err := readCertImageCubins(p)
			if err != nil {
				return nil, err
			}
			out = append(out, cubins...)
		}
		return out, nil
	}
	if len(targets) != 1 || anyCubinArg(targets) {
		return nil, errors.New(certifyUsage)
	}
	cap, err := readCapturePathLimits(targets[0], cudaprof.Limits{})
	if err != nil {
		return nil, fmt.Errorf("read capture %s: %w", targets[0], err)
	}
	var out [][]byte
	for _, mod := range cap.Modules {
		if b := cap.Files[mod.Code.CUBIN]; len(b) > 0 {
			out = append(out, b)
		}
	}
	if len(out) == 0 {
		return nil, errors.New("certify: the capture holds no module cubin")
	}
	return out, nil
}

func isCertCubinArg(p string) bool {
	lower := strings.ToLower(p)
	return strings.HasSuffix(lower, ".cubin") || strings.HasSuffix(lower, ".cubin.hex") ||
		strings.HasSuffix(lower, ".fatbin") || strings.HasSuffix(lower, ".fatbin.hex")
}

func allCubinArgs(args []string) bool {
	if len(args) == 0 {
		return false
	}
	for _, a := range args {
		if !isCertCubinArg(a) {
			return false
		}
	}
	return true
}

func anyCubinArg(args []string) bool {
	for _, a := range args {
		if isCertCubinArg(a) {
			return true
		}
	}
	return false
}

func readCertCubinBytes(path string) ([]byte, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if strings.HasSuffix(strings.ToLower(path), ".hex") {
		raw, err := hex.DecodeString(strings.Join(strings.Fields(string(data)), ""))
		if err != nil {
			return nil, fmt.Errorf("certify: decode %s: %w", filepath.Base(path), err)
		}
		return raw, nil
	}
	if !bytes.HasPrefix(data, []byte("\x7fELF")) && !elfinspect.IsFatbin(data) {
		clean := strings.Join(strings.Fields(string(data)), "")
		if len(clean) >= 8 && len(clean)%2 == 0 {
			if raw, err := hex.DecodeString(clean); err == nil && (bytes.HasPrefix(raw, []byte("\x7fELF")) || elfinspect.IsFatbin(raw)) {
				return raw, nil
			}
		}
	}
	return data, nil
}

func readCertImageCubins(path string) ([][]byte, error) {
	raw, err := readCertCubinBytes(path)
	if err != nil {
		return nil, err
	}
	if !elfinspect.IsFatbin(raw) {
		return [][]byte{raw}, nil
	}
	entries, err := elfinspect.UnwrapCubins(raw)
	if err != nil {
		return nil, fmt.Errorf("certify: %s: %w", filepath.Base(path), err)
	}
	if len(entries) == 0 {
		return nil, fmt.Errorf("certify: %s contains no cubin entries", filepath.Base(path))
	}
	out := make([][]byte, len(entries))
	for i, e := range entries {
		out[i] = e.Data
	}
	return out, nil
}

func certSidecarPath(path string) string {
	base := strings.TrimSuffix(path, ".hex")
	switch {
	case strings.HasSuffix(base, ".cubin"):
		base = strings.TrimSuffix(base, ".cubin")
	case strings.HasSuffix(base, ".fatbin"):
		base = strings.TrimSuffix(base, ".fatbin")
	}
	return base + ".sass"
}

func standaloneCubinKernels(paths []string, explicitSASS string) (ks []cert.Kernel, data []string, err error) {
	seen := make(map[string]bool, len(paths))
	for _, p := range paths {
		cubins, err := readCertImageCubins(p)
		if err != nil {
			return nil, nil, err
		}
		sassFile := explicitSASS
		if sassFile == "" {
			if sidecar := certSidecarPath(p); sidecar != "" {
				if _, err := os.Stat(sidecar); err == nil {
					sassFile = sidecar
				}
			}
		}
		if len(cubins) > 1 && sassFile != "" {
			return nil, nil, fmt.Errorf("certify: %s contains %d cubins; a single SASS listing applies only to a single-cubin image", filepath.Base(p), len(cubins))
		}
		for _, cubin := range cubins {
			if _, err := sass.OpenCubin(cubin); err != nil {
				return nil, nil, fmt.Errorf("certify: %s: %w", filepath.Base(p), err)
			}
			h := sha256.Sum256(cubin)
			if seen[string(h[:])] {
				continue
			}
			seen[string(h[:])] = true

			ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
			if err != nil {
				return nil, nil, fmt.Errorf("certify: %s: %w", filepath.Base(p), err)
			}
			elfKernels, kerr := elfinspect.Kernels(ef)
			if kerr != nil {
				ef.Close()
				return nil, nil, fmt.Errorf("certify: %s: %w", filepath.Base(p), kerr)
			}
			sm, _ := elfinspect.Arch(bytes.NewReader(cubin))
			hasCode := len(elfKernels) > 0 || elfHasExecSection(ef)
			dis, err := loadCertDisassembly(p, sassFile, cubin, sm, hasCode, elfKernels, func(name string) certSectionData {
				sec := ef.Section(name)
				if sec == nil {
					return nil
				}
				return sec
			})
			ef.Close()
			if err != nil {
				return nil, nil, fmt.Errorf("certify: %s: %w", filepath.Base(p), err)
			}
			if !hasCode {
				data = append(data, hex.EncodeToString(h[:]))
				continue
			}
			mk, err := cert.NewModule(cubin, dis)
			if err != nil {
				return nil, nil, fmt.Errorf("certify: %s: %w", filepath.Base(p), err)
			}
			ks = append(ks, mk...)
		}
	}
	if len(ks) == 0 && len(data) == 0 {
		return nil, nil, errors.New("certify: no module cubins supplied")
	}
	return ks, data, nil
}

func elfHasExecSection(ef *elf.File) bool {
	for _, s := range ef.Sections {
		if s.Flags&elf.SHF_EXECINSTR != 0 && s.Size > 0 {
			return true
		}
	}
	return false
}

type certSectionData interface{ Data() ([]byte, error) }

func loadCertDisassembly(cubinPath, sassFile string, cubin []byte, sm int, hasCode bool, elfKernels []elfinspect.Kernel, section func(string) certSectionData) (*sass.Disassembly, error) {
	var (
		dis *sass.Disassembly
		err error
	)
	switch {
	case sassFile != "":
		listing, err := os.ReadFile(sassFile)
		if err != nil {
			return nil, err
		}
		dis, err = sass.ParseString(string(listing))
		if err != nil {
			return nil, err
		}
	case !hasCode:
		return &sass.Disassembly{}, nil
	default:
		dis, err = decodeOrDisassembleCUBIN(cubin)
		if err != nil {
			return nil, err
		}
	}
	if !hasCode {
		if len(dis.Functions) > 0 {
			return nil, fmt.Errorf("SASS listing names functions for code-free module %s", filepath.Base(cubinPath))
		}
		return dis, nil
	}
	for _, k := range elfKernels {
		if dis.Function(k.Name) == nil {
			return nil, fmt.Errorf("SASS listing has no function %q", k.Name)
		}
	}
	if len(dis.Functions) == 0 {
		return nil, fmt.Errorf("SASS listing has no functions for executable module %s", filepath.Base(cubinPath))
	}
	for _, fn := range dis.Functions {
		sec := section(".text." + fn.Name)
		if sec == nil {
			return nil, fmt.Errorf("SASS listing does not match %s: no code section .text.%s", filepath.Base(cubinPath), fn.Name)
		}
		if err := verifyCertEncodings(sec, fn, sm); err != nil {
			return nil, fmt.Errorf("SASS listing does not match %s: %w", filepath.Base(cubinPath), err)
		}
	}
	return dis, nil
}

func verifyCertEncodings(sec certSectionData, fn *sass.Function, sm int) error {
	code, err := sec.Data()
	if err != nil {
		return err
	}
	stride := uint64(16)
	if sm > 0 && sm < 70 {
		stride = 8
	}
	if len(code) == 0 || uint64(len(code))%stride != 0 {
		return fmt.Errorf(".text.%s size %d is not a non-zero multiple of %d bytes", fn.Name, len(code), stride)
	}
	wantInsts := uint64(len(code)) / stride
	if uint64(len(fn.Instructions)) != wantInsts {
		return fmt.Errorf("%s lists %d instructions, .text.%s has %d", fn.Name, len(fn.Instructions), fn.Name, wantInsts)
	}
	anyPresent, allPresent := false, true
	for i, in := range fn.Instructions {
		wantAddr := uint64(i) * stride
		if in.Address != wantAddr {
			return fmt.Errorf("%s instruction %d at %#x, want %#x", fn.Name, i, in.Address, wantAddr)
		}
		if stride == 16 && in.Encoding.Present() {
			anyPresent = true
			b := in.Encoding.Bytes()
			if !bytes.Equal(code[wantAddr:wantAddr+16], b[:]) {
				return fmt.Errorf("%s+%#x: listed %s disagrees with .text.%s", fn.Name, in.Address, in.Encoding, fn.Name)
			}
		} else {
			allPresent = false
		}
	}
	if anyPresent && !allPresent {
		return fmt.Errorf("%s mixes instructions with and without encoding words", fn.Name)
	}
	return nil
}

// captureKernels reads an entry for every function of every module whose
// cubin cap holds, and returns the hashes of the modules that hold no
// code. Two loads of the same cubin give one set of entries.
func captureKernels(cap *cudaprof.Capture) (ks []cert.Kernel, data []string, err error) {
	seen := make(map[string]bool)
	for _, mod := range cap.Modules {
		cubin := cap.Files[mod.Code.CUBIN]
		if len(cubin) == 0 {
			continue
		}
		if _, err := sass.OpenCubin(cubin); err != nil {
			return nil, nil, fmt.Errorf("certify: module %s: %w", mod.ID, err)
		}
		h := sha256.Sum256(cubin)
		if seen[string(h[:])] {
			continue
		}
		seen[string(h[:])] = true
		var (
			dis *sass.Disassembly
			err error
		)
		if listing := cap.Files[mod.Code.SASS]; mod.Code.SASS != "" && len(listing) > 0 {
			dis, err = sass.ParseString(string(listing))
		} else {
			dis, err = decodeOrDisassembleCUBIN(cubin)
		}
		if err != nil {
			return nil, nil, fmt.Errorf("certify: module %s: %w", mod.ID, err)
		}
		if len(dis.Functions) == 0 {
			data = append(data, hex.EncodeToString(h[:]))
			continue
		}
		mk, err := cert.NewModule(cubin, dis)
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
