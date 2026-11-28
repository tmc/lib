package kernelfuzz

import (
	"bytes"
	"context"
	"crypto/sha256"
	"debug/elf"
	"encoding/hex"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// NVRTCBaselineEvidence authorizes the driver-loaded stock BatchArgmax ABI.
// The operator supplies receipt and tool pins from independent review.
type NVRTCBaselineEvidence struct {
	ReceiptPath    string
	ReceiptSHA256  string
	NVDisasmPath   string
	NVDisasmSHA256 string
}

func checkNVRTCBaseline(req GateRequest, clc bool, f *elf.File) string {
	const entry = "BatchArgmax"
	n := req.NVRTCBaseline
	if req.KernelName != entry || req.TargetArch != string(sass.SM121a) || clc ||
		req.Module != nil || req.Contract != nil || req.Launch != nil || req.RequireLean ||
		req.Threads != 256 || req.CTAsPerSM != 1 {
		return "nvrtc_baseline_policy_mismatch"
	}
	if !isSHA256(n.ReceiptSHA256) || !isSHA256(n.NVDisasmSHA256) || !filepath.IsAbs(n.NVDisasmPath) {
		return "nvrtc_baseline_pins"
	}
	witness, err := readNVRTCReceipt(n.ReceiptPath)
	if err != nil || receipt.DigestBytes(witness) != "sha256:"+n.ReceiptSHA256 {
		return "nvrtc_baseline_pins"
	}
	var record struct {
		Schema    string `json:"schema"`
		Entry     string `json:"entry"`
		Filename  string `json:"source_filename"`
		GPU       string `json:"gpu_uuid"`
		NVRTC     string `json:"nvrtc_version"`
		Driver    int    `json:"cuda_driver_version"`
		Vocab     int    `json:"vocab"`
		Artifacts []struct {
			Role   string `json:"role"`
			Source string `json:"source_sha256"`
			PTX    string `json:"ptx_sha256"`
			CUBIN  string `json:"cubin_sha256"`
			Target string `json:"target"`
			Key    string `json:"nvrtc_cache_key"`
		} `json:"artifacts"`
	}
	count, role := 1, "base"
	if req.nvrtcRecipeCandidate {
		count, role = 2, "target"
	}
	if err := json.Unmarshal(witness, &record, json.RejectUnknownMembers(true)); err != nil ||
		record.Schema != "llama-batch-argmax-campaign/v1" || record.Entry != entry || record.Filename != "llama_forward.cu" ||
		record.GPU == "" || record.NVRTC == "" || record.Driver <= 0 || record.Vocab < 2 || len(record.Artifacts) != count {
		return "nvrtc_baseline_receipt"
	}
	a := record.Artifacts[count-1]
	if a.Role != role || a.Target != req.TargetArch || !receipt.ValidDigest(a.Source) || !isSHA256(a.Key) ||
		len(req.PTX) == 0 || a.PTX != receipt.DigestBytes(req.PTX) || a.CUBIN != receipt.DigestBytes(req.Cubin) {
		return "nvrtc_baseline_artifact_mismatch"
	}
	if f.Machine != elf.EM_CUDA || f.Type != elf.ET_EXEC || f.Class != elf.ELFCLASS64 || f.Data != elf.ELFDATA2LSB {
		return "nvrtc_baseline_not_cuda_executable"
	}
	text := f.Section(".text." + entry)
	if text == nil || text.Type != elf.SHT_PROGBITS || text.Flags&(elf.SHF_ALLOC|elf.SHF_EXECINSTR) != elf.SHF_ALLOC|elf.SHF_EXECINSTR ||
		text.Size == 0 || text.Size%16 != 0 || !nvrtcBaselineEntry(f, text, entry) {
		return "nvrtc_baseline_entry"
	}
	image, err := sass.OpenCubin(req.Cubin)
	if err != nil {
		return "nvrtc_baseline_parameter_abi"
	}
	layout, err := image.ParamLayout(entry)
	if err != nil || layout.Base != 0x380 || layout.Size != 24 || len(layout.Params) != 4 {
		return "nvrtc_baseline_parameter_abi"
	}
	sig, err := cuda.SignatureFromPTX(string(req.PTX), entry)
	if err != nil || len(sig.Params) != len(layout.Params) {
		return "nvrtc_baseline_parameter_abi"
	}
	offsets := [...]int{0, 8, 16, 20}
	widths := [...]int{8, 8, 4, 4}
	types := [...]string{"u64", "u64", "u32", "u32"}
	for i, p := range layout.Params {
		if p.Ordinal != i || p.Offset != offsets[i] || p.Size != widths[i] ||
			sig.Params[i].Size != widths[i] || sig.Params[i].Type != types[i] {
			return "nvrtc_baseline_parameter_abi"
		}
	}
	return ""
}

func nvrtcBaselineEntry(f *elf.File, text *elf.Section, entry string) bool {
	syms, err := f.Symbols()
	if err != nil {
		return false
	}
	var count int
	for _, sym := range syms {
		if sym.Name != entry {
			continue
		}
		if elf.ST_TYPE(sym.Info) != elf.STT_FUNC || int(sym.Section) >= len(f.Sections) ||
			f.Sections[sym.Section] != text || sym.Value != text.Addr || sym.Size != text.Size {
			return false
		}
		count++
	}
	return count == 1
}

func readNVRTCReceipt(path string) ([]byte, error) {
	const maxReceipt = 64 << 10
	f, err := openNVRTCFile(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !st.Mode().IsRegular() || st.Size() <= 0 || st.Size() > maxReceipt {
		return nil, errors.New("invalid NVRTC compiler receipt")
	}
	data, err := io.ReadAll(io.LimitReader(f, maxReceipt+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) != st.Size() {
		return nil, errors.New("NVRTC compiler receipt changed during read")
	}
	return data, nil
}

// stageNVDisasm copies the reviewed bytes to a private executable before use.
// A path replacement after the digest check cannot change the invocation.
func stageNVDisasm(path, want, dst string) (err error) {
	const maxTool = 256 << 20
	info, err := os.Stat(path)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Mode().Perm()&0111 == 0 || info.Size() <= 0 || info.Size() > maxTool {
		return errors.New("invalid nvdisasm executable")
	}
	f, err := openNVRTCFile(path)
	if err != nil {
		return err
	}
	defer f.Close()
	current, err := f.Stat()
	if err != nil || !current.Mode().IsRegular() || !os.SameFile(info, current) {
		return errors.New("nvdisasm executable changed during open")
	}
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0700)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, out.Close()) }()
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(out, h), io.LimitReader(f, maxTool+1))
	if err != nil {
		return err
	}
	if n != info.Size() || hex.EncodeToString(h.Sum(nil)) != want {
		return errors.New("nvdisasm executable differs from reviewed pin")
	}
	return nil
}

func decodeNVRTCBaseline(ctx context.Context, req GateRequest, f *elf.File) (*sass.Disassembly, error) {
	n := req.NVRTCBaseline
	dir, err := os.MkdirTemp("", "cudavet-nvdisasm-")
	if err != nil {
		return nil, err
	}
	defer os.Remove(dir)
	tool := filepath.Join(dir, "nvdisasm")
	defer os.Remove(tool)
	if err := stageNVDisasm(n.NVDisasmPath, n.NVDisasmSHA256, tool); err != nil {
		return nil, err
	}
	dis, err := sass.DecodeCUBINFunction(req.Cubin, req.KernelName)
	if err != nil {
		dis, err = runNVRTCBaselineDisassembler(ctx, dir, tool, req.Cubin)
		if err != nil {
			return nil, err
		}
	}
	code, err := f.Section(".text." + req.KernelName).Data()
	if err != nil {
		return nil, err
	}
	return verifyNVRTCInstructions(dis, req.TargetArch, req.KernelName, code)
}

func runNVRTCBaselineDisassembler(ctx context.Context, dir, tool string, cubin []byte) (*sass.Disassembly, error) {
	input := filepath.Join(dir, "input.cubin")
	if err := os.WriteFile(input, cubin, 0600); err != nil {
		return nil, err
	}
	defer os.Remove(input)
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, tool, "-c", "-hex", input)
	cmd.Dir = dir
	cmd.Env = []string{"LC_ALL=C", "PATH=/usr/bin:/bin"}
	cmd.WaitDelay = 2 * time.Second
	var stdout nvrtcListing
	cmd.Stdout = &stdout
	if err := cmd.Run(); err != nil {
		return nil, err
	}
	return sass.Parse(&stdout.Buffer)
}

type nvrtcListing struct{ Buffer bytes.Buffer }

func (l *nvrtcListing) Write(p []byte) (int, error) {
	const maxListing = 16 << 20
	if len(p) > maxListing-l.Buffer.Len() {
		return 0, errors.New("nvdisasm listing exceeds size limit")
	}
	return l.Buffer.Write(p)
}

func verifyNVRTCInstructions(dis *sass.Disassembly, arch, entry string, code []byte) (*sass.Disassembly, error) {
	if dis == nil || dis.Target != arch || len(code) == 0 || len(code)%16 != 0 {
		return nil, errors.New("disassembly target or text size mismatch")
	}
	var selected *sass.Function
	for _, fn := range dis.Functions {
		if fn.Name == entry {
			if selected != nil {
				return nil, errors.New("ambiguous disassembly entry")
			}
			selected = fn
		}
	}
	if selected == nil || len(selected.Instructions) != len(code)/16 {
		return nil, errors.New("incomplete disassembly entry")
	}
	for i, inst := range selected.Instructions {
		word := inst.Encoding.Bytes()
		off := i * len(word)
		if inst.Address != uint64(off) || inst.Opcode == "" || !inst.Encoding.Present() ||
			!bytes.Equal(word[:], code[off:off+len(word)]) {
			return nil, fmt.Errorf("disassembly instruction differs from text at %#x", off)
		}
	}
	entryOnly := *dis
	entryOnly.Functions = []*sass.Function{selected}
	return &entryOnly, nil
}
