package sass

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"sort"
	"strings"

	host_elf "github.com/tmc/lib/nvidia/x/host/elf"
)

// A Source disassembles a CUBIN image into functions and instructions.
type Source interface {
	DisassembleCUBIN(cubin []byte) (*Disassembly, error)
}

// NativeSource decodes CUBINs in pure Go using [DecodeCUBIN].
type NativeSource struct{}

// DisassembleCUBIN decodes cubin natively without invoking nvdisasm.
func (NativeSource) DisassembleCUBIN(cubin []byte) (*Disassembly, error) {
	return DecodeCUBIN(cubin)
}

// NvdisasmSource disassembles CUBINs by running nvdisasm with hex encodings.
type NvdisasmSource struct {
	Disassembler Disassembler
}

// DisassembleCUBIN invokes nvdisasm with [Options.PrintCode] and
// [Options.PrintHex] and parses its output.
func (s NvdisasmSource) DisassembleCUBIN(cubin []byte) (*Disassembly, error) {
	r, err := s.Disassembler.Disassemble(context.Background(), cubin, Options{
		PrintCode: true,
		PrintHex:  true,
	})
	if err != nil {
		return nil, err
	}
	return Parse(bytes.NewReader(r.Stdout))
}

// DisassembleFunction is [NvdisasmSource.DisassembleCUBIN] restricted to the
// function name: nvdisasm lists only the section of its function symbol
// ([CubinImage.FunctionIndex]). The listing of one function is the same
// whether or not the others are listed, and its size does not grow with them.
func (s NvdisasmSource) DisassembleFunction(cubin []byte, name string) (*Disassembly, error) {
	im, err := OpenCubin(cubin)
	if err != nil {
		return nil, err
	}
	idx, err := im.FunctionIndex(name)
	if err != nil {
		return nil, err
	}
	r, err := s.Disassembler.Disassemble(context.Background(), cubin, Options{
		Functions: []int{idx},
		PrintCode: true,
		PrintHex:  true,
	})
	if err != nil {
		return nil, err
	}
	return Parse(bytes.NewReader(r.Stdout))
}

// Native is the default pure-Go [Source].
var Native Source = NativeSource{}

// DecodeFunction reconstructs fn's instructions solely from their 128-bit
// [Encoding] words using [Decode] for target sm, discarding any prior text.
func DecodeFunction(sm string, fn *Function) (*Function, error) {
	if fn == nil {
		return nil, errors.New("decode function: nil function")
	}
	if _, err := tableForSM(sm); err != nil {
		return nil, err
	}

	out := &Function{
		Name:        fn.Name,
		BaseAddress: fn.BaseAddress,
		ELFSection:  fn.ELFSection,
		Symbols:     slices.Clone(fn.Symbols),
		Labels:      make(map[string]uint64),
		targetSM:    parseSMVersion(sm),
	}

	decoded := make([]DecodedInst, len(fn.Instructions))
	addrs := make([]uint64, len(fn.Instructions))
	addrSet := make(map[uint64]bool, len(fn.Instructions))
	for i, inst := range fn.Instructions {
		if !inst.Encoding.Present() {
			return nil, fmt.Errorf("decode function %s: instruction %d at %#x has no encoding", fn.Name, i, inst.Address)
		}
		di, err := Decode(sm, inst.Encoding.Bytes())
		if err != nil {
			return nil, fmt.Errorf("decode function %s at %#x: %w", fn.Name, inst.Address, err)
		}
		decoded[i] = di
		addrs[i] = inst.Address
		addrSet[inst.Address] = true
	}

	// Preserve any indirect branch target annotations from the input if present,
	// and build deterministic labels for PC-relative targets inside the function.
	extraByAddr := make(map[uint64]string)
	for _, inst := range fn.Instructions {
		if targets, ok := fn.branchTargets(inst); ok {
			var parts []string
			for _, t := range targets {
				parts = append(parts, fmt.Sprintf("%#x", t))
			}
			extraByAddr[inst.Address] = fmt.Sprintf(`(*"BRANCH_TARGETS %s"*)`, strings.Join(parts, ","))
		}
	}

	labelsByAddr := buildTargetLabels(fn.Name, out.Symbols, addrs, addrSet, decoded, nil)
	for addr, lbl := range labelsByAddr {
		out.Labels[lbl] = addr
	}

	out.Instructions = make([]Instruction, len(fn.Instructions))
	for i, di := range decoded {
		inst := fn.Instructions[i]
		out.Instructions[i] = di.instructionWithLabels(inst.Address, inst.Encoding, labelsByAddr, extraByAddr[inst.Address])
	}
	return out, nil
}

const eiattrIndirectBranchTargets = 0x34

// readIndirectBranchTargets parses EIATTR_INDIRECT_BRANCH_TARGETS (0x34) from
// .nv.info.<kernel> if present, returning brxOffset -> target offsets.
func readIndirectBranchTargets(ef *elf.File, kernel string) map[uint64][]uint64 {
	sec := ef.Section(".nv.info." + kernel)
	if sec == nil {
		return nil
	}
	data, err := sec.Data()
	if err != nil {
		return nil
	}
	out := make(map[uint64][]uint64)
	for len(data) >= 4 {
		format, attr := data[0], data[1]
		switch format {
		case 0x01, 0x02, 0x03:
			data = data[4:]
			continue
		case 0x04:
			n := int(binary.LittleEndian.Uint16(data[2:]))
			if len(data) < 4+n {
				return out
			}
			payload := data[4 : 4+n]
			data = data[4+n:]
			if attr != eiattrIndirectBranchTargets {
				continue
			}
			for len(payload) >= 12 {
				brxOff := uint64(binary.LittleEndian.Uint32(payload[0:4]))
				cnt := int(binary.LittleEndian.Uint32(payload[8:12]))
				if cnt < 0 || len(payload) < 12+4*cnt {
					break
				}
				targets := make([]uint64, cnt)
				for k := range cnt {
					targets[k] = uint64(binary.LittleEndian.Uint32(payload[12+4*k : 16+4*k]))
				}
				out[brxOff] = append(out[brxOff], targets...)
				payload = payload[12+4*cnt:]
			}
		default:
			return out
		}
	}
	return out
}

// DecodeCUBIN decodes all .text.<kernel> sections of a CUBIN ELF image in pure
// Go without invoking nvdisasm. It wraps [ErrNoISATables] when local ISA tables
// have not been generated via "go generate -run gensasstables ./x/isa/sass".
func DecodeCUBIN(cubin []byte) (*Disassembly, error) {
	return decodeCUBIN(cubin, "")
}

// DecodeCUBINFunction is [DecodeCUBIN] restricted to the section .text.<name>:
// other sections are not decoded, so an instruction outside name that the
// tables cannot decode does not fail it.
func DecodeCUBINFunction(cubin []byte, name string) (*Disassembly, error) {
	if name == "" {
		return nil, errors.New("decode cubin: empty function name")
	}
	dis, err := decodeCUBIN(cubin, name)
	if err != nil {
		return nil, err
	}
	if dis.Function(name) == nil {
		return nil, fmt.Errorf("decode cubin: no section .text.%s", name)
	}
	return dis, nil
}

// decodeCUBIN decodes the .text.<kernel> sections of cubin, or only
// .text.<only> when only is not empty.
func decodeCUBIN(cubin []byte, only string) (*Disassembly, error) {
	if err := checkCUBIN(cubin); err != nil {
		return nil, fmt.Errorf("read cubin: %w", err)
	}
	im, err := OpenCubin(cubin)
	if err != nil {
		return nil, err
	}
	var sm string
	if target, err := ReadTarget(bytes.NewReader(cubin)); err == nil {
		sm = target.String()
	} else {
		archSM, archErr := host_elf.Arch(bytes.NewReader(cubin))
		if archErr != nil {
			return nil, fmt.Errorf("decode cubin: %w", err)
		}
		sm = fmt.Sprintf("sm_%d", archSM)
	}
	if _, err := tableForSM(sm); err != nil {
		return nil, err
	}

	symsBySec := make(map[int][]Symbol)
	if syms, err := im.file.Symbols(); err == nil {
		for _, s := range syms {
			if elf.ST_TYPE(s.Info) != elf.STT_FUNC {
				continue
			}
			secIdx := int(s.Section)
			if secIdx <= 0 || secIdx >= len(im.file.Sections) {
				continue
			}
			symsBySec[secIdx] = append(symsBySec[secIdx], Symbol{
				Name:    s.Name,
				Address: s.Value,
			})
		}
	}

	dis := &Disassembly{
		Target:  sm,
		funcMap: make(map[string]*Function),
	}

	for secIdx, sec := range im.file.Sections {
		if sec.Type != elf.SHT_PROGBITS || sec.Flags&elf.SHF_EXECINSTR == 0 {
			continue
		}
		kname, ok := strings.CutPrefix(sec.Name, ".text.")
		if !ok || kname == "" || only != "" && kname != only {
			continue
		}
		code, err := sec.Data()
		if err != nil {
			return nil, fmt.Errorf("decode cubin %s: %w", sec.Name, err)
		}
		if len(code)%16 != 0 {
			return nil, fmt.Errorf("decode cubin %s: size %d is not a multiple of 16 bytes", sec.Name, len(code))
		}

		var subSyms []Symbol
		for _, s := range symsBySec[secIdx] {
			if s.Name == kname || s.Address == 0 || s.Address >= uint64(len(code)) {
				continue
			}
			subSyms = append(subSyms, s)
		}
		sort.Slice(subSyms, func(i, j int) bool {
			if subSyms[i].Address != subSyms[j].Address {
				return subSyms[i].Address < subSyms[j].Address
			}
			return subSyms[i].Name < subSyms[j].Name
		})

		nInst := len(code) / 16
		decoded := make([]DecodedInst, nInst)
		words := make([]Encoding, nInst)
		addrs := make([]uint64, nInst)
		addrSet := make(map[uint64]bool, nInst)
		for i := range nInst {
			pc := uint64(i * 16)
			var w16 [16]byte
			copy(w16[:], code[pc:pc+16])
			di, err := Decode(sm, w16)
			if err != nil {
				return nil, fmt.Errorf("decode cubin %s at %#x: %w", sec.Name, pc, err)
			}
			decoded[i] = di
			words[i] = Encoding{
				Lo: binary.LittleEndian.Uint64(w16[0:8]),
				Hi: binary.LittleEndian.Uint64(w16[8:16]),
			}
			addrs[i] = pc
			addrSet[pc] = true
		}

		indTargets := readIndirectBranchTargets(im.file, kname)
		labelsByAddr := buildTargetLabels(kname, subSyms, addrs, addrSet, decoded, indTargets)
		fnLabels := make(map[string]uint64, len(labelsByAddr))
		for addr, lbl := range labelsByAddr {
			fnLabels[lbl] = addr
		}

		extraByAddr := make(map[uint64]string)
		for brxPC, tlist := range indTargets {
			var names []string
			for _, t := range tlist {
				if lbl, ok := labelsByAddr[t]; ok {
					names = append(names, lbl)
				} else {
					names = append(names, fmt.Sprintf("%#x", t))
				}
			}
			if len(names) > 0 {
				extraByAddr[brxPC] = fmt.Sprintf(`(*"BRANCH_TARGETS %s"*)`, strings.Join(names, ","))
			}
		}

		insts := make([]Instruction, nInst)
		for i, di := range decoded {
			pc := addrs[i]
			insts[i] = di.instructionWithLabels(pc, words[i], labelsByAddr, extraByAddr[pc])
		}

		fn := &Function{
			Name:         kname,
			BaseAddress:  sec.Addr,
			Instructions: insts,
			Symbols:      subSyms,
			ELFSection:   sec.Name,
			Labels:       fnLabels,
			targetSM:     parseSMVersion(sm),
		}
		dis.Functions = append(dis.Functions, fn)
		dis.funcMap[kname] = fn
		dis.sections = append(dis.sections, Section{
			Name:       kname,
			Text:       bytes.Clone(code),
			ELFSection: sec.Name,
		})
	}
	return dis, nil
}

func buildTargetLabels(
	fnName string,
	syms []Symbol,
	addrs []uint64,
	addrSet map[uint64]bool,
	decoded []DecodedInst,
	indTargets map[uint64][]uint64,
) map[uint64]string {
	labels := make(map[uint64]string)
	if len(addrs) > 0 && addrs[0] == 0 && fnName != "" {
		labels[0] = fnName
	}
	for _, s := range syms {
		labels[s.Address] = s.Name
	}
	var wantAddrs []uint64
	seen := make(map[uint64]bool)
	record := func(t uint64) {
		if !addrSet[t] || seen[t] {
			return
		}
		if _, hasSym := labels[t]; hasSym {
			return
		}
		seen[t] = true
		wantAddrs = append(wantAddrs, t)
	}
	for i, di := range decoded {
		pc := addrs[i]
		for _, op := range di.Operands {
			if op.Role == OperandTarget || (di.Mnemonic == "RET" && strings.Contains(op.Text, " ")) {
				record(uint64(int64(pc) + 16 + op.relOff))
			}
		}
	}
	for _, ts := range indTargets {
		for _, t := range ts {
			record(t)
		}
	}
	slices.Sort(wantAddrs)
	for idx, a := range wantAddrs {
		labels[a] = fmt.Sprintf(".L_x_%d", idx)
	}
	return labels
}

// ContractFrom reads the contract of kernel in im using src to obtain its SASS.
func (im *CubinImage) ContractFrom(src Source, kernel string) (*Contract, error) {
	if src == nil {
		return nil, fmt.Errorf("contract %s: nil source", kernel)
	}
	dis, err := src.DisassembleCUBIN(im.data)
	if err != nil {
		return nil, fmt.Errorf("contract %s: %w", kernel, err)
	}
	fn := dis.Function(kernel)
	if fn == nil {
		return nil, fmt.Errorf("contract %s: kernel not found in disassembly", kernel)
	}
	return im.Contract(fn, kernel)
}

// DecodeContract reads the contract of kernel in im natively without nvdisasm.
func (im *CubinImage) DecodeContract(kernel string) (*Contract, error) {
	return im.ContractFrom(Native, kernel)
}

// ComputePressure computes per-instruction live register counts across fn's CFG
// by backward dataflow to a fixed point, without invoking nvdisasm.
func ComputePressure(fn *Function, arch Arch) (map[uint64]RegisterPressure, error) {
	if fn == nil || len(fn.Instructions) == 0 {
		return nil, errors.New("compute pressure: no instructions")
	}
	g, err := NewCFG(fn)
	if err != nil {
		return nil, fmt.Errorf("compute pressure %s: %w", fn.Name, err)
	}
	if g.IsDegenerate {
		return nil, fmt.Errorf("compute pressure %s: degenerate control flow graph", fn.Name)
	}

	// Precompute (defs, uses) for every instruction in each block.
	type instDU struct {
		defs, uses []Register
		always     bool
	}
	blockDU := make([][]instDU, len(g.Blocks))
	for bi, blk := range g.Blocks {
		duList := make([]instDU, len(blk.Instructions))
		for ii, inst := range blk.Instructions {
			defs, uses, ok := DefsUses(inst)
			if !ok {
				if !inst.Encoding.Present() {
					return nil, fmt.Errorf("compute pressure %s at %#x: opcode %q is outside the covered subset and has no encoding", fn.Name, inst.Address, inst.Opcode)
				}
				di, decErr := Decode(string(arch), inst.Encoding.Bytes())
				if decErr != nil {
					return nil, fmt.Errorf("compute pressure %s at %#x: %w", fn.Name, inst.Address, decErr)
				}
				defs, uses = di.DefsUses()
			}
			alw, _ := guard(inst.Predicate)
			duList[ii] = instDU{defs: defs, uses: uses, always: alw}
		}
		blockDU[bi] = duList
	}

	// Reachability from entry block 0 (and any subroutine entry blocks).
	reachable := make([]bool, len(g.Blocks))
	var queue []int
	if len(g.Blocks) > 0 {
		reachable[0] = true
		queue = append(queue, 0)
	}
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		for _, v := range g.Successors(u) {
			if !reachable[v] {
				reachable[v] = true
				queue = append(queue, v)
			}
		}
	}

	liveIn := make([]LiveSet, len(g.Blocks))
	liveAfter := make([][]LiveSet, len(g.Blocks))
	for bi := range g.Blocks {
		liveIn[bi] = LiveSet{}
		liveAfter[bi] = make([]LiveSet, len(g.Blocks[bi].Instructions))
	}

	for changed := true; changed; {
		changed = false
		for bi := len(g.Blocks) - 1; bi >= 0; bi-- {
			if !reachable[bi] {
				continue
			}
			cur := LiveSet{}
			for _, succ := range g.Successors(bi) {
				for r := range liveIn[succ] {
					cur[r] = true
				}
			}
			duList := blockDU[bi]
			for ii := len(duList) - 1; ii >= 0; ii-- {
				snap := make(LiveSet, len(cur))
				for r := range cur {
					snap[r] = true
				}
				liveAfter[bi][ii] = snap

				if duList[ii].always {
					for _, d := range duList[ii].defs {
						delete(cur, d)
					}
				}
				for _, u := range duList[ii].uses {
					cur[u] = true
				}
			}
			if !sameLiveSet(cur, liveIn[bi]) {
				liveIn[bi] = cur
				changed = true
			}
		}
	}

	res := make(map[uint64]RegisterPressure, len(fn.Instructions))
	for bi, blk := range g.Blocks {
		for ii, inst := range blk.Instructions {
			if !reachable[bi] {
				res[inst.Address] = RegisterPressure{}
				continue
			}
			var p RegisterPressure
			for r := range liveAfter[bi][ii] {
				switch r.Class {
				case GPR:
					p.GPR++
				case Pred:
					p.Pred++
				case UGPR:
					p.UGPR++
				case UPred:
					p.UPred++
				}
			}
			res[inst.Address] = p
		}
	}
	return res, nil
}

func sameLiveSet(a, b LiveSet) bool {
	if len(a) != len(b) {
		return false
	}
	for k := range a {
		if !b[k] {
			return false
		}
	}
	return true
}

// DecodeCUBINWithPressure decodes cubin natively via [DecodeCUBIN] and joins
// whole-CFG live register counts from [ComputePressure].
func DecodeCUBINWithPressure(cubin []byte) (*Disassembly, error) {
	dis, err := DecodeCUBIN(cubin)
	if err != nil {
		return nil, err
	}
	pmap := make(map[string]map[uint64]RegisterPressure, len(dis.Functions))
	for _, fn := range dis.Functions {
		fp, pErr := ComputePressure(fn, Arch(dis.Target))
		if pErr != nil {
			dis.PressureErr = pErr
			return dis, nil
		}
		pmap[fn.Name] = fp
	}
	if err := JoinPressure(dis, pmap); err != nil {
		return nil, err
	}
	return dis, nil
}
