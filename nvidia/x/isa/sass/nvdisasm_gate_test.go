package sass_test

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"math/bits"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/nvdisasmoracle"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// nvdisasmGateAllowlist lists single-bit-mutant disagreements where Decode
// accepts an encoding that nvdisasm rejects through CONDITIONS expressions not
// compiled into the static ISA tables. Real compiler-emitted words are never
// excused by this table.
var nvdisasmGateAllowlist = map[string]string{
	// Opcode-bit mutants landing on ldgmc_int__Ra32 whose CONDITIONS reject
	// out-of-domain modifier combinations.
	"accept:LDGMC": "CONDITIONS not evaluated on opcode-bit mutant",
	// Opcode-bit mutants landing on bar__SYNCALL_dfrBlk_noSrc_II whose
	// CONDITIONS reject the mutated barrier count/mode combination.
	"accept:BAR": "CONDITIONS not evaluated on opcode-bit mutant",
	// Opcode-bit mutants landing on imma_sp_ whose CONDITIONS reject invalid
	// sparse metadata/register combinations.
	"accept:IMMA": "CONDITIONS not evaluated on opcode-bit mutant",
	// Opcode-bit mutant landing on f2f_f64_upconvert__R_UR32_R_RUR whose
	// CONDITIONS reject unaligned destination register pairs.
	"accept:F2F": "CONDITIONS not evaluated on opcode-bit mutant",
	// Opcode-bit mutants landing on ucgabarget_ whose CONDITIONS reject
	// out-of-range uniform register indices.
	"accept:UCGABARGET": "CONDITIONS not evaluated on opcode-bit mutant",
	// Single-bit mutant on MEMBAR scope where ALTERNATE membar_tma_ carries a
	// hidden default constant (*5) that static tables intentionally skip.
	"tokens:membar_tma_:.ASYNC": "ALTERNATE hidden constant not checked on scope-bit mutant",
}

var (
	gateRegTokenRE = regexp.MustCompile(`(^|[^\w.])!?((?:U?R)(?:\d+|Z)|(?:U?P)(?:\d|T)|B\d+)\b`)
	gateHexImmRE   = regexp.MustCompile(`(^|[^\w.])(-?)0x([0-9a-fA-F]+)\b`)
)

// TestNvdisasmDecoderAndControlGate compares [sass.Decode] and
// [sass.DecodeControl] against a live nvdisasm 13.5 oracle across every
// sm_121/sm_121a instruction word in the repository test corpus plus
// single-bit flips covering all 128 bit positions.
//
// To run this gate and populate or refresh the SHA-256 oracle cache:
//
//	NVDISASM_CMD="ssh gpu-host /usr/local/cuda-13.5/bin/nvdisasm" \
//	NVDISASM_CACHE=$HOME/tmp/lib/20261119-sass-foundation/oracle-cache \
//	go test -count=1 -v -run 'Gate|Nvdisasm' ./x/isa/sass
//
// Set NVDISASM_GATE_MUTANTS=all to sweep all 128 single-bit flips of every
// distinct word instead of the default 1-in-16 bit-position sample.
func TestNvdisasmDecoderAndControlGate(t *testing.T) {
	oracle, ok := nvdisasmoracle.FromEnv()
	if !ok {
		t.Skipf("set %s to run live nvdisasm decoder and control-word gate", nvdisasmoracle.EnvCommand)
	}
	probeNop := nvdisasmoracle.EncodeWord(0x0000000000007918, 0x000fc00000000000)
	if _, err := sass.Decode("sm_121a", probeNop); errors.Is(err, sass.ErrNoISATables) {
		t.Skipf("skipping live nvdisasm decoder gate without local ISA tables: %v", err)
	}

	realWords, sources := gateCollectSM121aCorpus(t)
	if len(realWords) < 4000 {
		t.Fatalf("collected only %d distinct sm_121a words from %d sources, want >= 4000", len(realWords), sources)
	}

	words := append([]sass.Encoding(nil), realWords...)
	seen := make(map[sass.Encoding]bool, len(realWords)*9)
	for _, w := range realWords {
		seen[w] = true
	}
	fullMutants := os.Getenv("NVDISASM_GATE_MUTANTS") == "all"
	for i, w := range realWords {
		for b := 0; b < 128; b++ {
			if !fullMutants && (b+i)%16 != 0 {
				continue
			}
			m := w
			if b < 64 {
				m.Lo ^= 1 << uint(b)
			} else {
				m.Hi ^= 1 << uint(b-64)
			}
			if m.Present() && !seen[m] {
				seen[m] = true
				words = append(words, m)
			}
		}
	}

	rawWords := make([][16]byte, len(words))
	for i, w := range words {
		rawWords[i] = nvdisasmoracle.EncodeWord(w.Lo, w.Hi)
	}

	ctx := context.Background()
	toolID, err := oracle.ToolIdentity(ctx)
	if err != nil {
		t.Fatalf("oracle.ToolIdentity: %v", err)
	}
	t.Logf("nvdisasm oracle identity: %s", toolID)

	truth, err := oracle.Words(ctx, "SM121a", rawWords)
	if err != nil {
		t.Fatalf("oracle.Words(%d words): %v", len(rawWords), err)
	}

	// Gate 5: when NVDISASM_CACHE is configured, re-read from the warm cache
	// and measure warm-cache oracle lookup + full native decode + comparison.
	warmStart := time.Now()
	if oracle.CacheDir != "" {
		truth, err = oracle.Words(ctx, "SM121a", rawWords)
		if err != nil {
			t.Fatalf("oracle.Words warm cache: %v", err)
		}
	}

	type gateStats struct {
		bothOK, bothBad     int
		decOnly, nvOnly     int
		mnemonicOK, guardOK int
		controlOK           int
		regsMatch, regsTot  int
		immMatch, immTot    int
		modsMatch, modsTot  int
		disagreements       map[string]int
		examples            map[string]string
		unexpected          int
	}
	workers := min(max(1, runtime.GOMAXPROCS(0)), max(1, len(words)))
	partials := make([]gateStats, workers)
	chunk := (len(words) + workers - 1) / workers
	var wg sync.WaitGroup
	for wi := range workers {
		start := wi * chunk
		if start >= len(words) {
			break
		}
		end := min(start+chunk, len(words))
		wg.Add(1)
		go func(wi, start, end int) {
			defer wg.Done()
			st := gateStats{
				disagreements: map[string]int{},
				examples:      map[string]string{},
			}
			record := func(isReal bool, key, ex string) {
				st.disagreements[key]++
				if _, exists := st.examples[key]; !exists {
					st.examples[key] = ex
				}
				if isReal {
					st.unexpected++
					return
				}
				if _, allowed := nvdisasmGateAllowlist[key]; !allowed {
					st.unexpected++
				}
			}
			for i := start; i < end; i++ {
				w := words[i]
				isReal := i < len(realWords)
				pc := uint64(i) * 16
				nv := truth[i]
				dec, decErr := sass.Decode("sm_121a", rawWords[i])
				decOK := decErr == nil
				hexWord := fmt.Sprintf("%016x%016x", w.Hi, w.Lo)

				switch {
				case !nv.OK && !decOK:
					st.bothBad++
					continue
				case !nv.OK && decOK:
					st.decOnly++
					record(isReal, "accept:"+dec.Mnemonic, fmt.Sprintf("%s (real=%v) nvdisasm rejected, Decode accepted %s (%s)", hexWord, isReal, dec.Opcode, dec.Class))
					continue
				case nv.OK && !decOK:
					st.nvOnly++
					_, nvOp, _ := nv.Normalized()
					base, _, _ := strings.Cut(nvOp, ".")
					record(isReal, "reject:"+base, fmt.Sprintf("%s (real=%v) nvdisasm %q, Decode error: %v", hexWord, isReal, nv, decErr))
					continue
				}

				st.bothOK++
				nvPred, nvOp, nvArgs := nv.Normalized()
				nvBase, nvModStr, _ := strings.Cut(nvOp, ".")

				// Cross-verify standalone DecodeControl against DecodedInst.Control and nvdisasm.
				ctrl, ctrlErr := sass.DecodeControl(w, sass.SM121a)
				ctrlProb := ""
				switch {
				case ctrlErr != nil:
					ctrlProb = fmt.Sprintf("DecodeControl error: %v", ctrlErr)
				case !dec.HasControl || ctrl != dec.Control:
					ctrlProb = fmt.Sprintf("DecodeControl=%+v != Decode.Control=%+v (HasControl=%v)", ctrl, dec.Control, dec.HasControl)
				case isReal && ctrl.IgnoredBit125:
					ctrlProb = "real compiler word has bit 125 (IgnoredBit125) set"
				case !ctrl.Yield && ctrl.Reuse != 0:
					ctrlProb = fmt.Sprintf("Reuse=%#x nonzero with Yield=false", ctrl.Reuse)
				case strings.Count(nvArgs, ".reuse") != bits.OnesCount8(ctrl.Reuse):
					ctrlProb = fmt.Sprintf("nvdisasm printed %d .reuse suffixes, Control.Reuse=%#x (popcount %d)", strings.Count(nvArgs, ".reuse"), ctrl.Reuse, bits.OnesCount8(ctrl.Reuse))
				}
				if ctrlProb == "" {
					st.controlOK++
				} else {
					record(isReal, "control:"+dec.Class, fmt.Sprintf("%s nvdisasm %q: %s", hexWord, nv, ctrlProb))
				}

				mnemMatch := dec.Mnemonic == nvBase || nvOp == dec.Mnemonic || strings.HasPrefix(nvOp, dec.Mnemonic+".")
				if mnemMatch {
					st.mnemonicOK++
				} else {
					record(isReal, "mnemonic:"+dec.Mnemonic+"->"+nvBase, fmt.Sprintf("%s nvdisasm %q, Decode %q (%s)", hexWord, nv, dec.Opcode, dec.Class))
				}

				if dec.Predicate == nvPred {
					st.guardOK++
				} else {
					record(isReal, "guard:"+dec.Class, fmt.Sprintf("%s nvdisasm pred=%q, Decode pred=%q", hexWord, nvPred, dec.Predicate))
				}

				rm, rt, im, it, mm, mt, missing := gateCompareTokens(dec, w, pc, nvModStr, nvArgs)
				st.regsMatch += rm
				st.regsTot += rt
				st.immMatch += im
				st.immTot += it
				st.modsMatch += mm
				st.modsTot += mt
				if len(missing) > 0 && mnemMatch {
					record(isReal, "tokens:"+dec.Class+":"+strings.Join(missing, ","),
						fmt.Sprintf("%s nvdisasm %q, Decode %q %q (%s), missing %v", hexWord, nv, dec.Opcode, dec.Instruction(pc, w).Operands, dec.Class, missing))
				}
			}
			partials[wi] = st
		}(wi, start, end)
	}
	wg.Wait()

	var (
		bothOK, bothBad     int
		decOnly, nvOnly     int
		mnemonicOK, guardOK int
		controlOK           int
		regsMatch, regsTot  int
		immMatch, immTot    int
		modsMatch, modsTot  int
		disagreements       = map[string]int{}
		examples            = map[string]string{}
		unexpected          int
	)
	for _, st := range partials {
		bothOK += st.bothOK
		bothBad += st.bothBad
		decOnly += st.decOnly
		nvOnly += st.nvOnly
		mnemonicOK += st.mnemonicOK
		guardOK += st.guardOK
		controlOK += st.controlOK
		regsMatch += st.regsMatch
		regsTot += st.regsTot
		immMatch += st.immMatch
		immTot += st.immTot
		modsMatch += st.modsMatch
		modsTot += st.modsTot
		unexpected += st.unexpected
		for k, n := range st.disagreements {
			disagreements[k] += n
			if _, exists := examples[k]; !exists {
				examples[k] = st.examples[k]
			}
		}
	}

	warmElapsed := time.Since(warmStart)
	if !fullMutants && oracle.CacheDir != "" && warmElapsed >= 10*time.Second {
		t.Errorf("warm-cache gate took %v, want < 10s (Gate 5)", warmElapsed)
	}

	t.Logf("%d words (%d real from %d sources, %d single-bit mutants); warm-cache compare %v",
		len(words), len(realWords), sources, len(words)-len(realWords), warmElapsed.Round(time.Millisecond))
	t.Logf("validity: %d/%d agree (both accept %d, both reject %d); decoder-only accept %d, nvdisasm-only accept %d",
		bothOK+bothBad, len(words), bothOK, bothBad, decOnly, nvOnly)
	t.Logf("mnemonic: %d/%d; guard predicate: %d/%d; control (.reuse & DecodeControl): %d/%d",
		mnemonicOK, bothOK, guardOK, bothOK, controlOK, bothOK)
	t.Logf("registers: %d/%d tokens; immediates: %d/%d; modifiers: %d/%d",
		regsMatch, regsTot, immMatch, immTot, modsMatch, modsTot)

	var keys []string
	for k := range disagreements {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if disagreements[keys[i]] != disagreements[keys[j]] {
			return disagreements[keys[i]] > disagreements[keys[j]]
		}
		return keys[i] < keys[j]
	})
	for _, k := range keys {
		tag := "FAIL"
		if why, ok := nvdisasmGateAllowlist[k]; ok {
			tag = "allowed (" + why + ")"
		}
		t.Logf("%s %6d %s: %s", tag, disagreements[k], k, examples[k])
	}
	if unexpected > 0 {
		t.Fatalf("%d unexpected disagreements with nvdisasm", unexpected)
	}

	t.Run("SamePCBit125AndBatchTSweep", func(t *testing.T) {
		gateVerifyControlBit125AndBatchT(t, ctx, oracle, realWords)
	})
}

func gateVerifyControlBit125AndBatchT(t *testing.T, ctx context.Context, oracle *nvdisasmoracle.Oracle, realWords []sass.Encoding) {
	t.Helper()
	// Pick up to 256 diverse real words (covering classes with and without reuse
	// slots, including branches) and place unflipped vs bit-125-flipped words at
	// the exact same slice index so PC-relative branch targets are identical.
	step := max(1, len(realWords)/256)
	var baseSlice, flip125Slice [][16]byte
	var sample []sass.Encoding
	for i := 0; i < len(realWords); i += step {
		w := realWords[i]
		sample = append(sample, w)
		baseSlice = append(baseSlice, nvdisasmoracle.EncodeWord(w.Lo, w.Hi))
		flip125Slice = append(flip125Slice, nvdisasmoracle.EncodeWord(w.Lo, w.Hi^(uint64(1)<<61)))
	}
	resBase, err := oracle.Words(ctx, "SM121a", baseSlice)
	if err != nil {
		t.Fatalf("oracle.Words(baseSlice): %v", err)
	}
	resFlip, err := oracle.Words(ctx, "SM121a", flip125Slice)
	if err != nil {
		t.Fatalf("oracle.Words(flip125Slice): %v", err)
	}
	for i, w := range sample {
		if resBase[i] != resFlip[i] {
			t.Fatalf("word[%d] %016x%016x bit-125 flip changed nvdisasm output: %+v -> %+v",
				i, w.Hi, w.Lo, resBase[i], resFlip[i])
		}
		flipped := sass.Encoding{Lo: w.Lo, Hi: w.Hi | (uint64(1) << 61)}
		c, err := sass.DecodeControl(flipped, sass.SM121a)
		if err != nil || !c.IgnoredBit125 {
			t.Fatalf("DecodeControl(bit125 set) = (%+v, %v), want IgnoredBit125=true", c, err)
		}
		re, err := sass.EncodeControl(flipped, c, sass.SM121a)
		if err != nil || re != w {
			t.Fatalf("EncodeControl did not clear bit 125 back to original word: got %v (%v), want %v", re, err, w)
		}
	}

	// Sweep batch_t values 1..5 in bits[124:122] on classes with no reuse slots
	// (STG 0x986, LDG 0x981, S2R 0x919, ATOMG 0x9a8) with Yield=true and confirm
	// nvdisasm accepts them with zero .reuse suffixes while DecodeControl reports Batch.
	wantOps := []uint64{0x986, 0x981, 0x919, 0x9a8}
	var batchWords [][16]byte
	var batchMeta []sass.Encoding
	for _, wantOp := range wantOps {
		for _, w := range realWords {
			if w.Lo&0xfff != wantOp {
				continue
			}
			for v := uint64(1); v <= 5; v++ {
				mw := sass.Encoding{
					Lo: w.Lo,
					Hi: (w.Hi &^ (uint64(7) << 58)) | (uint64(1) << 45) | (v << 58),
				}
				batchMeta = append(batchMeta, mw)
				batchWords = append(batchWords, nvdisasmoracle.EncodeWord(mw.Lo, mw.Hi))
			}
			break
		}
	}
	resBatch, err := oracle.Words(ctx, "SM121a", batchWords)
	if err != nil {
		t.Fatalf("oracle.Words(batchWords): %v", err)
	}
	for i, mw := range batchMeta {
		if !resBatch[i].OK {
			t.Fatalf("nvdisasm rejected batch_t word %016x%016x", mw.Hi, mw.Lo)
		}
		if strings.Contains(resBatch[i].Operands, ".reuse") {
			t.Fatalf("non-reuse batch_t word %016x%016x printed .reuse: %s", mw.Hi, mw.Lo, resBatch[i])
		}
		c, err := sass.DecodeControl(mw, sass.SM121a)
		if err != nil || c.Reuse != 0 || c.Batch == 0 {
			t.Fatalf("DecodeControl(batch_t word) = (%+v, %v), want Reuse=0 Batch!=0", c, err)
		}
	}
}

func gateCompareTokens(dec sass.DecodedInst, w sass.Encoding, pc uint64, nvModStr, nvArgs string) (rm, rt, im, it, mm, mt int, missing []string) {
	rendered := dec.Instruction(pc, w)

	var availRegs []string
	for _, m := range gateRegTokenRE.FindAllStringSubmatch(rendered.Operands, -1) {
		availRegs = append(availRegs, m[2])
	}
	var extraFieldRegs []string
	for _, f := range dec.Fields {
		if f.Name == "Pg" || f.Operand == "Opcode" || f.Symbol == "" {
			continue
		}
		if gateRegTokenRE.MatchString(f.Symbol) {
			extraFieldRegs = append(extraFieldRegs, f.Symbol)
		}
	}
	usedRendered := make([]bool, len(availRegs))
	usedExtra := make([]bool, len(extraFieldRegs))
	for _, m := range gateRegTokenRE.FindAllStringSubmatch(nvArgs, -1) {
		rt++
		tok := m[2]
		matched := false
		for i, r := range availRegs {
			if !usedRendered[i] && r == tok {
				usedRendered[i] = true
				matched = true
				break
			}
		}
		if !matched {
			for i, r := range extraFieldRegs {
				if !usedExtra[i] && r == tok {
					usedExtra[i] = true
					matched = true
					break
				}
			}
		}
		if matched {
			rm++
		} else {
			missing = append(missing, tok)
		}
	}

	var availImms []uint64
	for _, m := range gateHexImmRE.FindAllStringSubmatch(rendered.Operands, -1) {
		v, err := strconv.ParseUint(m[3], 16, 64)
		if err != nil {
			continue
		}
		if m[2] == "-" {
			v = -v
		}
		availImms = append(availImms, v)
	}
	usedImm := make([]bool, len(availImms))
	usedFieldImm := make([]bool, len(dec.Fields))
	for _, m := range gateHexImmRE.FindAllStringSubmatch(nvArgs, -1) {
		it++
		v, err := strconv.ParseUint(m[3], 16, 64)
		if err != nil {
			continue
		}
		if m[2] == "-" {
			v = -v
		}
		matched := false
		for i, av := range availImms {
			if !usedImm[i] && av == v {
				usedImm[i] = true
				matched = true
				break
			}
		}
		if !matched {
			for i, f := range dec.Fields {
				if usedFieldImm[i] || f.Operand == "" || f.Operand == "Opcode" {
					continue
				}
				if gateFieldImmEquals(f, v, pc) {
					usedFieldImm[i] = true
					matched = true
					break
				}
			}
		}
		if matched {
			im++
		} else {
			missing = append(missing, m[2]+"0x"+strings.ToLower(m[3]))
		}
	}

	if nvModStr != "" {
		modSet := make(map[string]bool)
		for _, s := range strings.Split(dec.Opcode, ".")[1:] {
			modSet[s] = true
		}
		for _, op := range dec.Operands {
			for _, part := range strings.Split(op.Text, ".")[1:] {
				modSet[part] = true
			}
		}
		for _, f := range dec.Fields {
			for _, s := range strings.Split(strings.TrimPrefix(f.Symbol, "_"), ".") {
				if s != "" {
					modSet[s] = true
				}
			}
		}
		for _, w := range strings.Split(dec.Class, "_") {
			if w != "" {
				modSet[strings.ToUpper(w)] = true
			}
		}
		for _, mod := range strings.Split(nvModStr, ".") {
			mt++
			if modSet[mod] {
				mm++
			} else {
				missing = append(missing, "."+mod)
			}
		}
	}
	return rm, rt, im, it, mm, mt, missing
}

func gateFieldImmEquals(f sass.DecodedField, want, pc uint64) bool {
	raw := f.Raw
	sext := raw
	if f.Width > 0 && f.Width < 64 && (raw>>uint(f.Width-1))&1 == 1 {
		sext |= ^uint64(0) << uint(f.Width)
	}
	for _, cand := range []uint64{
		raw,
		sext,
		raw << 2,
		raw << 3,
		sext << 2,
		sext << 4,
		pc + 16 + (sext << 2),
		pc + 16 + sext,
	} {
		if cand == want {
			return true
		}
	}
	return false
}

func gateCollectSM121aCorpus(t *testing.T) ([]sass.Encoding, int) {
	t.Helper()
	var out []sass.Encoding
	seen := make(map[sass.Encoding]bool)
	sources := 0

	add := func(e sass.Encoding) {
		if e.Present() && !seen[e] {
			seen[e] = true
			out = append(out, e)
		}
	}

	nvidiaRoot := filepath.Clean(filepath.Join("..", "..", ".."))
	var sassPaths, cubinPaths []string
	if err := filepath.WalkDir(nvidiaRoot, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			if d.Name() == ".git" {
				return filepath.SkipDir
			}
			return nil
		}
		switch {
		case strings.HasSuffix(path, ".sass"):
			lower := strings.ToLower(path)
			if strings.Contains(lower, "sm90") || strings.Contains(lower, "sm_90") ||
				strings.Contains(lower, "sm100") || strings.Contains(lower, "sm_100") {
				return nil
			}
			if strings.Contains(lower, "sm121") || strings.Contains(lower, "sm_121") ||
				strings.Contains(lower, "/align/") || strings.Contains(lower, "/fault/") {
				sassPaths = append(sassPaths, path)
			}
		case strings.HasSuffix(path, ".cubin.hex"):
			cubinPaths = append(cubinPaths, path)
		}
		return nil
	}); err != nil {
		t.Fatalf("walk corpus under %s: %v", nvidiaRoot, err)
	}

	sort.Strings(sassPaths)
	for _, p := range sassPaths {
		data, err := os.ReadFile(p)
		if err != nil {
			t.Fatalf("read %s: %v", p, err)
		}
		dis, err := sass.Parse(bytes.NewReader(data))
		if err != nil {
			continue
		}
		hadEncoded := false
		for _, fn := range dis.Functions {
			for _, in := range fn.Instructions {
				if in.Encoding.Present() {
					hadEncoded = true
					add(in.Encoding)
				}
			}
		}
		if hadEncoded {
			sources++
		}
	}

	sort.Strings(cubinPaths)
	for _, p := range cubinPaths {
		rawHex, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		var clean strings.Builder
		for _, r := range string(rawHex) {
			if (r >= '0' && r <= '9') || (r >= 'a' && r <= 'f') || (r >= 'A' && r <= 'F') {
				clean.WriteRune(r)
			}
		}
		cb, err := hex.DecodeString(clean.String())
		if err != nil || len(cb) < 64 {
			continue
		}
		tgt, err := sass.ReadTarget(bytes.NewReader(cb))
		if err != nil || (tgt.SM != 120 && tgt.SM != 121) {
			continue
		}
		ef, err := elfinspect.OpenCubin(bytes.NewReader(cb))
		if err != nil {
			continue
		}
		hadWords := false
		for _, sec := range ef.Sections {
			if sec.Type != elf.SHT_PROGBITS || sec.Flags&elf.SHF_EXECINSTR == 0 || !strings.HasPrefix(sec.Name, ".text.") {
				continue
			}
			code, err := sec.Data()
			if err != nil || len(code) < 16 {
				continue
			}
			for off := 0; off+16 <= len(code); off += 16 {
				w := sass.Encoding{
					Lo: binary.LittleEndian.Uint64(code[off : off+8]),
					Hi: binary.LittleEndian.Uint64(code[off+8 : off+16]),
				}
				if w.Present() {
					hadWords = true
					add(w)
				}
			}
		}
		ef.Close()
		if hadWords {
			sources++
		}
	}
	return out, sources
}
