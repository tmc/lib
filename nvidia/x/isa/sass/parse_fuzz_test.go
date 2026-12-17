package sass

import (
	"bytes"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

// sassSeeds are the nvdisasm listings Parse is fuzzed from.
var sassSeeds = []string{"testdata/align/*.sass", "testdata/div64/*.sass", "testdata/effects-sm121.sass", "testdata/effects-sm90-ds4.sass", "testdata/effects-sm90.sass", "testdata/fault/*.sass", "testdata/liverange/batchargmax.sm_121a.wide.sass", "testdata/liverange/bytes.sm_121a.wide.sass", "testdata/liverange/convert.sm_121a.ftz.wide.sass", "testdata/liverange/convert.sm_121a.wide.sass", "testdata/liverange/convert.sm_90.wide.sass", "testdata/liverange/cs2r.sm_121a.life.sass", "testdata/liverange/cs2r.sm_90.life.sass", "testdata/liverange/defsuses.sm_121a.wide.sass", "testdata/liverange/defsuses.sm_90.wide.sass", "testdata/liverange/f2i64.sm_121a.wide.sass", "testdata/liverange/f2i64.sm_90.wide.sass", "testdata/liverange/mma.sm_121a.wide.sass", "testdata/liverange/tcgen05.cta1.sm_100a.wide.sass", "testdata/mnemonics/sm_100a.sass", "testdata/mnemonics/sm_103a.sass", "testdata/mnemonics/sm_120a.sass", "testdata/mnemonics/sm_121a.sass", "testdata/mnemonics/sm_90.sass", "testdata/proxywait/*.sass", "testdata/roundtrip/sm121a-roundtrip.sass", "testdata/sm100a-cta2-13.4.sass", "testdata/sm100a-umma-13.4.sass", "testdata/sm103a-umma-13.4.sass", "testdata/sm121a-encoding.sass", "testdata/sm121a-loop-13.3.sass", "testdata/sm121a-loop-13.4.sass", "testdata/sm121a-reconvergence.sass", "testdata/timers/hoist.sm_121a.sass", "testdata/waits/abortpoll.sm_121a.sass", "testdata/waits/bounded.mutant.sm_121a.sass", "testdata/waits/bounded.sm_121a.sass", "testdata/waits/call.sm_121a.sass", "testdata/waits/causalflashattentiondecode.sm_121.sass", "testdata/waits/jumptable.sm_121a.sass", "testdata/waits/spin.sm_121a.sass"}

// cubinSeeds are the hex-encoded CUDA ELF images ReadToolchains is fuzzed from.
var cubinSeeds = []string{"testdata/align/*.cubin.hex", "testdata/asyncbuf.sm121a.cubin.hex", "testdata/div64/*.cubin.hex", "testdata/effects-sm90.cubin.hex", "testdata/fault/*.cubin.hex", "testdata/roundtrip/sm121a-roundtrip.cubin.hex", "testdata/target-13.5-sm_103a.cubin.hex", "testdata/target-13.5-sm_103f.cubin.hex", "testdata/target-13.5-sm_120-loaded-cc121.cubin.hex", "testdata/target-13.5-sm_120.cubin.hex", "testdata/target-13.5-sm_120f-loaded-cc121.cubin.hex", "testdata/target-13.5-sm_121a.cubin.hex", "testdata/tkinfo-mixed-13.0-13.1.cubin.hex", "testdata/tkinfo-nvasm-13.0-sm75.cubin.hex", "testdata/tkinfo-nvjet-127-sm121.cubin.hex", "testdata/tkinfo-nvjet-unpadded-sm121.cubin.hex", "testdata/tkinfo-ptxas-12.7-finalizer-sm120.cubin.hex", "testdata/tkinfo-ptxas-12.9-finalizer-loaded-cc121.cubin.hex", "testdata/tkinfo-ptxas-13.0-sm121.cubin.hex"}

// sassDecoder checks Parse. Parse has no printer of a whole Disassembly, but
// Section.Text is the package's own rendering of one kernel's region, and it
// is documented to re-parse through ParseString; sectionsReparse holds it to
// that.
var sassDecoder = cudatest.Decoder[*Disassembly]{
	Decode: func(b []byte) (*Disassembly, error) { return Parse(bytes.NewReader(b)) },
	Equal: func(a, b *Disassembly) bool {
		return reflect.DeepEqual(a.Functions, b.Functions) && reflect.DeepEqual(a.Sections(), b.Sections())
	},
	Invariants: []func(*Disassembly) error{
		sectionsReparse,
		sectionAddressesStrictlyIncreasing,
		instructionAddressesAligned,
	},
}

// sectionsReparse checks that each Section's Text parses back to that one
// section, and that the instructions it yields are a contiguous run of the
// instructions the whole listing gave its function. A run, not the whole list:
// one kernel may have several regions, and Function merges them.
func sectionsReparse(d *Disassembly) error {
	for i, s := range d.Sections() {
		r, err := Parse(bytes.NewReader(s.Text))
		if err != nil {
			return fmt.Errorf("section %d (%s): re-parse: %v", i, s.Name, err)
		}
		got := r.Sections()
		if len(got) != 1 || got[0].Name != s.Name || !bytes.Equal(got[0].Text, s.Text) {
			return fmt.Errorf("section %d (%s): re-parses as %d sections %v", i, s.Name, len(got), sectionNames(got))
		}
		fn, rf := d.Function(s.Name), r.Function(s.Name)
		if fn == nil || rf == nil {
			return fmt.Errorf("section %d (%s): function missing (listing %v, re-parse %v)", i, s.Name, fn != nil, rf != nil)
		}
		if !containsRun(fn.Instructions, rf.Instructions) {
			return fmt.Errorf("section %d (%s): re-parse gives %d instructions that are not a run of the function's %d",
				i, s.Name, len(rf.Instructions), len(fn.Instructions))
		}
	}
	return nil
}

func sectionNames(ss []Section) []string {
	var names []string
	for _, s := range ss {
		names = append(names, s.Name)
	}
	return names
}

// containsRun reports whether run occurs contiguously in all.
func containsRun(all, run []Instruction) bool {
	for i := 0; i+len(run) <= len(all); i++ {
		if reflect.DeepEqual(all[i:i+len(run)], run) {
			return true
		}
	}
	return false
}

// sectionAddressesStrictlyIncreasing checks that instruction addresses are strictly increasing within each section.
func sectionAddressesStrictlyIncreasing(d *Disassembly) error {
	for i, s := range d.Sections() {
		r, err := Parse(bytes.NewReader(s.Text))
		if err != nil {
			return fmt.Errorf("section %d (%s): re-parse: %w", i, s.Name, err)
		}
		for _, fn := range r.Functions {
			for j := 1; j < len(fn.Instructions); j++ {
				if fn.Instructions[j].Address <= fn.Instructions[j-1].Address {
					return fmt.Errorf("section %d (%s): non-increasing address: 0x%04x after 0x%04x",
						i, s.Name, fn.Instructions[j].Address, fn.Instructions[j-1].Address)
				}
			}
		}
	}
	return nil
}

// instructionAddressesAligned checks that all parsed instruction addresses satisfy
// the weakest hardware alignment rule (8-byte on sm < 70, 16-byte on sm >= 70).
func instructionAddressesAligned(d *Disassembly) error {
	for _, fn := range d.Functions {
		for _, inst := range fn.Instructions {
			if inst.Address%8 != 0 {
				return fmt.Errorf("function %s: unaligned instruction address 0x%04x (must be a multiple of at least 8)", fn.Name, inst.Address)
			}
		}
	}
	return nil
}

func FuzzSASSParseNeverPanics(f *testing.F) {
	seeds := cudatest.ReadSeeds(f, sassSeeds...)
	for _, p := range cudatest.SortedPaths(seeds) {
		f.Add(seeds[p])
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		sassDecoder.Check(t, data)
	})
}

// TestSASSSectionsReparseFails shows the section invariant rejects a
// disassembly whose Text does not hold its instructions.
func TestSASSSectionsReparseFails(t *testing.T) {
	d, err := ParseString(".text.k:\n        /*0000*/                   EXIT ;\n")
	if err != nil {
		t.Fatal(err)
	}
	if err := sectionsReparse(d); err != nil {
		t.Fatalf("valid listing: %v", err)
	}
	d.sections[0].Text = []byte(".text.k:\n        /*0010*/                   EXIT ;\n")
	if sectionsReparse(d) == nil {
		t.Error("accepted a section whose Text names a different instruction")
	}
	d.sections[0].Text = []byte(".text.j:\n")
	if sectionsReparse(d) == nil {
		t.Error("accepted a section whose Text names a different kernel")
	}
}

// TestSASSParseMutantControls mutates bytes of a fixture that the parse
// retains and requires each mutant to decode to a different listing or be
// rejected.
func TestSASSParseMutantControls(t *testing.T) {
	seed, err := os.ReadFile("testdata/sm121a-encoding.sass")
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name   string
		anchor string // text in the seed
		offset int    // byte of anchor to mutate
		b      byte
	}{
		{"address", "/*0010*/", 5, '2'},
		{"opcode", "S2R R0", 1, '3'},
		{"operand", "IMAD R9, R9, UR4, R0", 6, '8'},
		{"encoding low word", "/* 0x0000df00ff017b82 */", 10, '1'},
		{"encoding high word", "/* 0x000e2e0000002100 */", 8, 'f'},
		{"predicate", "@P0 EXIT", 2, '1'},
		{"kernel name", ".global         addk", 19, 'j'},
		{"banner name", "//--------------------- .text.addk", 33, 'j'},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			i := bytes.Index(seed, []byte(tt.anchor))
			if i < 0 {
				t.Fatalf("seed has no %q", tt.anchor)
			}
			sassDecoder.CheckMutant(t, seed, i+tt.offset, tt.b)
		})
	}
}

// FuzzSASSParseLifeRangeCountNeverPanics checks ParseLifeRangeCount on
// arbitrary text. Invariants: on nil error, returns a non-nil map with
// non-negative register pressure counts.
func FuzzSASSParseLifeRangeCountNeverPanics(f *testing.F) {
	f.Add([]byte(sampleLifeRangeText))
	seeds := cudatest.ReadSeeds(f, sassSeeds...)
	for _, p := range cudatest.SortedPaths(seeds) {
		f.Add(seeds[p])
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		m, err := ParseLifeRangeCount(bytes.NewReader(data))
		if err != nil {
			return
		}
		if m == nil {
			t.Errorf("parse %q: nil error with a nil map", data)
		}
		for kernel, addrs := range m {
			for addr, p := range addrs {
				if p.GPR < 0 || p.Pred < 0 || p.UGPR < 0 || p.UPred < 0 {
					t.Errorf("kernel %s addr 0x%x: negative pressure %+v", kernel, addr, p)
				}
			}
		}
	})
}

// FuzzSASSReadToolchainsNeverPanics checks ReadToolchains on arbitrary bytes.
// An image with no stamp is documented to yield no elements and no error, so
// the zero-value check of cudatest.Decoder does not apply; each element it
// does return must carry a count.
func FuzzSASSReadToolchainsNeverPanics(f *testing.F) {
	seeds := cudatest.ReadSeeds(f, cubinSeeds...)
	for _, p := range cudatest.SortedPaths(seeds) {
		b, err := hex.DecodeString(strings.Join(strings.Fields(string(seeds[p])), ""))
		if err != nil {
			f.Fatalf("decode %s: %v", p, err)
		}
		f.Add(b)
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		ts, err := ReadToolchains(bytes.NewReader(data))
		if err != nil {
			return
		}
		for _, tc := range ts {
			if tc.Count < 1 || tc.Tool == "" {
				t.Errorf("toolchain %+v: empty tool or no count", tc)
			}
		}
	})
}

func TestSeedCorpusCoversEveryRecordedFixture(t *testing.T) {
	var seeded []string
	for _, pats := range [][]string{sassSeeds, cubinSeeds, jsonSeeds} {
		seeded = append(seeded, cudatest.SortedPaths(cudatest.ReadSeeds(t, pats...))...)
	}
	excluded := map[string]string{
		"testdata/proxywait/read.cu":                             "CUDA source for the proxywait destination listing seeds",
		"testdata/proxywait/README.md":                           "provenance for the proxywait listing seeds",
		"testdata/proxywait/proxywait.cu":                        "CUDA source for the proxywait listing seeds",
		"testdata/effects-sm90.cu":                               "CUDA source of the effects fixtures, not a disassembly",
		"testdata/liverange/bytes.cu":                            "CUDA source for the packed integer and half-precision life-range seed",
		"testdata/liverange/defsuses.cu":                         "CUDA source of the wide life-range witness, not a disassembly",
		"testdata/liverange/convert.cu":                          "CUDA source of the conversion life-range witness, not a disassembly",
		"testdata/liverange/f2i64.cu":                            "CUDA source of the 64-bit F2I life-range witness, not a disassembly",
		"testdata/liverange/mma.cu":                              "CUDA source of the tensor-core and TMA life-range witness, not a disassembly",
		"testdata/liverange/defsuses.sm_121a.bbcfg.dot":          "seed of FuzzDOTGraphs in dot_test.go",
		"testdata/waits/spin.cu":                                 "CUDA source of the spin-wait fixture, not a disassembly",
		"testdata/waits/gen.sh":                                  "records the spin-wait fixtures",
		"testdata/waits/call.cu":                                 "CUDA source of the subroutine-call wait fixture, not a disassembly",
		"testdata/waits/call.sm_121a.bbcfg.dot":                  "seed of FuzzDOTGraphs in dot_test.go",
		"testdata/waits/bounded.cu":                              "CUDA source of the wait-class fixture, not a disassembly",
		"testdata/waits/mutate.py":                               "rewrites the bounded fixture's cubin into its deadline mutant",
		"testdata/waits/abortpoll.cu":                            "CUDA source of the abort-poll wait fixture, not a disassembly",
		"testdata/waits/jumptable.cu":                            "CUDA source of the jump-table wait fixture, not a disassembly",
		"testdata/waits/bounded.sm_121a.cubin.hex":               "cubin of the wait-class fixture, read by TestContractWaits",
		"testdata/waits/bounded.mutant.sm_121a.cubin.hex":        "cubin of the deadline mutant, read by TestContractWaits",
		"testdata/README.md":                                     "describes the fixtures",
		"testdata/roundtrip/README.md":                           "describes the round-trip fixtures",
		"testdata/roundtrip/.gitignore":                          "keeps the raw cubin out of the repository",
		"testdata/roundtrip/kernel.cu":                           "CUDA source of the round-trip fixtures, not a disassembly",
		"testdata/roundtrip/sm121a-roundtrip.bbcfg.dot":          "seed of FuzzDOTGraphs in dot_test.go",
		"testdata/mnemonics/probe.cu":                            "CUDA source of the mnemonic controls, not a disassembly",
		"testdata/mnemonics/gen.sh":                              "records the mnemonic controls",
		"testdata/liverange/cs2r.cu":                             "CUDA source of the CS2R life-range witness, not a disassembly",
		"testdata/liverange/gen.sh":                              "records the life-range witnesses",
		"testdata/liverange/tool-versions.txt":                   "toolkit and image that recorded the life-range witnesses",
		"testdata/timers/hoist.cu":                               "CUDA source of the timer-placement witness, not a disassembly",
		"testdata/timers/gen.sh":                                 "records the timer-placement witness",
		"testdata/mnemonics/tool-versions.txt":                   "toolkit and image that recorded the mnemonic controls",
		"testdata/mnemonics/sm_90.ptx":                           "PTX the sm_90 mnemonic control was assembled from",
		"testdata/mnemonics/sm_100a.ptx":                         "PTX the sm_100a mnemonic control was assembled from",
		"testdata/mnemonics/sm_103a.ptx":                         "PTX the sm_103a mnemonic control was assembled from",
		"testdata/mnemonics/sm_120a.ptx":                         "PTX the sm_120a mnemonic control was assembled from",
		"testdata/mnemonics/sm_121a.ptx":                         "PTX the sm_121a mnemonic control was assembled from",
		"testdata/align/align.cu":                                "CUDA source of the alignment fixture, not a disassembly",
		"testdata/align/build.sh":                                "records the alignment fixture",
		"testdata/align/VERSIONS":                                "toolkit that recorded the alignment fixture",
		"testdata/div64/div64.cu":                                "CUDA source of the division-call fixture, not a disassembly",
		"testdata/div64/build.sh":                                "records the division-call fixture",
		"testdata/div64/VERSIONS":                                "toolkit that recorded the division-call fixture",
		"testdata/fault/fault.cu":                                "CUDA source of the fault fixture, not a disassembly",
		"testdata/fault/build.sh":                                "records the fault fixture",
		"testdata/fault/VERSIONS":                                "toolkit that recorded the fault fixture",
		"testdata/addrspace_shared.ll":                           "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/addrspace_shared_inferred.ll":                  "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/attn_boundary_router_cluster.lb.sass":          "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/attn_boundary_router_cluster.lb1.sass":         "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/gen-asyncbuf.sh":                               "generator of the asynchronous copy address fixtures",
		"testdata/gen-life.sh":                                   "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/gen-tcgen05.sh":                                "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/gen.sh":                                        "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/hierarchy/control.cu":                          "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/hierarchy/control.sm_100a.cubin.hex":           "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/hierarchy/control.sm_100a.sass":                "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/hierarchy/control.sm_121a.cubin.hex":           "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/hierarchy/control.sm_121a.sass":                "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/hierarchy/gen.sh":                              "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/hierarchy/toolkit.txt":                         "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/k_norm_rope_store.sass":                        "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/kernels.cubin.hex":                             "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/slice/ds4_v41_ops.sm_121a.cubin.hex":           "benchmark of the parameter slice behind Contract, not a fuzz seed",
		"testdata/slice/ds4_v41_ops.tool-version.txt":            "benchmark of the parameter slice behind Contract, not a fuzz seed",
		"testdata/slice/gen.sh":                                  "benchmark of the parameter slice behind Contract, not a fuzz seed",
		"testdata/asyncbuf.cu":                                   "fixture of the asynchronous copy address tests, not a cudasass listing seed",
		"testdata/asyncbuf.sm121a.sass":                          "fixture of the asynchronous copy address tests, not a cudasass listing seed",
		"testdata/asyncbuf.tool-version.txt":                     "fixture of the asynchronous copy address tests, not a cudasass listing seed",
		"testdata/lowering.cu":                                   "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/lowering.sm121a.ptx":                           "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/lowering.sm121a.rr24.life.sass":                "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/lowering.sm121a.rr24.life.tool-version.txt":    "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/lowering.sm121a.sass":                          "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/lowering.sm90.demangled.sass":                  "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/lowering.sm90.ptx":                             "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/lowering.sm90.rr24.life.sass":                  "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/lowering.sm90.rr24.sass":                       "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/lowering.sm90.sass":                            "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/moe8_expert_sum.sass":                          "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/moe8_qkv_gate3.r255.sass":                      "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/moe8_qkv_gate3.r96.sass":                       "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/moe8_qkv_gate7.r255.sass":                      "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/moe8_qkv_gate7.r96.sass":                       "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/moe8_router_hilo1.r255.sass":                   "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/moe8_router_hilo1.r64.sass":                    "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/moe8_router_hilo4.r255.sass":                   "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/moe8_router_hilo4.r96.sass":                    "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/moe8_router_hilo5.r255.sass":                   "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/moe8_router_hilo5.r96.sass":                    "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/other.cu":                                      "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/other.sm90.ptx":                                "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/other.sm90.sass":                               "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/post_expert_sum_cluster.lb.sass":               "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/post_expert_sum_cluster.lb1.sass":              "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/pre_expert_norm_cluster.lb.sass":               "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/pre_expert_norm_cluster.lb1.sass":              "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/q_norm_rope.sass":                              "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/rms_norm_gate.sass":                            "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/stock_boundary_attn_cluster.lb.sass":           "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/stock_boundary_attn_cluster.lb1.sass":          "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/stock_boundary_ffn_cluster.lb.sass":            "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/stock_boundary_ffn_cluster.lb1.sass":           "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/stock_boundary_ffn_slice1024_cluster.lb.sass":  "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/stock_boundary_ffn_slice1024_cluster.lb1.sass": "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/stock_post_expert_sum_4096_cluster.lb.sass":    "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/stock_post_expert_sum_4096_cluster.lb1.sass":   "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/stock_pre_norm_4096_cluster.lb.sass":           "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/stock_pre_norm_4096_cluster.lb1.sass":          "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/tcgen05.cta1.sm_100a.ptx":                      "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/tcgen05.cta1.sm_100a.sass":                     "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/tcgen05.cta2.mxf4.sm_100a.ptx":                 "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/tcgen05.cta2.mxf4.sm_100a.sass":                "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/tcgen05.cta2.mxf4.sm_103a.ptx":                 "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/tcgen05.cta2.mxf4.sm_103a.sass":                "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/tcgen05.cta2.sm_100a.ptx":                      "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/tcgen05.cta2.sm_100a.sass":                     "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/tcgen05.cu":                                    "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/tcgen05.tool-version.txt":                      "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
		"testdata/v_store.sass":                                  "fixture of merged occupancy, lowering, or equivalence tests, not a cudasass listing seed",
	}
	for k, v := range excluded {
		delete(excluded, k)
		excluded[filepath.FromSlash(k)] = v
	}
	cudatest.CheckSeedCoverage(t, "testdata", seeded, excluded)
}
