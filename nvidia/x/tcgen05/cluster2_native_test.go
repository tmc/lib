package tcgen05

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"

	"github.com/tmc/lib/nvidia/x/cudalowering"
	"github.com/tmc/lib/nvidia/x/cudasass"
	"github.com/tmc/lib/nvidia/x/internal/cudatest"
	"github.com/tmc/lib/nvidia/x/internal/cudatool"
)

// cluster2RecordEnv names a directory to which TestTCGen05Cluster2NativeCompile
// writes each kernel's SASS, encodings removed, for use as a fixture.
const cluster2RecordEnv = "CUDA_TCGEN05_RECORD_SASS"

type cluster2Kernel struct {
	name string
	src  func(target string) (string, error)
}

// cluster2Kernels are the generators that emit tcgen05.mma.cta_group::2.
func cluster2Kernels() []cluster2Kernel {
	return []cluster2Kernel{
		{"cluster2_gemm", func(string) (string, error) {
			src, err := TCGen05Cluster2GEMM{Name: "cluster2_gemm"}.CUDA()
			return Prelude + "\n" + src, err
		}},
		{"tma_multicast_gather_gemm", func(target string) (string, error) {
			return TCGen05TMAMulticastGatherGEMM{Name: "tma_multicast_gather_gemm", Target: target}.CUDAFile()
		}},
		{"tma_multicast_scatter_gemm", func(target string) (string, error) {
			return TCGen05TMAMulticastGatherGEMM{Name: "tma_multicast_scatter_gemm", Target: target, ScatterOutput: true}.CUDAFile()
		}},
		{"paged_attn_cta2", func(target string) (string, error) {
			return TCGen05PagedAttention{
				Name: "paged_attn_cta2", NumQHeads: 4, NumKVHeads: 2, HeadDim: 16, PageSize: 8, MaxPages: 4, SeqLen: 12,
				Target: target, CTAGroup: 2, PingPong: true, KVFormat: WeightNVFP4,
			}.Source(), nil
		}},
		{"mla_paged_attn_cta2", func(target string) (string, error) {
			return TCGen05MLAPagedAttention{
				Name: "mla_paged_attn_cta2", NumHeads: 4, KVLoRARank: 16, RoPEDim: 8, VHeadDim: 16, PageSize: 8, MaxPages: 4, SeqLen: 12,
				Target: target, CTAGroup: 2, PingPong: true,
			}.Source(), nil
		}},
	}
}

// TestTCGen05Cluster2NativeCompile compiles every kernel that emits
// tcgen05.mma.cta_group::2 for sm_100a and sm_103a with nvcc and ptxas,
// disassembles the cubin with cuobjdump -sass, and requires
// cudalowering.CompareSM100PTXAndSASS to find each PTX cta_group::2 MMA as
// a 2-CTA SASS MMA with no divergence. A ptxas refusal fails the test.
//
// It shares the CUDA_TCGEN05_NATIVE gate with TestTCGen05NativeQualification
// but loads and launches nothing, so it needs no GPU and no lease.
func TestTCGen05Cluster2NativeCompile(t *testing.T) {
	if os.Getenv(tcgen05NativeEnv) != "1" {
		t.Skipf("%s=1 enables the cta_group::2 compile gate", tcgen05NativeEnv)
	}
	nvcc, cudaVer := cudatest.NVCC(t)
	cuobjdump, err := cudatool.LookTool("cuobjdump", "")
	if err != nil {
		t.Fatalf("cuobjdump: %v", err)
	}
	record := os.Getenv(cluster2RecordEnv)
	dir := t.TempDir()
	run := func(t *testing.T, name string, args ...string) []byte {
		t.Helper()
		ctx := testdeadline.Context(t)
		out, err := exec.CommandContext(ctx, name, args...).CombinedOutput()
		if err != nil {
			t.Fatalf("%s %s (CUDA %s): %v\n%s", filepath.Base(name), strings.Join(args, " "), cudaVer, testdeadline.Err(ctx, err), out)
		}
		return out
	}
	for _, target := range []string{"sm_100a", "sm_103a"} {
		cudatest.SkipUnlessTarget(t, nvcc, target)
		for _, k := range cluster2Kernels() {
			t.Run(target+"/"+k.name, func(t *testing.T) {
				src, err := k.src(target)
				if err != nil {
					t.Fatal(err)
				}
				base := filepath.Join(dir, k.name+"."+target)
				if err := os.WriteFile(base+".cu", []byte(src), 0o600); err != nil {
					t.Fatal(err)
				}
				run(t, nvcc, "-std=c++17", "-arch="+target, "-ptx", base+".cu", "-o", base+".ptx")
				run(t, nvcc, "-std=c++17", "-arch="+target, "-cubin", base+".cu", "-o", base+".cubin")
				ptx, err := os.ReadFile(base + ".ptx")
				if err != nil {
					t.Fatal(err)
				}
				sass := stripSASSEncodings(string(run(t, cuobjdump, "-sass", base+".cubin")))
				if record != "" {
					if err := os.WriteFile(filepath.Join(record, k.name+"."+target+".sass"), []byte(sass), 0o644); err != nil {
						t.Fatal(err)
					}
				}
				report, err := cudalowering.CompareSM100PTXAndSASS(string(ptx), sass)
				if err != nil {
					t.Fatal(err)
				}
				if report.PTX.MMACTAGroup2 == 0 {
					t.Fatalf("PTX has no tcgen05.mma.cta_group::2")
				}
				if err := report.Err(); err != nil {
					t.Errorf("PTX/SASS lowering: %v", err)
				}
				t.Logf("ptx cta_group::2 mma=%d, sass 2-CTA mma=%d, mnemonics %v",
					report.PTX.MMACTAGroup2, report.SASS.CTAGroup2, sm100Mnemonics(sass))
			})
		}
	}
}

var sassEncoding = regexp.MustCompile(`\s*/\* 0x[0-9a-f]{16} \*/`)

// stripSASSEncodings removes cuobjdump's per-instruction encoding comments.
func stripSASSEncodings(sass string) string {
	var lines []string
	for line := range strings.Lines(sass) {
		line = sassEncoding.ReplaceAllString(line, "")
		if strings.TrimSpace(line) != "" {
			lines = append(lines, strings.TrimRight(line, " \n"))
		}
	}
	return strings.Join(lines, "\n") + "\n"
}

// sm100Mnemonics lists the distinct tensor-memory and cluster mnemonics in
// a disassembly.
func sm100Mnemonics(sass string) []string {
	d, err := cudasass.ParseString(sass)
	if err != nil {
		return nil
	}
	var res []string
	for _, fn := range d.Functions {
		for _, in := range fn.Instructions {
			if _, ok := cudasass.ClassifySM100Inst(in); ok && !slices.Contains(res, in.Opcode) {
				res = append(res, in.Opcode)
			}
		}
	}
	slices.Sort(res)
	return res
}
