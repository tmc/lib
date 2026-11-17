package lower

import (
	"bytes"
	"debug/elf"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudatool"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

// implNativeArchs are the targets the implementation choices are compiled
// for when nvcc is present.
var implNativeArchs = []string{"sm_90a", "sm_121a"}

// A nvccResult is what nvccCubin reads from a compiled megakernel.
type nvccResult struct {
	regs  int            // the most registers per thread of any kernel
	code  int            // code bytes
	loads map[string]int // global load mnemonics in the disassembly and their counts; nil without cuobjdump
	sass  string         // the disassembly, or ""
}

// loadForms returns r's global load mnemonics, sorted, with their counts.
func (r nvccResult) loadForms() string {
	var forms []string
	for m, n := range r.loads {
		forms = append(forms, fmt.Sprintf("%s x%d", m, n))
	}
	slices.Sort(forms)
	return strings.Join(forms, ", ")
}

var sassLoad = regexp.MustCompile(`\bLDG(\.[A-Za-z0-9]+)*`)

// nvccCubin compiles src for arch with nvcc, once to an object, which
// compiles the host launchers too, and once to a cubin, which it reads
// and, where cuobjdump is present, disassembles. It returns the compiler's
// output on failure. It skips the test when there is no nvcc.
func nvccCubin(t *testing.T, src, arch string) (res nvccResult, out []byte, err error) {
	t.Helper()
	nvcc, lookErr := cudatool.LookTool("nvcc", os.Getenv("CUDACOMPILECHECK_NVCC"))
	if lookErr != nil {
		t.Skip("nvcc not found; the device branches are not compiled")
	}
	dir := t.TempDir()
	cu, obj, cubin := filepath.Join(dir, "k.cu"), filepath.Join(dir, "k.o"), filepath.Join(dir, "k.cubin")
	if err := os.WriteFile(cu, []byte(src), 0o600); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command(nvcc, "-std=c++20", "-arch="+arch, "-O3", "-c", "-o", obj, cu).CombinedOutput(); err != nil {
		return res, out, err
	}
	if out, err := exec.Command(nvcc, "-std=c++20", "-arch="+arch, "-O3", "--cubin", "-o", cubin, cu).CombinedOutput(); err != nil {
		return res, out, err
	}
	image, err := os.ReadFile(cubin)
	if err != nil {
		t.Fatal(err)
	}
	f, err := elfinspect.OpenCubin(bytes.NewReader(image))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	kernels, err := elfinspect.Kernels(f)
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range kernels {
		res.regs = max(res.regs, k.Registers)
	}
	for _, s := range f.Sections {
		if s.Type == elf.SHT_PROGBITS && s.Flags&elf.SHF_EXECINSTR != 0 {
			res.code += int(s.Size)
		}
	}
	if cuobjdump, err := cudatool.LookTool("cuobjdump", ""); err == nil {
		sass, err := exec.Command(cuobjdump, "-sass", cubin).Output()
		if err != nil {
			t.Fatalf("cuobjdump -sass: %v", err)
		}
		res.sass = string(sass)
		res.loads = make(map[string]int)
		for _, m := range sassLoad.FindAllString(res.sass, -1) {
			res.loads[m]++
		}
	}
	return res, nil, nil
}

// TestHintNVCC compiles a megakernel with each hint spelling for a
// device, where nvcc is present, and logs what the hint costs in
// registers and code bytes against the plain megakernel.
func TestHintNVCC(t *testing.T) {
	base := implGEMMRow(t)
	plain, err := base.Source()
	if err != nil {
		t.Fatal(err)
	}
	hinted := func(h LoadHint) string {
		m := base
		m.Stages = slices.Clone(base.Stages)
		m.Stages[0].Impl.Hints = []LoadHint{h}
		src, err := m.Source()
		if err != nil {
			t.Fatal(err)
		}
		return src
	}
	for _, arch := range implNativeArchs {
		t.Run(arch, func(t *testing.T) {
			base, out, err := nvccCubin(t, plain, arch)
			if err != nil {
				t.Fatalf("plain: %v\n%s", err, out)
			}
			t.Logf("plain: %d registers, %d code bytes; loads %s", base.regs, base.code, base.loadForms())
			for _, s := range LoadSpellings() {
				for _, h := range []LoadHint{{"w", L2PolicyEvictFirst, s.Spelling}, {"x", L2PolicyEvictLast, s.Spelling}} {
					if !slices.Contains(s.Policies, h.Policy) {
						continue
					}
					got, out, err := nvccCubin(t, hinted(h), arch)
					if err != nil {
						t.Errorf("%s: %v\n%s", h, err, out)
						continue
					}
					t.Logf("%s: %d registers (%+d), %d code bytes (%+d); loads %s",
						h, got.regs, got.regs-base.regs, got.code, got.code-base.code, got.loadForms())
					// The hint must reach the machine code: a hinted
					// megakernel that disassembles like the plain one
					// was compiled without it.
					if got.loads != nil && got.sass == base.sass {
						t.Errorf("%s: the disassembly is the plain megakernel's", h)
					}
				}
			}
		})
	}
	// Below sm_90 a policy spelling must fail to compile, not load unhinted.
	t.Run("sm_89", func(t *testing.T) {
		if _, out, err := nvccCubin(t, hinted(LoadHint{"w", L2PolicyEvictFirst, SpellCSNC}), "sm_89"); err != nil {
			t.Errorf("cs_nc: %v\n%s", err, out)
		}
		_, out, err := nvccCubin(t, hinted(LoadHint{"w", L2PolicyEvictFirst, SpellPolicyNC}), "sm_89")
		if err == nil || !strings.Contains(string(out), "an L2 cache hint policy needs sm_90 or later") {
			t.Errorf("policy_nc compiled for sm_89, or failed without the refusal: %v\n%s", err, out)
		}
	})
}
