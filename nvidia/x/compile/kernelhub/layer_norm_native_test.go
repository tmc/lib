//go:build native

package kernelhub

import (
	"bytes"
	"context"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	nvfatbinx "github.com/tmc/lib/nvidia/x/compile/fatbin"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

// lnFwdParams mirrors layer_norm::FwdParams in
// huggingface/kernels-community layer-norm/layer_norm/ln.h:34-115
// (provenance commit a02f43b2ccb92ed74b874f112b87274e4045f09 in metadata.json).
// Size is 240 bytes (0xf0 in EIATTR_KPARAM_INFO).
type lnFwdParams struct {
	ctasPerCol    int32
	rows          int32
	cols          int32
	_             uint32
	x0            driver.DevicePtr
	x1            driver.DevicePtr
	residual      driver.DevicePtr
	x             driver.DevicePtr
	dmask         driver.DevicePtr
	dmask1        driver.DevicePtr
	mu            driver.DevicePtr
	rs            driver.DevicePtr
	gamma         driver.DevicePtr
	gamma1        driver.DevicePtr
	rowscale      driver.DevicePtr
	colscale      driver.DevicePtr
	x0Subset      driver.DevicePtr
	zSubset       driver.DevicePtr
	inverseCols   float32
	dropoutKeepP  float32
	dropoutScale  float32
	rowscaleConst float32
	isRMSNorm     uint8
	_             [7]byte
	workspace     driver.DevicePtr
	barrier       driver.DevicePtr
	z             driver.DevicePtr
	z1            driver.DevicePtr
	beta          driver.DevicePtr
	beta1         driver.DevicePtr
	epsilon       float32
	_             uint32
	philoxArgs    [32]byte
}

func resolveRefDir(t *testing.T, envVar, subdir, wantRepo string) string {
	t.Helper()
	if dir := os.Getenv(envVar); dir != "" {
		return dir
	}
	dir := os.Getenv("KERNELHUB_TORCH_REF")
	if dir == "" {
		t.Skip("KERNELHUB_TORCH_REF not set")
	}
	if _, err := os.Stat(filepath.Join(dir, subdir, "ref.json")); err == nil {
		return filepath.Join(dir, subdir)
	}
	b, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Skipf("KERNELHUB_TORCH_REF has no ref.json for %s: %v", wantRepo, err)
	}
	var hdr struct {
		Repo string `json:"repo"`
	}
	if err := json.Unmarshal(b, &hdr); err != nil {
		t.Fatal(err)
	}
	if hdr.Repo != wantRepo {
		t.Skipf("KERNELHUB_TORCH_REF is for %s, not %s", hdr.Repo, wantRepo)
	}
	return dir
}

func readFloat32File(t *testing.T, path string) []float32 {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

// TestLayerNormNative fetches kernels-community/layer-norm version 1 from the
// hub, extracts the device's cubin from its extension module, launches
// ln_fwd_kernel from Go with the grid and block its C++ wrapper uses, and
// requires the outputs to equal, bit for bit, those PyTorch produced through
// the same module.
func TestLayerNormNative(t *testing.T) {
	if unsafe.Sizeof(lnFwdParams{}) != 240 {
		t.Fatalf("lnFwdParams size = %d, want 240", unsafe.Sizeof(lnFwdParams{}))
	}
	refDir := resolveRefDir(t, "KERNELHUB_TORCH_REF_LAYER_NORM", "layer-norm", "kernels-community/layer-norm")
	dev := cudatest.RequireDevice(t)

	var ref struct {
		Repo         string  `json:"repo"`
		Version      int     `json:"version"`
		Variant      string  `json:"variant"`
		ModuleSHA256 string  `json:"module_sha256"`
		Rows         int     `json:"rows"`
		Cols         int     `json:"cols"`
		Epsilon      float32 `json:"epsilon"`
		Cases        []struct {
			Op        string `json:"op"`
			IsRMSNorm bool   `json:"is_rms_norm"`
			HasBeta   bool   `json:"has_beta"`
		} `json:"cases"`
	}
	b, err := os.ReadFile(filepath.Join(refDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &ref); err != nil {
		t.Fatal(err)
	}

	c := &Client{CacheDir: os.Getenv("KERNELHUB_CACHE")}
	if c.CacheDir == "" {
		c.CacheDir = t.TempDir()
	}
	f, err := c.Fetch(context.Background(), ref.Repo, ref.Version, ref.Variant)
	if err != nil {
		t.Fatal(err)
	}
	modPath, err := f.Module()
	if err != nil {
		t.Fatal(err)
	}
	module, err := os.ReadFile(modPath)
	if err != nil {
		t.Fatal(err)
	}
	if sum := sha256.Sum256(module); hex.EncodeToString(sum[:]) != ref.ModuleSHA256 {
		t.Fatalf("hub module %s differs from the one PyTorch loaded", filepath.Base(modPath))
	}
	imgs, err := imagesWithZeroPadding(module)
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	// Select fp32 HIDDEN_SIZE=512 kernel:
	// Kernel_traits<float, float, float, float, float, uint32_t, 512, 1, 4, 1, 16>
	// with Is_dropout=false, Has_colscale=false, Has_subset=false, Is_even_cols=true
	// (ln_fwd_512.cu:6, ln_fwd_kernels.cuh:226-233).
	const wantSymbol = "_ZN10layer_norm13ln_fwd_kernelINS_13Kernel_traitsIfffffjLj512ELj1ELj4ELj1ELj16ENS_18Kernel_traits_baseILj512EfffffjLj128EEEEELb0ELb0ELb0ELb1EEEvNS_9FwdParamsE"
	sm := major*10 + minor
	var img Image
	var ks []Kernel
	var found bool
	for _, im := range imgs {
		if im.PTX || im.Compressed || im.SM/10 != sm/10 || im.SM > sm || (im.ArchSpecific && im.SM != sm) {
			continue
		}
		if !bytes.Contains(im.Data, []byte(wantSymbol)) {
			continue
		}
		klist, err := Kernels(im.Data)
		if err != nil {
			t.Fatal(err)
		}
		for _, k := range klist {
			if k.Name == wantSymbol {
				img, ks, found = im, klist, true
				break
			}
		}
		if found {
			break
		}
	}
	if !found {
		t.Fatalf("no cubin for sm_%d containing %s", sm, wantSymbol)
	}
	mod, err := cuda.LoadModule(dev, img.Data)
	if err != nil {
		t.Fatal(err)
	}
	defer mod.Close()
	t.Logf("%s v%d %s at %.12s: sm_%d cubin, %d kernels", ref.Repo, ref.Version, ref.Variant, f.Commit, img.SM, len(ks))
	fn, err := mod.Function(wantSymbol)
	if err != nil {
		t.Fatal(err)
	}

	// Launch geometry from layer_norm/ln_fwd_kernels.cuh:236-238,260-261 and
	// layer_norm/ln_kernel_traits.h:130 (WARPS_M=4, WARPS_N=1 -> THREADS_PER_CTA=128)
	// and layer_norm/ln_utils.cuh:741 (SMEM_BYTES_FWD=0 for WARPS_N=1):
	// ctas_per_col = multiProcessorCount * ctas_per_sm / CTAS_PER_ROW.
	smCount, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		t.Fatal(err)
	}
	var ctasPerSM int32
	if err := dev.WithContext(func() error {
		var err error
		ctasPerSM, err = fn.Raw().MaxActiveBlocksPerMultiprocessor(128, 0)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	ctasPerCol := smCount * int(ctasPerSM)
	if ctasPerCol < 1 {
		ctasPerCol = 1
	}

	for _, tc := range ref.Cases {
		x0 := readFloat32File(t, filepath.Join(refDir, tc.Op+".x0"))
		gamma := readFloat32File(t, filepath.Join(refDir, tc.Op+".gamma"))
		want := readFloat32File(t, filepath.Join(refDir, tc.Op+".out"))

		dx0, err := cuda.Alloc[float32](dev, len(x0))
		if err != nil {
			t.Fatal(err)
		}
		dgamma, err := cuda.Alloc[float32](dev, len(gamma))
		if err != nil {
			t.Fatal(err)
		}
		dmu, err := cuda.Alloc[float32](dev, ref.Rows)
		if err != nil {
			t.Fatal(err)
		}
		drs, err := cuda.Alloc[float32](dev, ref.Rows)
		if err != nil {
			t.Fatal(err)
		}
		dz, err := cuda.Alloc[float32](dev, len(want))
		if err != nil {
			t.Fatal(err)
		}
		if err := dx0.CopyFromHost(x0); err != nil {
			t.Fatal(err)
		}
		if err := dgamma.CopyFromHost(gamma); err != nil {
			t.Fatal(err)
		}
		var betaPtr driver.DevicePtr
		if tc.HasBeta {
			beta := readFloat32File(t, filepath.Join(refDir, tc.Op+".beta"))
			dbeta, err := cuda.Alloc[float32](dev, len(beta))
			if err != nil {
				t.Fatal(err)
			}
			if err := dbeta.CopyFromHost(beta); err != nil {
				t.Fatal(err)
			}
			betaPtr = dbeta.Ptr()
		}

		launch := func(isRMSNorm bool) []float32 {
			var rmsFlag uint8
			if isRMSNorm {
				rmsFlag = 1
			}
			params := lnFwdParams{
				ctasPerCol:    int32(ctasPerCol),
				rows:          int32(ref.Rows),
				cols:          int32(ref.Cols),
				x0:            dx0.Ptr(),
				mu:            dmu.Ptr(),
				rs:            drs.Ptr(),
				gamma:         dgamma.Ptr(),
				inverseCols:   1.0 / float32(ref.Cols),
				dropoutKeepP:  1.0,
				dropoutScale:  1.0,
				rowscaleConst: 1.0,
				isRMSNorm:     rmsFlag,
				z:             dz.Ptr(),
				beta:          betaPtr,
				epsilon:       ref.Epsilon,
			}
			err := dev.WithContext(func() error {
				return cuda.RawKernel(fn.Raw()).Grid(uint32(ctasPerCol), 1, 1).Block(128, 1, 1).
					Launch(params)
			})
			if err != nil {
				t.Fatal(err)
			}
			got := make([]float32, len(want))
			if err := dz.CopyToHost(got); err != nil {
				t.Fatal(err)
			}
			return got
		}

		mismatch := func(got []float32) int {
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					return i
				}
			}
			return -1
		}

		// Negative control: flipping is_rms_norm must not match PyTorch's output.
		if mismatch(launch(!tc.IsRMSNorm)) < 0 {
			t.Errorf("%s: launch with flipped is_rms_norm=%v matched the reference", tc.Op, !tc.IsRMSNorm)
		}

		got := launch(tc.IsRMSNorm)
		if i := mismatch(got); i >= 0 {
			t.Errorf("%s: out[%d] = %#x, PyTorch %#x", tc.Op, i, math.Float32bits(got[i]), math.Float32bits(want[i]))
			continue
		}
		t.Logf("%s: %d values bit-identical to PyTorch (is_rms_norm=%v, has_beta=%v)", tc.Op, len(want), tc.IsRMSNorm, tc.HasBeta)
	}
}

func checkCubinVariantsIdentical(t *testing.T, repo string, version int, variants []string) {
	t.Helper()
	c := &Client{CacheDir: os.Getenv("KERNELHUB_CACHE")}
	if c.CacheDir == "" {
		c.CacheDir = t.TempDir()
	}
	type cubinInfo struct {
		variant string
		sm      int
		data    []byte
	}
	var got []cubinInfo
	for _, v := range variants {
		f, err := c.Fetch(context.Background(), repo, version, v)
		if err != nil {
			t.Fatalf("fetch %s v%d %s: %v", repo, version, v, err)
		}
		modPath, err := f.Module()
		if err != nil {
			t.Fatalf("module %s %s: %v", repo, v, err)
		}
		modBytes, err := os.ReadFile(modPath)
		if err != nil {
			t.Fatal(err)
		}
		imgs, err := Images(modBytes)
		if err != nil {
			t.Fatalf("images %s %s: %v", repo, v, err)
		}
		img, ok := Select(imgs, 121)
		if !ok {
			t.Fatalf("%s %s: no cubin for sm_121", repo, v)
		}
		sum := sha256.Sum256(img.Data)
		t.Logf("%s v%d %s: sm_%d cubin %d bytes sha256=%.16x", repo, version, v, img.SM, len(img.Data), sum)
		got = append(got, cubinInfo{variant: v, sm: img.SM, data: img.Data})
	}
	base := got[0]
	for _, cur := range got[1:] {
		if bytes.Equal(base.data, cur.data) {
			continue
		}
		diff := describeCubinDiff(base.data, cur.data)
		t.Errorf("%s v%d: sm_%d cubin differs between %s and %s: %s", repo, version, cur.sm, base.variant, cur.variant, diff)
	}
}

func describeCubinDiff(a, b []byte) string {
	n := min(len(a), len(b))
	first := -1
	diffs := 0
	for i := range n {
		if a[i] != b[i] {
			if first < 0 {
				first = i
			}
			diffs++
		}
	}
	diffs += max(len(a), len(b)) - n
	var extra string
	ka, errA := Kernels(a)
	kb, errB := Kernels(b)
	if errA == nil && errB == nil {
		var namesA, namesB []string
		for _, k := range ka {
			namesA = append(namesA, k.Name)
		}
		for _, k := range kb {
			namesB = append(namesB, k.Name)
		}
		if !slices.Equal(namesA, namesB) {
			extra = fmt.Sprintf(" (kernel list differs: %d vs %d)", len(namesA), len(namesB))
		} else {
			extra = fmt.Sprintf(" (same %d kernel symbols)", len(namesA))
		}
	}
	return fmt.Sprintf("len %d vs %d, first diff at byte %#x (%d bytes differ)%s", len(a), len(b), first, diffs, extra)
}

// imagesWithZeroPadding reads .nv_fatbin from a multi-TU extension module
// where alignment padding of zero bytes appears between fatbin containers.
func imagesWithZeroPadding(module []byte) ([]Image, error) {
	f, err := elf.NewFile(bytes.NewReader(module))
	if err != nil {
		return nil, fmt.Errorf("images: %w", err)
	}
	defer f.Close()
	s := f.Section(".nv_fatbin")
	if s == nil {
		return nil, fmt.Errorf("images: module has no .nv_fatbin section")
	}
	data, err := s.Data()
	if err != nil {
		return nil, fmt.Errorf("images: read .nv_fatbin: %w", err)
	}
	var imgs []Image
	for pos := 0; pos < len(data); {
		for pos < len(data) && data[pos] == 0 {
			pos++
		}
		if pos >= len(data) {
			break
		}
		if len(data)-pos < 16 {
			return nil, fmt.Errorf("images: truncated fatbin header at offset %d", pos)
		}
		hsize := int(binary.LittleEndian.Uint16(data[pos+6:]))
		size := binary.LittleEndian.Uint64(data[pos+8:])
		if hsize < 16 || size > uint64(len(data)-pos-hsize) {
			return nil, fmt.Errorf("images: invalid fatbin container at offset %d", pos)
		}
		end := pos + hsize + int(size)
		entries, err := nvfatbinx.Inspect(data[pos:end])
		if err != nil {
			return nil, fmt.Errorf("images at offset %d: %w", pos, err)
		}
		for _, e := range entries {
			arch, specific := strings.CutSuffix(e.Arch, "a")
			sm, err := strconv.Atoi(arch)
			if err != nil {
				return nil, fmt.Errorf("images: architecture %q: %w", e.Arch, err)
			}
			imgs = append(imgs, Image{SM: sm, ArchSpecific: specific, PTX: e.Kind == nvfatbinx.PTX, Compressed: e.Compressed, Data: e.Data})
		}
		pos = end
	}
	return imgs, nil
}
