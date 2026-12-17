package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
)

// TestDS4Inventory checks the independent inventory against clang's active
// declarations. A match says nothing about lowering or device execution.
func TestDS4Inventory(t *testing.T) {
	root, manifest := os.Getenv("CUDABIND_DS4_ROOT"), os.Getenv("CUDABIND_DS4_MANIFEST")
	if manifest == "" {
		t.Skip("set CUDABIND_DS4_ROOT and CUDABIND_DS4_MANIFEST for the DS4 inventory")
	}
	if !filepath.IsAbs(root) {
		t.Fatal("CUDABIND_DS4_ROOT must be absolute")
	}
	type entry struct {
		Name     string
		Template string `json:"template_params"`
		File     string `json:"upstream_file"`
		Hash     string `json:"upstream_file_sha256"`
		Start    int    `json:"start_line"`
		End      int    `json:"end_line"`
	}
	var inventory struct {
		Modules  map[string][]entry
		Excluded []entry `json:"excluded_kernels"`
	}
	data, err := os.ReadFile(manifest)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &inventory); err != nil {
		t.Fatal(err)
	}

	lib := testLibclangPath(t)
	var kernels []listing
	base := config{dir: root, libclang: lib, deviceOnly: true, std: "c++17", arch: "sm_121a", defines: []string{"DS4_CUDA_HAVE_MXF4=1"}, includes: []string{"cuda/mmq"}}
	units := make(map[string]string)
	for _, file := range []string{"ds4_cuda.cu", "cuda/mmq/ds4_repack.cu", "cuda/mmq/quantize.cu", "cuda/mmq/ds4_mmq_d2r.cu", "cuda/mmq/ds4_mmq.cu", "cuda/mmq/mmid.cu", "cuda/mmq/mmvq.cu"} {
		cfg := base
		cfg.list, cfg.file = true, file
		m, err := parse(&cfg)
		if err != nil {
			t.Fatal(err)
		}
		for _, row := range m.inventory {
			if row.Kind == "__global__" {
				kernels = append(kernels, row)
				units[row.File] = file
			}
		}
	}
	hashes := make(map[string]string)
	seen := make(map[string]bool)
	selected := make(map[string][]string)
	templates := maps.Clone(ds4TemplateArgs)
	check := func(e entry, active bool) bool {
		t.Helper()
		if !filepath.IsLocal(e.File) {
			t.Fatalf("invalid inventory path %q", e.File)
		}
		if _, ok := hashes[e.File]; !ok {
			b, err := os.ReadFile(filepath.Join(root, e.File))
			if err != nil {
				t.Fatal(err)
			}
			hashes[e.File] = fmt.Sprintf("%x", sha256.Sum256(b))
		}
		if hashes[e.File] != e.Hash {
			t.Fatalf("stale inventory for %s", e.File)
		}
		key := fmt.Sprintf("%s:%d:%s", e.File, e.Start, e.Name)
		if seen[key] {
			t.Fatalf("duplicate inventory entry %s", key)
		}
		seen[key] = true
		for _, k := range kernels {
			if k.File == e.File && e.Start <= k.Line && k.Line <= e.End && shortQualified(k.Name) == e.Name {
				if active {
					// DS4 generalized the FP32 matmul to accept BF16 weights.
					if k.Name == "matmul_f32_kernel" && e.Template == "class Weight" {
						templates[k.Name] = "float"
					}
					_, specified := templates[k.Name]
					if specified != k.Template {
						t.Fatalf("template selection mismatch for %s", k.Name)
					}
					unit := units[k.File]
					selected[unit] = append(selected[unit], k.Name)
				}
				return true
			}
		}
		return false
	}
	active := 0
	for _, name := range slices.Sorted(maps.Keys(inventory.Modules)) {
		entries := inventory.Modules[name]
		found := 0
		for _, e := range entries {
			if !check(e, true) {
				t.Errorf("%s: missing %s at %s:%d", name, e.Name, e.File, e.Start)
				continue
			}
			found++
		}
		active += found
		t.Logf("%s declarations %d/%d", name, found, len(entries))
	}
	var absent []string
	for _, e := range inventory.Excluded {
		if !check(e, false) {
			absent = append(absent, e.Name)
		}
	}
	if len(inventory.Modules) != 7 || active != 217 || len(inventory.Excluded) != 112 || strings.Join(absent, ",") != "dsv41_causal_scores_kernel" {
		t.Errorf("got %d modules, %d active, %d excluded, absent %v; want 7, 217, 112 and only the HIP-only dsv41_causal_scores_kernel absent", len(inventory.Modules), active, len(inventory.Excluded), absent)
	}
	if !t.Failed() {
		testDS4Bindings(t, base, selected, templates)
	}
}

// One concrete signature per active template. Some manifest rows describe
// families in prose. These choices exercise binding, not dispatch policy.
var ds4TemplateArgs = map[string]string{
	"attention_decode_mixed_heads8_online_kernel":  "true",
	"attention_indexed_mixed_heads8_online_kernel": "8, 16, true",
	"attention_indexed_mixed_kernel":               "false",
	"d2r_build_worklist_kernel":                    "64",
	"down_q2k_d2r_kernel":                          "64, 64",
	"ds4_mmq_moe_down_sum6_q8_1_qwarp32_kernel":    "GGML_TYPE_Q2_K",
	"ds4_mmq_moe_down_sum6_vec_kernel":             "GGML_TYPE_Q2_K, 8",
	"ds4_mmq_moe_gate_up_mid_q8_1_qwarp32_kernel":  "GGML_TYPE_Q2_K",
	"ds4_mmq_moe_gate_up_mid_vec_by_slot_kernel":   "GGML_TYPE_Q2_K, 8",
	"ds4_mmq_moe_gate_up_mid_vec_kernel":           "GGML_TYPE_Q2_K, 8",
	"ds4_mmq_q8_0_exact_gemv4_kernel":              "2, false",
	"ds4_mmq_q8_0_exact_gemv_kernel":               "2",
	"dspark_markov_argmax_kernel":                  "false",
	"dsv41_index_scores_kernel":                    "1, false",
	"gateup_iq2_swiglu_q8_d2r_kernel":              "32, 32",
	"grouped_q8_0_a_preq_rows_kernel":              "2",
	"hc_expand_kernel":                             "false",
	"hc_weighted_sum_kernel":                       "false",
	"indexer_topk_chunk_pow2_kernel":               "4096",
	"indexer_topk_cub_kernel":                      "512u, 4u, 11u",
	"indexer_topk_merge_pow2_kernel":               "4096",
	"indexer_topk_pow2_kernel":                     "256, false",
	"indexer_topk_pow2_u16_kernel":                 "8192",
	"indexer_topk_stream512_kernel":                "false",
	"indexer_topk_tree_merge_pow2_kernel":          "4096",
	"iq2_xxs_aligned_moe_gate_up_mid_dedup_kernel": "2",
	"matmul_q8_0_mma_exact_kernel":                 "false",
	"mm_ids_helper":                                "6",
	"mm_ids_helper_global":                         "6",
	"moe_down_expert_tile16_rowspan_kernel":        "512",
	"moe_down_sum_qwarp32_kernel":                  "6, true",
	"moe_gate_up_mid_expert_tile8_rowspan_kernel":  "512",
	"mul_mat_q":                          "GGML_TYPE_Q8_0, 8, false",
	"mul_mat_q_stream_k_fixup":           "GGML_TYPE_Q8_0, 8, false",
	"mul_mat_vec_q":                      "GGML_TYPE_Q8_0, 1, false, false",
	"mul_mat_vec_q_moe":                  "GGML_TYPE_Q2_K, 2",
	"q8_0_aligned_dense_vec_kernel":      "16",
	"q8_0_aligned_dense_vec_nc_kernel":   "2",
	"q8_0_aligned_dense_vec_pair_kernel": "16",
	"quantize_mmq_q8_1":                  "MMQ_Q8_1_DS_LAYOUT_D4",
	"rms_norm_weight_kernel":             "false",
	"router_select_warp_topk_kernel":     "128, 3",
}

// Compile the bindings together. The Go overlay puts generated
// files beside their verbatim inputs without writing to the DS4 checkout.
func testDS4Bindings(t *testing.T, cfg config, selected map[string][]string, templates map[string]string) {
	t.Helper()
	t.Setenv("CGO_ENABLED", "0")
	t.Setenv("CUDABIND_NATIVE", "0")
	cfg.defaultDevice = true
	cfg.defines = append(cfg.defines, "__extension__=")
	cfg.nvrtcFlags = []string{"--use_fast_math", "-lineinfo"}
	cfg.outputKind = "cubin"
	cfg.build, cfg.pkg = "!cgo", "ds4"
	cfg.shared = []string{"auto"}
	cfg.macros, cfg.globals = []string{"none"}, []string{"none"}
	dir := t.TempDir()
	overlay := make(map[string]string)
	count := 0
	for i, file := range slices.Sorted(maps.Keys(selected)) {
		cfg.file, cfg.kernels, cfg.instantiates = file, nil, nil
		cfg.unions = nil
		if file == "cuda/mmq/ds4_mmq.cu" {
			cfg.unions = []string{"ds4_q8_gemv4_segs.w"}
		}
		for _, name := range selected[file] {
			if args, ok := templates[name]; ok {
				cfg.instantiates = append(cfg.instantiates, name+"="+name+"<"+args+">")
			} else {
				cfg.kernels = append(cfg.kernels, name)
			}
		}
		if len(cfg.kernels) == 0 {
			cfg.kernels = []string{"none"}
		}
		cfg.typeName = fmt.Sprintf("Probe%d", i)
		cfg.prefix, cfg.output = cfg.typeName, cfg.typeName+".go"
		m, err := parse(&cfg)
		if err != nil {
			t.Fatal(err)
		}
		src, tests, err := generate(&cfg, m)
		if err != nil {
			t.Fatal(err)
		}
		count += len(m.kernels)
		for name, data := range map[string][]byte{cfg.output: src, testName(cfg.output): tests} {
			path := filepath.Join(dir, name)
			if err := os.WriteFile(path, data, 0600); err != nil {
				t.Fatal(err)
			}
			overlay[filepath.Join(cfg.dir, name)] = path
		}
	}
	if count != 217 {
		t.Fatalf("generated %d kernels, want 217", count)
	}
	data, err := json.Marshal(struct{ Replace map[string]string }{overlay})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "overlay.json")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	args := []string{"test", "-count=1", "-overlay", path}
	cmd := exec.Command("go", append(args, slices.Sorted(maps.Keys(overlay))...)...)
	cmd.Env = cmdwork.Env(t, os.Environ())
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("DS4 generated host tests: %v\n%s", err, out)
	}
	t.Logf("compiled and host-tested %d bindings", count)
}
