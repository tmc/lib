package egcompilecmd

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/ir/lower"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

const pl20DeployYAML = `# GB300 TP4/EP4 deployment
version: 1
device: sm_103a
parallelism:
  tp: 4
  ep: 4
sglang:
  cuda_graph_buckets: [1, 2, 4, 8, 16, 32]
kv_cache:
  dtype: bf16
`

func pl20Facts() *modelfacts.Model {
	fullPhysical := map[int]bool{7: true, 15: true, 19: true}
	layers := make([]modelfacts.Layer, 20)
	for i := range layers {
		p := fmt.Sprintf("model.layers.%d.", i)
		l := modelfacts.Layer{
			Heads:    16,
			KVHeads:  2,
			HeadDim:  128,
			AttnNorm: modelfacts.Norm{Weight: p + "input_layernorm.weight", Eps: 1e-5, DType: "f32"},
			MLPNorm:  modelfacts.Norm{Weight: p + "post_attention_layernorm.weight", Eps: 1e-5, DType: "f32"},
			QKNorm: &modelfacts.QKNorm{
				Q: modelfacts.Norm{Weight: p + "self_attn.q_norm.weight", Eps: 1e-5, DType: "f32"},
				K: modelfacts.Norm{Weight: p + "self_attn.k_norm.weight", Eps: 1e-5, DType: "f32"},
			},
			Q:         modelfacts.Projection{Weight: p + "self_attn.q_proj.weight"},
			K:         modelfacts.Projection{Weight: p + "self_attn.k_proj.weight"},
			V:         modelfacts.Projection{Weight: p + "self_attn.v_proj.weight"},
			O:         modelfacts.Projection{Weight: p + "self_attn.o_proj.weight"},
			Attention: modelfacts.Attention{Scale: 1 / math.Sqrt(128)},
			Residual:  1,
		}
		if fullPhysical[i] {
			l.Attention.ScaleExpr = &modelfacts.QScaleExpr{
				Kind:       modelfacts.QScaleLog1pPos,
				DType:      "f32",
				Bias:       1.0,
				Scale:      0.1,
				BiasParam:  p + "self_attn.q_scale_bias",
				ScaleParam: p + "self_attn.q_scale_slope",
			}
		} else {
			l.RoPE = &modelfacts.RoPE{Theta: 10000, RotaryDim: 128}
			l.Attention.SlidingWindow = 512
		}
		if i == 0 {
			l.MLP = modelfacts.MLP{
				Activation:   modelfacts.ActivationSiLU,
				Intermediate: 3072,
				Gate:         modelfacts.Projection{Weight: p + "mlp.gate_proj.weight"},
				Up:           modelfacts.Projection{Weight: p + "mlp.up_proj.weight"},
				Down:         modelfacts.Projection{Weight: p + "mlp.down_proj.weight"},
			}
		} else {
			l.MLP = modelfacts.MLP{
				Activation:   modelfacts.ActivationSiLU,
				Intermediate: 1024,
				Gate:         modelfacts.Projection{Weight: p + "mlp.shared_expert.gate_proj.weight"},
				Up:           modelfacts.Projection{Weight: p + "mlp.shared_expert.up_proj.weight"},
				Down:         modelfacts.Projection{Weight: p + "mlp.shared_expert.down_proj.weight"},
				Experts: &modelfacts.Experts{
					Count:           576,
					TopK:            4,
					Intermediate:    512,
					Router:          p + "mlp.gate.weight",
					Score:           modelfacts.ScoreSigmoid,
					SelectionBias:   p + "mlp.gate.e_score_correction_bias",
					SelectionBiasOn: modelfacts.SelectionBiasLogits,
					Normalize:       true,
					NormalizeEps:    1e-20,
					Scale:           2.448,
					RouterDType:     "f32",
					CombineDType:    "f32",
				},
			}
		}
		layers[i] = l
	}

	var visits []modelfacts.Visit
	addRange := func(lo, hi int) {
		for layer := lo; layer < hi; layer++ {
			ord := len(visits)
			visits = append(visits, modelfacts.Visit{Ordinal: ord, Layer: layer, KVSlot: ord})
		}
	}
	addRange(0, 5)
	addRange(5, 15)
	addRange(5, 15)
	addRange(5, 15)
	addRange(15, 20)

	return &modelfacts.Model{
		Hidden:  960,
		Vocab:   131072,
		Weights: "mxfp8",
		WeightFormat: &modelfacts.FormatSpec{
			Format:      "mxfp8",
			ScaleDType:  "ue8m0",
			BlockSize:   32,
			ScaleLayout: "tcgen05_128x4",
		},
		KVCache: "bf16",
		EmbedScale: &modelfacts.EmbedScale{
			Kind:  modelfacts.EmbedScaleSqrtHidden,
			Value: math.Sqrt(960),
			DType: "f32",
		},
		Layers: layers,
		Visits: visits,
	}
}

func TestParseDeploy(t *testing.T) {
	cfg, dev, err := ParseDeploy([]byte(pl20DeployYAML))
	if err != nil {
		t.Fatalf("ParseDeploy(yaml): %v", err)
	}
	if cfg.Version != 1 || cfg.Device != "sm_103a" || cfg.Parallelism.TP != 4 || cfg.Parallelism.EP != 4 {
		t.Fatalf("unexpected deploy config: %+v", cfg)
	}
	if !slices.Equal(cfg.SGLang.CUDAGraphBuckets, []int{1, 2, 4, 8, 16, 32}) {
		t.Errorf("buckets = %v", cfg.SGLang.CUDAGraphBuckets)
	}
	if dev.Target != "sm_103a" || dev.SharedPerBlockOptin <= 0 {
		t.Errorf("unexpected resolved device: %+v", dev)
	}

	// Block-list YAML form and JSON form must parse identically.
	blockYAML := `
version: 1
device: sm_103a
parallelism:
  tp: 4
  ep: 4
sglang:
  cuda_graph_buckets:
    - 1
    - 2
    - 4
    - 8
    - 16
    - 32
kv_cache:
  dtype: bf16
`
	cfgBlock, _, err := ParseDeploy([]byte(blockYAML))
	if err != nil {
		t.Fatalf("ParseDeploy(block yaml): %v", err)
	}
	if !slices.Equal(cfgBlock.SGLang.CUDAGraphBuckets, cfg.SGLang.CUDAGraphBuckets) {
		t.Errorf("block yaml buckets = %v, want %v", cfgBlock.SGLang.CUDAGraphBuckets, cfg.SGLang.CUDAGraphBuckets)
	}

	jsonBytes, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfgJSON, devJSON, err := ParseDeploy(jsonBytes)
	if err != nil {
		t.Fatalf("ParseDeploy(json): %v", err)
	}
	if cfgJSON.Device != cfg.Device || devJSON.Target != dev.Target {
		t.Errorf("json round-trip mismatch: %+v vs %+v", cfgJSON, cfg)
	}
}

func TestParseDeployRejects(t *testing.T) {
	tests := []struct {
		name string
		src  string
		want string
	}{
		{"unknown top key", pl20DeployYAML + "extra: 1\n", "unknown key"},
		{"unknown nested key", strings.Replace(pl20DeployYAML, "  ep: 4", "  ep: 4\n  pp: 2", 1), "unknown key parallelism.pp"},
		{"duplicate key", strings.Replace(pl20DeployYAML, "  ep: 4", "  ep: 4\n  ep: 4", 1), "duplicate key"},
		{"tab indent", strings.Replace(pl20DeployYAML, "  tp: 4", "\ttp: 4", 1), "tabs"},
		{"bad version", strings.Replace(pl20DeployYAML, "version: 1", "version: 2", 1), "unsupported version"},
		{"unknown device", strings.Replace(pl20DeployYAML, "sm_103a", "sm_999a", 1), "unknown device"},
		{"non-canonical device", strings.Replace(pl20DeployYAML, "sm_103a", "SM_103A", 1), "non-canonical device"},
		{"duplicate buckets", strings.Replace(pl20DeployYAML, "[1, 2, 4, 8, 16, 32]", "[1, 2, 2, 8]", 1), "strictly increasing"},
		{"out of order buckets", strings.Replace(pl20DeployYAML, "[1, 2, 4, 8, 16, 32]", "[1, 8, 4, 16]", 1), "strictly increasing"},
		{"invalid tp", strings.Replace(pl20DeployYAML, "tp: 4", "tp: 0", 1), "parallelism.tp"},
		{"invalid ep", strings.Replace(pl20DeployYAML, "ep: 4", "ep: -1", 1), "parallelism.ep"},
		{"unsupported kv dtype", strings.Replace(pl20DeployYAML, "dtype: bf16", "dtype: nvfp4", 1), "unsupported kv_cache.dtype"},
		{"e4m3 on sm_80", strings.ReplaceAll(strings.Replace(pl20DeployYAML, "sm_103a", "sm_80", 1), "dtype: bf16", "dtype: e4m3"), "requires sm_89+"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, _, err := ParseDeploy([]byte(tt.src)); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("ParseDeploy = %v, want error containing %q", err, tt.want)
			}
		})
	}
}

func TestAOTDeterministicAndDriftGate(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	dir := t.TempDir()
	factsPath := filepath.Join(dir, "pl20.facts.json")
	writeFacts(t, factsPath, pl20Facts())
	deployPath := filepath.Join(dir, "deploy.yaml")
	if err := os.WriteFile(deployPath, []byte(pl20DeployYAML), 0o644); err != nil {
		t.Fatal(err)
	}

	out1 := filepath.Join(dir, "out1")
	out2 := filepath.Join(dir, "out2")

	// 1. Two independent host runs must produce byte-identical plan.json and kernels.
	for _, outDir := range []string{out1, out2} {
		var stdout, stderr bytes.Buffer
		code := run([]string{
			"-facts", factsPath,
			"-deploy", deployPath,
			"-emit", "cuda,tileir",
			"-o", outDir,
		}, &stdout, &stderr)
		if code != 0 {
			t.Fatalf("compile to %s failed (exit %d): %s", outDir, code, stderr.String())
		}
	}

	tree1, err := readTree(out1)
	if err != nil {
		t.Fatal(err)
	}
	tree2, err := readTree(out2)
	if err != nil {
		t.Fatal(err)
	}
	if len(tree1) != len(tree2) {
		t.Fatalf("file count mismatch: %d vs %d", len(tree1), len(tree2))
	}
	wantFiles := []string{
		"cuda/resid_rms_norm_bf16.cu",
		"cuda/resid_rms_norm_fp32.cu",
		"plan.json",
		"tileir/resid_rms_norm_bf16.tileir",
		"tileir/resid_rms_norm_fp32.tileir",
	}
	for _, rel := range wantFiles {
		if _, ok := tree1[rel]; !ok {
			t.Fatalf("missing expected artifact %s", rel)
		}
	}
	checkPL20Plan(t, checkPackTree(t, dir, tree1, tree2), tree1)
	checkAOTDrift(t, factsPath, deployPath, out1)
}

func TestAOTQwenDenseShapes(t *testing.T) {
	dir := t.TempDir()
	model := pl20Facts()
	model.Hidden, model.Vocab = 5120, 248320
	model.Weights, model.WeightFormat = "bf16", nil
	model.EmbedScale, model.Visits = nil, nil
	model.Layers = model.Layers[:1]
	l := &model.Layers[0]
	l.Heads, l.KVHeads, l.HeadDim = 24, 4, 256
	l.RoPE.RotaryDim = 64
	l.Attention.Scale = 1 / math.Sqrt(float64(l.HeadDim))
	l.AttnNorm.DType, l.AttnNorm.Offset = "bf16", 1
	l.MLP.Intermediate = 17408
	model.MTP = &modelfacts.MTP{
		InputProjection: modelfacts.Projection{Weight: "mtp.fc.weight"},
		Layers:          []modelfacts.Layer{*l},
	}
	factsPath := filepath.Join(dir, "qwen.facts.json")
	writeFacts(t, factsPath, model)
	deployPath := filepath.Join(dir, "deploy.yaml")
	deploy := strings.NewReplacer("tp: 4", "tp: 1", "ep: 4", "ep: 1", "[1, 2, 4, 8, 16, 32]", "[1, 6]").Replace(pl20DeployYAML)
	if err := os.WriteFile(deployPath, []byte(deploy), 0o644); err != nil {
		t.Fatal(err)
	}
	var trees [2]map[string][]byte
	for i := range trees {
		out := filepath.Join(dir, fmt.Sprint(i))
		var stdout, stderr bytes.Buffer
		if code := run([]string{"-facts", factsPath, "-deploy", deployPath, "-emit", "cuda,tileir", "-o", out}, &stdout, &stderr); code != 0 {
			t.Fatalf("compile exit %d: %s", code, &stderr)
		}
		var err error
		trees[i], err = readTree(out)
		if err != nil {
			t.Fatal(err)
		}
	}
	plan := checkPackTree(t, dir, trees[0], trees[1])
	want := map[string][3]int{
		"layer_00_m6_qkv":         {6, 8192, 5120},
		"mtp_layer_00_m6_qkv":     {6, 8192, 5120},
		"mtp_m6_input_projection": {6, 5120, 10240},
	}
	for _, v := range plan.Variants {
		if v.Collective != nil || v.WeightDType == "mxfp8" {
			t.Errorf("unexpected TP or MXFP8 variant: %s", v.Name)
		}
		if shape, ok := want[v.Name]; ok {
			if v.Shape == nil || *v.Shape != shape || v.CUDAPath == "" || v.TileIRPath == "" {
				t.Fatalf("invalid variant: %+v", v)
			}
			delete(want, v.Name)
		}
	}
	if len(want) != 0 {
		t.Fatalf("missing variants: %v", want)
	}
}

func checkPackTree(t *testing.T, dir string, tree1, tree2 map[string][]byte) aotPlan {
	t.Helper()
	if len(tree1) != len(tree2) {
		t.Fatalf("file count mismatch: %d vs %d", len(tree1), len(tree2))
	}
	for rel, b1 := range tree1 {
		b2, ok := tree2[rel]
		if !ok {
			t.Fatalf("second pack missing %s", rel)
		}

		if !bytes.Equal(b1, b2) {
			t.Errorf("artifact %s differs across two independent host runs", rel)
		}
		if strings.Contains(string(b1), dir) {
			t.Errorf("artifact %s leaks absolute temp path %q", rel, dir)
		}
		if strings.HasSuffix(rel, ".cu") || strings.HasSuffix(rel, ".tileir") {
			if !strings.HasPrefix(string(b1), generatedHeader) {
				t.Errorf("artifact %s missing generated header", rel)
			}
		}
		if strings.HasSuffix(rel, ".tileir") {
			mod, err := tileir.ParseString(string(b1))
			if err != nil {
				t.Fatalf("parse %s: %v", rel, err)
			}
			version := tileir.DefaultBytecodeVersion
			if strings.HasSuffix(rel, "_gemm_multimem_epilogue.tileir") || strings.HasSuffix(rel, "_multimem_allreduce.tileir") {
				version = lower.TileIRMultimemVersion
			}
			wire, err := mod.EncodeBytecodeVersion(version)
			if err != nil {
				t.Fatalf("encode %s: %v", rel, err)
			}
			if _, err := tileir.DecodeBytecodeBytes(wire); err != nil {
				t.Fatalf("decode %s: %v", rel, err)
			}
		}
	}

	var plan aotPlan
	if err := json.Unmarshal(tree1["plan.json"], &plan); err != nil {
		t.Fatal(err)
	}
	for _, v := range plan.Variants {
		var r aotSourceReceipt
		if err := json.Unmarshal(tree1[v.ReceiptPath], &r); err != nil {
			t.Fatalf("receipt %s: %v", v.ReceiptPath, err)
		}
		if r.PlanSHA256 != sha256Hex(tree1["plan.json"]) || r.Target != plan.Device.Target || r.Variant != v.Name || len(r.Sources) == 0 || r.Launch.Entry == "" {
			t.Fatalf("invalid receipt %s: %+v", v.ReceiptPath, r)
		}
		for _, a := range r.Sources {
			if b, ok := tree1[a.Path]; !ok || a.SHA256 != sha256Hex(b) || a.Bytes != len(b) || a.Variant != v.Name {
				t.Fatalf("receipt %s has invalid source %+v", v.ReceiptPath, a)
			}
		}
	}
	return plan
}

func checkPL20Plan(t *testing.T, plan aotPlan, tree1 map[string][]byte) {
	t.Helper()

	if plan.Device.Target != "sm_103a" {
		t.Errorf("plan.Device.Target = %q, want sm_103a", plan.Device.Target)
	}
	if plan.Parallelism.KVHeadReplication != 2 {
		t.Errorf("KVHeadReplication = %d, want 2 (TP4 over 2 KV heads)", plan.Parallelism.KVHeadReplication)
	}
	if len(plan.Visits) != 40 || plan.Model.Hidden != 960 {
		t.Errorf("plan visits=%d hidden=%d, want 40, 960", len(plan.Visits), plan.Model.Hidden)
	}
	lookup := make(map[string]variantPlan)
	for _, v := range plan.Variants {
		lookup[v.Name] = v
	}
	for _, name := range []string{"layer_00_m1_add_rmsnorm_qkv", "layer_01_m1_grouped_matmul_mxfp8", "tp_m1_gemm_multimem_epilogue", "tp_m1_multimem_allreduce", "tp_m1_gin_put_signal"} {
		if _, ok := lookup[name]; !ok {
			t.Errorf("missing variant %s", name)
		}
	}
	bf16Var, fp32Var := lookup["resid_rms_norm_bf16"], lookup["resid_rms_norm_fp32"]
	if bf16Var.Name != "resid_rms_norm_bf16" || bf16Var.WeightDType != "bf16" {
		t.Errorf("unexpected bf16 variant: %+v", bf16Var)
	}
	if fp32Var.Name != "resid_rms_norm_fp32" || fp32Var.WeightDType != "f32" {
		t.Errorf("unexpected fp32 variant: %+v", fp32Var)
	}
	if bf16Var.CUDASHA256 == fp32Var.CUDASHA256 {
		t.Errorf("bf16 and fp32 variants have identical CUDA SHA-256 %s", bf16Var.CUDASHA256)
	}
	if bf16Var.TileIRSHA256 == fp32Var.TileIRSHA256 {
		t.Errorf("bf16 and fp32 variants have identical TileIR SHA-256 %s", bf16Var.TileIRSHA256)
	}
	for _, art := range plan.Artifacts {
		got := sha256Hex(tree1[art.Path])
		if got != art.SHA256 {
			t.Errorf("artifact %s sha256 = %s, plan records %s", art.Path, got, art.SHA256)
		}
	}

}

func checkAOTDrift(t *testing.T, factsPath, deployPath, out1 string) {
	t.Helper()
	// 3. -check passes on clean output.
	{
		var stdout, stderr bytes.Buffer
		code := run([]string{
			"-facts", factsPath,
			"-deploy", deployPath,
			"-emit", "cuda,tileir",
			"-o", out1,
			"-check",
		}, &stdout, &stderr)
		if code != 0 {
			t.Fatalf("-check on clean output failed (exit %d): %s", code, stderr.String())
		}
	}

	// 4. -check fails loudly when an unexpected untracked file is added.
	extraPath := filepath.Join(out1, "cuda", "stale_extra.cu")
	if err := os.WriteFile(extraPath, []byte("// stray\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	{
		var stdout, stderr bytes.Buffer
		code := run([]string{
			"-facts", factsPath,
			"-deploy", deployPath,
			"-emit", "cuda,tileir",
			"-o", out1,
			"-check",
		}, &stdout, &stderr)
		if code == 0 || !strings.Contains(stderr.String(), "unexpected extra file cuda/stale_extra.cu") {
			t.Fatalf("-check with extra file: exit=%d stderr=%q, want failure naming extra file", code, stderr.String())
		}
	}
	_ = os.Remove(extraPath)

	for _, rel := range []string{"cuda/resid_rms_norm_fp32.cu", "receipts/resid_rms_norm_fp32.kernelreceipt.json"} {
		path := filepath.Join(out1, rel)
		orig, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, append(slices.Clone(orig), 'x'), 0o644); err != nil {
			t.Fatal(err)
		}
		var stdout, stderr bytes.Buffer
		code := run([]string{"-facts", factsPath, "-deploy", deployPath, "-emit", "cuda,tileir", "-o", out1, "-check"}, &stdout, &stderr)
		if code == 0 || !strings.Contains(stderr.String(), "modified file "+rel) {
			t.Fatalf("-check after modifying %s: exit=%d stderr=%q", rel, code, stderr.String())
		}
		if err := os.WriteFile(path, orig, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func TestAOTCastKVCacheTransform(t *testing.T) {
	dir := t.TempDir()
	factsPath := filepath.Join(dir, "pl20.facts.json")
	writeFacts(t, factsPath, pl20Facts())
	deployPath := filepath.Join(dir, "deploy_e4m3.yaml")
	deployE4M3 := strings.Replace(pl20DeployYAML, "dtype: bf16", "dtype: e4m3", 1)
	if err := os.WriteFile(deployPath, []byte(deployE4M3), 0o644); err != nil {
		t.Fatal(err)
	}
	outDir := filepath.Join(dir, "out")
	var stdout, stderr bytes.Buffer
	code := run([]string{
		"-facts", factsPath,
		"-deploy", deployPath,
		"-emit", "tileir",
		"-o", outDir,
	}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("compile failed (exit %d): %s", code, stderr.String())
	}
	planBytes, err := os.ReadFile(filepath.Join(outDir, "plan.json"))
	if err != nil {
		t.Fatal(err)
	}
	var plan aotPlan
	if err := json.Unmarshal(planBytes, &plan); err != nil {
		t.Fatal(err)
	}
	if len(plan.DTypeTransforms) != 1 || plan.DTypeTransforms[0].Op != "CastKVCache" ||
		plan.DTypeTransforms[0].From != "bf16" || plan.DTypeTransforms[0].To != "e4m3" ||
		!plan.DTypeTransforms[0].PreserveKVSlots {
		t.Fatalf("unexpected dtype_transforms: %+v", plan.DTypeTransforms)
	}
}
