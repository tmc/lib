package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	modelopt "github.com/tmc/lib/nvidia/x/nn/ckpt"
)

// Stage A of the Qwen3.5-122B-A10B-NVFP4 bring-up: config pinning, the
// tensor inventory, shard hashes, and a host reference forward of layers 0
// and 3 checked against Hugging Face transformers (the O1 oracle,
// testdata/qwen35/o1_layers.py). The checkpoint tests need the snapshot:
//
//	QWEN35_SNAPSHOT=/path/to/snapshots/98915d837c4e7c87ac8296d02e89de19b3207e6d
//	QWEN35_O1=/path/to/o1/dump          (TestQwen35LayerReference)
//	QWEN35_VERIFY_SHARDS=1              (TestQwen35ShardManifest, reads 78 GiB)
//	QWEN35_EVIDENCE=/path/to/dir        (optional: write the error table)

func qwen35Snapshot(t *testing.T) *qwen35Checkpoint {
	t.Helper()
	dir := os.Getenv("QWEN35_SNAPSHOT")
	if dir == "" {
		t.Skip("SKIPPED, NOT VERIFIED: QWEN35_SNAPSHOT is not set")
	}
	ck, err := openQwen35Checkpoint(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := ck.Close(); err != nil {
			t.Error(err)
		}
	})
	return ck
}

func TestQwen35Config(t *testing.T) {
	data, err := os.ReadFile("testdata/qwen35/config.json")
	if err != nil {
		t.Fatal(err)
	}
	c, err := parseQwen35Config(data)
	if err != nil {
		t.Fatal(err)
	}
	if c.rotaryDim() != 64 || c.HiddenSize != 3072 || len(c.LayerTypes) != 48 || c.LayerTypes[0] != "linear_attention" || c.LayerTypes[3] != "full_attention" || len(c.Ignore) != 148 {
		t.Fatalf("parsed %+v", c.qwen35TextConfig)
	}
	edit := func(old, new string) []byte {
		if !bytes.Contains(data, []byte(old)) {
			t.Fatalf("config.json has no %q", old)
		}
		return bytes.Replace(data, []byte(old), []byte(new), 1)
	}
	tests := []struct {
		name string
		data []byte
		want string
	}{
		{"hash", edit(`"head_dim": 256`, `"head_dim":256`), "sha256"},
		{"unknown text key", edit(`"head_dim": 256`, `"head_dim": 256, "sliding_window": 4096`), `unknown field "sliding_window"`},
		{"unknown top key", edit(`"image_token_id"`, `"audio_token_id": 1, "image_token_id"`), `unknown field "audio_token_id"`},
		{"unknown rope key", edit(`"rope_type": "default"`, `"rope_type": "default", "factor": 2`), `unknown field "factor"`},
		{"head_dim", edit(`"head_dim": 256`, `"head_dim": 128`), "head_dim = 128"},
		{"rotary", edit(`"partial_rotary_factor": 0.25,
        "rms_norm_eps"`, `"partial_rotary_factor": 0.5,
        "rms_norm_eps"`), "partial_rotary_factor = 0.5"},
		{"no output gate", edit(`"attn_output_gate": true`, `"attn_output_gate": false`), "attn_output_gate"},
		{"rope type", edit(`"rope_type": "default"`, `"rope_type": "yarn"`), "rope_type"},
		{"layer order", edit(`"full_attention",`, `"linear_attention",`), "layer_types[3]"},
		{"experts", edit(`"num_experts": 256`, `"num_experts": 128`), "num_experts = 128"},
		{"top-k", edit(`"num_experts_per_tok": 8`, `"num_experts_per_tok": 10`), "num_experts_per_tok"},
		{"ssm dtype", edit(`"mamba_ssm_dtype": "float32"`, `"mamba_ssm_dtype": "bfloat16"`), "mamba_ssm_dtype"},
		{"mlp only", edit(`"mlp_only_layers": []`, `"mlp_only_layers": [0]`), "mlp_only_layers"},
		{"quant algo", edit(`"quant_algo": "NVFP4"`, `"quant_algo": "FP8"`), "quant_algo"},
		{"group size", edit(`"group_size": 16`, `"group_size": 32`), "group_0"},
		{"no vision", edit(`"vision_config"`, `"vision_config_x"`), `unknown field "vision_config_x"`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parse := decodeQwen35Config
			if tt.name == "hash" {
				parse = parseQwen35Config
			}
			_, err := parse(tt.data)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("err = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestQwen35QuantConfig(t *testing.T) {
	data, err := os.ReadFile("testdata/qwen35/hf_quant_config.json")
	if err != nil {
		t.Fatal(err)
	}
	if sum := sha256.Sum256(data); hex.EncodeToString(sum[:]) != qwen35QuantConfigSHA256 {
		t.Fatalf("hf_quant_config.json sha256 %x, want %s", sum, qwen35QuantConfigSHA256)
	}
	q, err := modelopt.ParseQuantConfig(data)
	if err != nil {
		t.Fatal(err)
	}
	cfgData, err := os.ReadFile("testdata/qwen35/config.json")
	if err != nil {
		t.Fatal(err)
	}
	c, err := parseQwen35Config(cfgData)
	if err != nil {
		t.Fatal(err)
	}
	ck := syntheticQwen35(c)
	inv, err := auditQwen35(c, q, ck.index, ck.headers)
	if err != nil {
		t.Fatal(err)
	}
	checkQwen35Counts(t, inv, ck.extra)
}

// syntheticCheckpoint is an inventory with every expected tensor, plus a
// handful of vision and MTP tensors, spread over three shards.
type syntheticCheckpoint struct {
	index   map[string]string
	headers map[string][]safetensors.TensorInfo
	extra   map[qwen35Role]int
}

func syntheticQwen35(c *qwen35Config) *syntheticCheckpoint {
	s := &syntheticCheckpoint{index: make(map[string]string), headers: make(map[string][]safetensors.TensorInfo), extra: make(map[qwen35Role]int)}
	add := func(name string, dtype safetensors.Dtype, shape []int) {
		shard := fmt.Sprintf("model-%05d-of-00003.safetensors", len(s.index)%3+1)
		n := int64(dtype.Size())
		for _, d := range shape {
			n *= int64(d)
		}
		s.index[name] = shard
		s.headers[shard] = append(s.headers[shard], safetensors.TensorInfo{Name: name, Dtype: dtype, Shape: shape, Size: n})
	}
	for name, w := range c.qwen35Expected() {
		add(name, w.Dtype, w.Shape)
	}
	for _, x := range []struct {
		name string
		role qwen35Role
	}{
		{"model.visual.blocks.0.attn.qkv.weight", qwen35RoleVision},
		{"model.visual.blocks.0.attn.qkv.bias", qwen35RoleVision},
		{"model.visual.pos_embed.weight", qwen35RoleVision},
		{"mtp.fc.weight", qwen35RoleMTP},
		{"mtp.layers.0.mlp.experts.0.up_proj.weight", qwen35RoleMTP},
		{"mtp.norm.weight", qwen35RoleMTP},
	} {
		add(x.name, safetensors.BF16, []int{4, 4})
		s.extra[x.role]++
	}
	return s
}

func checkQwen35Counts(t *testing.T, inv *qwen35Inventory, skipped map[qwen35Role]int) {
	t.Helper()
	// Per decoder layer: 2 norms, the router, 3 shared-expert linears and
	// the shared-expert gate, 256 experts x 3 linears x 4 NVFP4 tensors,
	// plus 9 DeltaNet tensors or 6 attention tensors.
	const moe = 2 + 1 + 3 + 1 + 256*3*4
	if inv.PerLayer["linear_attention"] != moe+9 || inv.PerLayer["full_attention"] != moe+6 {
		t.Errorf("per layer: %v, want linear_attention %d full_attention %d", inv.PerLayer, moe+9, moe+6)
	}
	const nvfp4 = 48 * 256 * 3 * 4
	bf16 := 3 + 36*(moe+9-256*12) + 12*(moe+6-256*12)
	if inv.Count[qwen35RoleNVFP4] != nvfp4 || inv.NVFP4Modules != nvfp4/4 || inv.Count[qwen35RoleBF16] != bf16 {
		t.Errorf("counts %v, %d NVFP4 modules; want nvfp4 %d in %d modules, bf16 %d", inv.Count, inv.NVFP4Modules, nvfp4, nvfp4/4, bf16)
	}
	for _, role := range []qwen35Role{qwen35RoleVision, qwen35RoleMTP} {
		if inv.Count[role] != skipped[role] {
			t.Errorf("%s: %d skipped, want %d", role, inv.Count[role], skipped[role])
		}
	}
	if len(inv.Excluded) != 148 {
		t.Errorf("%d exclude patterns matched, want 148", len(inv.Excluded))
	}
	if t.Failed() {
		return
	}
	t.Logf("inventory: %v tensors, %v bytes, %d NVFP4 modules, per layer %v", inv.Count, inv.Bytes, inv.NVFP4Modules, inv.PerLayer)
}

func TestQwen35AuditRejects(t *testing.T) {
	data, err := os.ReadFile("testdata/qwen35/config.json")
	if err != nil {
		t.Fatal(err)
	}
	c, err := parseQwen35Config(data)
	if err != nil {
		t.Fatal(err)
	}
	qdata, err := os.ReadFile("testdata/qwen35/hf_quant_config.json")
	if err != nil {
		t.Fatal(err)
	}
	const (
		expertW  = "model.language_model.layers.5.mlp.experts.17.down_proj.weight"
		qkv      = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
		attnPat  = "model.language_model.layers.3.self_attn*"
		attnMod  = "model.language_model.layers.3.self_attn.k_proj"
		expertPa = "model.language_model.layers.5.mlp.experts.17*"
	)
	edit := func(s *syntheticCheckpoint, name string, f func(*safetensors.TensorInfo)) {
		shard := s.index[name]
		for i := range s.headers[shard] {
			if s.headers[shard][i].Name == name {
				f(&s.headers[shard][i])
			}
		}
	}
	drop := func(s *syntheticCheckpoint, name string) {
		shard := s.index[name]
		delete(s.index, name)
		s.headers[shard] = slices.DeleteFunc(s.headers[shard], func(i safetensors.TensorInfo) bool { return i.Name == name })
	}
	tests := []struct {
		name   string
		mutate func(*syntheticCheckpoint, *modelopt.QuantConfig, *qwen35Config)
		want   string
	}{
		{"missing tensor", func(s *syntheticCheckpoint, _ *modelopt.QuantConfig, _ *qwen35Config) { drop(s, expertW) }, "missing " + expertW},
		{"unexpected tensor", func(s *syntheticCheckpoint, _ *modelopt.QuantConfig, _ *qwen35Config) {
			s.index["model.language_model.layers.0.linear_attn.extra"] = "model-00001-of-00003.safetensors"
			s.headers["model-00001-of-00003.safetensors"] = append(s.headers["model-00001-of-00003.safetensors"], safetensors.TensorInfo{Name: "model.language_model.layers.0.linear_attn.extra", Dtype: safetensors.BF16, Shape: []int{1}})
		}, "unbound tensor model.language_model.layers.0.linear_attn.extra"},
		{"nvfp4 as bf16", func(s *syntheticCheckpoint, _ *modelopt.QuantConfig, _ *qwen35Config) {
			edit(s, expertW, func(i *safetensors.TensorInfo) { i.Dtype = safetensors.BF16 })
		}, expertW + " is BF16"},
		{"shape", func(s *syntheticCheckpoint, _ *modelopt.QuantConfig, _ *qwen35Config) {
			edit(s, qkv, func(i *safetensors.TensorInfo) { i.Shape = []int{12288, 2048} })
		}, qkv + " is BF16 [12288 2048]"},
		{"index shard", func(s *syntheticCheckpoint, _ *modelopt.QuantConfig, _ *qwen35Config) {
			s.index[qkv] = "model-00009-of-00003.safetensors"
		}, "but the index maps it"},
		{"excluded nvfp4", func(_ *syntheticCheckpoint, q *modelopt.QuantConfig, c *qwen35Config) {
			q.Quantization.ExcludeModules = append(q.Quantization.ExcludeModules, expertPa)
			c.Ignore = append(c.Ignore, expertPa)
		}, "is NVFP4 but hf_quant_config excludes it"},
		{"bf16 not excluded", func(_ *syntheticCheckpoint, q *modelopt.QuantConfig, c *qwen35Config) {
			q.Quantization.ExcludeModules = slices.DeleteFunc(q.Quantization.ExcludeModules, func(p string) bool { return p == attnPat })
			c.Ignore = slices.DeleteFunc(c.Ignore, func(p string) bool { return p == attnPat })
		}, attnMod + " is bf16 but hf_quant_config does not exclude it"},
		{"dead pattern", func(_ *syntheticCheckpoint, q *modelopt.QuantConfig, c *qwen35Config) {
			q.Quantization.ExcludeModules = append(q.Quantization.ExcludeModules, "model.audio*")
			c.Ignore = append(c.Ignore, "model.audio*")
		}, `"model.audio*" matches no module`},
		{"ignore differs", func(_ *syntheticCheckpoint, q *modelopt.QuantConfig, _ *qwen35Config) {
			q.Quantization.ExcludeModules = q.Quantization.ExcludeModules[1:]
		}, "differ"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			q, err := modelopt.ParseQuantConfig(qdata)
			if err != nil {
				t.Fatal(err)
			}
			cc := *c
			cc.Ignore = slices.Clone(c.Ignore)
			s := syntheticQwen35(&cc)
			tt.mutate(s, q, &cc)
			_, err = auditQwen35(&cc, q, s.index, s.headers)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("err = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestQwen35CheckpointAudit(t *testing.T) {
	ck := qwen35Snapshot(t)
	inv, err := ck.audit()
	if err != nil {
		t.Fatal(err)
	}
	if len(inv.Roles) != 149309 {
		t.Fatalf("audited %d tensors, want 149309", len(inv.Roles))
	}
	checkQwen35Counts(t, inv, map[qwen35Role]int{qwen35RoleVision: 333, qwen35RoleMTP: 785})
}

func TestQwen35Manifest(t *testing.T) {
	dir := t.TempDir()
	data := []byte("shard contents")
	if err := os.WriteFile(filepath.Join(dir, "a.safetensors"), data, 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(data)
	good := qwen35ShardSum{Name: "a.safetensors", Size: int64(len(data)), SHA256: hex.EncodeToString(sum[:])}
	if err := verifyQwen35Shard(dir, good); err != nil {
		t.Fatal(err)
	}
	bad := good
	bad.SHA256 = strings.Repeat("0", 64)
	if err := verifyQwen35Shard(dir, bad); err == nil || !strings.Contains(err.Error(), "sha256") {
		t.Fatalf("wrong hash: err = %v", err)
	}
	bad = good
	bad.Size++
	if err := verifyQwen35Shard(dir, bad); err == nil || !strings.Contains(err.Error(), "bytes, want") {
		t.Fatalf("wrong size: err = %v", err)
	}
	m, err := os.ReadFile("testdata/qwen35/shards.sha256")
	if err != nil {
		t.Fatal(err)
	}
	sums, err := parseQwen35Manifest(m)
	if err != nil {
		t.Fatal(err)
	}
	if len(sums) != 9 {
		t.Fatalf("manifest has %d shards, want 9", len(sums))
	}
}

// TestQwen35ShardManifest hashes every shard of the snapshot (78 GiB),
// dropping each chunk from the page cache after hashing it.
func TestQwen35ShardManifest(t *testing.T) {
	ck := qwen35Snapshot(t)
	if os.Getenv("QWEN35_VERIFY_SHARDS") != "1" {
		t.Skip("SKIPPED, NOT VERIFIED: set QWEN35_VERIFY_SHARDS=1 to hash 78 GiB")
	}
	m, err := os.ReadFile("testdata/qwen35/shards.sha256")
	if err != nil {
		t.Fatal(err)
	}
	sums, err := parseQwen35Manifest(m)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, s := range sums {
		names = append(names, s.Name)
	}
	if want := slices.Sorted(distinctValues(ck.index)); !slices.Equal(names, want) {
		t.Fatalf("manifest shards %v, index shards %v", names, want)
	}
	var wg sync.WaitGroup
	errs := make([]error, len(sums))
	sem := make(chan struct{}, 3)
	for i, s := range sums {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			errs[i] = verifyQwen35Shard(ck.dir, s)
		}()
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			t.Error(err)
			continue
		}
		t.Logf("%s %d %s ok", sums[i].Name, sums[i].Size, sums[i].SHA256)
	}
}
