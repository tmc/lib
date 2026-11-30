package advise

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func checkBlackwellRule(t *testing.T, cap *obsprofcore.Capture, rule string, want bool) {
	t.Helper()
	report, err := Analyze(cap)
	if err != nil {
		t.Fatal(err)
	}
	var got int
	for _, item := range report.Items {
		if item.Rule == rule {
			got++
		}
	}
	if want && got != 1 || !want && got != 0 {
		t.Errorf("%s emitted %d times, want present=%v", rule, got, want)
	}

}

func TestDecodeCopiesWithoutTMA(t *testing.T) {
	for _, tt := range []struct {
		name, arch, extra string
		want              bool
	}{
		{"flash_fwd_splitkv", "sm_90", "", true},
		{"_Z17flash_fwd_splitkvv", "sm_103a", "", true},
		{"paged_attention_v2", "sm_103a", "", true},
		{"fmha_cutlassF", "sm_103a", "", true},
		{"mla_paged_fwd", "sm_103a", "", true},
		{"attention_decode", "sm_89", "", false},
		{"prefill_flash_fwd_splitkv", "sm_103a", "", false},
		{"fmha_cutlassF_varlen", "sm_103a", "", false},
		{"gemm_decode_attention", "sm_103a", "", false},
		{"paged_attention_v2", "sm_103a", "UTMALDG.2D", false},
	} {
		t.Run(tt.name+"/"+tt.arch+"/"+tt.extra, func(t *testing.T) {
			ops := []string{"LDGSTS.E.128", "LDGSTS.E.128"}
			if tt.extra != "" {
				ops = append(ops, tt.extra)
			}
			meta, _ := json.Marshal(map[string]string{"architecture": tt.arch})
			checkBlackwellRule(t, &obsprofcore.Capture{Metadata: meta, Files: map[string][]byte{"kernel.sass": buildSASS(tt.name, ops)}}, "cpasync-decode-no-tma", tt.want)
		})
	}
}

func TestShortContextSplitKV(t *testing.T) {
	for _, tt := range []struct {
		name, kernel, fields, args string
		labels                     map[string][]int64
		want                       bool
	}{
		{"args boundary", "paged_attention_v2", `"arguments":{"splits":{"type":"u32","offset":4},"kv_tiles":{"type":"u32","offset":8}}`, "ffffffff0800000004000000", nil, true},
		{"args seq boundary", "paged_attention_v2", `"arguments":{"splits":{"type":"u32","offset":0},"seq_len":{"type":"u32","offset":4}}`, "0800000000020000", nil, true},
		{"args seq above", "paged_attention_v2", `"arguments":{"splits":{"type":"u32","offset":0},"seq_len":{"type":"u32","offset":4}}`, "0800000001020000", nil, false},
		{"structured seq beats suffix", "flash_fwd_splitkv_splits8_kv_tiles4", `"seq_len":513`, "", nil, false},
		{"args below", "paged_attention_v2", `"arguments":{"splits":{"type":"u32","offset":4},"kv_tiles":{"type":"u32","offset":8}}`, "ffffffff0700000004000000", nil, false},
		{"args long", "paged_attention_v2", `"arguments":{"splits":{"type":"u32","offset":4},"kv_tiles":{"type":"u32","offset":8}}`, "ffffffff0800000005000000", nil, false},
		{"metadata seq boundary", "paged_attention_v2", `"splits":8,"seq_len":256,"kv_tile_tokens":64`, "", nil, true},
		{"metadata seq above", "paged_attention_v2", `"splits":8,"seq_len":257,"kv_tile_tokens":64`, "", nil, false},
		{"truncated beats suffix", "flash_fwd_splitkv_splits8_kv_tiles2", `"arguments":{"splits":{"type":"u32","offset":4}}`, "08000000", nil, false},
		{"unknown layout", "paged_attention_v2", "", "0800000004000000", nil, false},
		{"non scalar layout", "paged_attention_v2", `"kv_tiles":2,"arguments":{"splits":{"type":"pointer","offset":0}}`, "08000000", nil, false},
		{"negative signed", "paged_attention_v2", `"kv_tiles":2,"arguments":{"splits":{"type":"s32","offset":0}}`, "ffffffff", nil, false},
		{"symbol fallback", "flash_fwd_splitkv_splits8_kv_tiles4", "", "", nil, true},
		{"label overrides symbol", "flash_fwd_splitkv_splits8_kv_tiles4", "", "", map[string][]int64{"splits": {7}}, false},
		{"numeric labels", "paged_attention_v2_splitkv", "", "", map[string][]int64{"splits": {8}, "kv_tiles": {4}}, true},
		{"prefill", "prefill_flash_fwd_splitkv_splits8_kv_tiles4", "", "", nil, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := &profile.Sample{Label: map[string][]string{"kernel": {tt.kernel}}, NumLabel: tt.labels}
			if tt.args != "" {
				s.Label["args_hex"] = []string{tt.args}
			}
			meta := []byte(`{"kernels":{"` + tt.kernel + `":{` + tt.fields + `}}}`)
			checkBlackwellRule(t, &obsprofcore.Capture{Metadata: meta, Profile: &profile.Profile{Sample: []*profile.Sample{s}}}, "short-context-splitkv", tt.want)
		})
	}
}

func TestBlackwellAccuracyAndMulticast(t *testing.T) {
	for _, tt := range []struct {
		name, arch, extra, rule string
		ops                     []string
		want                    bool
	}{
		{"rmsnorm", "sm_100a", `"exact_parity":true`, "fast-math-approx-drift", []string{"MUFU.RSQ"}, true},
		{"paged_attention_v2", "sm_103a", `"accuracy_sensitive":true`, "fast-math-approx-drift", []string{"MUFU.RCP"}, true},
		{"softmax", "sm_103a", `"accuracy_sensitive":true`, "fast-math-approx-drift", []string{"MUFU.EX2"}, true},
		{"gemm", "sm_103a", `"exact_parity":true`, "fast-math-approx-drift", []string{"MUFU.EX2"}, false},
		{"rmsnorm", "sm_103a", `"exact_parity":true`, "fast-math-approx-drift", []string{"FADD"}, false},
		{"rmsnorm", "sm_103a", "", "fast-math-approx-drift", []string{"MUFU.RSQ"}, false},
		{"gemm", "sm_103a", `"kernels":{"gemm":{"weight_reuse_ctas":3}}`, "blackwell-tma-no-multicast", []string{"UTCHMMA.1CTA", "UTMALDG.2D"}, true},
		{"gemm", "sm_100a", `"kernels":{"gemm":{"weight_reuse_ctas":3}}`, "blackwell-tma-no-multicast", []string{"UTCHMMA.1CTA", "UTMALDG.2D"}, true},
		{"gemm", "sm_103a", `"kernels":{"gemm":{"weight_reuse_ctas":2}}`, "blackwell-tma-no-multicast", []string{"UTCHMMA.1CTA", "UTMALDG.2D"}, false},
		{"gemm", "sm_103a", `"kernels":{"gemm":{"weight_reuse_ctas":1}}`, "blackwell-tma-no-multicast", []string{"UTCHMMA.1CTA", "UTMALDG.2D"}, false},
		{"gemm", "sm_103a", `"kernels":{"gemm":{"weight_reuse_ctas":3}}`, "blackwell-tma-no-multicast", []string{"UTCHMMA.2CTA", "UTMALDG.2D"}, false},
		{"gemm", "sm_103a", `"kernels":{"gemm":{"weight_reuse_ctas":3}}`, "blackwell-tma-no-multicast", []string{"UTCHMMA.1CTA", "UTMALDG.2D.MULTICAST"}, false},
		{"gemm", "sm_121a", `"kernels":{"gemm":{"weight_reuse_ctas":3}}`, "blackwell-tma-no-multicast", []string{"UTCHMMA.1CTA", "UTMALDG.2D"}, false},
	} {
		t.Run(tt.name+"/"+tt.arch+"/"+tt.extra+"/"+strings.Join(tt.ops, "+"), func(t *testing.T) {
			meta := `{"architecture":"` + tt.arch + `"`
			if tt.extra != "" {
				meta += "," + tt.extra
			}
			checkBlackwellRule(t, &obsprofcore.Capture{Metadata: []byte(meta + "}"), Files: map[string][]byte{"kernel.sass": buildSASS(tt.name, tt.ops)}}, tt.rule, tt.want)
		})
	}
}

func TestBlackwellPTXOnly(t *testing.T) {
	for _, tt := range []struct {
		name, op, rule string
		want           bool
	}{
		{"softmax", "div.approx.f32 %f0, %f1, %f2", "fast-math-approx-drift", true},
		{"softmax", "div.rn.f32 %f0, %f1, %f2", "fast-math-approx-drift", false},
		{"paged_attention_v2", "cp.async.cg.shared.global [%r0], [%rd0], 16; cp.async.cg.shared.global [%r1], [%rd1], 16", "cpasync-decode-no-tma", true},
	} {
		t.Run(tt.op, func(t *testing.T) {
			src := ".version 8.8\n.target sm_103a\n.address_size 64\n.visible .entry " + tt.name + "() { " + tt.op + "; ret; }"
			checkBlackwellRule(t, &obsprofcore.Capture{
				Metadata: []byte(`{"architecture":"sm_103a","exact_parity":true}`),
				Files:    map[string][]byte{"kernel.ptx": []byte(src)},
			}, tt.rule, tt.want)
		})
	}
}

func TestSplitKVCapturedActivity(t *testing.T) {
	const kernel = "flash_fwd_splitkv_splits7_kv_tiles5"
	meta := []byte(`{"kernels":{"` + kernel + `":{"arguments":{"splits":{"type":"u32","offset":0},"kv_tiles":{"type":"u32","offset":4}}}}}`)
	activities := []obsprofcore.ActivityRecord{{
		Subtype: "kernel", Name: kernel, Valid: true, Start: 10, End: 20,
		Args: &obsprofcore.KernelArgs{Path: "extra", Hex: "0800000004000000", FullSize: 8},
	}}
	cap := &obsprofcore.Capture{Metadata: meta, Profile: obsprofcore.BuildActivityProfile("fixture", 1, activities, nil)}
	checkBlackwellRule(t, cap, "short-context-splitkv", true)

	activities[0].Args = nil
	cap.Profile = obsprofcore.BuildActivityProfile("fixture", 1, activities, nil)
	checkBlackwellRule(t, cap, "short-context-splitkv", false)
}

func TestCampaignDecodePTXEvidence(t *testing.T) {
	const ptxHeader = ".version 8.8\n.target sm_103a\n.address_size 64\n.visible .entry paged_attention_v2() { "
	const copy = "cp.async.cg.shared.global [%r0], [%rd0], 16; "
	for _, tt := range []struct {
		name, body string
		want       bool
	}{
		{"two loads", copy + copy, true},
		{"one load and wait", copy + "cp.async.commit_group; cp.async.wait_group 0; ", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cap := &obsprofcore.Capture{
				Metadata: []byte(`{"architecture":"sm_103a"}`),
				Files:    map[string][]byte{"kernel.ptx": []byte(ptxHeader + tt.body + "ret; }")},
			}
			report, err := Analyze(cap)
			if err != nil {
				t.Fatal(err)
			}
			var got int
			for _, item := range report.Items {
				if item.Rule == "cpasync-decode-no-tma" {
					got++
					if item.EvidenceLevel != EvidenceSuspected || !item.NoRuntimeAttribution {
						t.Errorf("PTX fallback claimed runtime evidence: %+v", item)
					}
				}
			}
			if tt.want && got != 1 || !tt.want && got != 0 {
				t.Errorf("got %d decode findings, want present=%v", got, tt.want)
			}
		})
	}
}
