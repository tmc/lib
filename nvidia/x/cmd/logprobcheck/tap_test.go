package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/parity"
)

func TestTapDir(t *testing.T) {
	for _, tc := range []struct {
		name    string
		flags   string
		code    int
		wantErr string
	}{
		{"duplicate", "", 2, "duplicate tap"},
		{"bad native name", "", 2, "invalid tap name"},
		{"bad canonical name", "", 2, "invalid tap name"},
		{"orphan", "", 2, "forced tap without ordinary dump"},
		{"invalid tail", "-rope-tail 0:4", 2, "invalid rope tail"},
		{"wrong width", "-tap-cols 3", 2, "not divisible"},
		{"inapplicable", "-max-kl 0.1", 2, "is not supported"},
		{"not finite", "-rel-tol NaN", 2, "invalid tap"},
		{"infinite", "-max-abs +Inf", 2, "invalid tap"},
		{"zero", "-rel-tol 0.5 -max-abs 0", 2, "must be positive"},
		{"invalid atol", "-atol NaN", 2, "invalid tap"},
		{"invalid rtol", "-rtol +Inf", 2, "invalid tap"},
		{"forced shape", "", 2, "length mismatch"},
		{"absolute and element", "-max-abs 2 -atol 0.1", 1, ""},
		{"relative and element", "-rel-tol 0.5 -rtol 0.6", 0, ""},
		{"exact", "", 1, ""},
		{"absolute", "-max-abs 0.05", 1, ""},
		{"within absolute", "-max-abs 1", 0, ""},
		{"relative", "-rel-tol 0.5", 0, ""},
		{"combined", "-rel-tol 0.5 -max-abs 0.05", 1, ""},
		{"cosine", "-rel-tol 0.5 -cos-min 0.999", 1, ""},
		{"native", "-rel-tol 0.001", 1, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ref, cand := t.TempDir(), t.TempDir()
			for _, dir := range []string{ref, cand} {
				writeTap(t, dir, "P31.L0.ffn_norm.f32", 1, 2)
				writeTap(t, dir, "P30.L0.ffn_shexp.f32", 1, 2)
			}
			rn, cn := "P31.L0.ffn_shexp.f32", "P31.L0.ffn_shexp.f32"
			if tc.name == "native" {
				rn, cn = "c_ffn_shexp-0_pos31.bin", "go-L00-ffn_shexp-pos31.f32le"
			}
			writeTap(t, ref, rn, 1, 2)
			writeTap(t, cand, cn, 1, 3)
			switch tc.name {
			case "duplicate":
				writeTap(t, cand, "P031.L00.ffn_shexp.fp32", 1, 2)
			case "bad native name":
				writeTap(t, cand, "go-L00-out-posX.f32le", 1, 2)
			case "bad canonical name":
				writeTap(t, cand, "P0.Lx.out.f32", 1, 2)
			case "forced shape":
				writeTap(t, cand, "P31.L0.ffn_shexp.forced.f32", 1)
			case "orphan":
				writeTap(t, cand, "P0.L0.out.forced.f32", 1, 2)
			}
			args := append([]string{"tensor", "-tap-dir"}, strings.Fields(tc.flags)...)
			var buf bytes.Buffer
			code, err := runCLI(append(args, ref, cand), &buf)
			if code != tc.code || (tc.wantErr == "" && err != nil) || (tc.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tc.wantErr))) {
				t.Fatalf("exit %d, err %v, output %s", code, err, buf.Bytes())
			}
			if err != nil {
				return
			}
			var r parity.TapBisectReport
			if err := json.Unmarshal(buf.Bytes(), &r); err != nil {
				t.Fatal(err)
			}
			if r.ChainVerified || r.VerifiedEdgeCount != 0 || r.Passed != (code == 0) {
				t.Fatalf("wrong coverage or verdict: %+v", r)
			}
			if !r.Passed {
				if r.FirstBadPos != 31 || r.FirstBadLayer != 0 || r.FirstBadTap != "ffn_shexp" {
					t.Fatalf("bad location: %+v", r)
				}
				rec, err := parity.BuildTapReceipt(&r, parity.ReceiptMeta{})
				if err != nil {
					t.Fatal(err)
				}
				if rec.FirstDiffPos != 31 || !strings.Contains(rec.Detail, "first_bad_tap=ffn_shexp") {
					t.Fatal(rec)
				}
			}
		})
	}
}

func TestTapCoverage(t *testing.T) {
	ref, cand := t.TempDir(), t.TempDir()
	for _, dir := range []string{ref, cand} {
		for _, name := range []string{"P31.L0.out.f32", "P31.L1.in.f32"} {
			writeTap(t, dir, name, 1, 2)
		}
	}
	writeTap(t, cand, "P31.L1.attn_out.f32", 1, 4)
	r, err := parity.CompareTapDirs(ref, cand, parity.TapBisectOpts{CosineMin: 1})
	if err != nil {
		t.Fatal(err)
	}
	if r.Passed || r.ChainVerified || r.VerifiedEdgeCount != 1 || r.MatchedCount != 2 ||
		len(r.ExtraCandKeys) != 1 || r.ExtraCandKeys[0] != "P0031.L01.attn_out" || r.FirstBadPos != -1 {
		t.Fatalf("coverage and numerical failures conflated: %+v", r)
	}
	writeTap(t, ref, "P31.L1.attn_out.f32", 1, 4)
	for _, dir := range []string{ref, cand} {
		writeTap(t, dir, "P31.L3.in.f32", 1, 4)
	}
	r, err = parity.CompareTapDirs(ref, cand, parity.TapBisectOpts{CosineMin: 1})
	if err != nil || !r.Passed || r.ChainVerified || r.VerifiedEdgeCount != 1 {
		t.Fatalf("unobserved boundary at L3: %+v, %v", r, err)
	}
}

func TestTapChainCoverage(t *testing.T) {
	for _, test := range []struct {
		name     string
		taps     string
		edges    int
		complete bool
	}{
		{"connected", "P0.L0.out P0.L1.in P0.L1.out P0.L2.in", 2, true},
		{"missing input", "P0.L0.out P0.L1.out P0.L2.in", 1, false},
		{"missing output", "P0.L0.out P0.L1.in P0.L2.in", 1, false},
		{"gap", "P0.L0.out P0.L1.in P0.L3.out P0.L4.in", 2, false},
		{"missing prefix", "P0.L1.out P0.L2.in", 1, false},
		{"missing suffix", "P0.L0.out P0.L1.in P0.L2.ffn", 1, false},
		{"two positions", "P0.L0.out P0.L1.in P1.L0.out P1.L1.in", 2, true},
		{"one position missing", "P0.L0.out P0.L1.in P1.L0.out", 1, false},
		{"single layer", "P0.L0.in P0.L0.out", 0, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			ref, cand := t.TempDir(), t.TempDir()
			for _, tap := range strings.Fields(test.taps) {
				writeTap(t, ref, tap+".f32", 1, 2)
				writeTap(t, cand, tap+".f32", 1, 2)
			}
			r, err := parity.CompareTapDirs(ref, cand, parity.TapBisectOpts{CheckElemTol: true})
			if err != nil {
				t.Fatal(err)
			}
			if !r.Passed || r.ChainVerified != test.complete || r.VerifiedEdgeCount != test.edges {
				t.Fatalf("passed=%v chain_verified=%v edges=%d, want true, %v, %d",
					r.Passed, r.ChainVerified, r.VerifiedEdgeCount, test.complete, test.edges)
			}
		})
	}
}

func writeTap(t *testing.T, dir, name string, values ...float64) {
	t.Helper()
	b, err := parity.Encode(values, parity.DTypeF32, 1, len(values))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, name), b, 0600); err != nil {
		t.Fatal(err)
	}
}

func TestTapOrderAndRows(t *testing.T) {
	ref, cand := t.TempDir(), t.TempDir()
	for _, name := range []string{"ffn_shexp", "hc_attn_pre_mixes"} {
		writeTap(t, ref, "c_"+name+"-0_pos31.bin", 100, 0, 1, 0)
		writeTap(t, cand, "go-L00-"+name+"-pos31.f32le", 100, 0, -1, 0)
	}
	// The first row dominates the aggregate cosine. The second row fails.
	r, err := parity.CompareTapDirs(ref, cand, parity.TapBisectOpts{Cols: 2, CosineMin: 0.99})
	if err != nil {
		t.Fatal(err)
	}
	if r.Passed || r.FirstBadTap != "hc_attn_pre_mixes" || r.Entries[0].MinCosine != -1 {
		t.Fatalf("wrong first tap or row cosine: %+v", r)
	}
}

func TestTapZeroReference(t *testing.T) {
	ref, cand := t.TempDir(), t.TempDir()
	writeTap(t, ref, "P1.L2.out.f32", 0, 0)
	writeTap(t, cand, "P1.L2.out.f32", 0, 1)
	var out bytes.Buffer
	code, err := runCLI([]string{"tensor", "-tap-dir", "-rel-tol", "0.01", ref, cand}, &out)
	if code != 1 || err != nil || !json.Valid(out.Bytes()) ||
		!strings.Contains(out.String(), `"max_rel_rmse": null`) || !strings.Contains(out.String(), `"exceeds_tol": true`) {
		t.Fatalf("exit %d, err %v, output %s", code, err, out.String())
	}
}

func TestTapReceiptPositionZero(t *testing.T) {
	ref, cand := t.TempDir(), t.TempDir()
	writeTap(t, ref, "P0.L2.in.f32", 1, 2)
	writeTap(t, cand, "P0.L2.in.f32", 1, 3)
	path := filepath.Join(t.TempDir(), "receipt.json")
	var out bytes.Buffer
	code, err := runCLI([]string{"tensor", "-tap-dir", "-receipt-out", path, ref, cand}, &out)
	if code != 1 || err != nil {
		t.Fatalf("exit %d, err %v", code, err)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(b, &fields); err != nil {
		t.Fatal(err)
	}
	if string(fields["first_diff_pos"]) != "0" {
		t.Fatalf("zero position missing from receipt: %s", b)
	}
}

func TestTensorReportBeforeReceipt(t *testing.T) {
	dir := t.TempDir()
	writeTap(t, dir, "P0.L0.out.f32", 1, 2)
	file := filepath.Join(dir, "P0.L0.out.f32")
	for _, mode := range []struct {
		name  string
		opts  []string
		input string
	}{
		{"tap", []string{"-tap-dir"}, dir},
		{"tensor", []string{"-shape", "1,2"}, file},
	} {
		t.Run(mode.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "receipt.json")
			args := append([]string{"tensor", "-receipt-out", path}, mode.opts...)
			args = append(args, mode.input, mode.input)
			var buf bytes.Buffer
			code, err := runCLI(args, failingOutput{})
			if code != 1 || !errors.Is(err, io.ErrClosedPipe) {
				t.Fatalf("write failure: exit %d, err %v", code, err)
			}
			if _, err := os.Stat(path); !os.IsNotExist(err) {
				t.Fatalf("published receipt on write failure: %v", err)
			}
			code, err = runCLI(args, &buf)
			if code != 0 || err != nil {
				t.Fatalf("recovery: exit %d, err %v", code, err)
			}
			if _, err := os.Stat(path); err != nil {
				t.Fatal(err)
			}
		})
	}
}

type failingOutput struct{}

func (failingOutput) Write([]byte) (int, error) { return 0, io.ErrClosedPipe }

func TestTensorZeroReference(t *testing.T) {
	dir := t.TempDir()
	writeTap(t, dir, "ref", 1, 0, 0, 0)
	writeTap(t, dir, "cand", 1, 0, 0, 1)
	ref, cand := filepath.Join(dir, "ref"), filepath.Join(dir, "cand")
	var buf bytes.Buffer
	code, err := runCLI([]string{"tensor", "-shape", "2,2", "-rel-tol", "0.01", ref, cand}, &buf)
	if err != nil || code != 1 {
		t.Fatalf("zero row: exit %d, err %v", code, err)
	}
	var raw struct {
		Ref    string                     `json:"ref_sha256"`
		Cand   string                     `json:"cand_sha256"`
		All    map[string]json.RawMessage `json:"all_rows"`
		NonBOS map[string]json.RawMessage `json:"non_bos"`
	}
	if err := json.Unmarshal(buf.Bytes(), &raw); err != nil {
		t.Fatal(err)
	}
	if len(raw.Ref) != 64 || len(raw.Cand) != 64 || raw.Ref == raw.Cand || string(raw.All["max_rel_rmse"]) != "null" || string(raw.NonBOS["aggregate_rel_rmse"]) != "null" {
		t.Fatal(buf.String())
	}
}

func TestTensorGates(t *testing.T) {
	for _, tt := range []struct {
		name, flags string
		ref, cand   []float64
		first       int
	}{
		{"absolute and element", "-max-abs 2 -atol 0.01", []float64{1, 2}, []float64{1, 3}, 0},
		{"logits and element", "-logits -rtol 0.01", []float64{1, 2}, []float64{1, 3}, 0},
		{"relative aggregate passes", "-rel-tol 0.1", []float64{1, 1, 100, 100}, []float64{1, 2, 100, 100}, -1},
		{"row zero cosine", "-cos-min 0.95", []float64{1, 0, 2, 2}, []float64{-1, 0, 2, 2}, 0},
		{"later row cosine", "-cos-min 0.95", []float64{1, 0, 2, 2}, []float64{1, 0, -2, -2}, 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			writeTap(t, dir, "ref", tt.ref...)
			writeTap(t, dir, "cand", tt.cand...)
			args := []string{"tensor", "-shape", fmt.Sprintf("%d,2", len(tt.ref)/2)}
			args = append(args, strings.Fields(tt.flags)...)
			args = append(args, filepath.Join(dir, "ref"), filepath.Join(dir, "cand"))
			var buf bytes.Buffer
			code, err := runCLI(args, &buf)
			var rep parity.TensorReport
			if err != nil || json.Unmarshal(buf.Bytes(), &rep) != nil || (code == 0) != (tt.first < 0) || rep.Passed != (code == 0) || rep.FirstThresholdBreachRow != tt.first || rep.FirstDiffPos != tt.first {
				t.Fatalf("exit %d, err %v, report %s", code, err, buf.String())
			}
			rec, err := parity.BuildTensorReceipt(&rep, parity.ReceiptMeta{})
			if err != nil || rec.CosineSim == nil || *rec.CosineSim != rep.AllRows.MinCosine || rec.Passed != rep.Passed {
				t.Fatalf("receipt %+v, err %v", rec, err)
			}
		})
	}
}
