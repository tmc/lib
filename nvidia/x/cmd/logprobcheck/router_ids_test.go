package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestRouterIDDir(t *testing.T) {
	for _, tc := range []struct {
		name string
		cand []int32
		code int
		want string
	}{
		{"match", []int32{0, 2, 1, 3}, 0, ""},
		{"both", []int32{2, 0, 1, 2}, 1, ""},
		{"missing", nil, 2, "incomplete router ID coverage"},
		{"incomplete row", []int32{1, 2, 3}, 2, "byte count"},
		{"short", []int32{0, 2}, 2, "inconsistent"},
		{"duplicate ID", []int32{0, 0, 1, 2}, 2, "duplicate expert"},
		{"negative ID", []int32{0, -1, 1, 2}, 2, "invalid"},
		{"out of range", []int32{4, 0, 1, 2}, 2, "invalid"},
		{"duplicate file", []int32{0, 2, 1, 3}, 2, "duplicate router ID"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ref, cand := t.TempDir(), t.TempDir()
			write := func(dir, name string, ids []int32) {
				t.Helper()
				b, err := binary.Append(nil, binary.LittleEndian, ids)
				if err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(dir, name), b, 0600); err != nil {
					t.Fatal(err)
				}
			}
			write(ref, "c_ffn_moe_topk-0_pos31.i32", []int32{0, 2, 1, 3})
			write(cand, "go-L00-router_ids-pos30.i32", []int32{2, 3})
			if tc.cand != nil {
				write(cand, "go-L00-router_ids-pos31.i32", tc.cand)
			}
			if tc.name == "duplicate file" {
				write(cand, "go-L0-router_ids-pos31.i32", tc.cand)
			}
			var out bytes.Buffer
			code, err := runCLI([]string{"router", "-id-dir", "-position", "31", "-experts", "4", "-topk", "2", "-layers", "1", ref, cand}, &out)
			if code != tc.code || (tc.want == "" && err != nil) || (tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want))) {
				t.Fatalf("exit %d err %v output %s", code, err, out.Bytes())
			}
			if err != nil {
				return
			}
			var r routerIDReport
			if err := json.Unmarshal(out.Bytes(), &r); err != nil {
				t.Fatal(err)
			}
			if r.Scope != "ids_only" || r.Passed != (code == 0) || r.RowsPerLayer != 2 {
				t.Fatalf("report: %+v", r)
			}
			if code == 1 && (r.OrderOnly != 1 || r.SetMismatch != 1 ||
				r.FirstOrderOnly == nil || r.FirstOrderOnly.Position != 31 || !slices.Equal(r.FirstOrderOnly.CandIDs, []int{2, 0}) ||
				r.FirstSetMismatch == nil || r.FirstSetMismatch.Position != 32) {
				t.Fatalf("order and membership: %s", out.Bytes())
			}
		})
	}
}

func TestRouterIDFlags(t *testing.T) {
	for _, args := range [][]string{nil, {"-position", "0", "-weight-atol", "0.1"}, {"-position", "0", "-receipt-out", filepath.Join(t.TempDir(), "r.json")}} {
		var out bytes.Buffer
		cmd := append([]string{"router", "-id-dir"}, args...)
		code, err := runCLI(append(cmd, t.TempDir(), t.TempDir()), &out)
		if code != 2 || err == nil || !strings.Contains(err.Error(), "-id-dir") {
			t.Errorf("%v: exit %d err %v", args, code, err)
		}
	}
}
