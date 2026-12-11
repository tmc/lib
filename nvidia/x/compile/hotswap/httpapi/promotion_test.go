package httpapi

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestPromotionSnapshot(t *testing.T) {
	allow, deny := true, false
	row := promotionRow{
		Schema: "cudaprof-hillclimb-step/v1", Cohort: "sm_121a", Kernel: "kernel",
		BaseSHA256: receipt.DigestBytes([]byte("base")), CandidateSHA256: receipt.DigestBytes([]byte("candidate")),
		Stage: 2, Promoted: &allow, EvidenceSHA256: receipt.DigestBytes([]byte("evidence")),
		ReceiptSHA256: receipt.DigestBytes([]byte("receipt")),
	}
	encode := func(r promotionRow) string {
		t.Helper()
		data, err := json.Marshal(r)
		if err != nil {
			t.Fatal(err)
		}
		return string(data) + "\n"
	}
	valid := encode(row)
	pin := receipt.DigestBytes([]byte(valid))
	mutate := func(edit func(*promotionRow)) string {
		next := row
		edit(&next)
		return encode(next)
	}
	stage1 := mutate(func(r *promotionRow) {
		r.Stage, r.Promoted, r.DeadEnd = 1, &deny, "candidate_static_rejected"
		r.BaseSHA256, r.CandidateSHA256, r.ReceiptSHA256, r.EvidenceSHA256 = "", "", "", ""
	})
	refused := mutate(func(r *promotionRow) { r.Promoted, r.DeadEnd = &deny, "wall_time_not_improved" })
	for _, tt := range []struct {
		name, body, cohort, pin, want string
		admits                        bool
	}{
		{name: "approved", body: valid, admits: true},
		{name: "unrelated Stage 1 refusal", body: valid + stage1, admits: true},
		{name: "refusal only", body: refused},
		{name: "revoked", body: valid + refused},
		{name: "repromoted", body: valid + refused + valid, admits: true},
		{name: "missing pin", body: valid, pin: "missing", want: "trusted SHA-256"},
		{name: "modified", body: valid + refused, pin: pin, want: "does not match trusted pin"},
		{name: "other cohort", body: valid, cohort: "sm_103a", want: "cohort"},
		{name: "generalized cohort sm_90a", body: mutate(func(r *promotionRow) { r.Cohort = "sm_90a" }), cohort: "sm_90a", admits: true},
		{name: "generalized cohort sm_120f", body: mutate(func(r *promotionRow) { r.Cohort = "sm_120f" }), cohort: "sm_120f", admits: true},
		{name: "invalid cohort", body: valid, cohort: "compute_121a", want: "unsupported cohort"},
		{name: "truncated row", body: strings.TrimSuffix(valid, "\n"), want: "complete"},
		{name: "alias member", body: strings.Replace(valid, "receipt_sha256", "Receipt_sha256", 1), want: "unexpected member"},
		{name: "duplicate decision", body: strings.Replace(valid, `"promoted":true`, `"promoted":true,"Promoted":false`, 1), want: "duplicate"},
		{name: "aliased receipt", body: valid + mutate(func(r *promotionRow) { r.Kernel = "other" }), want: "aliases"},
		{name: "no evidence", body: mutate(func(r *promotionRow) { r.EvidenceSHA256 = "" }), want: "requires Stage 2 evidence"},
		{name: "no baseline", body: mutate(func(r *promotionRow) { r.BaseSHA256 = "" }), want: "distinct artifact identities"},
		{name: "no receipt", body: mutate(func(r *promotionRow) { r.ReceiptSHA256 = "" }), want: "promotion requires a receipt"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if tt.pin == "" {
				tt.pin = receipt.DigestBytes([]byte(tt.body))
			} else if tt.pin == "missing" {
				tt.pin = ""
			}
			if tt.cohort == "" {
				tt.cohort = row.Cohort
			}
			authorize, err := NewPromotionAuthorizer(strings.NewReader(tt.body), tt.pin, tt.cohort)
			if tt.want != "" {
				if authorize != nil || err == nil || !strings.Contains(err.Error(), tt.want) {
					t.Fatalf("snapshot error = %v, want %q", err, tt.want)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if err := authorize(context.Background(), row.ReceiptSHA256); (err == nil) != tt.admits {
				t.Fatalf("authorization error = %v, want admits=%v", err, tt.admits)
			}
			if err := authorize(context.Background(), receipt.DigestBytes([]byte("unknown"))); err == nil {
				t.Fatal("snapshot authorized an unknown receipt")
			}
		})
	}
}

// The pin is supplied by a trusted deployment configuration.
func ExampleNewPromotionAuthorizer() {
	const snapshot = `{"schema":"cudaprof-hillclimb-step/v1","cohort":"sm_121a","kernel":"kernel","stage":1,"promoted":false,"dead_end":"candidate_static_rejected"}` + "\n"
	const trustedPin = "sha256:76ba363f36902b5c09ef71dfc0aa041523979a797f94b1193cd81b736beed4d5"
	authorize, err := NewPromotionAuthorizer(strings.NewReader(snapshot), trustedPin, "sm_121a")
	fmt.Println(err)
	fmt.Println(authorize(context.Background(), receipt.DigestBytes([]byte("unapproved receipt"))))
	// Output:
	// <nil>
	// receipt is not promoted in the pinned snapshot
}
