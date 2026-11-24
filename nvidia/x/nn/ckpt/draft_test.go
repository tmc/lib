package ckpt

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"
	"testing"
	"time"
)

func TestDraftGate(t *testing.T) {
	t.Run("opens on release or after grace deadline", func(t *testing.T) {
		now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
		clock := func() time.Time { return now }
		g := NewDraftGate(10*time.Second, clock)
		if g.Open() {
			t.Fatal("unarmed gate should be closed")
		}
		g.Arm()
		if g.Open() {
			t.Fatal("newly armed gate should be closed")
		}
		now = now.Add(9 * time.Second)
		if g.Open() {
			t.Fatal("gate opened before grace elapsed")
		}
		now = now.Add(time.Second)
		if !g.Open() {
			t.Fatal("gate did not open at grace deadline")
		}
	})

	t.Run("release opens before arm or deadline", func(t *testing.T) {
		now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
		g := NewDraftGate(600*time.Second, func() time.Time { return now })
		g.Arm()
		g.Release()
		if !g.Open() {
			t.Fatal("released gate should be open")
		}
	})

	t.Run("non-positive grace disables expiry", func(t *testing.T) {
		now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
		g := NewDraftGate(0, func() time.Time { return now })
		g.Arm()
		now = now.Add(24 * time.Hour)
		if g.Open() {
			t.Fatal("gate with grace<=0 must stay closed until Release")
		}
		g.Release()
		if !g.Open() {
			t.Fatal("gate should open after Release")
		}
	})
}

func TestDraftNamespace(t *testing.T) {
	ns, err := DraftNamespace("abc123", "EagleDraft", "1.0.0", "hf://org/model?a=1&b=2")
	if err != nil {
		t.Fatalf("DraftNamespace failed: %v", err)
	}
	if !IsDraftTensor(ns + "model.layers.0.weight") {
		t.Fatalf("IsDraftTensor(%q) = false", ns)
	}
	if IsDraftTensor("model.layers.0.weight") {
		t.Fatal("IsDraftTensor returned true for main tensor")
	}

	// Independent oracle: exact canonical JSON without HTML escaping.
	canonical := `{"draft_class":"EagleDraft","identity_hash":"abc123","uri":"hf://org/model?a=1&b=2","version":"1.0.0"}`
	sum := sha256.Sum256([]byte(canonical))
	want := "mx_draft::" + hex.EncodeToString(sum[:16]) + "::"
	if ns != want {
		t.Fatalf("DraftNamespace = %q, want %q", ns, want)
	}

	// Every input field must affect the namespace.
	variants := []struct {
		name       string
		a, b, c, d string
	}{
		{"identityHash", "abc124", "EagleDraft", "1.0.0", "hf://org/model?a=1&b=2"},
		{"draftClass", "abc123", "MTPDraft", "1.0.0", "hf://org/model?a=1&b=2"},
		{"version", "abc123", "EagleDraft", "1.0.1", "hf://org/model?a=1&b=2"},
		{"uri", "abc123", "EagleDraft", "1.0.0", "hf://org/other"},
	}
	for _, v := range variants {
		got, err := DraftNamespace(v.a, v.b, v.c, v.d)
		if err != nil {
			t.Fatalf("%s: unexpected error: %v", v.name, err)
		}
		if got == ns {
			t.Errorf("changing %s did not change namespace %q", v.name, got)
		}
		if !strings.HasPrefix(got, DraftPrefix) || !strings.HasSuffix(got, "::") {
			t.Errorf("unexpected namespace format: %q", got)
		}
	}

	if _, err := DraftNamespace("", "EagleDraft", "1.0", "uri"); err == nil {
		t.Error("expected error for empty identityHash")
	}
	if _, err := DraftNamespace("id", "", "1.0", "uri"); err == nil {
		t.Error("expected error for empty draftClass")
	}
}
