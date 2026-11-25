package hftokenizer

import (
	"slices"
	"testing"
)

func TestSplitTrinityText(t *testing.T) {
	// Spans from the checkpoint pre-tokenizer via tokenizers 0.22.1.
	for _, tt := range []struct {
		text string
		want []string
	}{
		{"A12345猫ไทย한글B", []string{"A", "12", "345", "猫", "ไทย", "한글", "B"}},
		{"hello  !wow 💡 x", []string{"hello", " ", " !", "wow", " 💡", " x"}},
		{"isn't !yes", []string{"isn", "'t", " !", "yes"}},
		{"a   b\r\n c", []string{"a", "  ", " b", "\r\n", " c"}},
		{"é १२３٤", []string{"é", " ", "१", "२３٤"}},
		{"aⅫ1234¼23b", []string{"a", "Ⅻ", "1", "234", "¼", "23", "b"}},
		{"AⅫ²½B", []string{"A", "Ⅻ²½", "B"}},
	} {
		if got := splitTrinityText(tt.text); !slices.Equal(got, tt.want) {
			t.Errorf("splitTrinityText(%q) = %q, want %q", tt.text, got, tt.want)
		}
	}
}
