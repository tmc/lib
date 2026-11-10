package cuda

import (
	"strings"
	"testing"
)

func TestNewGreenStreamNilContext(t *testing.T) {
	s, err := (&Device{}).NewGreenStream(0)
	if s != nil || err == nil || !strings.Contains(err.Error(), "nil green context") {
		t.Fatalf("NewGreenStream(0) = %v, %v; want nil green context error", s, err)
	}
}
