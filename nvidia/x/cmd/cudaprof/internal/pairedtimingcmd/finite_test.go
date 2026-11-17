package pairedtimingcmd

import (
	"bytes"
	"strings"
	"testing"
)

func TestFiniteInputsCannotPrintNonfiniteScore(t *testing.T) {
	in := `{"series":[{"name":"finite","load":"x","weight":1e200,"blocks":[[1e200,1e200,1e200,1e200]]}]}`
	for _, args := range [][]string{{"-bootstrap=0"}, {"-bootstrap=0", "-json"}} {
		var out, errout bytes.Buffer
		err := run(args, strings.NewReader(in), &out, &errout)
		if err == nil || out.Len() != 0 {
			t.Fatalf("got %q,%v", out.String(), err)
		}
	}
}
