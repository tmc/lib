package cudatest_test

import (
	"fmt"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

func ExampleParseLitmus() {
	out := `# device GPU sm_90 pairs=1
mp/bar-fence/sc trials=100 fresh=100 stale=0
sb/sc trials=10 00=0 01=6 10=4 11=0
sb/none trials=10 00=3 01=4 10=3 11=0
`
	rep, err := cudatest.ParseLitmus(strings.NewReader(out))
	if err != nil {
		fmt.Println(err)
		return
	}
	rep.WriteTable(os.Stdout)
	// Output:
	// test             outcome  rule       count  trials  verdict
	// mp/bar-fence/sc  fresh    allowed    100    100     ok
	// mp/bar-fence/sc  stale    forbidden  0      100     ok
	// sb/sc            00       forbidden  0      10      ok
	// sb/sc            01       allowed    6      10      ok
	// sb/sc            10       allowed    4      10      ok
	// sb/sc            11       allowed    0      10      unobserved
	// sb/none          00       allowed    3      10      ok
	// sb/none          01       allowed    4      10      ok
	// sb/none          10       allowed    3      10      ok
	// sb/none          11       allowed    0      10      unobserved
}

func ExampleLitmusReport_Check() {
	out := "mp/no-bar/sc trials=8 fresh=5 stale=3\nmp/bar-fence/sc trials=8 fresh=7 stale=1\n"
	rep, _ := cudatest.ParseLitmus(strings.NewReader(out))
	err := rep.Check()
	fmt.Println(strings.Split(err.Error(), "\n")[0])
	// Output:
	// mp/bar-fence/sc: forbidden outcome stale observed 1 of 8
}
