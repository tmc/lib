package mega_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func ExampleGenerateFixture() {
	s, src, _ := mega.GenerateFixture()
	fmt.Println(s.Target.Name, len(s.Steps), len(src) > 0) /* Output: sm_90a 2 true */
}
func ExampleTargetFor() {
	t, _ := mega.TargetFor("sm_100a")
	fmt.Println(t.Name, len(t.LegalCounts)) /* Output: sm_100a 30 */
}
func ExampleRegisterSchedule_Validate() {
	s, _, _ := mega.GenerateFixture()
	fmt.Println(s.Validate()) /* Output: <nil> */
}
func ExampleRegisterReference() {
	fmt.Println(mega.RegisterReference([]uint32{4, 5})) /* Output: [5 6] */
}
func ExampleFixedBudgetSource() { fmt.Println(len(mega.FixedBudgetSource()) > 0) /* Output: true */ }
