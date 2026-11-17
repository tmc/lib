package telemetry_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"strings"
)

func inputs() telemetry.XIDLogOptions {
	return telemetry.XIDLogOptions{Source: telemetry.XIDLogSource{BootID: "supplied-boot", InputID: "constructed example"}, Product: "L4", Driver: "580"}
}
func Example_xidlog() {
	r, _ := telemetry.NewReader(strings.NewReader("NVRM: Xid (PCI:0000:65:00): 31, constructed\n"), telemetry.Text, inputs())
	v, _ := r.Next()
	fmt.Println(v.Kind, v.PCI, v.Code, v.Applicability == telemetry.UncoveredProduct)
	// Output: xid 0000:65:00 31 true
}
func ExampleNewReader() {
	r, _ := telemetry.NewReader(strings.NewReader("unrelated\n"), telemetry.Text, inputs())
	v, _ := r.Next()
	fmt.Println(v.Kind)
	// Output: other
}
func ExampleXIDLogReader_Next() {
	r, _ := telemetry.NewReader(strings.NewReader("truncated"), telemetry.Text, inputs())
	v, _ := r.Next()
	fmt.Println(v.Kind, v.Partial)
	// Output: malformed true
}
func ExampleParseText() {
	v, _ := telemetry.ParseText("NVRM: Xid (PCI:0000:65:00): 9999, future", inputs())
	fmt.Println(v.Kind, v.Applicability == telemetry.UnknownID)
	// Output: xid true
}
func ExampleParseKmsg() {
	v, _ := telemetry.ParseKmsg("6,10,123,-;unrelated\n", inputs())
	fmt.Println(v.Header.Sequence, v.Header.MonotonicMicroseconds)
	// Output: 10 123
}
func ExampleKind_String() {
	fmt.Println(telemetry.Gap.String())
	// Output: gap
}
func ExampleXIDLogSource() {
	s := telemetry.XIDLogSource{BootID: "previous", InputID: "caller supplied text", PreviousBoot: true}
	fmt.Println(s.PreviousBoot)
	// Output: true
}
func ExampleXIDLogOptions() {
	fmt.Println(inputs().Product)
	// Output: L4
}
func ExampleRecord() {
	var r telemetry.Record
	fmt.Println(r.Recovery == nil)
	// Output: true
}
func ExampleKmsg() {
	h := telemetry.Kmsg{Sequence: 10}
	fmt.Println(h.Sequence)
	// Output: 10
}
func ExampleXIDLogFormat() {
	fmt.Println(telemetry.Text != telemetry.KernelRecords)
	// Output: true
}
