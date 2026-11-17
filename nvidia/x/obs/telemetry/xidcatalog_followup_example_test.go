package telemetry_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleLookupRaw() {
	entry, known := telemetry.LookupRaw(154)
	fmt.Println(entry.Name, known)
	// Output: GPU_RECOVERY_ACTION_CHANGED true
}

func ExampleLookupProduct() {
	entry, coverage := telemetry.LookupProduct(154, "L4")
	fmt.Println(entry.Code, coverage == telemetry.UncoveredProduct)
	// Output: 154 true
}

func ExampleDecodeRules() {
	rules := telemetry.DecodeRules(144)
	fmt.Println(len(rules), rules[0].Row, rules[0].Cells[5])
	// Output: 6 2 IGNORE
}

func ExampleDecodeSources() {
	cells := telemetry.DecodeSources()
	fmt.Println(cells[0].Sheet, cells[0].Coordinate, cells[0].Value)
	// Output: Xid 144-150 Decode A1 Xid
}

func ExampleDecodeXID() {
	result := telemetry.DecodeXID(145, telemetry.B100, "575.0", 0x86, 1)
	fmt.Println(result.Outcome == telemetry.OneDecodeMatch, result.Matches[0].Rule.Row, result.Matches[0].Bucket)
	// Output: true 23 RESET_GPU
}

func ExampleRecognizeRecoveryText() {
	state, known := telemetry.RecognizeRecoveryText("Future action")
	fmt.Println(state == telemetry.UnknownRecoveryText, known)
	// Output: true false
}

func ExampleParseRecoveryTransition() {
	event, err := telemetry.ParseRecoveryTransition("NVRM: Xid (PCI:0008:01:00): 154, GPU recovery action changed from 0x0 (None) to 0x1 (GPU Reset Required)")
	fmt.Println(event.PCI, event.From.Hex, event.To.Text, err)
	// Output: 0008:01:00 0x0 GPU Reset Required <nil>
}

func ExampleApplicability() {
	_, state := telemetry.LookupProduct(1, telemetry.H100)
	fmt.Println(state == telemetry.NotApplicable)
	// Output: true
}

func ExampleDecodeRule() {
	rule := telemetry.DecodeRules(144)[0]
	fmt.Println(rule.Code, rule.Row)
	// Output: 144 2
}

func ExampleSourceCell() {
	cell := telemetry.DecodeSources()[0]
	fmt.Println(cell.Coordinate, cell.Value)
	// Output: A1 Xid
}

func ExampleDecodeOutcome() {
	result := telemetry.DecodeXID(144, telemetry.B100, "unknown", 1, 1)
	fmt.Println(result.Outcome == telemetry.UnknownDriver)
	// Output: true
}

func ExampleDecodeVariant() {
	result := telemetry.DecodeXID(145, telemetry.B100, "575.0", 0x86, 1)
	fmt.Println(result.Matches[0].Variant == telemetry.SecondaryDecode)
	// Output: true
}

func ExampleDecodeMatch() {
	result := telemetry.DecodeXID(144, telemetry.B100, "575.0", 1, 1)
	match := result.Matches[0]
	fmt.Println(match.StatusConstrained, match.Bucket)
	// Output: true IGNORE
}

func ExampleDecodeResult() {
	result := telemetry.DecodeXID(144, telemetry.B100, "575.0", 1, 1)
	fmt.Println(result.Driver, result.DriverMajor)
	// Output: 575.0 575
}

func ExampleRecoveryText() {
	state, known := telemetry.RecognizeRecoveryText("None")
	fmt.Println(known, state == telemetry.RecoveryNone)
	// Output: true true
}

func ExampleRecoveryToken() {
	transition, _ := telemetry.ParseRecoveryTransition("Xid 154 GPU recovery action changed from 0x0 (None) to 0xcd (Future action)")
	token := transition.To
	fmt.Println(token.Hex, token.Value, token.Recognized)
	// Output: 0xcd 205 false
}

func ExampleRecoveryTransition() {
	transition, _ := telemetry.ParseRecoveryTransition("Xid 154 GPU recovery action changed from 0x0 (None) to 0x2 (Node Reboot Required)")
	fmt.Println(transition.XID, transition.PCI == "", transition.To.Text)
	// Output: 154 true Node Reboot Required
}

func ExampleMaxRecoveryMessageBytes() {
	fmt.Println(telemetry.MaxRecoveryMessageBytes)
	// Output: 4096
}
