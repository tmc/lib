package nscq

import (
	"os"
	"testing"
)

// TestLiveSwitches reads the mounted NVSwitches through the library. It is
// the native check the package doc's runbook names, and it skips unless
// libnvidia-nscq loads; NSCQ_REQUIRE_LIBRARY and NSCQ_REQUIRE_SWITCH turn
// the two skips into failures.
func TestLiveSwitches(t *testing.T) {
	requireLibrary(t)
	s, err := NewSession(SessionFlagMountDevices)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	defer s.Close()

	ids, err := Observe(s, FieldUUID)
	if err != nil {
		t.Fatalf("Observe(FieldUUID): %v", err)
	}
	if len(ids) == 0 {
		if os.Getenv("NSCQ_REQUIRE_SWITCH") != "" {
			t.Fatal("NSCQ_REQUIRE_SWITCH is set but no NVSwitch is mounted")
		}
		t.Skip("no NVSwitch is mounted on this host")
	}
	switches := map[UUID]bool{}
	for _, id := range ids {
		if id.Result.IsError() {
			t.Errorf("%v: uuid: %v", id.Device, id.Result)
			continue
		}
		if id.Device == (UUID{}) {
			t.Error("a sample names the zero UUID as its switch")
		}
		switches[id.Device] = true
		label, err := id.Device.Label()
		if err != nil {
			t.Errorf("%v: Label: %v", id.Device, err)
		}
		t.Logf("switch %v label %q uuid value %v", id.Device, label, id.Value)
	}

	// A sample's Device is copied out of the pointer the library passes to
	// the callback, so a trampoline or layout that reads the wrong bytes
	// shows up as a device the uuid path did not report.
	temps, err := Observe(s, FieldTemperatureCurrent)
	if err != nil {
		t.Fatalf("Observe(FieldTemperatureCurrent): %v", err)
	}
	for _, v := range temps {
		if !switches[v.Device] {
			t.Errorf("temperature sample for unknown switch %v", v.Device)
		}
		t.Logf("switch %v temperature %d (%v)", v.Device, v.Value, v.Result)
	}
	links, err := Observe(s, FieldPortLinkStatus)
	if err != nil {
		t.Fatalf("Observe(FieldPortLinkStatus): %v", err)
	}
	active := 0
	for _, v := range links {
		if !switches[v.Device] {
			t.Errorf("link sample for unknown switch %v port %d", v.Device, v.Port)
		}
		if v.Value < NVLinkStateUnknown || v.Value > NVLinkStateSleep {
			t.Errorf("%v port %d: link state %v is not an nscq_nvlink_state_t", v.Device, v.Port, v.Value)
		}
		if v.Value == NVLinkStateActive {
			active++
		}
	}
	t.Logf("%d switches, %d ports, %d active", len(switches), len(links), active)
}
