package telemetry

var throttleReasonNames = [...]string{
	"gpu_idle", "app_clocks", "sw_power_cap", "hw_slowdown", "sync_boost",
	"sw_thermal", "hw_thermal", "hw_power_brake", "display_clock",
}

type throttleDevice interface {
	CurrentClocksEventReasons() (uint64, error)
	CurrentClocksThrottleReasons(*uint64) error
}

func throttleQuery(d throttleDevice) func() (uint64, error) {
	legacy := false
	return func() (uint64, error) {
		if !legacy {
			mask, err := d.CurrentClocksEventReasons()
			if !nvmlUnsupported(err) {
				return mask, err
			}
			legacy = true
		}
		var mask uint64
		err := d.CurrentClocksThrottleReasons(&mask)
		return mask, err
	}
}

func throttleReadings(dst []Reading, mask uint64, err error) []Reading {
	dst = append(dst, counterReading("clocks_event_reasons", UnitBitmask, mask, err))
	for bit, name := range throttleReasonNames {
		dst = append(dst, counterReading("throttle_"+name, "bool", (mask>>bit)&1, err))
	}
	return dst
}
