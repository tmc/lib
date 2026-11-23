package limiter

// Period is Options.period, for the device tests.
func Period(o Options, ns float64, sms int) uint32 { return o.period(ns, sms) }
