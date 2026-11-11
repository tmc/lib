package cudalower

// MMACfg20RawABI identifies original M1/cfg20 G1, not G2 or full forward.
const MMACfg20RawABI = "moe8-v16-cfg20-G1-M1-raw-topk-pairs-v1"

// MMACfg21RawABI identifies original M8/cfg21 G1, not G2 or full forward.
const MMACfg21RawABI = "moe8-v16-cfg21-G1-M8-raw-topk-pairs-v1"

// MMACfg22RawABI identifies original M16/cfg22 G1, not G2 or full forward.
const MMACfg22RawABI = "moe8-v16-cfg22-G1-M16-raw-topk-pairs-v1"

// MMACfg20HandSchedule returns original M1 G1 cfg20, including split-K2.
// Source support does not qualify numerical, occupancy or native behavior.
func MMACfg20HandSchedule() MMACfg6Schedule {
	return MMACfg6Schedule{MMACfg20RawABI, 1, 1, 2, 2, 6, 3}
}

// MMACfg21HandSchedule returns original M8 G1 cfg21, including split-K4.
// Source support does not qualify numerical, occupancy or native behavior.
func MMACfg21HandSchedule() MMACfg6Schedule {
	return MMACfg6Schedule{MMACfg21RawABI, 1, 1, 1, 4, 4, 2}
}

// MMACfg22HandSchedule returns original M16 G1 cfg22, including three producers.
// Source support does not qualify numerical, occupancy or native behavior.
func MMACfg22HandSchedule() MMACfg6Schedule {
	return MMACfg6Schedule{MMACfg22RawABI, 1, 1, 4, 1, 3, 3}
}

// smallG1Case recognizes only the three exact original selected G1 schedules.
// A zero M refuses unknown configurations, ABIs and GEMM roles.
func smallG1Case(s MMACfg6Schedule) (cfg, m, g2 int) {
	switch s {
	case MMACfg20HandSchedule():
		return 20, 1, 20
	case MMACfg21HandSchedule():
		return 21, 8, 21
	case MMACfg22HandSchedule():
		return 22, 16, 3
	}
	return 0, 0, 0
}
