package hostemu

// An MBarrierForm links a PTX mbarrier instruction to the cudahostemu.h
// function that emulates it and to the SASS instruction ptxas emits for it.
type MBarrierForm struct {
	PTX  string // the instruction; count is a register, remote an address from mapa
	Func string // the emulating function in cudahostemu.h
	SASS string // the SYNCS instruction emitted, or "" if none is
	Note string // other instructions emitted, or why there is no SASS
}

// MBarrierForms lists mbarrier forms as ptxas 13.4 (V13.4.59) compiles
// them for sm_121a (GB10). Each row was observed by compiling a one-kernel
// probe with that form and disassembling the cubin with cuobjdump -sass.
// Forms not listed were not tried.
var MBarrierForms = []MBarrierForm{
	{"mbarrier.init.shared::cta.b64 [bar], 32", "eg_emu_mbar_init", "SYNCS.EXCH.64", "after FENCE.VIEW.ASYNC.S"},
	{"mbarrier.inval.shared::cta.b64 [bar]", "eg_emu_mbar_inval", "SYNCS.CCTL.IV", ""},
	{"mbarrier.arrive.shared::cta.b64 st, [bar]", "eg_emu_mbar_arrive", "SYNCS.ARRIVE.TRANS64.A1T0", ""},
	{"mbarrier.arrive.relaxed.cta.shared::cta.b64 st, [bar]", "eg_emu_mbar_arrive", "SYNCS.ARRIVE.TRANS64.A1T0", "same as .release"},
	{"mbarrier.arrive.shared::cta.b64 st, [bar], count", "eg_emu_mbar_arrive", "SYNCS.ARRIVE.TRANS64.ART0", ""},
	{"mbarrier.arrive.expect_tx.shared::cta.b64 st, [bar], 128", "eg_emu_mbar_arrive_expect_tx", "SYNCS.ARRIVE.TRANS64", ""},
	{"mbarrier.arrive.noComplete.shared::cta.b64 st, [bar], count", "eg_emu_mbar_arrive_no_complete", "SYNCS.ARRIVE.TRANS64.TMASK.ART0", ""},
	{"mbarrier.arrive_drop.shared::cta.b64 st, [bar]", "eg_emu_mbar_arrive_drop", "SYNCS.ARRIVE.TRANS64.OPTOUT.A1T0", ""},
	{"mbarrier.arrive_drop.shared::cta.b64 st, [bar], count", "eg_emu_mbar_arrive_drop", "SYNCS.ARRIVE.TRANS64.OPTOUT.ART0", ""},
	{"mbarrier.arrive.release.cluster.shared::cluster.b64 _, [remote]", "eg_emu_mbar_arrive_cluster", "SYNCS.ARRIVE.TRANS64.RED.A1T0", "after MEMBAR.ALL.CTA and MEMBAR.ALL.GPU"},
	{"mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [remote], 128", "eg_emu_mbar_arrive_expect_tx_cluster", "SYNCS.ARRIVE.TRANS64.RED", "after MEMBAR.ALL.CTA and MEMBAR.ALL.GPU"},
	{"mbarrier.arrive_drop.release.cluster.shared::cluster.b64 _, [remote]", "eg_emu_mbar_arrive_drop_cluster", "SYNCS.ARRIVE.TRANS64.RED.OPTOUT.A1T0", "after MEMBAR.ALL.CTA and MEMBAR.ALL.GPU"},
	{"mbarrier.arrive.release.cta.shared::cluster.multicast::cluster::32b.b64 _, [bar], 1, 3", "eg_emu_mbar_arrive_multicast", "", "ptxas rejects the form for sm_121a"},
	{"mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [bar], 128", "eg_emu_mbar_expect_tx", "SYNCS.ARRIVE.TRANS64.RED.A0TR", ""},
	{"mbarrier.expect_tx.relaxed.cluster.shared::cluster.b64 [remote], 128", "eg_emu_mbar_expect_tx", "SYNCS.ARRIVE.TRANS64.RED.A0TR", ""},
	{"mbarrier.complete_tx.relaxed.cta.shared::cta.b64 [bar], 128", "eg_emu_mbar_complete_tx", "SYNCS.ARRIVE.TRANS64.RED.A0TX", ""},
	{"mbarrier.test_wait.parity.shared::cta.b64 p, [bar], 0", "eg_emu_mbar_test_wait", "SYNCS.PHASECHK.TRANS64", ""},
	{"mbarrier.test_wait.shared::cta.b64 p, [bar], st", "eg_emu_mbar_test_wait_state", "SYNCS.PHASECHK.TRANS64", ""},
	{"mbarrier.try_wait.parity.shared::cta.b64 p, [bar], 0", "eg_emu_mbar_try_wait", "SYNCS.PHASECHK.TRANS64.TRYWAIT", ""},
	{"mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 p, [bar], 0", "eg_emu_mbar_try_wait", "SYNCS.PHASECHK.TRANS64.TRYWAIT", "same as .acquire.cta"},
	{"mbarrier.try_wait.parity.shared::cta.b64 p, [bar], 0, 1000", "eg_emu_mbar_try_wait", "SYNCS.PHASECHK.TRANS64.TRYWAIT", "then, if not complete, NANOSLEEP.SYNCS 0x3e8 and SYNCS.PHASECHK.TRANS64"},
	{"mbarrier.try_wait.shared::cta.b64 p, [bar], st", "eg_emu_mbar_try_wait_state", "SYNCS.PHASECHK.TRANS64.TRYWAIT", ""},
	{"mbarrier.pending_count.b64 count, st", "eg_emu_mbar_pending_count", "", "integer arithmetic on the state register"},
}
