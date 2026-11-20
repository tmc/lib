// mbarsem.h: mbarrier operations with PTX memory-ordering qualifiers.
//
// The plain eg_emu_mbar_* functions stand for the PTX forms MBarrierForms
// lists: an arrive is .release.cta and a wait .acquire.cta, the PTX
// defaults, except that the shared::cluster arrive forms
// (eg_emu_mbar_arrive_cluster and the like) are .release.cluster, a scope
// PTX does not give by default. The _sem forms here name the qualifiers with sem,
// a combination of EG_EMU_RELAXED and EG_EMU_SCOPE_CLUSTER. Under Run they
// behave exactly as the plain forms, since plain host loads and stores see
// every write after any wait; CheckHazards models the qualifiers.
//
// Included by Run after cudahostemu.h.
#pragma once

#define EG_EMU_RELAXED 0x1u        // .relaxed instead of .release or .acquire
#define EG_EMU_SCOPE_CLUSTER 0x2u  // .cluster instead of .cta

inline uint64_t eg_emu_mbar_arrive_sem(uint64_t* bar, uint32_t count, unsigned sem) {
    (void)sem;
    return eg_emu_mbar_arrive(bar, count);
}

inline uint64_t eg_emu_mbar_arrive_expect_tx_sem(uint64_t* bar, uint32_t tx, unsigned sem) {
    (void)sem;
    return eg_emu_mbar_arrive_expect_tx(bar, tx);
}

inline void eg_emu_mbar_arrive_cluster_sem(uint64_t* bar, uint32_t count, unsigned sem) {
    (void)sem;
    eg_emu_mbar_arrive_cluster(bar, count);
}

inline void eg_emu_mbar_arrive_multicast_sem(uint64_t* bar, uint32_t count, uint32_t cta_mask, unsigned sem) {
    (void)sem;
    eg_emu_mbar_arrive_multicast(bar, count, cta_mask);
}

inline void eg_emu_mbar_wait_sem(uint64_t* bar, int phase_parity, unsigned sem) {
    (void)sem;
    eg_emu_mbar_wait(bar, phase_parity);
}

inline bool eg_emu_mbar_try_wait_sem(uint64_t* bar, int phase_parity, unsigned sem) {
    (void)sem;
    return eg_emu_mbar_try_wait(bar, phase_parity);
}

inline bool eg_emu_mbar_test_wait_sem(uint64_t* bar, int phase_parity, unsigned sem) {
    (void)sem;
    return eg_emu_mbar_test_wait(bar, phase_parity);
}

// eg_emu_fence_acq_rel is fence.acq_rel.cta, or fence.acq_rel.cluster with
// EG_EMU_SCOPE_CLUSTER in scope. It makes a following relaxed arrive a
// release and a preceding relaxed wait an acquire, at its scope.
inline void eg_emu_fence_acq_rel(unsigned scope) { (void)scope; }
