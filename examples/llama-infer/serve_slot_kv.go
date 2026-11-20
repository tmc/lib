//go:build !tpu

package main

// serveSlotKVEntry records the prompt token sequence currently resident in a
// physical KV slot's [0, validLen) positions.
type serveSlotKVEntry struct {
	tokens   []int32
	validLen int
	lastUsed uint64
}

// serveSlotKV tracks per-slot resident prompt prefixes for zero-copy in-place
// KV reuse across requests. Caller synchronization is provided by
// serveBackend.mu.
type serveSlotKV struct {
	clock   uint64
	commits uint64
	slots   []serveSlotKVEntry
}

func newServeSlotKV(numSlots int) *serveSlotKV {
	if numSlots <= 0 {
		return &serveSlotKV{}
	}
	return &serveSlotKV{
		slots: make([]serveSlotKVEntry, numSlots),
	}
}

// matchedPrefix returns the longest 16-token-aligned common prefix between
// slot's resident prompt tokens and prompt, capped at len(prompt)-1 so at
// least one suffix token always runs through prefill to produce next-token
// logits.
func (s *serveSlotKV) matchedPrefix(slot int, prompt []int32) int {
	trust := servePrefixReuseMutant
	if serveMutant == "firstblock" {
		trust = s.prefix(slot, prompt, false) >= servePrefixBlockTokens
	}
	return s.prefix(slot, prompt, trust)
}

// prefix returns matchedPrefix's match. With trust, the planted reuse
// mutant, it stops comparing at the first differing token and counts every
// resident token the prompt could have matched as matched.
func (s *serveSlotKV) prefix(slot int, prompt []int32, trust bool) int {
	if s == nil || slot < 0 || slot >= len(s.slots) || len(prompt) <= servePrefixBlockTokens {
		return 0
	}
	e := &s.slots[slot]
	limit := min(e.validLen, len(e.tokens))
	if limit <= 0 {
		return 0
	}
	maxCmp := min(limit, len(prompt))
	lcp := 0
	for lcp < maxCmp && e.tokens[lcp] == prompt[lcp] {
		lcp++
	}
	if trust {
		lcp = maxCmp
	}
	if lcp >= len(prompt) {
		lcp = len(prompt) - 1
	}
	return (lcp / servePrefixBlockTokens) * servePrefixBlockTokens
}

// selectFreeSlot chooses the index in free whose slot has the largest aligned
// prefix match with prompt, breaking ties by least recently used. When enabled
// is false or free is empty, it selects the top of the free stack with 0
// matched tokens.
func (s *serveSlotKV) selectFreeSlot(free []int, prompt []int32, enabled bool) (freeIdx int, matched int) {
	if len(free) == 0 {
		return -1, 0
	}
	bestIdx := len(free) - 1
	if !enabled || s == nil {
		return bestIdx, 0
	}
	bestSlot := free[bestIdx]
	bestMatch := s.prefix(bestSlot, prompt, false)
	bestLastUsed := s.slotLastUsed(bestSlot)
	for i := len(free) - 2; i >= 0; i-- {
		slot := free[i]
		m := s.prefix(slot, prompt, false)
		lu := s.slotLastUsed(slot)
		if m > bestMatch || (m == bestMatch && lu < bestLastUsed) {
			bestIdx = i
			bestSlot = slot
			bestMatch = m
			bestLastUsed = lu
		}
	}
	return bestIdx, s.matchedPrefix(bestSlot, prompt)
}

func (s *serveSlotKV) slotLastUsed(slot int) uint64 {
	if s == nil || slot < 0 || slot >= len(s.slots) {
		return 0
	}
	return s.slots[slot].lastUsed
}

// onAcquire records that slot has been claimed for a prompt reusing matched
// prefix tokens in place, truncating any stale tail beyond matched.
func (s *serveSlotKV) onAcquire(slot int, matched int) {
	if s == nil || slot < 0 || slot >= len(s.slots) {
		return
	}
	s.clock++
	e := &s.slots[slot]
	if matched <= 0 {
		e.validLen = 0
		e.tokens = e.tokens[:0]
	} else if matched < e.validLen {
		e.validLen = matched
		e.tokens = e.tokens[:matched]
	}
	e.lastUsed = s.clock
}

// commitPrompt copies prompt into slot's ledger after the final prefill chunk
// step succeeds on the GPU. It never aliases prompt's backing array.
func (s *serveSlotKV) commitPrompt(slot int, prompt []int32) {
	if s == nil || slot < 0 || slot >= len(s.slots) {
		return
	}
	s.clock++
	s.commits++
	e := &s.slots[slot]
	e.tokens = append(e.tokens[:0], prompt...)
	e.validLen = len(prompt)
	e.lastUsed = s.clock
}

// invalidateSlot clears slot's resident prefix ledger.
func (s *serveSlotKV) invalidateSlot(slot int) {
	if s == nil || slot < 0 || slot >= len(s.slots) {
		return
	}
	e := &s.slots[slot]
	e.validLen = 0
	e.tokens = e.tokens[:0]
}

// reset clears all slots' resident prefix ledgers and resets the LRU clock.
func (s *serveSlotKV) reset() {
	if s == nil {
		return
	}
	for i := range s.slots {
		s.slots[i].validLen = 0
		s.slots[i].tokens = s.slots[i].tokens[:0]
		s.slots[i].lastUsed = 0
	}
	s.clock = 0
	s.commits = 0
}

func (s *serveSlotKV) validLen(slot int) int {
	if s == nil || slot < 0 || slot >= len(s.slots) {
		return 0
	}
	return s.slots[slot].validLen
}
