// Package agenttrace reads, replays and scores agent workload traces in
// the replay format of the Evolving Infra benchmarks (the Trie client's
// schema-v2 traces and schema-v3 tasks, one JSON object per line).
//
// A [Task] is one agent session: its agents, each a sequence of generate,
// wait, append_message and replace_context events, and the dependency edges
// that start a sub-agent after an event of its parent and join it back. A
// generate event's prompt is either recorded token ids, chat messages to be
// rendered by the server, or runs of block ids that [Blocks] expands with
// the keyed splitmix64 mix of the Trie client, so equal block ids give
// equal tokens and the server sees exactly the trace's prefix sharing.
//
// [Replay] sends tasks through a [Sender] with the client's semantics: a
// fixed number of concurrent task slots refilled in trace order, a fresh
// replay cycle (and so fresh block content) for each re-admission of a
// task, dependency edges between events, waits clipped and scaled, and the
// stationary warm start, which begins each slot's first task at a uniform
// cut through its recorded span. A [LifecycleWriter] records one event per
// request step in the client's lifecycle schema.
//
// [ScoreDir] and [ScoreLogs] score a run's lifecycle events by the rules of
// the reference score.py: only requests admitted inside the window that
// are not warm-start requests count, and the prefix hit is token-weighted.
//
// [Ceiling] computes the prompt-token fraction an engine with one infinite,
// never-evicting cache could serve (h*), per agent and in total, in the
// recorded order; [Replay] computes it at send time over the requests it
// sent. [LostReuse] is 1 - h/h* for a measured hit rate h.
//
// [Generate] writes synthetic tasks in the same format for four shapes:
// decode-heavy, dynamic (sub-agents and compaction), prefill-heavy, and
// long-session, a scaled synthetic shape of long multi-turn conversations
// with idle gaps, modelled on published aggregate statistics (see
// [LongSessionConfig]).
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package agenttrace
