// Package agenttrace reads and scores agent workload traces in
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
// [ScoreDir] and [ScoreLogs] score a run's lifecycle events by the rules of
// the reference score.py: only requests admitted inside the window that
// are not warm-start requests count, and the prefix hit is token-weighted.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package agenttrace
