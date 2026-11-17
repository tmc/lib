//go:build !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"time"

	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

// KVSession names the agent branch a request belongs to, so that the
// prefix cache can count the live branches referencing each block (see
// cudakv.Branch). A fork or sub-agent is a new SessionID; a compaction is
// a higher Version of the same SessionID. A request without it changes no
// count.
type KVSession struct {
	SessionID string `json:"session_id"`
	Version   uint64 `json:"version"`
	// End marks the branch's last request: the cache releases the
	// branch's counts when the request is done, whether it succeeds,
	// fails, is cancelled or is refused before it is scheduled.
	End bool `json:"end,omitempty"`
}

func (k *KVSession) validate() error {
	if k != nil && k.SessionID == "" {
		return errors.New("kv_session.session_id is empty")
	}
	return nil
}

type kvSessionCtxKey struct{}

// withKVSession attaches k to ctx; a nil k returns ctx unchanged.
func withKVSession(ctx context.Context, k *KVSession) context.Context {
	if k == nil {
		return ctx
	}
	return context.WithValue(ctx, kvSessionCtxKey{}, *k)
}

func kvSessionFrom(ctx context.Context) (KVSession, bool) {
	if ctx == nil {
		return KVSession{}, false
	}
	k, ok := ctx.Value(kvSessionCtxKey{}).(KVSession)
	return k, ok
}

// attachBranch records the branch of the request carried by ctx, whose
// prompt is tokens. A request without a branch, or with a stale version,
// changes nothing.
func (s *servePrefixCacheState) attachBranch(ctx context.Context, tokens []int32) {
	k, ok := kvSessionFrom(ctx)
	if s == nil || !ok {
		return
	}
	// ErrStaleBranch: a late request of a replaced version; its blocks
	// are cached as usual but counted for no branch.
	s.cache.AttachBranch(cudakv.Branch{ID: k.SessionID, Version: k.Version}, tokens)
}

// A kvSessionEnder is a serving backend whose prefix cache counts
// kv_session branches. endKVSession releases the branch's counts if ctx
// carries its last request; releasing an ended branch does nothing.
type kvSessionEnder interface {
	endKVSession(ctx context.Context)
}

// endBranch releases the branch's counts if ctx carries its last request.
func (s *servePrefixCacheState) endBranch(ctx context.Context) {
	k, ok := kvSessionFrom(ctx)
	if s == nil || !ok || !k.End {
		return
	}
	s.cache.EndBranch(k.SessionID)
}

// setEvictionOrder sets the cache's eviction order by name, the
// kv.prefix_eviction setting: lru (the default, also the empty name),
// branch-lru or predicted-return.
func (s *servePrefixCacheState) setEvictionOrder(name string) error {
	switch name {
	case "", "lru":
		s.cache.SetEvictionOrder(nil)
	case "branch-lru":
		s.cache.SetEvictionOrder(cudakv.BranchLRUOrder{})
	case "predicted-return":
		s.cache.SetClock(time.Now)
		s.cache.SetEvictionOrder(cudakv.PredictedReturnOrder{})
	default:
		return fmt.Errorf("unknown prefix eviction order %q", name)
	}
	return nil
}
