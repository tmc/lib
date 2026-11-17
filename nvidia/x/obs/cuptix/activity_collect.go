package cuptix

import (
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
)

type driverAPIDecision struct {
	name  string
	allow bool
}

// collection receives completed buffers. Native callbacks may run concurrently;
// records and diagnostics are retained independently of callback buffer memory.
// The record limit bounds host memory even when a consumer does not drain it.
type collection struct {
	mu                                                                sync.Mutex
	pool                                                              *bufferPool
	layouts                                                           map[cupti.ActivityKind]uint
	next                                                              recordIterator
	name                                                              func(uintptr) (string, error)
	driverCallbackName                                                func(uint32) (string, error)
	firewall                                                          *DriverAPIFirewall
	cbidCache                                                         map[uint32]driverAPIDecision
	dropped                                                           func(driver.Context, uint32) (uint, error)
	limit                                                             int
	records                                                           []ActivityRecord
	incomplete, discarded, nativeDropped, failures                    uint64
	totalDriverAPIs, keptDriverAPIs, droppedDriverAPIs, callbackNanos uint64
	deviceWorkRecords                                                 uint64
	firstError                                                        error
}

func (c *collection) complete(context driver.Context, stream uint32, ptr uintptr, size, valid uint) {
	start := time.Now()
	err := c.pool.finish(ptr, size, valid, func(data []byte) error {
		return decodeBuffer(data, c.layouts, c.next, c.name, func(r ActivityRecord) error {
			if r.Kind == cupti.ActivityKindDriver {
				c.mu.Lock()
				c.totalDriverAPIs++
				if c.firewall != nil {
					if r.Name != "" {
						if !c.firewall.Allow(r.Name) {
							c.droppedDriverAPIs++
							c.mu.Unlock()
							return nil
						}
					} else if c.driverCallbackName != nil {
						dec, ok := c.cbidCache[r.CallbackID]
						if !ok {
							c.mu.Unlock()
							resolved, err := c.driverCallbackName(r.CallbackID)
							if err == nil && resolved != "" {
								dec = driverAPIDecision{
									name:  strings.Clone(resolved),
									allow: c.firewall.Allow(resolved),
								}
							} else {
								dec = driverAPIDecision{allow: true}
							}
							c.mu.Lock()
							if c.cbidCache == nil {
								c.cbidCache = make(map[uint32]driverAPIDecision)
							}
							c.cbidCache[r.CallbackID] = dec
						}
						if !dec.allow {
							c.droppedDriverAPIs++
							c.mu.Unlock()
							return nil
						}
						r.Name = dec.name
					}
				} else if r.Name == "" && c.driverCallbackName != nil {
					c.mu.Unlock()
					if resolved, err := c.driverCallbackName(r.CallbackID); err == nil && resolved != "" {
						r.Name = strings.Clone(resolved)
					}
					c.mu.Lock()
				}
				c.keptDriverAPIs++
			} else {
				c.mu.Lock()
				if isDeviceExecutionKind(r.Kind) {
					c.deviceWorkRecords++
				}
			}
			defer c.mu.Unlock()
			incomplete := !r.Complete
			switch r.Kind {
			case cupti.ActivityKindExternalCorrelation:
				incomplete = false
			case cupti.ActivityKindMemory2:
				incomplete = r.Timestamp == 0
			}
			if incomplete {
				c.incomplete++
			}
			if len(c.records) >= c.limit {
				c.discarded++
				return nil // Keep decoding to return the whole buffer safely.
			}
			c.records = append(c.records, r)
			return nil
		})
	})
	elapsed := uint64(time.Since(start).Nanoseconds())
	c.recordError(err)
	// CUPTI resets this native count on each query, so accumulate rather than
	// replacing it. Query even if decoding failed or the buffer was empty.
	n, err := c.dropped(context, stream)
	if err != nil {
		c.mu.Lock()
		c.callbackNanos += elapsed
		c.mu.Unlock()
		c.recordError(fmt.Errorf("cuptiactivity: dropped records: %w", err))
		return
	}
	c.mu.Lock()
	c.callbackNanos += elapsed
	c.nativeDropped += uint64(n)
	c.mu.Unlock()
}

func (c *collection) checkBlindFirewall() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.firewall == nil || len(c.firewall.Rules) == 0 {
		return nil
	}
	stats := FirewallStats{
		TotalDriverAPIs:   c.totalDriverAPIs,
		KeptDriverAPIs:    c.keptDriverAPIs,
		DroppedDriverAPIs: c.droppedDriverAPIs,
		CallbackNanos:     c.callbackNanos,
	}
	if err := stats.CheckBlind(c.deviceWorkRecords); err != nil {
		if c.firstError == nil {
			c.firstError = err
		}
		return err
	}
	return nil
}

func (c *collection) recordError(err error) {
	if err == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.failures++
	if c.firstError == nil {
		c.firstError = err
	}
}
