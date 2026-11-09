package servesettings

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"time"
)

// Source supplies versioned layer updates to the manager's common apply path.
type Source interface {
	Watch(context.Context) <-chan Update
}

// InProcessSource submits updates from a test, benchmark, or local controller.
// Updates is owned by the caller; closing it ends the watch.
type InProcessSource struct{ Updates <-chan Update }

func (s InProcessSource) Watch(ctx context.Context) <-chan Update { return s.Updates }

// FileSource polls a JSON object of setting keys. Each successfully read file
// replaces the entire file layer. Invalid files are NACKed, preserving the
// previous layer. File errors are reported as rejected source updates.
type FileSource struct {
	Path     string
	Interval time.Duration
}

func (s FileSource) Watch(ctx context.Context) <-chan Update {
	ch := make(chan Update)
	go func() {
		defer close(ch)
		interval := s.Interval
		if interval <= 0 {
			interval = time.Second
		}
		timer := time.NewTimer(0)
		defer timer.Stop()
		last := ""
		for {
			select {
			case <-ctx.Done():
				return
			case <-timer.C:
			}
			b, err := os.ReadFile(s.Path)
			version := fmt.Sprintf("file-%x", sha256.Sum256(b))
			u := Update{Layer: "file", Version: version, Replace: true}
			if err != nil {
				u.Version = "file-read-error"
				u.SourceError = "read settings file"
			} else {
				dec := json.NewDecoder(bytes.NewReader(b))
				dec.UseNumber()
				err = dec.Decode(&u.Values)
				if err == nil {
					if dec.Decode(new(any)) != io.EOF {
						err = fmt.Errorf("extra JSON value")
					}
				}
				if err != nil {
					u.SourceError = "invalid settings file JSON"
				}
			}
			if err == nil && u.Values == nil {
				u.SourceError = "settings file must contain an object"
			}
			signature := u.Version
			if err != nil {
				signature += "-error"
			}
			if signature != last {
				select {
				case ch <- u:
					last = signature
				case <-ctx.Done():
					return
				}
			}
			timer.Reset(interval)
		}
	}()
	return ch
}

// Run applies every source update and returns after cancellation or closure.
// If Reply is non-nil, Run sends its ACK/NACK there unless canceled.
func (m *Manager) Run(ctx context.Context, s Source) {
	ch := s.Watch(ctx)
	for {
		select {
		case <-ctx.Done():
			return
		case u, ok := <-ch:
			if !ok {
				return
			}
			r := m.Apply(ctx, u)
			if u.Reply != nil {
				select {
				case u.Reply <- r:
				case <-ctx.Done():
					return
				}
			}
		}
	}
}
