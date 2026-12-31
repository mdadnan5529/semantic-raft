package raftnode

import (
	"encoding/json"
	"fmt"
	"io"
	"sync"

	"github.com/hashicorp/raft"
)

// SemanticFSM stores committed SemanticLogEntry records in deterministic log order.
type SemanticFSM struct {
	mu      sync.RWMutex
	entries []SemanticLogEntry
}

// NewSemanticFSM returns an empty FSM ready for Raft log application.
func NewSemanticFSM() *SemanticFSM {
	return &SemanticFSM{}
}

// Apply is invoked by hashicorp/raft once a log entry is committed by consensus.
func (f *SemanticFSM) Apply(l *raft.Log) any {
	var entry SemanticLogEntry
	if err := json.Unmarshal(l.Data, &entry); err != nil {
		return fmt.Errorf("fsm unmarshal semantic log entry: %w", err)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.entries = append(f.entries, entry)
	return nil
}

// Entries returns a copy of all committed semantic log entries.
func (f *SemanticFSM) Entries() []SemanticLogEntry {
	f.mu.RLock()
	defer f.mu.RUnlock()
	out := make([]SemanticLogEntry, len(f.entries))
	copy(out, f.entries)
	return out
}

// Snapshot persists the current FSM state for Raft log compaction.
func (f *SemanticFSM) Snapshot() (raft.FSMSnapshot, error) {
	f.mu.RLock()
	defer f.mu.RUnlock()
	snap := make([]SemanticLogEntry, len(f.entries))
	copy(snap, f.entries)
	return &semanticSnapshot{entries: snap}, nil
}

// Restore replaces the FSM state from a Raft snapshot.
func (f *SemanticFSM) Restore(rc io.ReadCloser) error {
	defer rc.Close()
	var entries []SemanticLogEntry
	if err := json.NewDecoder(rc).Decode(&entries); err != nil {
		return fmt.Errorf("fsm restore snapshot: %w", err)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.entries = entries
	return nil
}

type semanticSnapshot struct {
	entries []SemanticLogEntry
}

func (s *semanticSnapshot) Persist(sink raft.SnapshotSink) error {
	b, err := json.Marshal(s.entries)
	if err != nil {
		_ = sink.Cancel()
		return err
	}
	if _, err := sink.Write(b); err != nil {
		_ = sink.Cancel()
		return err
	}
	return sink.Close()
}

func (s *semanticSnapshot) Release() {}
