package llm

import (
	"context"
	"encoding/json"
	"strings"
)

// Completer is the minimal interface used by Raft nodes to call an LLM backend.
type Completer interface {
	Chat(ctx context.Context, messages []Message, opts ...Option) (string, error)
	Model() string
	Provider() string
}

// MockClient is a deterministic offline Completer for local demos and unit tests.
type MockClient struct {
	provider string
	model    string
}

// NewMockClient creates a mock Completer labeled with the given provider and model.
func NewMockClient(provider, model string) *MockClient {
	return &MockClient{provider: provider, model: model}
}

func (m *MockClient) Model() string    { return m.model }
func (m *MockClient) Provider() string { return m.provider }

func (m *MockClient) Chat(_ context.Context, messages []Message, _ ...Option) (string, error) {
	joined := ""
	for _, msg := range messages {
		joined += "\n" + msg.Content
	}
	lower := strings.ToLower(joined)

	// Phase 2: Blind semantic verification prompt
	if strings.Contains(lower, "return strictly valid json") || strings.Contains(lower, "\"valid\"") {
		verdict := map[string]any{
			"valid":  true,
			"reason": "The candidate reasoning is mathematically and logically sound for the given Raft quorum task.",
		}
		// Reject obviously poisoned mock proposals if ever tested
		if strings.Contains(lower, "wrong_answer") || strings.Contains(lower, "quorum of 1") {
			verdict["valid"] = false
			verdict["reason"] = "Contradicts Raft majority quorum formula floor(N/2) + 1."
		}
		b, _ := json.Marshal(verdict)
		return string(b), nil
	}

	// Phase 1: Leader proposal prompts
	if strings.Contains(lower, "step 2") || strings.Contains(lower, "committed state") {
		return "Building on Step 1's committed state (N=5, quorum=3, fault tolerance=2): If 2 nodes fail simultaneously, the remaining 3 nodes still form a strict majority (3 >= 3), so leader election and log commits continue safely. If a 3rd node fails (only 2 alive), the cluster loses quorum (2 < 3) and halts writes to preserve consistency.", nil
	}
	return "For a 5-node Raft cluster (N=5), the strict majority quorum is floor(5/2) + 1 = 3 nodes. This allows the cluster to tolerate up to 5 - 3 = 2 simultaneous node failures while remaining available and consistent.", nil
}
