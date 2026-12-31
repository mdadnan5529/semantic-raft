package raftnode

import (
	"time"
)

// SemanticLogEntry is the Raft log entry committed to the FSM only after
// a strict majority semantic quorum approves the leader's candidate proposal.
type SemanticLogEntry struct {
	StepIndex      int       `json:"step_index"`
	LeaderID       string    `json:"leader_id"`
	ModelName      string    `json:"model_name"`
	Provider       string    `json:"provider"`
	Task           string    `json:"task"`
	Proposal       string    `json:"proposal"`
	ApprovingNodes []string  `json:"approving_nodes"`
	RejectingNodes []string  `json:"rejecting_nodes,omitempty"`
	CommittedAt    time.Time `json:"committed_at"`
}

// VerifyRequest is sent from the Leader to Followers on POST /semantic/verify.
type VerifyRequest struct {
	StepIndex int    `json:"step_index"`
	Task      string `json:"task"`
	Candidate string `json:"candidate"`
	PriorCtx  string `json:"prior_context,omitempty"`
}

// VerifyResponse is the strict JSON verdict returned by each Follower.
type VerifyResponse struct {
	NodeID string `json:"node_id"`
	Model  string `json:"model"`
	Valid  bool   `json:"valid"`
	Reason string `json:"reason"`
}

// PeerInfo identifies a peer node's Raft ID and HTTP verification address.
type PeerInfo struct {
	ID       string
	HTTPAddr string
}
