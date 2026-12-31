package raftnode

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/hashicorp/raft"

	"semantic-raft/internal/llm"
)

// StorageBundle abstracts Raft's log, stable, snapshot, and transport backends
// so in-memory stores can be swapped for BoltDB + TCPTransport in production.
type StorageBundle struct {
	LogStore      raft.LogStore
	StableStore   raft.StableStore
	SnapshotStore raft.SnapshotStore
	Transport     *raft.InmemTransport
}

// NewInmemStorage creates an in-memory StorageBundle for single-binary execution.
func NewInmemStorage(id string) StorageBundle {
	_, trans := raft.NewInmemTransport(raft.ServerAddress(id))
	return StorageBundle{
		LogStore:      raft.NewInmemStore(),
		StableStore:   raft.NewInmemStore(),
		SnapshotStore: raft.NewInmemSnapshotStore(),
		Transport:     trans,
	}
}

// Config configures a single Semantic Raft node.
type Config struct {
	ID                 string
	HTTPAddr           string
	Peers              []PeerInfo
	TotalClusterNodes  int
	LLM                llm.Completer
	VerifyTimeout      time.Duration
	HeartbeatTimeout   time.Duration
	ElectionTimeout    time.Duration
	LeaderLeaseTimeout time.Duration
	CommitTimeout      time.Duration
	Storage            StorageBundle
	Logger             *log.Logger
}

// Node wraps a hashicorp/raft instance, its SemanticFSM, its LLM client, and
// its HTTP server for blind semantic quorum verification.
type Node struct {
	cfg        Config
	raft       *raft.Raft
	fsm        *SemanticFSM
	httpServer *http.Server
	httpClient *http.Client
	listener   net.Listener
	mu         sync.RWMutex
	shutdown   bool
	logger     *log.Logger
}

// NewNode constructs and starts a Semantic Raft node and its HTTP verification endpoint.
func NewNode(cfg Config) (*Node, error) {
	if cfg.VerifyTimeout <= 0 {
		cfg.VerifyTimeout = 30 * time.Second
	}
	if cfg.Logger == nil {
		cfg.Logger = log.Default()
	}
	if cfg.TotalClusterNodes <= 0 {
		cfg.TotalClusterNodes = len(cfg.Peers) + 1
	}

	raftCfg := raft.DefaultConfig()
	raftCfg.LocalID = raft.ServerID(cfg.ID)
	raftCfg.Logger = nil
	raftCfg.LogOutput = io.Discard
	if cfg.HeartbeatTimeout > 0 {
		raftCfg.HeartbeatTimeout = cfg.HeartbeatTimeout
	}
	if cfg.ElectionTimeout > 0 {
		raftCfg.ElectionTimeout = cfg.ElectionTimeout
	}
	if cfg.LeaderLeaseTimeout > 0 {
		raftCfg.LeaderLeaseTimeout = cfg.LeaderLeaseTimeout
	}
	if cfg.CommitTimeout > 0 {
		raftCfg.CommitTimeout = cfg.CommitTimeout
	}

	fsm := NewSemanticFSM()
	r, err := raft.NewRaft(
		raftCfg,
		fsm,
		cfg.Storage.LogStore,
		cfg.Storage.StableStore,
		cfg.Storage.SnapshotStore,
		cfg.Storage.Transport,
	)
	if err != nil {
		return nil, fmt.Errorf("create raft node %s: %w", cfg.ID, err)
	}

	n := &Node{
		cfg:    cfg,
		raft:   r,
		fsm:    fsm,
		logger: cfg.Logger,
		httpClient: &http.Client{
			Timeout: cfg.VerifyTimeout,
		},
	}

	mux := http.NewServeMux()
	mux.HandleFunc("POST /semantic/verify", n.handleVerify)

	ln, err := net.Listen("tcp", cfg.HTTPAddr)
	if err != nil {
		_ = r.Shutdown().Error()
		return nil, fmt.Errorf("listen on %s for node %s: %w", cfg.HTTPAddr, cfg.ID, err)
	}
	n.listener = ln
	n.httpServer = &http.Server{Handler: mux}

	go func() {
		if err := n.httpServer.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			n.logger.Printf("[%s] HTTP server error: %v", n.cfg.ID, err)
		}
	}()

	return n, nil
}

// ID returns the node's Raft server ID.
func (n *Node) ID() string { return n.cfg.ID }

// Model returns the node's LLM model name.
func (n *Node) Model() string { return n.cfg.LLM.Model() }

// Provider returns the node's LLM provider name.
func (n *Node) Provider() string { return n.cfg.LLM.Provider() }

// HTTPAddr returns the bound HTTP verification address.
func (n *Node) HTTPAddr() string { return n.listener.Addr().String() }

// Transport returns the underlying InmemTransport for connecting peers locally.
func (n *Node) Transport() *raft.InmemTransport { return n.cfg.Storage.Transport }

// Raft returns the underlying hashicorp/raft instance.
func (n *Node) Raft() *raft.Raft { return n.raft }

// IsLeader returns true if this node is currently the Raft leader.
func (n *Node) IsLeader() bool {
	return n.raft.State() == raft.Leader
}

// Entries returns all committed SemanticLogEntry items from this node's FSM.
func (n *Node) Entries() []SemanticLogEntry {
	return n.fsm.Entries()
}

// Shutdown stops both the HTTP verification server and the Raft node.
func (n *Node) Shutdown() error {
	n.mu.Lock()
	if n.shutdown {
		n.mu.Unlock()
		return nil
	}
	n.shutdown = true
	n.mu.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	_ = n.httpServer.Shutdown(ctx)
	return n.raft.Shutdown().Error()
}

// ProposeAndCommit executes the 3-phase Semantic Raft protocol on the Leader:
// Phase 1: Generate candidate proposal using the Leader's assigned LLM.
// Phase 2: Broadcast to all Followers via POST /semantic/verify for blind LLM evaluation.
// Phase 3: Commit SemanticLogEntry via raft.Apply() only if a strict majority approves.
func (n *Node) ProposeAndCommit(ctx context.Context, stepIndex int, task, priorContext string) (SemanticLogEntry, error) {
	if !n.IsLeader() {
		return SemanticLogEntry{}, fmt.Errorf("node %s is not the Raft leader", n.cfg.ID)
	}

	// Phase 1: Leader Proposal
	n.logger.Printf("[PHASE 1 | PROPOSAL] Leader=%s provider=%s model=%s step=%d", n.cfg.ID, n.Provider(), n.Model(), stepIndex)
	sysPrompt := "You are the leader node in a Semantic Raft distributed consensus cluster. Provide a clear, concise, factually accurate answer to the reasoning task."
	userPrompt := fmt.Sprintf("Step %d Task:\n%s", stepIndex, task)
	if priorContext != "" {
		userPrompt = fmt.Sprintf("Committed State from Previous Step:\n%s\n\nStep %d Task:\n%s", priorContext, stepIndex, task)
	}
	proposal, err := n.cfg.LLM.Chat(ctx, []llm.Message{
		{Role: "system", Content: sysPrompt},
		{Role: "user", Content: userPrompt},
	}, llm.WithTemperature(0.2))
	if err != nil {
		return SemanticLogEntry{}, fmt.Errorf("leader proposal LLM error: %w", err)
	}
	n.logger.Printf("[PHASE 1 | CANDIDATE] %s proposed: %s", n.cfg.ID, proposal)

	// Phase 2: Prompt-Enforced Blind Verification across all Followers
	n.logger.Printf("[PHASE 2 | VERIFY] Leader=%s broadcasting candidate to %d peers", n.cfg.ID, len(n.cfg.Peers))
	reqPayload := VerifyRequest{
		StepIndex: stepIndex,
		Task:      task,
		Candidate: proposal,
		PriorCtx:  priorContext,
	}

	approving := []string{n.cfg.ID} // Leader approves its own proposal
	var rejecting []string
	var wg sync.WaitGroup
	var voteMu sync.Mutex

	for _, peer := range n.cfg.Peers {
		peer := peer
		wg.Add(1)
		go func() {
			defer wg.Done()
			verdict, err := n.callPeerVerify(ctx, peer, reqPayload)
			voteMu.Lock()
			defer voteMu.Unlock()
			if err != nil {
				n.logger.Printf("[PHASE 2 | VOTE] Follower=%s UNREACHABLE/ERROR: %v", peer.ID, err)
				rejecting = append(rejecting, peer.ID)
				return
			}
			if verdict.Valid {
				n.logger.Printf("[PHASE 2 | VOTE] Follower=%s model=%s verdict=APPROVE reason=%q", verdict.NodeID, verdict.Model, verdict.Reason)
				approving = append(approving, verdict.NodeID)
			} else {
				n.logger.Printf("[PHASE 2 | VOTE] Follower=%s model=%s verdict=REJECT reason=%q", verdict.NodeID, verdict.Model, verdict.Reason)
				rejecting = append(rejecting, verdict.NodeID)
			}
		}()
	}
	wg.Wait()

	// Phase 3: Semantic Quorum Commit
	quorum := (n.cfg.TotalClusterNodes / 2) + 1
	if len(approving) < quorum {
		n.logger.Printf("[PHASE 3 | QUORUM FAILED] step=%d approvals=%d/%d (need %d) approving=%v rejecting=%v — state pollution prevented",
			stepIndex, len(approving), n.cfg.TotalClusterNodes, quorum, approving, rejecting)
		return SemanticLogEntry{}, fmt.Errorf("semantic quorum failed: got %d approvals, need %d", len(approving), quorum)
	}

	entry := SemanticLogEntry{
		StepIndex:      stepIndex,
		LeaderID:       n.cfg.ID,
		ModelName:      n.Model(),
		Provider:       n.Provider(),
		Task:           task,
		Proposal:       proposal,
		ApprovingNodes: approving,
		RejectingNodes: rejecting,
		CommittedAt:    time.Now().UTC(),
	}

	data, err := json.Marshal(entry)
	if err != nil {
		return SemanticLogEntry{}, fmt.Errorf("marshal semantic log entry: %w", err)
	}

	applyFuture := n.raft.Apply(data, 5*time.Second)
	if err := applyFuture.Error(); err != nil {
		return SemanticLogEntry{}, fmt.Errorf("raft apply failed: %w", err)
	}

	n.logger.Printf("[PHASE 3 | COMMITTED] step=%d leader=%s model=%s quorum=%d/%d approving=%v raft_index=%d",
		stepIndex, entry.LeaderID, entry.ModelName, len(approving), n.cfg.TotalClusterNodes, approving, applyFuture.Index())
	return entry, nil
}

func (n *Node) callPeerVerify(ctx context.Context, peer PeerInfo, reqBody VerifyRequest) (VerifyResponse, error) {
	payload, err := json.Marshal(reqBody)
	if err != nil {
		return VerifyResponse{}, err
	}
	url := fmt.Sprintf("http://%s/semantic/verify", peer.HTTPAddr)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(payload))
	if err != nil {
		return VerifyResponse{}, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := n.httpClient.Do(req)
	if err != nil {
		return VerifyResponse{}, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return VerifyResponse{}, err
	}
	if resp.StatusCode != http.StatusOK {
		return VerifyResponse{}, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var verdict VerifyResponse
	if err := json.Unmarshal(body, &verdict); err != nil {
		return VerifyResponse{}, fmt.Errorf("decode verify response: %w", err)
	}
	return verdict, nil
}

func (n *Node) handleVerify(w http.ResponseWriter, r *http.Request) {
	var req VerifyRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid verify request JSON", http.StatusBadRequest)
		return
	}

	sysPrompt := "You are an independent verifier node in a Semantic Raft cluster. Critically evaluate whether the candidate answer is logically and factually correct for the task. You MUST return strictly valid JSON with exactly two keys: {\"valid\": true|false, \"reason\": \"concise explanation\"}."
	userPrompt := fmt.Sprintf("Step %d Task:\n%s\n", req.StepIndex, req.Task)
	if req.PriorCtx != "" {
		userPrompt += fmt.Sprintf("\nPrior Committed State:\n%s\n", req.PriorCtx)
	}
	userPrompt += fmt.Sprintf("\nCandidate Answer to Verify:\n%s\n\nReturn strictly valid JSON: {\"valid\": true/false, \"reason\": \"...\"}", req.Candidate)

	raw, err := n.cfg.LLM.Chat(r.Context(), []llm.Message{
		{Role: "system", Content: sysPrompt},
		{Role: "user", Content: userPrompt},
	}, llm.WithTemperature(0.0), llm.WithJSONFormat())
	if err != nil {
		http.Error(w, fmt.Sprintf("verifier llm error: %v", err), http.StatusBadGateway)
		return
	}

	parsed := parseVerdictJSON(raw)
	verdict := VerifyResponse{
		NodeID: n.cfg.ID,
		Model:  n.Model(),
		Valid:  parsed.Valid,
		Reason: parsed.Reason,
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(verdict)
}

type rawVerdict struct {
	Valid  bool   `json:"valid"`
	Reason string `json:"reason"`
}

func parseVerdictJSON(raw string) rawVerdict {
	cleaned := strings.TrimSpace(raw)
	cleaned = strings.TrimPrefix(cleaned, "```json")
	cleaned = strings.TrimPrefix(cleaned, "```")
	cleaned = strings.TrimSuffix(cleaned, "```")
	cleaned = strings.TrimSpace(cleaned)

	var v rawVerdict
	if err := json.Unmarshal([]byte(cleaned), &v); err == nil {
		return v
	}
	// Fallback if model wrapped JSON in prose
	start := strings.Index(cleaned, "{")
	end := strings.LastIndex(cleaned, "}")
	if start >= 0 && end > start {
		if err := json.Unmarshal([]byte(cleaned[start:end+1]), &v); err == nil {
			return v
		}
	}
	return rawVerdict{
		Valid:  false,
		Reason: fmt.Sprintf("verifier returned unparseable JSON: %s", cleaned),
	}
}
