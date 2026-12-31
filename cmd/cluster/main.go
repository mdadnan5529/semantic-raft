package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"strings"
	"time"

	"github.com/hashicorp/raft"
	"gopkg.in/yaml.v3"

	"semantic-raft/internal/llm"
	"semantic-raft/internal/raftnode"
)

type AppConfig struct {
	Cluster ClusterSettings `yaml:"cluster"`
	Nodes   []NodeSettings  `yaml:"nodes"`
}

type ClusterSettings struct {
	HeartbeatTimeout   time.Duration `yaml:"heartbeat_timeout"`
	ElectionTimeout    time.Duration `yaml:"election_timeout"`
	LeaderLeaseTimeout time.Duration `yaml:"leader_lease_timeout"`
	CommitTimeout      time.Duration `yaml:"commit_timeout"`
	VerifyTimeout      time.Duration `yaml:"verify_timeout"`
	LLMMaxRetries      int           `yaml:"llm_max_retries"`
	LLMInitialBackoff  time.Duration `yaml:"llm_initial_backoff"`
}

type NodeSettings struct {
	ID        string `yaml:"id"`
	HTTPAddr  string `yaml:"http_addr"`
	Provider  string `yaml:"provider"`
	BaseURL   string `yaml:"base_url"`
	APIKey    string `yaml:"api_key"`
	APIKeyEnv string `yaml:"api_key_env"`
	Model     string `yaml:"model"`
}

func main() {
	configPath := flag.String("config", "config.yaml", "path to cluster configuration YAML")
	useMock := flag.Bool("mock", false, "use deterministic offline mock LLMs instead of live API calls")
	flag.Parse()

	logger := log.New(os.Stdout, "", log.Ltime|log.Lmicroseconds)

	loadDotEnv(".env")

	cfg, err := loadConfig(*configPath)
	if err != nil {
		logger.Fatalf("failed to load config %s: %v", *configPath, err)
	}
	if len(cfg.Nodes) < 3 {
		logger.Fatalf("expected at least 3 nodes in config, got %d", len(cfg.Nodes))
	}

	logger.Println("======================================================================")
	logger.Println("  SEMANTIC RAFT — 3-Node Fault-Tolerant Multi-Agent Consensus Demo")
	logger.Println("======================================================================")
	if *useMock {
		logger.Println("[MODE] Running with deterministic MOCK LLM backends (offline demo)")
	} else {
		logger.Println("[MODE] Running with LIVE OpenAI-compatible LLM backends from config.yaml")
	}

	// Build nodes and pairwise in-memory Raft transports
	nodes := make([]*raftnode.Node, 0, len(cfg.Nodes))
	for i, ns := range cfg.Nodes {
		var completer llm.Completer
		if *useMock {
			completer = llm.NewMockClient(ns.Provider, ns.Model)
		} else {
			apiKey := ns.APIKey
			if apiKey == "" && ns.APIKeyEnv != "" {
				apiKey = os.Getenv(ns.APIKeyEnv)
			}
			completer = llm.NewClient(llm.ProviderConfig{
				Provider:       ns.Provider,
				BaseURL:        ns.BaseURL,
				APIKey:         apiKey,
				Model:          ns.Model,
				MaxRetries:     cfg.Cluster.LLMMaxRetries,
				InitialBackoff: cfg.Cluster.LLMInitialBackoff,
				Timeout:        cfg.Cluster.VerifyTimeout,
			})
		}

		peers := make([]raftnode.PeerInfo, 0, len(cfg.Nodes)-1)
		for j, other := range cfg.Nodes {
			if i == j {
				continue
			}
			peers = append(peers, raftnode.PeerInfo{
				ID:       other.ID,
				HTTPAddr: other.HTTPAddr,
			})
		}

		node, err := raftnode.NewNode(raftnode.Config{
			ID:                 ns.ID,
			HTTPAddr:           ns.HTTPAddr,
			Peers:              peers,
			TotalClusterNodes:  len(cfg.Nodes),
			LLM:                completer,
			VerifyTimeout:      cfg.Cluster.VerifyTimeout,
			HeartbeatTimeout:   cfg.Cluster.HeartbeatTimeout,
			ElectionTimeout:    cfg.Cluster.ElectionTimeout,
			LeaderLeaseTimeout: cfg.Cluster.LeaderLeaseTimeout,
			CommitTimeout:      cfg.Cluster.CommitTimeout,
			Storage:            raftnode.NewInmemStorage(ns.ID),
			Logger:             logger,
		})
		if err != nil {
			logger.Fatalf("failed to start node %s: %v", ns.ID, err)
		}
		nodes = append(nodes, node)
		logger.Printf("[BOOT] Started %s | http=%s | provider=%s | model=%s", ns.ID, node.HTTPAddr(), ns.Provider, ns.Model)
	}
	defer func() {
		for _, n := range nodes {
			_ = n.Shutdown()
		}
	}()

	// Connect all InmemTransports pairwise
	servers := make([]raft.Server, 0, len(nodes))
	for i, n := range nodes {
		servers = append(servers, raft.Server{
			ID:      raft.ServerID(n.ID()),
			Address: n.Transport().LocalAddr(),
		})
		for j, other := range nodes {
			if i != j {
				n.Transport().Connect(other.Transport().LocalAddr(), other.Transport())
			}
		}
	}

	// Bootstrap cluster from node-1
	if err := nodes[0].Raft().BootstrapCluster(raft.Configuration{Servers: servers}).Error(); err != nil {
		logger.Fatalf("bootstrap cluster failed: %v", err)
	}

	// Wait for initial deterministic Raft leader election
	leader, err := waitForLeader(nodes, 10*time.Second)
	if err != nil {
		logger.Fatalf("initial leader election failed: %v", err)
	}
	logger.Printf("[ELECTION] Leader elected: %s (provider=%s, model=%s)", leader.ID(), leader.Provider(), leader.Model())

	ctx := context.Background()

	// Step 1: Quorum calculation
	step1Task := "For a 5-node Raft cluster (N=5), calculate the strict majority quorum size and the maximum number of simultaneous node failures the cluster can tolerate."
	logger.Println("\n--- STEP 1: Quorum Calculation ---")
	entry1, err := leader.ProposeAndCommit(ctx, 1, step1Task, "")
	if err != nil {
		logger.Fatalf("Step 1 failed: %v", err)
	}

	// Give Raft a brief moment to replicate Step 1 to all followers
	time.Sleep(300 * time.Millisecond)

	// Simulate Leader Failover
	failedLeader := leader
	logger.Printf("\n--- FAILOVER SIMULATION: Shutting down Leader %s (%s) ---", failedLeader.ID(), failedLeader.Model())
	for _, n := range nodes {
		if n.ID() != failedLeader.ID() {
			n.Transport().Disconnect(failedLeader.Transport().LocalAddr())
			failedLeader.Transport().Disconnect(n.Transport().LocalAddr())
		}
	}
	if err := failedLeader.Shutdown(); err != nil {
		logger.Printf("[FAILOVER] warning shutting down %s: %v", failedLeader.ID(), err)
	}

	surviving := make([]*raftnode.Node, 0, len(nodes)-1)
	for _, n := range nodes {
		if n.ID() != failedLeader.ID() {
			surviving = append(surviving, n)
		}
	}

	newLeader, err := waitForLeader(surviving, 10*time.Second)
	if err != nil {
		logger.Fatalf("re-election after failover failed: %v", err)
	}
	logger.Printf("[ELECTION | FAILOVER] New Leader elected: %s (provider=%s, model=%s) — switched LLM backend!",
		newLeader.ID(), newLeader.Provider(), newLeader.Model())

	// Read Step 1 from the new Leader's replicated FSM state
	replicated := newLeader.Entries()
	if len(replicated) == 0 {
		logger.Fatalf("expected Step 1 in new leader %s FSM state, got empty log", newLeader.ID())
	}
	priorState := fmt.Sprintf("Step %d (committed by %s/%s): %s",
		replicated[0].StepIndex, replicated[0].LeaderID, replicated[0].ModelName, replicated[0].Proposal)

	// Step 2: Build on Step 1's committed state
	step2Task := "Using the committed state from Step 1, explain what happens if 2 nodes fail simultaneously, and what happens if a 3rd node subsequently fails."
	logger.Println("\n--- STEP 2: Dependent Reasoning on Replicated FSM State ---")
	entry2, err := newLeader.ProposeAndCommit(ctx, 2, step2Task, priorState)
	if err != nil {
		logger.Fatalf("Step 2 failed: %v", err)
	}

	time.Sleep(300 * time.Millisecond)

	// Print final replicated FSM summary
	logger.Println("\n======================================================================")
	logger.Println("  FINAL REPLICATED FSM LOG SUMMARY")
	logger.Println("======================================================================")
	for _, e := range newLeader.Entries() {
		logger.Printf("Step %d | Leader=%s | Model=%s | Approvals=%v",
			e.StepIndex, e.LeaderID, e.ModelName, e.ApprovingNodes)
	}
	logger.Printf("Completed: Step 1 by %s (%s), Step 2 by %s (%s).",
		entry1.LeaderID, entry1.ModelName, entry2.LeaderID, entry2.ModelName)
}

func loadConfig(path string) (AppConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return AppConfig{}, err
	}
	var cfg AppConfig
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return AppConfig{}, err
	}
	return cfg, nil
}

func waitForLeader(nodes []*raftnode.Node, timeout time.Duration) (*raftnode.Node, error) {
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		for _, n := range nodes {
			if n.IsLeader() {
				return n, nil
			}
		}
		time.Sleep(50 * time.Millisecond)
	}
	return nil, fmt.Errorf("timed out after %s waiting for leader election", timeout)
}

func loadDotEnv(path string) {
	data, err := os.ReadFile(path)
	if err != nil {
		return
	}
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		key, val, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		key = strings.TrimSpace(key)
		val = strings.Trim(strings.TrimSpace(val), `"'`)
		if key != "" && os.Getenv(key) == "" {
			_ = os.Setenv(key, val)
		}
	}
}
