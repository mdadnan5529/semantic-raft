# Semantic Raft

A runnable Go prototype demonstrating **Semantic Raft** — a fault-tolerant, multi-agent LLM consensus cluster combining [`hashicorp/raft`](https://github.com/hashicorp/raft) for deterministic leader election and log replication with an HTTP RPC layer (`POST /semantic/verify`) for blind semantic quorum validation.

## Architecture

```
semantic-raft/
├── cmd/cluster/main.go       # 3-node bootstrap, multi-step workflow, failover simulation
├── internal/llm/
│   ├── client.go             # OpenAI-compatible /v1/chat/completions client + 429 retry/backoff
│   └── mock.go               # Completer interface + offline MockClient for demos/tests
├── internal/raftnode/
│   ├── types.go              # SemanticLogEntry, VerifyRequest, VerifyResponse
│   ├── fsm.go                # hashicorp/raft FSM storing committed SemanticLogEntry items
│   └── node.go               # Raft node, StorageBundle abstraction, /semantic/verify HTTP RPC
├── config.yaml               # Heterogeneous 3-node cluster config (OpenRouter, Groq, Ollama)
└── .env.example              # API key environment variable template
```

### 3-Phase Consensus Flow

1. **Phase 1 — Leader Proposal:** The Raft-elected leader calls its assigned LLM to solve the current reasoning step and produce a candidate answer.
2. **Phase 2 — Blind Semantic Verification:** Before calling `raft.Apply()`, the leader broadcasts the task and candidate answer to all followers via `POST /semantic/verify`. Each follower independently evaluates correctness using its own LLM and returns strict JSON: `{"valid": true/false, "reason": "..."}`.
3. **Phase 3 — Semantic Quorum Commit:** Only if a strict majority (`N/2 + 1`) approves does the leader commit the `SemanticLogEntry` (step index, leader ID, model name, proposal, approving nodes) to the Raft FSM log. Otherwise the entry is rejected and state pollution is prevented.

## Quick Start (One Command)

### Option A: Offline Demo (no API keys required)

Run the full 3-node cluster, Raft election, blind verification, leader failover, and Step 2 dependent reasoning immediately:

```bash
go run ./cmd/cluster -mock
```

### Option B: Live Multi-Provider Cluster

1. Copy `.env.example` to `.env` and export the API keys for the providers you want to use (Ollama runs locally with no key):
   ```bash
   cp .env.example .env
   set -a && source .env && set +a
   ```
2. Edit `config.yaml` to mix any OpenAI-compatible backends across `node-1`, `node-2`, and `node-3`:
   - **OpenRouter:** `https://openrouter.ai/api/v1` (e.g. `nvidia/nemotron-3-ultra-550b-a55b:free`, `z-ai/glm-5.3:free`, `google/gemma-4-31b-it:free`)
   - **Groq:** `https://api.groq.com/openai/v1` (e.g. `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`)
   - **Local Ollama:** `http://localhost:11434/v1` (e.g. `llama3.2:latest`)
3. Run the cluster:
   ```bash
   go run ./cmd/cluster -config config.yaml
   ```

## Failover Simulation

After **Step 1** commits and replicates across the 3 nodes:
1. The demo shuts down the elected leader and disconnects its transport.
2. Surviving nodes detect missed heartbeats and elect a new leader (switching to the new leader's underlying LLM backend).
3. **Step 2** reads Step 1's committed state from the new leader's replicated FSM log and continues seamlessly.
