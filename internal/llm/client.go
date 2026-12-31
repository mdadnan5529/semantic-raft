package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// ProviderConfig holds the connection settings for an OpenAI-compatible backend.
type ProviderConfig struct {
	Provider       string
	BaseURL        string
	APIKey         string
	Model          string
	MaxRetries     int
	InitialBackoff time.Duration
	Timeout        time.Duration
}

// Message represents a single chat message.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// ChatRequest is sent to /v1/chat/completions.
type ChatRequest struct {
	Model          string          `json:"model"`
	Messages       []Message       `json:"messages"`
	Temperature    *float64        `json:"temperature,omitempty"`
	ResponseFormat *ResponseFormat `json:"response_format,omitempty"`
}

// ResponseFormat requests structured JSON output when supported by the provider.
type ResponseFormat struct {
	Type string `json:"type"`
}

// ChatResponse models the standard OpenAI-compatible completion response.
type ChatResponse struct {
	ID      string   `json:"id"`
	Model   string   `json:"model"`
	Choices []Choice `json:"choices"`
	Error   *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error,omitempty"`
}

// Choice holds a generated message choice.
type Choice struct {
	Index   int     `json:"index"`
	Message Message `json:"message"`
}

// Client is a unified OpenAI-compatible LLM client with retry/backoff and 429 handling.
type Client struct {
	cfg        ProviderConfig
	httpClient *http.Client
}

// NewClient creates a new LLM client for the given provider configuration.
func NewClient(cfg ProviderConfig) *Client {
	if cfg.MaxRetries <= 0 {
		cfg.MaxRetries = 4
	}
	if cfg.InitialBackoff <= 0 {
		cfg.InitialBackoff = 1 * time.Second
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 30 * time.Second
	}
	cfg.BaseURL = strings.TrimRight(cfg.BaseURL, "/")
	return &Client{
		cfg: cfg,
		httpClient: &http.Client{
			Timeout: cfg.Timeout,
		},
	}
}

// Model returns the configured model name.
func (c *Client) Model() string { return c.cfg.Model }

// Provider returns the configured provider label.
func (c *Client) Provider() string { return c.cfg.Provider }

// BaseURL returns the configured API base URL.
func (c *Client) BaseURL() string { return c.cfg.BaseURL }

// Chat sends a chat completion request with exponential backoff on HTTP 429 and transient errors.
func (c *Client) Chat(ctx context.Context, messages []Message, opts ...Option) (string, error) {
	reqBody := ChatRequest{
		Model:    c.cfg.Model,
		Messages: messages,
	}
	for _, opt := range opts {
		opt(&reqBody)
	}

	payload, err := json.Marshal(reqBody)
	if err != nil {
		return "", fmt.Errorf("marshal chat request: %w", err)
	}

	endpoint := c.cfg.BaseURL + "/chat/completions"
	// If the user configured a bare host or /v1 already, avoid double /v1/v1
	if !strings.HasSuffix(c.cfg.BaseURL, "/v1") && !strings.Contains(c.cfg.BaseURL, "/api/v1") {
		endpoint = c.cfg.BaseURL + "/v1/chat/completions"
	}

	var lastErr error
	for attempt := 0; attempt <= c.cfg.MaxRetries; attempt++ {
		if attempt > 0 {
			wait := c.backoffDuration(attempt, lastErr)
			select {
			case <-ctx.Done():
				return "", fmt.Errorf("llm request canceled while backing off: %w", ctx.Err())
			case <-time.After(wait):
			}
		}

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(payload))
		if err != nil {
			return "", fmt.Errorf("create http request: %w", err)
		}
		req.Header.Set("Content-Type", "application/json")
		if c.cfg.APIKey != "" {
			req.Header.Set("Authorization", "Bearer "+c.cfg.APIKey)
		}
		if strings.EqualFold(c.cfg.Provider, "openrouter") {
			req.Header.Set("HTTP-Referer", "https://github.com/mdadnan5529/semantic-raft")
			req.Header.Set("X-Title", "Semantic Raft")
		}

		resp, err := c.httpClient.Do(req)
		if err != nil {
			lastErr = fmt.Errorf("http call failed (attempt %d): %w", attempt+1, err)
			continue
		}

		body, readErr := io.ReadAll(resp.Body)
		resp.Body.Close()
		if readErr != nil {
			lastErr = fmt.Errorf("read response body (attempt %d): %w", attempt+1, readErr)
			continue
		}

		if resp.StatusCode == http.StatusTooManyRequests {
			retryAfter := parseRetryAfter(resp.Header.Get("Retry-After"))
			lastErr = &rateLimitError{
				retryAfter: retryAfter,
				message:    fmt.Sprintf("HTTP 429 rate limited by %s (%s): %s", c.cfg.Provider, c.cfg.Model, truncate(string(body), 240)),
			}
			continue
		}

		if resp.StatusCode >= 500 && resp.StatusCode <= 599 {
			lastErr = fmt.Errorf("transient HTTP %d from %s: %s", resp.StatusCode, c.cfg.Provider, truncate(string(body), 240))
			continue
		}

		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			return "", fmt.Errorf("HTTP %d from %s (%s): %s", resp.StatusCode, c.cfg.Provider, c.cfg.Model, truncate(string(body), 300))
		}

		var chatResp ChatResponse
		if err := json.Unmarshal(body, &chatResp); err != nil {
			return "", fmt.Errorf("decode chat response: %w (body: %s)", err, truncate(string(body), 240))
		}
		if chatResp.Error != nil && chatResp.Error.Message != "" {
			return "", fmt.Errorf("provider error from %s: %s", c.cfg.Provider, chatResp.Error.Message)
		}
		if len(chatResp.Choices) == 0 {
			return "", fmt.Errorf("empty choices from %s (%s)", c.cfg.Provider, c.cfg.Model)
		}
		return strings.TrimSpace(chatResp.Choices[0].Message.Content), nil
	}

	return "", fmt.Errorf("exhausted %d retries for %s (%s): %w", c.cfg.MaxRetries, c.cfg.Provider, c.cfg.Model, lastErr)
}

// Option customizes a ChatRequest.
type Option func(*ChatRequest)

// WithTemperature sets the sampling temperature.
func WithTemperature(t float64) Option {
	return func(r *ChatRequest) {
		r.Temperature = &t
	}
}

// WithJSONFormat requests a JSON object response format.
func WithJSONFormat() Option {
	return func(r *ChatRequest) {
		r.ResponseFormat = &ResponseFormat{Type: "json_object"}
	}
}

type rateLimitError struct {
	retryAfter time.Duration
	message    string
}

func (e *rateLimitError) Error() string { return e.message }

func (c *Client) backoffDuration(attempt int, lastErr error) time.Duration {
	var rle *rateLimitError
	if errors.As(lastErr, &rle) && rle.retryAfter > 0 {
		return rle.retryAfter
	}
	factor := math.Pow(2, float64(attempt-1))
	d := time.Duration(float64(c.cfg.InitialBackoff) * factor)
	if d > 30*time.Second {
		d = 30 * time.Second
	}
	return d
}

func parseRetryAfter(val string) time.Duration {
	val = strings.TrimSpace(val)
	if val == "" {
		return 0
	}
	if secs, err := strconv.Atoi(val); err == nil && secs > 0 {
		return time.Duration(secs) * time.Second
	}
	if t, err := http.ParseTime(val); err == nil {
		if d := time.Until(t); d > 0 {
			return d
		}
	}
	return 0
}

func truncate(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return s[:max] + "..."
}
