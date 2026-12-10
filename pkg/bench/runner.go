package bench

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"time"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/config"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/strategy"
)

// BenchPrompt is a single benchmark prompt.
type BenchPrompt struct {
	Name    string
	Message string
}

// DefaultPrompts are the standard benchmark prompts.
var DefaultPrompts = []BenchPrompt{
	{Name: "simple_qa", Message: "What is the capital of France?"},
	{Name: "math", Message: "What is 23 * 47?"},
	{Name: "code", Message: "Write a Go function that reverses a string."},
	{Name: "reasoning", Message: "If a train travels at 60mph for 2 hours, how far does it go? Show your reasoning."},
}

// Runner runs benchmarks across all strategies and models.
type Runner struct {
	Cfg        *config.Config
	Catalog    *catalog.Catalog
	Strategies []strategy.Strategy
	Prompts    []BenchPrompt
	Client     *http.Client
}

// Run executes the benchmark and returns all metrics.
func (r *Runner) Run(ctx context.Context) ([]BenchMetrics, error) {
	log.Printf("debug: bench: Run: %d strategies, %d prompts", len(r.Strategies), len(r.Prompts))
	if len(r.Prompts) == 0 {
		r.Prompts = DefaultPrompts
		log.Printf("debug: bench: using default prompts (%d)", len(DefaultPrompts))
	}

	var results []BenchMetrics
	entries := r.Catalog.FreeEntries()
	log.Printf("debug: bench: %d free catalog entries", len(entries))

	for _, strat := range r.Strategies {
		log.Printf("bench: running strategy %s", strat.Name())

		stratReq := strategy.Request{
			Messages:  []map[string]any{{"role": "user", "content": "benchmark"}},
			MaxTokens: 256,
		}
		ranked := strat.Rank(stratReq, entries, nil)
		log.Printf("debug: bench: strategy %s ranked %d candidates", strat.Name(), len(ranked))
		if len(ranked) == 0 {
			log.Printf("bench: no models for strategy %s", strat.Name())
			continue
		}

		// Test top-3 models per strategy
		tested := 0
		for _, r2 := range ranked {
			if tested >= 3 {
				break
			}
			provCfg := r.findProvider(r2.ProviderID)
			if provCfg == nil {
				log.Printf("debug: bench: strategy %s model %s/%s: no provider config found, skipping", strat.Name(), r2.ProviderID, r2.ModelID)
				continue
			}
			log.Printf("debug: bench: strategy %s testing model %s/%s", strat.Name(), r2.ProviderID, r2.ModelID)

			for _, prompt := range r.Prompts {
				log.Printf("debug: bench: strategy %s model %s/%s prompt %s", strat.Name(), r2.ProviderID, r2.ModelID, prompt.Name)
				m := r.benchOne(ctx, *provCfg, r2.ModelID, strat.Name(), prompt)
				results = append(results, m)
				log.Printf("debug: bench: strategy %s model %s/%s prompt %s: status=%d success=%v ttft=%v total=%v",
					strat.Name(), r2.ProviderID, r2.ModelID, prompt.Name, m.StatusCode, m.Success, m.TTFT, m.TotalDuration)
			}
			tested++
		}
	}
	log.Printf("debug: bench: Run complete: %d results", len(results))
	return results, nil
}

func (r *Runner) benchOne(ctx context.Context, cfg config.ProviderConfig, modelID, stratName string, prompt BenchPrompt) BenchMetrics {
	log.Printf("debug: bench: benchOne: provider=%s model=%s strategy=%s prompt=%s endpoint=%s",
		cfg.ID, modelID, stratName, prompt.Name, strings.TrimRight(cfg.BaseURL, "/")+"/chat/completions")

	endpoint := strings.TrimRight(cfg.BaseURL, "/") + "/chat/completions"

	payload := map[string]any{
		"model":      modelID,
		"max_tokens": 256,
		"messages":   []map[string]any{{"role": "user", "content": prompt.Message}},
	}
	if cfg.NativeFeatures.ServiceTier != "" {
		payload["service_tier"] = cfg.NativeFeatures.ServiceTier
		log.Printf("debug: bench: benchOne: service_tier=%s", cfg.NativeFeatures.ServiceTier)
	}

	data, _ := json.Marshal(payload)
	log.Printf("debug: bench: benchOne: request body=%s", string(data))

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(data))
	if err != nil {
		log.Printf("debug: bench: benchOne: failed to build request: %v", err)
		return BenchMetrics{
			ProviderID: cfg.ID, ModelID: modelID, StrategyName: stratName,
			ErrorMsg: err.Error(),
		}
	}
	req.Header.Set("Content-Type", "application/json")
	h, v := cfg.ResolvedAuth()
	if v != "" && v != "Bearer " {
		req.Header.Set(h, v)
		log.Printf("debug: bench: benchOne: auth header set")
	}
	for k, val := range cfg.ExtraHeaders {
		req.Header.Set(k, val)
		log.Printf("debug: bench: benchOne: extra header %s=%s", k, val)
	}

	start := time.Now()
	resp, err := r.Client.Do(req)
	ttft := time.Since(start)
	if err != nil {
		log.Printf("debug: bench: benchOne: request failed after %v: %v", ttft, err)
		return BenchMetrics{
			ProviderID: cfg.ID, ModelID: modelID, StrategyName: stratName,
			TTFT: ttft, ErrorMsg: err.Error(),
		}
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(resp.Body)
	totalDur := time.Since(start)

	log.Printf("debug: bench: benchOne: response status=%d body_size=%d total_duration=%v", resp.StatusCode, len(body), totalDur)

	m := BenchMetrics{
		ProviderID:    cfg.ID,
		ModelID:       modelID,
		StrategyName:  stratName,
		TTFT:          ttft,
		TotalDuration: totalDur,
		StatusCode:    resp.StatusCode,
		Success:       resp.StatusCode == http.StatusOK,
	}

	if resp.StatusCode == http.StatusOK {
		var parsed struct {
			Usage struct {
				PromptTokens     int `json:"prompt_tokens"`
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
			// DeepSeek R1 includes reasoning tokens
			Choices []struct {
				Message struct {
					ReasoningContent string `json:"reasoning_content"`
				} `json:"message"`
			} `json:"choices"`
		}
		if json.Unmarshal(body, &parsed) == nil {
			m.PromptTokens = parsed.Usage.PromptTokens
			m.CompletionTokens = parsed.Usage.CompletionTokens
			log.Printf("debug: bench: benchOne: usage prompt_tokens=%d completion_tokens=%d", m.PromptTokens, m.CompletionTokens)
			// Count reasoning tokens from DeepSeek R1
			if len(parsed.Choices) > 0 {
				rc := parsed.Choices[0].Message.ReasoningContent
				if rc != "" {
					m.ReasoningTokens = len(rc) / 4 // rough token estimate
					log.Printf("debug: bench: benchOne: reasoning_tokens=%d", m.ReasoningTokens)
				}
			}
		}
	} else {
		m.ErrorMsg = fmt.Sprintf("status %d: %s", resp.StatusCode, body)
		log.Printf("debug: bench: benchOne: error response: %s", m.ErrorMsg)
	}
	return m
}

func (r *Runner) findProvider(id string) *config.ProviderConfig {
	for i := range r.Cfg.Providers {
		if r.Cfg.Providers[i].ID == id && r.Cfg.Providers[i].Enabled {
			return &r.Cfg.Providers[i]
		}
	}
	return nil
}
