package scan

// Provider: Groq
// Docs: https://console.groq.com/docs/models
//       https://console.groq.com/docs/rate-limits
// Last verified: 2026-02-28
// Free tier: all listed models are free on developer tier
// Auth: Authorization: Bearer (standard)
// Special headers: none; per-model RPM/TPM/TPD limits
// Note: No Retry-After header; use exponential backoff
// Note: x-ratelimit-reset-* headers use Go duration strings ("1m0s", "6.566s")

import (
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
)

// GroqScanner discovers free models on Groq.
// All models returned by the API are free on the developer tier.
type GroqScanner struct {
	Client *http.Client
}

type groqModelsResponse struct {
	Object string `json:"object"`
	Data   []struct {
		ID      string `json:"id"`
		Object  string `json:"object"`
		Created int64  `json:"created"`
		OwnedBy string `json:"owned_by"`
		// context_window may be present in some responses
		ContextWindow int `json:"context_window"`
	} `json:"data"`
}

func (s *GroqScanner) ScanFreeModels(ctx context.Context, cfg config.ProviderConfig) ([]catalog.CatalogEntry, error) {
	log.Printf("debug: GroqScanner: scanning provider=%s base_url=%s", cfg.ID, cfg.BaseURL)

	endpoint := cfg.Discovery.ModelsEndpoint
	if endpoint == "" {
		endpoint = "/openai/v1/models"
	}
	// Groq's models endpoint uses a different path from the base URL
	baseURL := strings.TrimRight(cfg.BaseURL, "/")
	// If base_url already contains /openai/v1, strip duplicated prefix
	url := baseURL + "/models"
	if strings.Contains(endpoint, "/openai/v1") {
		url = "https://api.groq.com" + endpoint
	}
	log.Printf("debug: GroqScanner: url=%s", url)

	req, err := makeRequest(ctx, url, cfg)
	if err != nil {
		return nil, err
	}

	resp, err := s.Client.Do(req)
	if err != nil {
		log.Printf("debug: GroqScanner: models request error: %v", err)
		return nil, fmt.Errorf("groq models request: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		log.Printf("debug: GroqScanner: reading response error: %v", err)
		return nil, fmt.Errorf("reading groq response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		log.Printf("debug: GroqScanner: models status %d body=%s", resp.StatusCode, string(body)[:200])
		return nil, fmt.Errorf("groq models: status %d: %s", resp.StatusCode, body)
	}

	log.Printf("debug: GroqScanner: response body size=%d", len(body))

	var gr groqModelsResponse
	if err := json.Unmarshal(body, &gr); err != nil {
		log.Printf("debug: GroqScanner: parsing error: %v", err)
		return nil, fmt.Errorf("parsing groq models: %w", err)
	}

	log.Printf("debug: GroqScanner: parsed %d model entries", len(gr.Data))

	var entries []catalog.CatalogEntry
	for _, m := range gr.Data {
		// Skip speech, embedding and safety-classifier models
		if isNonChatModel(m.ID) {
			log.Printf("debug: GroqScanner: skipping non-chat model: %s", m.ID)
			continue
		}
		log.Printf("debug: GroqScanner: adding entry: model_id=%s context_window=%d", m.ID, m.ContextWindow)
		entries = append(entries, catalog.CatalogEntry{
			ProviderID:     cfg.ID,
			ModelID:        m.ID,
			IsFree:         true,
			TierType:       "free",
			ContextWindow:  m.ContextWindow,
			DiscoveredAt:   time.Now(),
			LastVerifiedAt: time.Now(),
		})
	}
	log.Printf("debug: GroqScanner: total entries=%d", len(entries))
	return entries, nil
}
