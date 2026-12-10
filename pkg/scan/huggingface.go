package scan

// Provider: Hugging Face Inference API
// Docs: https://huggingface.co/docs/api-inference/quicktour
//       https://huggingface.co/docs/huggingface_hub/guides/inference
// Last verified: 2026-02-28
// Free tier: 300 calls/hour/token (resets hourly)
// Auth: Authorization: Bearer (standard)
// Discovery: HF Hub API (NOT /v1/models — that has 100k+ models)
//   GET https://huggingface.co/api/models?pipeline_tag=text-generation&inference=warm&gated=false&limit=50
// Special: 503 + "loading" = cold start; wait estimated_time and retry SAME provider
// Note: Only models supporting /v1/chat/completions are in catalog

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

// HuggingFaceScanner uses the HF Hub API to find warm, non-gated chat models.
type HuggingFaceScanner struct {
	Client *http.Client
}

type hfModel struct {
	ModelID     string   `json:"modelId"`
	ID          string   `json:"id"` // alias
	Gated       bool     `json:"gated"`
	Tags        []string `json:"tags"`
	PipelineTag string   `json:"pipeline_tag"`
}

const hfHubBase = "https://huggingface.co/api/models"

func (s *HuggingFaceScanner) ScanFreeModels(ctx context.Context, cfg config.ProviderConfig) ([]catalog.CatalogEntry, error) {
	// Use Hub API with filters for warm, non-gated text-generation models
	filters := cfg.Discovery.HubAPIFilters
	if filters == "" {
		filters = "pipeline_tag=text-generation&inference=warm&gated=false&limit=50"
	}
	url := hfHubBase + "?" + filters
	log.Printf("debug: HuggingFaceScanner: scanning URL=%s filters=%s", url, filters)

	apiKey := cfg.ResolvedAPIKey()
	log.Printf("debug: HuggingFaceScanner: resolved api_key=%v", apiKey != "")

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, fmt.Errorf("building hf request: %w", err)
	}
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}

	resp, err := s.Client.Do(req)
	if err != nil {
		log.Printf("debug: HuggingFaceScanner: %s hub request error: %v", cfg.ID, err)
		return nil, fmt.Errorf("hf hub request: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		log.Printf("debug: HuggingFaceScanner: %s reading response error: %v", cfg.ID, err)
		return nil, fmt.Errorf("reading hf response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		log.Printf("debug: HuggingFaceScanner: %s hub status %d body=%s", cfg.ID, resp.StatusCode, string(body)[:200])
		return nil, fmt.Errorf("hf hub: status %d: %s", resp.StatusCode, body)
	}

	log.Printf("debug: HuggingFaceScanner: %s response body size=%d first 200 chars=%s", cfg.ID, len(body), string(body)[:200])

	var models []hfModel
	if err := json.Unmarshal(body, &models); err != nil {
		log.Printf("debug: HuggingFaceScanner: %s parsing error: %v", cfg.ID, err)
		return nil, fmt.Errorf("parsing hf models: %w", err)
	}

	log.Printf("debug: HuggingFaceScanner: %s parsed %d models", cfg.ID, len(models))

	var entries []catalog.CatalogEntry
	for i, m := range models {
		id := m.ModelID
		if id == "" {
			id = m.ID
		}
		if id == "" || m.Gated {
			log.Printf("debug: HuggingFaceScanner: %s model[%d] gated or empty id skipped", cfg.ID, i)
			continue
		}
		// Only include models that support the chat completions endpoint
		if !hasTextGenTag(m.Tags) && m.PipelineTag != "text-generation" {
			log.Printf("debug: HuggingFaceScanner: %s model %s no text-generation tag skipped", cfg.ID, id)
			continue
		}

		entries = append(entries, catalog.CatalogEntry{
			ProviderID:     cfg.ID,
			ModelID:        id,
			IsFree:         true,
			TierType:       "free",
			DiscoveredAt:   time.Now(),
			LastVerifiedAt: time.Now(),
			Metadata: map[string]any{
				"pipeline_tag": m.PipelineTag,
			},
		})
		log.Printf("debug: HuggingFaceScanner: %s added entry: provider=%s model=%s", cfg.ID, cfg.ID, id)
	}
	log.Printf("debug: HuggingFaceScanner: %s total entries=%d", cfg.ID, len(entries))
	return entries, nil
}

func hasTextGenTag(tags []string) bool {
	for _, t := range tags {
		if strings.EqualFold(t, "text-generation") || strings.EqualFold(t, "conversational") {
			return true
		}
	}
	return false
}
