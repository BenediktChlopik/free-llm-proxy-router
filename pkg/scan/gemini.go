package scan

// Provider: Google AI Studio (Gemini)
// Docs: https://ai.google.dev/gemini-api/docs/models
//       https://ai.google.dev/gemini-api/docs/rate-limits
// Last verified: 2026-02-28
// Free tier: available per model (RPM/TPM/RPD/IPM per model); limits cut Dec 2025
// Auth: x-goog-api-key header (NOT Authorization: Bearer)
// Discovery: GET /v1beta/models (different base URL from inference)
// Note: supportedGenerationMethods must include "generateContent"
// Note: RPD resets at midnight Pacific Time

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/config"
)

// GeminiScanner discovers chat-capable free models from Google AI Studio.
type GeminiScanner struct {
	Client *http.Client
}

type geminiModelsResponse struct {
	Models        []geminiModel `json:"models"`
	NextPageToken string        `json:"nextPageToken"`
}

type geminiModel struct {
	Name                       string   `json:"name"` // "models/gemini-1.5-flash"
	BaseModelID                string   `json:"baseModelId"`
	Version                    string   `json:"version"`
	DisplayName                string   `json:"displayName"`
	Description                string   `json:"description"`
	InputTokenLimit            int      `json:"inputTokenLimit"`
	OutputTokenLimit           int      `json:"outputTokenLimit"`
	SupportedGenerationMethods []string `json:"supportedGenerationMethods"`
}

// geminiDiscoveryBase is the discovery endpoint (different from inference base URL).
const geminiDiscoveryBase = "https://generativelanguage.googleapis.com"

func (s *GeminiScanner) ScanFreeModels(ctx context.Context, cfg config.ProviderConfig) ([]catalog.CatalogEntry, error) {
	// Use the discovery endpoint from config or the default
	discoveryURL := geminiDiscoveryBase + "/v1beta/models"
	if cfg.Discovery.ModelsEndpoint != "" {
		discoveryURL = cfg.Discovery.ModelsEndpoint
	}
	log.Printf("debug: GeminiScanner: scanning discovery URL=%s", discoveryURL)

	// The key goes in the x-goog-api-key header, never the URL: Go's
	// *url.Error includes the full URL, and scan errors are logged.
	// Use ResolvedAPIKey so dotenv-loaded values are picked up.
	apiKey := cfg.ResolvedAPIKey()
	log.Printf("debug: GeminiScanner: resolved api_key=%v", apiKey != "")

	var allModels []geminiModel
	pageToken := ""

	for {
		reqURL := discoveryURL
		if pageToken != "" {
			reqURL += "?pageToken=" + url.QueryEscape(pageToken)
		}

		req, err := http.NewRequestWithContext(ctx, http.MethodGet, reqURL, nil)
		if err != nil {
			return nil, fmt.Errorf("building gemini request: %w", err)
		}
		if apiKey != "" {
			req.Header.Set("x-goog-api-key", apiKey)
		}

		resp, err := s.Client.Do(req)
		if err != nil {
			log.Printf("debug: GeminiScanner: %s models request error: %v", cfg.ID, err)
			return nil, fmt.Errorf("gemini models request: %w", err)
		}

		body, err := io.ReadAll(resp.Body)
		resp.Body.Close()
		if err != nil {
			log.Printf("debug: GeminiScanner: %s reading response error: %v", cfg.ID, err)
			return nil, fmt.Errorf("reading gemini response: %w", err)
		}
		if resp.StatusCode != http.StatusOK {
			log.Printf("debug: GeminiScanner: %s models status %d body=%s", cfg.ID, resp.StatusCode, string(body[:min(len(body), 200)]))
			return nil, fmt.Errorf("gemini models: status %d: %s", resp.StatusCode, body)
		}

		log.Printf("debug: GeminiScanner: %s response body size=%d first 200 chars=%s", cfg.ID, len(body), string(body[:min(len(body), 200)]))

		var gr geminiModelsResponse
		if err := json.Unmarshal(body, &gr); err != nil {
			log.Printf("debug: GeminiScanner: %s parsing error: %v", cfg.ID, err)
			return nil, fmt.Errorf("parsing gemini models: %w", err)
		}

		log.Printf("debug: GeminiScanner: %s parsed %d models from response", cfg.ID, len(gr.Models))
		allModels = append(allModels, gr.Models...)
		if gr.NextPageToken == "" {
			break
		}
		pageToken = gr.NextPageToken
	}

	log.Printf("debug: GeminiScanner: %s total models collected=%d", cfg.ID, len(allModels))

	var entries []catalog.CatalogEntry
	for i, m := range allModels {
		if !supportsGenerateContent(m.SupportedGenerationMethods) {
			log.Printf("debug: GeminiScanner: %s model[%d] %s unsupported generation methods %v",
				cfg.ID, i, m.Name, m.SupportedGenerationMethods)
			continue
		}
		// Normalise the model ID: strip "models/" prefix
		modelID := strings.TrimPrefix(m.Name, "models/")
		if modelID == "" {
			log.Printf("debug: GeminiScanner: %s model[%d] empty modelID after prefix strip", cfg.ID, i)
			continue
		}
		// Skip paid-only and non-chat models (image, music, speech, robotics…)
		if isGeminiPaidOnly(modelID) || isNonChatModel(modelID) {
			log.Printf("debug: GeminiScanner: %s model %s paid-only or non-chat", cfg.ID, modelID)
			continue
		}

		contextWindow := m.InputTokenLimit
		entries = append(entries, catalog.CatalogEntry{
			ProviderID:     cfg.ID,
			ModelID:        modelID,
			IsFree:         true,
			TierType:       "free",
			ContextWindow:  contextWindow,
			DiscoveredAt:   time.Now(),
			LastVerifiedAt: time.Now(),
		})
		log.Printf("debug: GeminiScanner: %s added entry: provider=%s model=%s context_window=%d",
			cfg.ID, cfg.ID, modelID, contextWindow)
	}
	log.Printf("debug: GeminiScanner: %s total entries=%d", cfg.ID, len(entries))
	return entries, nil
}

func supportsGenerateContent(methods []string) bool {
	for _, m := range methods {
		if m == "generateContent" {
			return true
		}
	}
	return false
}

// isGeminiPaidOnly returns true for model IDs that require billing.
// This is a conservative heuristic; run free-llm-scan probe to confirm.
func isGeminiPaidOnly(modelID string) bool {
	lower := strings.ToLower(modelID)
	for _, skip := range []string{"ultra", "bison", "gecko"} {
		if strings.Contains(lower, skip) {
			return true
		}
	}
	return false
}
