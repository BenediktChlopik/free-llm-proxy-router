package scan

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/config"
)

// RefreshDiff is the structured output from an LLM-powered catalog refresh.
// The LLM returns a diff, never a full replacement of the catalog.
type RefreshDiff struct {
	// Changed is a list of entries whose free status has changed.
	Changed []catalog.CatalogEntry `json:"changed"`
	// Added is a list of newly discovered free models.
	Added []catalog.CatalogEntry `json:"added"`
	// RemovedConfidence is a list of models the LLM thinks may no longer be free.
	// These are flagged for human review — NOT auto-deleted.
	RemovedConfidence []RemovedEntry `json:"removed_confidence"`
}

// RemovedEntry flags a model for human review (not auto-deleted).
type RemovedEntry struct {
	ProviderID string  `json:"provider_id"`
	ModelID    string  `json:"model_id"`
	Confidence float64 `json:"confidence"` // 0.0–1.0 that it's no longer free
	Reason     string  `json:"reason"`
}

// LLMRefresher uses an LLM to diff the catalog against live provider information.
type LLMRefresher struct {
	Client     *http.Client
	PromptFile string
	Cfg        *config.RefreshConfig
}

// Refresh calls the configured LLM with the refresh prompt, parses the diff,
// and merges it conservatively into the existing catalog.
func (r *LLMRefresher) Refresh(ctx context.Context, cat *catalog.Catalog, providers []config.ProviderConfig) (*RefreshDiff, error) {
	log.Printf("debug: scan: LLMRefresher.Refresh: catalog has %d entries, %d providers", len(cat.Entries), len(providers))
	prompt, err := r.buildPrompt(cat)
	if err != nil {
		return nil, fmt.Errorf("building refresh prompt: %w", err)
	}
	log.Printf("debug: scan: LLMRefresher.Refresh: prompt length=%d", len(prompt))

	// Find the configured refresh provider
	var refreshProvider config.ProviderConfig
	found := false
	for _, p := range providers {
		if p.ID == r.Cfg.Provider {
			refreshProvider = p
			found = true
			break
		}
	}
	if !found {
		return nil, fmt.Errorf("refresh provider %q not found in config", r.Cfg.Provider)
	}
	log.Printf("debug: scan: LLMRefresher.Refresh: using provider=%s model=%s", refreshProvider.ID, r.Cfg.Model)

	// Call the LLM
	response, err := r.callLLM(ctx, refreshProvider, r.Cfg.Model, prompt)
	if err != nil {
		log.Printf("debug: scan: LLMRefresher.Refresh: callLLM error: %v", err)
		return nil, fmt.Errorf("calling refresh LLM: %w", err)
	}
	log.Printf("debug: scan: LLMRefresher.Refresh: LLM response length=%d", len(response))

	// Parse the diff from the response
	diff, err := parseDiff(response)
	if err != nil {
		log.Printf("debug: scan: LLMRefresher.Refresh: parseDiff error: %v", err)
		return nil, fmt.Errorf("parsing refresh diff: %w", err)
	}

	log.Printf("debug: scan: LLMRefresher.Refresh: diff changed=%d added=%d removed_confidence=%d",
		len(diff.Changed), len(diff.Added), len(diff.RemovedConfidence))
	return diff, nil
}

// MergeDiff applies a RefreshDiff to a catalog conservatively:
// - Changed entries are updated
// - Added entries are appended
// - RemovedConfidence entries are flagged for reverification, NOT deleted
func MergeDiff(cat *catalog.Catalog, diff *RefreshDiff) {
	log.Printf("debug: scan: MergeDiff: catalog has %d entries before merge", len(cat.Entries))
	for _, changed := range diff.Changed {
		found := false
		for i := range cat.Entries {
			if cat.Entries[i].ProviderID == changed.ProviderID &&
				cat.Entries[i].ModelID == changed.ModelID {
				log.Printf("debug: scan: MergeDiff: updating existing entry: provider=%s model=%s", changed.ProviderID, changed.ModelID)
				cat.Entries[i] = changed
				found = true
				break
			}
		}
		if !found {
			log.Printf("debug: scan: MergeDiff: adding new entry from changed: provider=%s model=%s", changed.ProviderID, changed.ModelID)
			cat.Entries = append(cat.Entries, changed)
		}
	}

	for _, added := range diff.Added {
		if cat.Find(added.ProviderID, added.ModelID) == nil {
			log.Printf("debug: scan: MergeDiff: adding new entry: provider=%s model=%s", added.ProviderID, added.ModelID)
			added.DiscoveredAt = time.Now()
			cat.Entries = append(cat.Entries, added)
		} else {
			log.Printf("debug: scan: MergeDiff: entry already exists, skipping: provider=%s model=%s", added.ProviderID, added.ModelID)
		}
	}

	// Flag removed-confidence entries for reverification
	for _, rc := range diff.RemovedConfidence {
		log.Printf("debug: scan: MergeDiff: flagging for reverification: provider=%s model=%s confidence=%.2f reason=%s",
			rc.ProviderID, rc.ModelID, rc.Confidence, rc.Reason)
		cat.MarkNeedsReverification(rc.ProviderID, rc.ModelID)
	}
	log.Printf("debug: scan: MergeDiff: catalog has %d entries after merge", len(cat.Entries))
}

func (r *LLMRefresher) buildPrompt(cat *catalog.Catalog) (string, error) {
	templateData, err := os.ReadFile(r.PromptFile)
	if err != nil {
		return "", fmt.Errorf("reading prompt file %s: %w", r.PromptFile, err)
	}

	// Summarise the current catalog for the LLM
	summary := catalogSummary(cat)
	prompt := strings.ReplaceAll(string(templateData), "{{CATALOG_SUMMARY}}", summary)
	return prompt, nil
}

func catalogSummary(cat *catalog.Catalog) string {
	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("Current catalog has %d entries:\n", len(cat.Entries)))
	for _, e := range cat.Entries {
		sb.WriteString(fmt.Sprintf("- %s/%s (free=%v, tier=%s)\n",
			e.ProviderID, e.ModelID, e.IsFree, e.TierType))
	}
	return sb.String()
}

func (r *LLMRefresher) callLLM(ctx context.Context, provider config.ProviderConfig, model, prompt string) (string, error) {
	log.Printf("debug: scan: LLMRefresher.callLLM: endpoint=%s model=%s", strings.TrimRight(provider.BaseURL, "/")+"/chat/completions", model)

	endpoint := strings.TrimRight(provider.BaseURL, "/") + "/chat/completions"

	// Strip "provider/" prefix if present (e.g. "groq/llama-3.3-70b-versatile" → "llama-3.3-70b-versatile").
	if idx := strings.IndexByte(model, '/'); idx >= 0 {
		model = model[idx+1:]
		log.Printf("debug: scan: LLMRefresher.callLLM: stripped provider prefix, model=%s", model)
	}

	payload := map[string]any{
		"model":      model,
		"max_tokens": 4096,
		"messages": []map[string]any{
			{"role": "user", "content": prompt},
		},
	}
	data, _ := json.Marshal(payload)
	log.Printf("debug: scan: LLMRefresher.callLLM: request body size=%d", len(data))

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(data))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")

	h, v := provider.ResolvedAuth()
	if v != "" && v != "Bearer " {
		req.Header.Set(h, v)
		log.Printf("debug: scan: LLMRefresher.callLLM: auth header set")
	}
	for k, val := range provider.ExtraHeaders {
		req.Header.Set(k, val)
		log.Printf("debug: scan: LLMRefresher.callLLM: extra header %s=%s", k, val)
	}

	resp, err := r.Client.Do(req)
	if err != nil {
		log.Printf("debug: scan: LLMRefresher.callLLM: request error: %v", err)
		return "", err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		log.Printf("debug: scan: LLMRefresher.callLLM: read body error: %v", err)
		return "", err
	}
	log.Printf("debug: scan: LLMRefresher.callLLM: response status=%d body_size=%d", resp.StatusCode, len(body))
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("LLM call failed: status %d: %s", resp.StatusCode, body)
	}

	var llmResp struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &llmResp); err != nil {
		log.Printf("debug: scan: LLMRefresher.callLLM: parse response error: %v", err)
		return "", fmt.Errorf("parsing LLM response: %w", err)
	}
	if len(llmResp.Choices) == 0 {
		log.Printf("debug: scan: LLMRefresher.callLLM: no choices in response")
		return "", fmt.Errorf("no choices in LLM response")
	}
	log.Printf("debug: scan: LLMRefresher.callLLM: response content length=%d", len(llmResp.Choices[0].Message.Content))
	return llmResp.Choices[0].Message.Content, nil
}

// parseDiff extracts a RefreshDiff from an LLM response.
// The LLM is expected to return JSON, but we scan for the first JSON block.
func parseDiff(content string) (*RefreshDiff, error) {
	log.Printf("debug: scan: parseDiff: content length=%d", len(content))
	// Find JSON object in the response
	start := strings.Index(content, "{")
	end := strings.LastIndex(content, "}")
	if start < 0 || end < start {
		log.Printf("debug: scan: parseDiff: no JSON found in response")
		return nil, fmt.Errorf("no JSON found in LLM response")
	}
	jsonStr := content[start : end+1]
	log.Printf("debug: scan: parseDiff: extracted JSON length=%d", len(jsonStr))

	var diff RefreshDiff
	if err := json.Unmarshal([]byte(jsonStr), &diff); err != nil {
		log.Printf("debug: scan: parseDiff: unmarshal error: %v", err)
		return nil, fmt.Errorf("parsing diff JSON: %w", err)
	}
	log.Printf("debug: scan: parseDiff: parsed diff changed=%d added=%d removed_confidence=%d",
		len(diff.Changed), len(diff.Added), len(diff.RemovedConfidence))
	return &diff, nil
}
