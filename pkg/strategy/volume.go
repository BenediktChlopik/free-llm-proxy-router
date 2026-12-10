package strategy

import (
	"log"
	"sort"
	"strings"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/models"
)

// StrategyVolume maximises requests-per-day by preferring providers with the
// highest RPD. It prefers Gemini Flash-Lite (highest RPD: 1000/day as of Dec 2025)
// and rotates across Gemini models to avoid hitting per-model RPD limits.
//
// When a model's RPD is exhausted, this strategy automatically rotates to the
// next-highest-RPD model within the same provider before crossing providers.
type StrategyVolume struct {
	// GeminiPreferredModel is the model to prefer for volume (highest RPD).
	// Default: "gemini-2.0-flash-lite"
	GeminiPreferredModel string
}

func (s *StrategyVolume) Name() string { return "volume" }

func (s *StrategyVolume) Rank(req Request, entries []catalog.CatalogEntry, enriched *models.EnrichedCatalog) []RankedEntry {
	log.Printf("debug: strategy/volume: Rank: %d entries to rank", len(entries))
	preferred := s.GeminiPreferredModel
	if preferred == "" {
		preferred = "gemini-2.0-flash-lite"
		log.Printf("debug: strategy/volume: no preferred model set, defaulting to gemini-2.0-flash-lite")
	}

	ranked := make([]RankedEntry, 0, len(entries))
	for i, e := range entries {
		if !e.IsFree {
			log.Printf("debug: strategy/volume: entry %d skipped not free: provider=%s model=%s", i, e.ProviderID, e.ModelID)
			continue
		}
		score := volumeScore(e, preferred)
		log.Printf("debug: strategy/volume: entry %d provider=%s model=%s score=%f", i, e.ProviderID, e.ModelID, score)
		ranked = append(ranked, RankedEntry{
			Entry:      &entries[i],
			ProviderID: e.ProviderID,
			ModelID:    e.ModelID,
			Score:      score,
		})
	}
	log.Printf("debug: strategy/volume: ranked %d candidates after sorting", len(ranked))
	sort.Slice(ranked, func(i, j int) bool {
		return ranked[i].Score < ranked[j].Score
	})
	return ranked
}

// volumeScore assigns a priority for a volume-maximising strategy.
// Lower score = higher priority.
func volumeScore(e catalog.CatalogEntry, geminiPreferred string) float64 {
	log.Printf("debug: strategy/volume: volumeScore: provider=%s model=%s geminiPreferred=%s", e.ProviderID, e.ModelID, geminiPreferred)
	lower := strings.ToLower(e.ModelID)
	provLower := strings.ToLower(e.ProviderID)

	// Tier 1: The preferred Gemini model (highest RPD)
	if provLower == "gemini" && strings.Contains(lower, strings.ToLower(geminiPreferred)) {
		log.Printf("debug: strategy/volume: volumeScore Tier 1: preferred Gemini model")
		return 1.0
	}
	// Tier 2: Other Gemini Flash models (high RPD)
	if provLower == "gemini" && strings.Contains(lower, "flash") {
		log.Printf("debug: strategy/volume: volumeScore Tier 2: other Gemini Flash model")
		return 2.0
	}
	// Tier 3: Any Gemini model
	if provLower == "gemini" {
		log.Printf("debug: strategy/volume: volumeScore Tier 3: any Gemini model")
		return 3.0
	}
	// Tier 4: Groq (fast, good throughput)
	if provLower == "groq" {
		log.Printf("debug: strategy/volume: volumeScore Tier 4: Groq")
		return 4.0
	}
	// Tier 5: OpenRouter (daily limit 50/day free without balance)
	if provLower == "openrouter" {
		log.Printf("debug: strategy/volume: volumeScore Tier 5: OpenRouter")
		return 5.0
	}
	// Tier 6: Everything else
	params := e.ParamScale()
	size := params.Effective
	if size == 0 {
		size = params.Billions
		log.Printf("debug: strategy/volume: volumeScore size was 0, using billions %f", params.Billions)
	}
	// Within remaining providers, prefer smaller models (lighter on quotas)
	result := 6.0 + size/1000
	log.Printf("debug: strategy/volume: volumeScore Tier 6: final score=%f", result)
	return result
}
