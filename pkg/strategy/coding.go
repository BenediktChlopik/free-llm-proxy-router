package strategy

import (
	"log"
	"sort"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/models"
)

// StrategyCoding prefers models known to have strong code capabilities.
type StrategyCoding struct{}

func (s *StrategyCoding) Name() string { return "coding" }

func (s *StrategyCoding) Rank(req Request, entries []catalog.CatalogEntry, enriched *models.EnrichedCatalog) []RankedEntry {
	log.Printf("debug: strategy/coding: Rank: %d entries to rank", len(entries))
	ranked := make([]RankedEntry, 0, len(entries))
	for i, e := range entries {
		if !e.IsFree {
			log.Printf("debug: strategy/coding: entry %d skipped not free: provider=%s model=%s", i, e.ProviderID, e.ModelID)
			continue
		}
		score := codingScore(e, enriched)
		log.Printf("debug: strategy/coding: entry %d provider=%s model=%s score=%f", i, e.ProviderID, e.ModelID, score)
		ranked = append(ranked, RankedEntry{
			Entry:      &entries[i],
			ProviderID: e.ProviderID,
			ModelID:    e.ModelID,
			Score:      score,
		})
	}
	log.Printf("debug: strategy/coding: ranked %d candidates after sorting", len(ranked))
	sort.Slice(ranked, func(i, j int) bool {
		return ranked[i].Score < ranked[j].Score
	})
	return ranked
}

func codingScore(e catalog.CatalogEntry, enriched *models.EnrichedCatalog) float64 {
	log.Printf("debug: strategy/coding: codingScore: provider=%s model=%s", e.ProviderID, e.ModelID)
	// Check enriched capabilities first
	if enriched != nil {
		log.Printf("debug: strategy/coding: codingScore: enriched catalog available, checking %d models", len(enriched.Models))
		for _, em := range enriched.Models {
			for _, inst := range em.Instances {
				if inst.ProviderID == e.ProviderID && inst.ModelID == e.ModelID {
					for _, cap := range em.Capabilities {
						if cap == models.CapCode {
							log.Printf("debug: strategy/coding: codingScore: enriched match -> 1.0")
							return 1.0 // explicitly flagged as code-capable
						}
					}
				}
			}
		}
	} else {
		log.Printf("debug: strategy/coding: codingScore: enriched catalog is nil")
	}

	// Fall back to inference from model name (using DetectCapabilities)
	caps := models.DetectCapabilities(e.ModelID)
	log.Printf("debug: strategy/coding: codingScore: detected capabilities: %v", caps)
	for _, c := range caps {
		if c == models.CapCode {
			log.Printf("debug: strategy/coding: codingScore: CapCode detected -> 1.5")
			return 1.5
		}
	}

	// Use parameter size as a proxy for code quality
	params := e.ParamScale()
	effective := params.Effective
	if effective == 0 {
		effective = params.Billions
		log.Printf("debug: strategy/coding: codingScore: effective was 0, using billions %f", params.Billions)
	}
	result := 2.0 + (1000.0 / (effective + 1))
	log.Printf("debug: strategy/coding: codingScore: effective=%.1f -> score=%.4f", effective, result)
	return result
}
