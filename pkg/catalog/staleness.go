package catalog

import (
	"log"
	"os"
	"time"
)

// IsStale returns true if the catalog file is older than maxAge.
func IsStale(path string, maxAge time.Duration) bool {
	log.Printf("debug: catalog: IsStale: path=%s maxAge=%v", path, maxAge)
	info, err := os.Stat(expandHome(path))
	if err != nil {
		log.Printf("debug: catalog: IsStale: file not found, returning true (stale)")
		return true // missing = stale
	}
	age := time.Since(info.ModTime())
	result := age > maxAge
	log.Printf("debug: catalog: IsStale: file age=%v maxAge=%v stale=%v", age, maxAge, result)
	return result
}

// NeedsEnrichment returns true if the enriched catalog is missing or older than
// the catalog file (i.e. the catalog was updated more recently).
func NeedsEnrichment(catalogPath, enrichedPath string) bool {
	log.Printf("debug: catalog: NeedsEnrichment: catalogPath=%s enrichedPath=%s", catalogPath, enrichedPath)
	catInfo, err := os.Stat(expandHome(catalogPath))
	if err != nil {
		log.Printf("debug: catalog: NeedsEnrichment: catalog not found, returning false")
		return false // no catalog yet — nothing to enrich
	}
	enrichedInfo, err := os.Stat(expandHome(enrichedPath))
	if err != nil {
		log.Printf("debug: catalog: NeedsEnrichment: enriched not found, returning true")
		return true // enriched missing
	}
	result := catInfo.ModTime().After(enrichedInfo.ModTime())
	log.Printf("debug: catalog: NeedsEnrichment: catalog mod=%v enriched mod=%v needs_enrichment=%v",
		catInfo.ModTime(), enrichedInfo.ModTime(), result)
	return result
}

// PendingReverification returns the list of model IDs (per provider) that need
// re-verification after unexpected 429s.
func PendingReverification(c *Catalog) []CatalogEntry {
	log.Printf("debug: catalog: PendingReverification: catalog has %d entries", len(c.Entries))
	var out []CatalogEntry
	for _, e := range c.Entries {
		if e.NeedsReverification {
			log.Printf("debug: catalog: PendingReverification: provider=%s model=%s needs reverification", e.ProviderID, e.ModelID)
			out = append(out, e)
		}
	}
	log.Printf("debug: catalog: PendingReverification: %d entries need reverification", len(out))
	return out
}
