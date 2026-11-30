#pragma once
/// @file archetype_cluster.h
/// Meta-anchored archetype clustering of one legend's saved lists.
/// Deterministic, no RNG.
///
/// Each list is a 40-card copy-count multiset v_x over lower-case card names
/// (39 Main Deck cards + the chosen champion). Distance is the weighted
/// Jaccard (Ruzicka) distance
///
///   d(x, y) = 1 - sum_c min(v_x[c], v_y[c]) / sum_c max(v_x[c], v_y[c])   in [0, 1]
///
/// Lists are clustered by average-linkage agglomerative clustering (UPGMA):
/// the two clusters with the smallest average pairwise distance merge while
/// that distance is <= tau (0.50). Ties (within 1e-12) merge the pair with
/// the smallest (min member index of a, min member index of b). With fewer
/// than `min_lists` (4) lists there is one cluster.
///
/// Clusters are ordered by size (descending), mean intra-cluster distance
/// (ascending), then medoid display path (ascending). A cluster's medoid
/// minimizes the summed distance to its members (ties: ascending display).
///
/// Callers pass lists sorted by display path, so member indices follow it.

#include <map>
#include <string>
#include <vector>

namespace riftbound {

using CardMultiset = std::map<std::string, int>;

/// Weighted Jaccard (Ruzicka) distance; two empty multisets are 0 apart.
double weightedJaccardDistance(const CardMultiset& a, const CardMultiset& b);

struct ArchetypeCluster {
    std::vector<int> members;    // indices into the input, ascending
    int medoid = -1;             // index into the input
    double mean_distance = 0.0;  // mean pairwise d inside (0 for one list)
};

struct ArchetypeClusterOptions {
    double tau = 0.50;
    int min_lists = 4;
};

/// Clusters of `lists` (with `displays[i]` the display path of lists[i]),
/// ordered as above. Empty input gives no cluster. Throws
/// std::invalid_argument when the two vectors differ in size.
std::vector<ArchetypeCluster> clusterArchetypes(const std::vector<CardMultiset>& lists,
                                                const std::vector<std::string>& displays,
                                                const ArchetypeClusterOptions& options = {});

}  // namespace riftbound
