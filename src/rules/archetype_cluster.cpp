/// @file archetype_cluster.cpp
/// UPGMA archetype clustering over weighted-Jaccard distance. See
/// archetype_cluster.h.

#include "rules/archetype_cluster.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace riftbound {
namespace {
constexpr double kEps = 1e-12;
}

double weightedJaccardDistance(const CardMultiset& a, const CardMultiset& b) {
    long long mins = 0;
    long long maxs = 0;
    auto ia = a.begin();
    auto ib = b.begin();
    while (ia != a.end() || ib != b.end()) {
        if (ib == b.end() || (ia != a.end() && ia->first < ib->first)) {
            maxs += std::max(0, ia->second);
            ++ia;
        } else if (ia == a.end() || ib->first < ia->first) {
            maxs += std::max(0, ib->second);
            ++ib;
        } else {
            const int x = std::max(0, ia->second);
            const int y = std::max(0, ib->second);
            mins += std::min(x, y);
            maxs += std::max(x, y);
            ++ia;
            ++ib;
        }
    }
    if (maxs == 0) return 0.0;
    return 1.0 - static_cast<double>(mins) / static_cast<double>(maxs);
}

std::vector<ArchetypeCluster> clusterArchetypes(const std::vector<CardMultiset>& lists,
                                                const std::vector<std::string>& displays,
                                                const ArchetypeClusterOptions& options) {
    if (lists.size() != displays.size())
        throw std::invalid_argument("clusterArchetypes: lists and displays differ in size");
    const int n = static_cast<int>(lists.size());
    if (n == 0) return {};

    std::vector<std::vector<double>> d(static_cast<std::size_t>(n), std::vector<double>(static_cast<std::size_t>(n), 0.0));
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            d[i][j] = d[j][i] = weightedJaccardDistance(lists[static_cast<std::size_t>(i)],
                                                        lists[static_cast<std::size_t>(j)]);

    std::vector<std::vector<int>> clusters;
    if (n < options.min_lists) {
        std::vector<int> all(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) all[static_cast<std::size_t>(i)] = i;
        clusters.push_back(std::move(all));
    } else {
        for (int i = 0; i < n; ++i) clusters.push_back({i});
        // Average pairwise distance between clusters, recomputed exactly from
        // the member distances so the result does not depend on merge order
        // round-off.
        auto avg = [&](const std::vector<int>& a, const std::vector<int>& b) {
            double sum = 0.0;
            for (int x : a)
                for (int y : b) sum += d[x][y];
            return sum / static_cast<double>(a.size() * b.size());
        };
        while (clusters.size() > 1) {
            double best = std::numeric_limits<double>::infinity();
            std::pair<int, int> best_key{std::numeric_limits<int>::max(), std::numeric_limits<int>::max()};
            std::size_t bi = 0;
            std::size_t bj = 0;
            for (std::size_t i = 0; i < clusters.size(); ++i) {
                for (std::size_t j = i + 1; j < clusters.size(); ++j) {
                    const double dist = avg(clusters[i], clusters[j]);
                    int ka = clusters[i].front();  // members kept ascending
                    int kb = clusters[j].front();
                    if (ka > kb) std::swap(ka, kb);
                    const std::pair<int, int> key{ka, kb};
                    if (dist < best - kEps || (std::fabs(dist - best) <= kEps && key < best_key)) {
                        best = dist;
                        best_key = key;
                        bi = i;
                        bj = j;
                    }
                }
            }
            if (best > options.tau + kEps) break;
            std::vector<int> merged = clusters[bi];
            merged.insert(merged.end(), clusters[bj].begin(), clusters[bj].end());
            std::sort(merged.begin(), merged.end());
            clusters.erase(clusters.begin() + static_cast<std::ptrdiff_t>(bj));
            clusters[bi] = std::move(merged);
        }
    }

    std::vector<ArchetypeCluster> out;
    for (const std::vector<int>& members : clusters) {
        ArchetypeCluster c;
        c.members = members;
        double best_sum = std::numeric_limits<double>::infinity();
        for (int m : members) {
            double sum = 0.0;
            for (int y : members) sum += d[m][y];
            if (sum < best_sum - kEps ||
                (std::fabs(sum - best_sum) <= kEps && displays[static_cast<std::size_t>(m)] <
                                                        displays[static_cast<std::size_t>(c.medoid)])) {
                best_sum = sum;
                c.medoid = m;
            }
        }
        const std::size_t k = members.size();
        if (k > 1) {
            double sum = 0.0;
            for (std::size_t i = 0; i < k; ++i)
                for (std::size_t j = i + 1; j < k; ++j) sum += d[members[i]][members[j]];
            c.mean_distance = sum / static_cast<double>(k * (k - 1) / 2);
        }
        out.push_back(std::move(c));
    }
    std::sort(out.begin(), out.end(), [&](const ArchetypeCluster& a, const ArchetypeCluster& b) {
        if (a.members.size() != b.members.size()) return a.members.size() > b.members.size();
        if (std::fabs(a.mean_distance - b.mean_distance) > kEps) return a.mean_distance < b.mean_distance;
        const std::string& da = displays[static_cast<std::size_t>(a.medoid)];
        const std::string& db = displays[static_cast<std::size_t>(b.medoid)];
        if (da != db) return da < db;
        return a.members.front() < b.members.front();
    });
    return out;
}

}  // namespace riftbound
