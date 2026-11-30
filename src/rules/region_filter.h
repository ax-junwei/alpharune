#pragma once
/// @file region_filter.h
/// Where a saved list was played, and the `--region` filter over saved lists.
///
/// Canonical codes: NA, EU, APAC, AU, ONLINE, UNKNOWN. A list's region comes
/// from its `# region: <CODE>` header (case-insensitive; "EU | APAC" names
/// two), else from a `region` key (a string or an array of strings) in an
/// `event.json` in the list's directory, else UNKNOWN.
///
/// `--region <REGION[,REGION,...]>`: the default, ALL, keeps every list. An
/// explicit set keeps a list when any of its codes is named. ONLINE and
/// UNKNOWN lists are kept only under ALL or when that code is named. An
/// invalid token is rejected with `std::invalid_argument`.

#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace riftbound {

/// NA, EU, APAC, AU, ONLINE, UNKNOWN, in this order.
const std::vector<std::string>& canonicalRegionCodes();

/// The canonical code of `token` (trimmed, any case), or nullopt.
std::optional<std::string> canonicalRegion(const std::string& token);

/// The codes a header value names, split on ',', '|', '/' and ';',
/// de-duplicated in order. Unknown tokens are skipped; none left = {UNKNOWN}.
std::vector<std::string> parseRegionHeader(const std::string& value);

/// The region codes of the saved list at `path`: `# region:` header first,
/// then `event.json` beside it, else {UNKNOWN}. Never empty.
std::vector<std::string> readListRegions(const std::filesystem::path& path);

class RegionFilter {
public:
    /// ALL: every list.
    RegionFilter() = default;

    /// From a `--region` value: "ALL" or a comma-separated list of codes,
    /// any case, spaces ignored. Throws std::invalid_argument on an empty
    /// value, an empty token, or a token that is not a canonical code.
    static RegionFilter parse(const std::string& spec);

    /// From codes already split (DeckBuildOptions::regions). Empty = ALL.
    /// Each entry may itself be comma-separated. Same errors as `parse`.
    static RegionFilter fromCodes(const std::vector<std::string>& codes);

    bool all() const { return all_; }
    /// The named codes, sorted (empty under ALL).
    const std::set<std::string>& codes() const { return codes_; }

    /// Whether a list with these region codes is kept.
    bool includes(const std::vector<std::string>& list_regions) const;
    bool includes(const std::string& list_region) const {
        return includes(std::vector<std::string>{list_region});
    }

    /// "ALL" or the codes in canonical order joined by ','.
    std::string describe() const;

private:
    bool all_ = true;
    std::set<std::string> codes_;
};

}  // namespace riftbound
