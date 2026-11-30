/// @file region_filter.cpp
/// Saved-list region metadata and the `--region` filter. See region_filter.h.

#include "rules/region_filter.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <stdexcept>

namespace riftbound {
namespace {

std::string trimmed(const std::string& s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    const auto b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string{} : s.substr(a, b - a + 1);
}

std::string upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return s;
}

std::string lowerStr(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::vector<std::string> splitOn(const std::string& s, const std::string& seps) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (seps.find(c) != std::string::npos) {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

void pushUnique(std::vector<std::string>& v, const std::string& code) {
    if (std::find(v.begin(), v.end(), code) == v.end()) v.push_back(code);
}

}  // namespace

const std::vector<std::string>& canonicalRegionCodes() {
    static const std::vector<std::string> codes = {"NA", "EU", "APAC", "AU", "ONLINE", "UNKNOWN"};
    return codes;
}

std::optional<std::string> canonicalRegion(const std::string& token) {
    const std::string t = upper(trimmed(token));
    for (const std::string& code : canonicalRegionCodes())
        if (t == code) return code;
    return std::nullopt;
}

std::vector<std::string> parseRegionHeader(const std::string& value) {
    std::vector<std::string> out;
    for (const std::string& token : splitOn(value, ",|/;"))
        if (auto code = canonicalRegion(token)) pushUnique(out, *code);
    if (out.empty()) out.push_back("UNKNOWN");
    return out;
}

std::vector<std::string> readListRegions(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (in) {
        std::string raw;
        while (std::getline(in, raw)) {
            const std::string line = trimmed(raw);
            if (line.empty() || line[0] != '#') continue;
            const std::string body = trimmed(line.substr(1));
            const auto colon = body.find(':');
            if (colon == std::string::npos) continue;
            if (lowerStr(trimmed(body.substr(0, colon))) != "region") continue;
            // A header that names no canonical code ("# region: Worlds",
            // "# region: TBD") says nothing usable: fall through to a sibling
            // event.json, the same as no header, rather than pinning UNKNOWN.
            bool mapped = false;
            for (const std::string& token : splitOn(body.substr(colon + 1), ",|/;"))
                if (canonicalRegion(token)) mapped = true;
            if (mapped) return parseRegionHeader(body.substr(colon + 1));
            break;
        }
    }
    // No (usable) header: an event.json beside the list may name the event's region.
    const std::filesystem::path event = path.parent_path() / "event.json";
    std::error_code ec;
    if (std::filesystem::is_regular_file(event, ec)) {
        std::ifstream ev(event);
        const nlohmann::json j = nlohmann::json::parse(ev, nullptr, /*allow_exceptions=*/false);
        if (j.is_object()) {
            auto it = j.find("region");
            if (it != j.end()) {
                std::vector<std::string> out;
                if (it->is_string()) {
                    out = parseRegionHeader(it->get<std::string>());
                } else if (it->is_array()) {
                    for (const auto& v : *it)
                        if (v.is_string())
                            if (auto code = canonicalRegion(v.get<std::string>())) pushUnique(out, *code);
                    if (out.empty()) out.push_back("UNKNOWN");
                }
                if (!out.empty()) return out;
            }
        }
    }
    return {"UNKNOWN"};
}

RegionFilter RegionFilter::parse(const std::string& spec) {
    const std::string t = trimmed(spec);
    if (t.empty())
        throw std::invalid_argument("--region needs ALL or a comma-separated list of NA, EU, APAC, "
                                    "AU, ONLINE, UNKNOWN");
    RegionFilter f;
    f.all_ = false;
    bool saw_all = false;
    for (const std::string& raw : splitOn(t, ",")) {
        const std::string token = trimmed(raw);
        if (token.empty())
            throw std::invalid_argument("--region '" + spec + "' has an empty region token");
        if (upper(token) == "ALL") {
            saw_all = true;
            continue;
        }
        const auto code = canonicalRegion(token);
        if (!code)
            throw std::invalid_argument("unknown region '" + token + "' in --region '" + spec +
                                        "' (valid: ALL, NA, EU, APAC, AU, ONLINE, UNKNOWN)");
        f.codes_.insert(*code);
    }
    if (saw_all) {
        f.all_ = true;
        f.codes_.clear();
    }
    return f;
}

RegionFilter RegionFilter::fromCodes(const std::vector<std::string>& codes) {
    if (codes.empty()) return RegionFilter{};
    std::string joined;
    for (std::size_t i = 0; i < codes.size(); ++i) {
        if (i > 0) joined += ",";
        joined += codes[i];
    }
    return parse(joined);
}

bool RegionFilter::includes(const std::vector<std::string>& list_regions) const {
    if (all_) return true;
    if (list_regions.empty()) return codes_.count("UNKNOWN") > 0;
    for (const std::string& r : list_regions) {
        const auto code = canonicalRegion(r);
        if (codes_.count(code ? *code : std::string("UNKNOWN"))) return true;
    }
    return false;
}

std::string RegionFilter::describe() const {
    if (all_) return "ALL";
    std::string out;
    for (const std::string& code : canonicalRegionCodes()) {
        if (!codes_.count(code)) continue;
        if (!out.empty()) out += ",";
        out += code;
    }
    return out;
}

}  // namespace riftbound
