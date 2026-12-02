#include "agents/alpha_model_evaluator.h"

#include "ml/libtorch_evaluator.h"

#include <c10/util/Exception.h>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace riftbound {

namespace {

/// The first line of an exception message: torch's own errors carry a
/// multi-line C++ stack trace after it.
std::string firstLine(const std::string& s) {
    const auto nl = s.find('\n');
    return nl == std::string::npos ? s : s.substr(0, nl);
}

}  // namespace

void validateAlphaModelPath(const std::string& checkpoint_path) {
    namespace fs = std::filesystem;
    const std::string tag = "alpha model='" + checkpoint_path + "': ";
    if (checkpoint_path.empty()) throw std::runtime_error("alpha model=: empty path");
    std::error_code ec;
    const auto st = fs::status(checkpoint_path, ec);
    if (ec || !fs::exists(st)) throw std::runtime_error(tag + "file not found");
    if (fs::is_directory(st))
        throw std::runtime_error(tag + "is a directory, not a checkpoint file");
    if (!fs::is_regular_file(st)) throw std::runtime_error(tag + "not a regular file");
    const std::string side = checkpoint_path + ".config.json";
    if (!fs::is_regular_file(side, ec))
        throw std::runtime_error(tag + "no sidecar (expected " + side +
                                 "; TrainerV3::save writes it next to the .pt)");
    nlohmann::json j;
    try {
        std::ifstream in(side);
        in >> j;
    } catch (const std::exception& e) {
        throw std::runtime_error(tag + "sidecar " + side + " is not valid JSON (" +
                                 firstLine(e.what()) + ")");
    }
    if (!j.is_object() || j.value("kind", std::string()) != "v3")
        throw std::runtime_error(tag + "sidecar " + side + " is not kind \"v3\"");
}

std::shared_ptr<::open_spiel::algorithms::Evaluator>
makeAlphaModelEvaluator(const std::string& checkpoint_path) {
    validateAlphaModelPath(checkpoint_path);
    const std::string tag = "alpha model='" + checkpoint_path + "': ";
    try {
        return ml::makeLibTorchEvaluator(checkpoint_path);
    } catch (const c10::Error& e) {
        throw std::runtime_error(tag + "not a loadable V3 checkpoint (" +
                                 firstLine(e.what_without_backtrace()) + ")");
    } catch (const std::exception& e) {
        throw std::runtime_error(tag + "not a loadable V3 checkpoint (" +
                                 firstLine(e.what()) + ")");
    }
}

}  // namespace riftbound
