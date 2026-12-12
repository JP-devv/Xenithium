// Xenithium · setting values a browser may not choose (browser_values.hpp).
#include "browser_values.hpp"

#include <algorithm>
#include <filesystem>
#include <iterator>
#include <ranges>
#include <vector>

#include "settings.hpp"
#include "xenithium/settings/catalog.hpp"
#include "xenithium/settings/env_file.hpp"
#include "xenithium/util/video.hpp"

namespace xenithium::launch::web {

namespace {

namespace fs = std::filesystem;

constexpr std::string_view kChatTemplateKey = "XEN_CHAT_TEMPLATE";
constexpr std::string_view kFfmpegKey = "XEN_VISION_FFMPEG";

// `path` with ~ / $HOME expanded, taken from `root` when relative, symlinks and `..` resolved as far as it exists.
fs::path resolved(std::string_view path, const std::string &root) {
  fs::path p(xenithium::settings::expand_home(path));
  if (p.is_relative()) p = fs::path(root) / p;
  std::error_code ec;
  const fs::path r = fs::weakly_canonical(p, ec);
  return ec ? p.lexically_normal() : r;
}

bool inside(const fs::path &path, const fs::path &dir) {
  if (dir.empty()) return false;
  const auto [d, p] = std::ranges::mismatch(dir, path);
  return d == dir.end() && p != path.end();
}

std::optional<std::string> chat_template_refusal(std::string_view value, const BrowserScope &scope) {
  const xenithium::settings::Setting *s = xenithium::settings::catalog().find(kChatTemplateKey);
  if (value.empty() || (s && std::ranges::any_of(s->bounds.choices, [&](const xenithium::settings::Choice &c) { return c.value == value; }))) return std::nullopt;
  const fs::path file = resolved(value, scope.root);
  for (const std::string &dir : {scope.model_dir, scope.models_dir})
    if (!dir.empty() && inside(file, resolved(dir, scope.root))) return std::nullopt;
  return "a template file from the console must lie in the model's folder or the models folder (" + scope.models_dir +
         "): its text becomes the prompt. Copy it there, or set the path in the settings file by hand";
}

std::optional<std::string> ffmpeg_refusal(std::string_view value, const BrowserScope &scope) {
  if (value.empty() || value == xenithium::util::kDefaultFfmpeg) return std::nullopt;
  const fs::path program = resolved(value, scope.root);
  std::vector<std::string> known = ffmpeg_candidates();
  std::ranges::copy(xenithium::util::ffmpeg_install_paths(), std::back_inserter(known));
  if (std::ranges::any_of(known, [&](const std::string &k) { return resolved(k, scope.root) == program; })) return std::nullopt;
  return "the console starts only an ffmpeg found where the server looks for one (\"ffmpeg\", or a program the Video decoder list "
         "shows). Set another path in the settings file by hand";
}

}  // namespace

std::optional<std::string> browser_value_refusal(std::string_view key, std::string_view value, const BrowserScope &scope) {
  if (key == kChatTemplateKey) return chat_template_refusal(value, scope);
  if (key == kFfmpegKey) return ffmpeg_refusal(value, scope);
  return std::nullopt;
}

}  // namespace xenithium::launch::web
