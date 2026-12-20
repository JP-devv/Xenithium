// Xenithium · Muse Glimmer's native tool-call parser.
//
// Muse was tuned on agentic ZCode trajectories and emits calls with ZCode's `atem` markup:
//   <atem:function_calls>
//     <atem:invoke name="WebFetch">
//       <atem:parameter name="url">https://...</atem:parameter>
//     </atem:invoke>
//   </atem:function_calls>
// The qwen3_xml parser of the other archs does not recognise those tags, so a Muse request with
// tools produced raw markup in `content` instead of an OpenAI tool call. This wrapper translates
// every complete `<atem:invoke>` block into qwen3_xml ahead of the existing parser, which keeps
// reasoning/content splitting, schema typing, streaming deltas and finish_reason unchanged.
#include "chat_internal.hpp"

namespace xenithium::text::chat::detail {

namespace {

constexpr std::string_view kAtemPrefix = "<atem:";
constexpr std::string_view kCallsOpen = "<atem:function_calls>";
constexpr std::string_view kCallsClose = "</atem:function_calls>";
constexpr std::string_view kInvokeOpen = "<atem:invoke";
constexpr std::string_view kInvokeClose = "</atem:invoke>";
constexpr std::string_view kParamOpen = "<atem:parameter";
constexpr std::string_view kParamClose = "</atem:parameter>";

// The value of `name="..."` (or `name='...'`) in an opening tag.
std::string name_attr(std::string_view tag) {
  const size_t p = tag.find("name=");
  if (p == npos) return {};
  size_t i = p + 5;
  while (i < tag.size() && (tag[i] == ' ' || tag[i] == '\t')) ++i;
  if (i >= tag.size() || (tag[i] != '"' && tag[i] != '\'')) return {};
  const char quote = tag[i++];
  const size_t end = tag.find(quote, i);
  if (end == npos) return {};
  return std::string(tag.substr(i, end - i));
}

// Drop the two wrapper tags; everything else (including Muse's `assistant to=` trace) is kept.
void strip_call_wrappers(std::string &s) {
  for (std::string_view tag : {kCallsOpen, kCallsClose}) {
    for (size_t p = s.find(tag); p != npos; p = s.find(tag, p)) s.erase(p, tag.size());
  }
}

// One `<atem:invoke ...>...</atem:invoke>` block -> qwen3_xml for the inner parser.
std::string to_qwen_xml(std::string_view block) {
  const size_t open_end = block.find('>');
  if (open_end == npos) return {};
  const std::string name = name_attr(block.substr(0, open_end + 1));
  if (name.empty()) return {};

  std::string out = "<tool_call><function=";
  out += name;
  out += '>';
  size_t pos = open_end + 1;
  for (size_t ps = block.find(kParamOpen, pos); ps != npos; ps = block.find(kParamOpen, pos)) {
    const size_t pgt = block.find('>', ps);
    if (pgt == npos) break;
    const std::string key = name_attr(block.substr(ps, pgt - ps + 1));
    const size_t pe = block.find(kParamClose, pgt + 1);
    if (pe == npos) break;
    out += "<parameter=";
    out += key;
    out += '>';
    out.append(block.substr(pgt + 1, pe - pgt - 1));
    out += "</parameter>";
    pos = pe + kParamClose.size();
  }
  out += "</function></tool_call>";
  return out;
}

class MuseParser final : public text::OutputParser {
 public:
  MuseParser(bool thinking, bool tools, const Value *schemas)
      : inner_(make_qwen3_parser(thinking, tools, schemas)) {}

  void feed(std::string_view text, std::vector<text::Delta> &out) override {
    buf_.append(text);
    drain(out);
  }

  void finish(std::vector<text::Delta> &out) override {
    drain(out);
    strip_call_wrappers(buf_);
    if (!buf_.empty()) inner_->feed(buf_, out);
    buf_.clear();
    inner_->finish(out);
  }

  int tool_calls() const override { return inner_->tool_calls(); }
  bool tool_markup() const override { return inner_->tool_markup(); }

 private:
  // Stream the text before any possible `<atem:` tag at once; keep only a trailing partial prefix of "<atem:" back
  // for the next chunk (a tag may straddle chunks). A complete `<atem:invoke>...</atem:invoke>` block is translated
  // to qwen3_xml when its close tag arrives; the wrapper tags are dropped wherever they land.
  void drain(std::vector<text::Delta> &out) {
    for (;;) {
      const size_t tag = buf_.find(kAtemPrefix);
      if (tag == npos) {
        const size_t max_keep = buf_.size() < kAtemPrefix.size() - 1 ? buf_.size() : kAtemPrefix.size() - 1;
        size_t keep = 0;
        for (size_t n = max_keep; n > 0; --n)
          if (buf_.compare(buf_.size() - n, n, kAtemPrefix, 0, n) == 0) { keep = n; break; }
        const size_t take = buf_.size() - keep;
        if (take > 0) {
          std::string prefix = buf_.substr(0, take);
          strip_call_wrappers(prefix);
          if (!prefix.empty()) inner_->feed(prefix, out);
          buf_.erase(0, take);
        }
        return;
      }
      if (tag > 0) {
        std::string prefix = buf_.substr(0, tag);
        strip_call_wrappers(prefix);
        if (!prefix.empty()) inner_->feed(prefix, out);
        buf_.erase(0, tag);
        continue;
      }
      // buf_ starts with "<atem:"
      if (buf_.compare(0, kInvokeOpen.size(), kInvokeOpen) == 0) {
        const size_t close = buf_.find(kInvokeClose);
        if (close == npos) return;  // an unfinished block waits for the next chunk
        std::string block = buf_.substr(0, close + kInvokeClose.size());
        std::string xml = to_qwen_xml(block);
        inner_->feed(xml.empty() ? std::string_view(block) : std::string_view(xml), out);
        buf_.erase(0, close + kInvokeClose.size());
        continue;
      }
      if (buf_.compare(0, kCallsOpen.size(), kCallsOpen) == 0) { buf_.erase(0, kCallsOpen.size()); continue; }
      if (buf_.compare(0, kCallsClose.size(), kCallsClose) == 0) { buf_.erase(0, kCallsClose.size()); continue; }
      // another atem tag (or a partial one): wait for its end; pass it through unchanged.
      const size_t gt = buf_.find('>');
      if (gt == npos) return;
      inner_->feed(std::string_view(buf_.data(), gt + 1), out);
      buf_.erase(0, gt + 1);
    }
  }

  std::unique_ptr<text::OutputParser> inner_;
  std::string buf_;
};

}  // namespace

std::unique_ptr<text::OutputParser> make_muse_parser(bool thinking, bool tools, const Value *schemas) {
  return std::make_unique<MuseParser>(thinking, tools, schemas);
}

}  // namespace xenithium::text::chat::detail
