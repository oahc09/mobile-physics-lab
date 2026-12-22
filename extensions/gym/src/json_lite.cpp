#include "mphys_ext/gym/json_lite.hpp"
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace mphys_gym {

namespace {
class Parser {
public:
    explicit Parser(const std::string& s) : s_(s) {}

    Json parseDocument() {
        skipWs();
        Json v = parseValue(0);
        skipWs();
        if (pos_ != s_.size()) fail("unexpected trailing characters after JSON value");
        return v;
    }

private:
    [[noreturn]] void fail(const std::string& msg) const {
        size_t line = 1, col = 1;
        for (size_t i = 0; i < pos_ && i < s_.size(); ++i) {
            if (s_[i] == '\n') { ++line; col = 1; } else { ++col; }
        }
        throw JsonError(msg + " at line " + std::to_string(line) + ", column " + std::to_string(col), line, col);
    }

    void skipWs() {
        while (pos_ < s_.size()) {
            char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos_;
            else break;
        }
    }

    char peek() const { return (pos_ < s_.size()) ? s_[pos_] : '\0'; }

    bool consumeLiteral(const char* lit) {
        size_t n = std::char_traits<char>::length(lit);
        if (s_.compare(pos_, n, lit) == 0) { pos_ += n; return true; }
        return false;
    }

    Json parseValue(int depth) {
        if (depth > 128) fail("maximum nesting depth exceeded");
        if (pos_ >= s_.size()) fail("unexpected end of input");
        char c = peek();
        if (c == '{') return parseObject(depth);
        if (c == '[') return parseArray(depth);
        if (c == '"') return Json::makeString(parseString());
        if (c == 't') { if (consumeLiteral("true")) return Json::makeBool(true); fail("invalid literal"); }
        if (c == 'f') { if (consumeLiteral("false")) return Json::makeBool(false); fail("invalid literal"); }
        if (c == 'n') { if (consumeLiteral("null")) return Json::makeNull(); fail("invalid literal"); }
        if (c == '-' || (c >= '0' && c <= '9')) return parseNumber();
        fail(std::string("unexpected character '") + c + "'");
    }

    Json parseObject(int depth) {
        ++pos_; // '{'
        Json obj = Json::makeObject();
        skipWs();
        if (peek() == '}') { ++pos_; return obj; }
        while (true) {
            skipWs();
            if (peek() != '"') fail("expected string key in object");
            std::string key = parseString();
            skipWs();
            if (peek() != ':') fail("expected ':' after object key");
            ++pos_;
            skipWs();
            Json v = parseValue(depth + 1);
            if (obj.has(key)) fail("duplicate object key '" + key + "'");
            obj.set(key, std::move(v));
            skipWs();
            char c = peek();
            if (c == ',') { ++pos_; continue; }
            if (c == '}') { ++pos_; return obj; }
            fail("expected ',' or '}' in object");
        }
    }

    Json parseArray(int depth) {
        ++pos_; // '['
        Json arr = Json::makeArray();
        skipWs();
        if (peek() == ']') { ++pos_; return arr; }
        while (true) {
            skipWs();
            arr.push(parseValue(depth + 1));
            skipWs();
            char c = peek();
            if (c == ',') { ++pos_; continue; }
            if (c == ']') { ++pos_; return arr; }
            fail("expected ',' or ']' in array");
        }
    }

    static void appendUtf8(std::string& out, unsigned cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    unsigned parseHex4() {
        unsigned v = 0;
        for (int i = 0; i < 4; ++i) {
            if (pos_ >= s_.size()) fail("incomplete \\u escape");
            char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<unsigned>(c - 'A' + 10);
            else fail("invalid hex digit in \\u escape");
        }
        return v;
    }

    std::string parseString() {
        ++pos_; // '"'
        std::string out;
        while (true) {
            if (pos_ >= s_.size()) fail("unterminated string");
            unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return out;
            if (c < 0x20) fail("unescaped control character in string");
            if (c != '\\') { out.push_back(static_cast<char>(c)); continue; }
            if (pos_ >= s_.size()) fail("unterminated escape sequence");
            char e = s_[pos_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    unsigned cp = parseHex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (pos_ + 1 < s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            unsigned lo = parseHex4();
                            if (lo < 0xDC00 || lo > 0xDFFF) fail("invalid low surrogate");
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else {
                            fail("missing low surrogate");
                        }
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        fail("unexpected low surrogate");
                    }
                    appendUtf8(out, cp);
                    break;
                }
                default: fail("invalid escape sequence");
            }
        }
    }

    Json parseNumber() {
        const size_t start = pos_;
        if (peek() == '-') ++pos_;
        if (pos_ >= s_.size()) fail("invalid number");
        if (peek() == '0') {
            ++pos_;
        } else if (peek() >= '1' && peek() <= '9') {
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        } else {
            fail("invalid number");
        }
        if (peek() == '.') {
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(peek()))) fail("expected digit after decimal point");
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (peek() == 'e' || peek() == 'E') {
            ++pos_;
            if (peek() == '+' || peek() == '-') ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(peek()))) fail("expected digit in exponent");
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        const std::string tok = s_.substr(start, pos_ - start);
        char* end = nullptr;
        double v = std::strtod(tok.c_str(), &end);
        if (!std::isfinite(v)) fail("number out of range");
        return Json::makeNumber(v);
    }

    const std::string& s_;
    size_t pos_ = 0;
};

void dumpString(const std::string& s, std::string& out) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
}

void dumpNumber(double d, std::string& out) {
    if (!std::isfinite(d)) { out += "null"; return; }
    if (d == std::floor(d) && std::abs(d) < 1e15) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(d));
        out += buf;
        return;
    }
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.10g", d);
    out += buf;
}

void dumpImpl(const Json& j, std::string& out, bool pretty, int indent) {
    const std::string nl = pretty ? "\n" : "";
    const std::string pad = pretty ? std::string(static_cast<size_t>(indent + 1) * 2, ' ') : "";
    const std::string padEnd = pretty ? std::string(static_cast<size_t>(indent) * 2, ' ') : "";
    switch (j.type()) {
        case Json::Type::Null: out += "null"; break;
        case Json::Type::Bool: out += j.asBool() ? "true" : "false"; break;
        case Json::Type::Number: dumpNumber(j.asNumber(), out); break;
        case Json::Type::String: dumpString(j.asString(), out); break;
        case Json::Type::Array: {
            const auto& a = j.items();
            if (a.empty()) { out += "[]"; break; }
            out += "[" + nl;
            for (size_t i = 0; i < a.size(); ++i) {
                out += pad;
                dumpImpl(a[i], out, pretty, indent + 1);
                if (i + 1 < a.size()) out += ",";
                out += nl;
            }
            out += padEnd + "]";
            break;
        }
        case Json::Type::Object: {
            const auto& o = j.members();
            if (o.empty()) { out += "{}"; break; }
            out += "{" + nl;
            size_t i = 0;
            for (const auto& kv : o) {
                out += pad;
                dumpString(kv.first, out);
                out += pretty ? ": " : ":";
                dumpImpl(kv.second, out, pretty, indent + 1);
                if (++i < o.size()) out += ",";
                out += nl;
            }
            out += padEnd + "}";
            break;
        }
    }
}
} // namespace

Json Json::parse(const std::string& text) {
    Parser p(text);
    return p.parseDocument();
}

std::string Json::dump(bool pretty, int indent) const {
    std::string out;
    dumpImpl(*this, out, pretty, indent);
    return out;
}

} // namespace mphys_gym
