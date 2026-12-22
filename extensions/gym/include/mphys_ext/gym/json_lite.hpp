#pragma once
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace mphys_gym {

class JsonError : public std::runtime_error {
public:
    JsonError(const std::string& msg, size_t line, size_t col)
        : std::runtime_error(msg), line_(line), col_(col) {}
    size_t line() const { return line_; }
    size_t column() const { return col_; }
private:
    size_t line_;
    size_t col_;
};

// Minimal zero-dependency JSON value (object / array / string / number / bool / null).
class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Json() = default;
    static Json makeNull() { return Json(); }
    static Json makeBool(bool b) { Json j; j.type_ = Type::Bool; j.bool_ = b; return j; }
    static Json makeNumber(double d) { Json j; j.type_ = Type::Number; j.num_ = d; return j; }
    static Json makeString(std::string s) { Json j; j.type_ = Type::String; j.str_ = std::move(s); return j; }
    static Json makeArray() { Json j; j.type_ = Type::Array; return j; }
    static Json makeObject() { Json j; j.type_ = Type::Object; return j; }

    Type type() const { return type_; }
    bool isNull() const { return type_ == Type::Null; }
    bool isBool() const { return type_ == Type::Bool; }
    bool isNumber() const { return type_ == Type::Number; }
    bool isString() const { return type_ == Type::String; }
    bool isArray() const { return type_ == Type::Array; }
    bool isObject() const { return type_ == Type::Object; }

    bool asBool() const { return bool_; }
    double asNumber() const { return num_; }
    const std::string& asString() const { return str_; }
    const std::vector<Json>& items() const { return arr_; }
    std::vector<Json>& items() { return arr_; }
    const std::map<std::string, Json>& members() const { return obj_; }

    void push(Json v) { type_ = Type::Array; arr_.push_back(std::move(v)); }
    void set(const std::string& key, Json v) { type_ = Type::Object; obj_[key] = std::move(v); }
    bool has(const std::string& key) const { return type_ == Type::Object && obj_.count(key) > 0; }
    const Json* find(const std::string& key) const {
        if (type_ != Type::Object) return nullptr;
        auto it = obj_.find(key);
        return (it == obj_.end()) ? nullptr : &it->second;
    }

    // Throws JsonError on malformed input. Rejects trailing garbage, NaN/Inf tokens, bad escapes.
    static Json parse(const std::string& text);
    // Pretty (2-space indent) when pretty=true, else compact single line.
    std::string dump(bool pretty = true, int indent = 0) const;

private:
    Type type_ = Type::Null;
    bool bool_ = false;
    double num_ = 0.0;
    std::string str_;
    std::vector<Json> arr_;
    std::map<std::string, Json> obj_;
};

} // namespace mphys_gym
