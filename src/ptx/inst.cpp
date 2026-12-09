// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "ptx/inst.h"

#include <algorithm>
#include <cctype>

namespace {

// Reads an address offset, an integer literal (PTX ISA 9.4, "Integer
// Constants").
int stoi(std::string& s) {
    std::string n = s;
    if (!n.empty() && n.back() == 'U') {
        n.pop_back();
    }
    size_t i = (!n.empty() && n[0] == '-') ? 1 : 0;
    int base = 0;
    if (n.size() > i + 2 && n[i] == '0' &&
        (n[i + 1] == 'b' || n[i + 1] == 'B')) {
        n.erase(i, 2);  // strtoull reads 0b only from C23
        base = 2;
    }
    size_t pos = 0;
    int64_t v = rubigi::stollOrUnsigned(n, &pos, base);
    if (pos != n.size()) {
        RAISE("Bad address offset '" + s + "'");
    }
    return (int)v;
}

bool isAlnum(char c) {
    return isalnum(c) || c == '_' || c == '-' || c == ':' || c == '%' ||
           c == '$';
}

bool isWhitespace(char c) {
    return c == ' ' || c == '\n' || c == '\t';
}

inline void advance(std::string s, unsigned& pos) {
    pos++;
    ASSERT(pos < s.size());
    // out() << s[pos] << std::flush;
}

inline void advanceWhitespace(std::string s, unsigned& pos) {
    while (true) {
        if (pos + 1 == s.size()) {
            break;
        } else if (isWhitespace(s[pos])) {
            advance(s, pos);
        } else if (pos + 1 < s.size() && s[pos] == '/' && s[pos + 1] == '/') {
            while (s[pos] != '\n') {
                advance(s, pos);
            }
        } else {
            break;
        }
    }
}

}  // namespace

namespace rubigi {
namespace ptx {

bool isAssertionOpcode(std::string_view opcode) {
    return std::find(ASSERTION_OPCODES.begin(), ASSERTION_OPCODES.end(),
                     opcode) != ASSERTION_OPCODES.end();
}

std::map<std::string, std::shared_ptr<InstructionForm>> InstructionForm::forms_;

std::string instrFailMsg(std::optional<const Instruction*> i,
                         const std::string& position, std::string problem,
                         std::string exp, std::string act, std::string fix) {
    if (i) {
        return BOLD("Instruction: ") + quote(i.value()->string_) + ".\n" +
               BOLD("Line: ") + position + ".\n" + BOLD("Problem: ") + problem +
               ".\n" + BOLD("Expected: ") + exp + ".\n" + BOLD("Actual: ") +
               act + ".\n" + BOLD("Fix: ") + fix + ".";
    }
    return BOLD("Problem: ") + problem + ".\n" + BOLD("Expected: ") + exp +
           ".\n" + BOLD("Actual: ") + act + ".\n" + BOLD("Fix: ") + fix + ".";
}

namespace {

void validateMbarrierSemScope(const Instruction* i, const std::string& thread) {
    if (i->opcode_ != "mbarrier") {
        return;
    }

    auto sem = i->modifiers_.find("sem");
    auto scope = i->modifiers_.find("scope");
    if (sem == i->modifiers_.end() || scope == i->modifiers_.end()) {
        return;
    }

    bool has_sem = !sem->second.empty();
    bool has_scope = !scope->second.empty();
    if (has_sem == has_scope) {
        return;
    }

    std::string line_pos =
        thread.empty()
            ? "line " + std::to_string(i->ptx_line_)
            : "thread " + thread + ":line " + std::to_string(i->ptx_line_);
    std::string present = has_sem ? ".sem" : ".scope";
    std::string missing = has_sem ? ".scope" : ".sem";
    std::string msg =
        "Parser Error!\n" +
        instrFailMsg(i, line_pos,
                     "The .sem and .scope modifiers must be specified together",
                     "both modifiers to be specified, or both modifiers to be "
                     "omitted",
                     "only the " + quote(present) + " modifier was specified",
                     "Add the " + quote(missing) + " modifier, or remove the " +
                         quote(present) + " modifier");
    ASSERT_MSG(false, msg);
}

// The scalar atom operations each type allows; .f16, .f16x2, .bf16 and
// .bf16x2 also require .noftz (PTX ISA 9.4, atom, Table 41).
const std::vector<std::pair<std::string, std::set<std::string>>> ATOM_TYPE_OPS =
    {
        {"u32", {"add", "inc", "dec", "min", "max"}},
        {"s32", {"add", "min", "max"}},
        {"u64", {"add", "min", "max"}},
        {"s64", {"min", "max"}},
        {"f32", {"add"}},
        {"f64", {"add"}},
        {"f16", {"add"}},
        {"f16x2", {"add"}},
        {"bf16", {"add"}},
        {"bf16x2", {"add"}},
        {"b16", {"cas"}},
        {"b32", {"and", "or", "xor", "exch", "cas"}},
        {"b64", {"and", "or", "xor", "exch", "cas"}},
        {"b128", {"exch", "cas"}},
};

void validateAtomOpType(const Instruction* i, const std::string& thread) {
    if (i->opcode_ != "atom") {
        return;
    }

    auto op = i->modifiers_.find("op");
    auto type = i->modifiers_.find("type");
    if (op == i->modifiers_.end() || type == i->modifiers_.end()) {
        return;
    }

    std::string line_pos =
        thread.empty()
            ? "line " + std::to_string(i->ptx_line_)
            : "thread " + thread + ":line " + std::to_string(i->ptx_line_);
    std::string name = "atom." + op->second;

    std::vector<std::string> allowed;
    bool valid = false;
    for (const auto& [t, ops] : ATOM_TYPE_OPS) {
        if (ops.count(op->second)) {
            allowed.push_back("." + t);
            valid = valid || t == type->second;
        }
    }
    if (!valid) {
        std::string list;
        for (size_t k = 0; k < allowed.size(); k++) {
            if (k > 0) {
                list += k + 1 == allowed.size() ? " or " : ", ";
            }
            list += allowed[k];
        }
        ASSERT_MSG(
            false,
            "Parser Error!\n" +
                instrFailMsg(
                    i, line_pos, name + " does not take ." + type->second,
                    "a type the PTX ISA allows for " + name + ": " + list,
                    "." + type->second, "Use one of those types"));
    }

    auto noftz = i->modifiers_.find("noftz");
    bool half = type->second == "f16" || type->second == "f16x2" ||
                type->second == "bf16" || type->second == "bf16x2";
    if (half && (noftz == i->modifiers_.end() || noftz->second.empty())) {
        ASSERT_MSG(
            false,
            "Parser Error!\n" +
                instrFailMsg(i, line_pos,
                             name + "." + type->second + " requires .noftz",
                             ".noftz, which the PTX ISA requires for "
                             "atom.add on .f16, .f16x2, .bf16 and "
                             ".bf16x2",
                             "no .noftz", "Add .noftz"));
    }
}

}  // namespace

ModifierForm parseModifierForm(std::string s, unsigned& pos) {
    ModifierForm m;

    if (s[pos] == '{') {
        m.optional_ = true;
        advance(s, pos);
    }

    ASSERT_MSG(s[pos] == '.',
               "Unexpected character '" + s[pos] + "'\n" + snippet(s, pos));
    advance(s, pos);

    while (true) {
        char c = s[pos];
        if (isAlnum(c)) {
            m.name_ += c;
        } else if (c == '}') {
            ASSERT(m.optional_);
            advance(s, pos);
            break;
        } else if (c == '.') {
            ASSERT(!m.optional_);
            break;
        } else if (c == '{' || c == ';' || c == ',') {
            ASSERT(!m.optional_);
            break;
        } else if (isWhitespace(c)) {
            ASSERT(!m.optional_);
            break;
        } else {
            ASSERT_MSG(false, "Unexpected character '" + s[pos] + "'");
        }
        advance(s, pos);
    }
    ASSERT_MSG(!m.name_.empty(),
               "Empty modifier name after '.'\n" + snippet(s, pos));
    return m;
}

OperandForm InstructionForm::parseOperandForm(
    std::string s, unsigned& pos, OperandBracketState& bracket_state) {
    OperandForm o;
    bool in_brace_tuple = false;

    if (s[pos] == '{') {
        o.optional_ = true;
        in_brace_tuple = true;
        advance(s, pos);
    }

    if (s[pos] == ',') {
        advance(s, pos);
    }

    advanceWhitespace(s, pos);

    while (true) {
        char c = s[pos];
        if (c == '[' && !o.name_.empty() && bracket_state.open_group == -1) {
            // An array element a[i] (PTX ISA 9.4, "Arrays as Operands").
            advance(s, pos);
            while (s[pos] != ']') {
                if (!isWhitespace(s[pos])) o.index_ += s[pos];
                advance(s, pos);
            }
            advance(s, pos);
        } else if (c == '[') {
            o.type_ = OperandType::ADDRESS;
            ASSERT_MSG(bracket_state.open_group == -1,
                       "Nested '[' in instruction form\n" + snippet(s, pos));
            bracket_state.open_group = bracket_state.next_group++;
            advance(s, pos);
        } else if (c == '(') {
            o.type_ = OperandType::PARAM;
            advance(s, pos);
        } else if (c == ']') {
            ASSERT_MSG(
                bracket_state.open_group != -1,
                "Unmatched ']' in instruction form\n"
                "Expected: an earlier '[' before this closing bracket\n" +
                    snippet(s, pos));
            ASSERT(o.type_ == OperandType::ADDRESS ||
                   o.type_ == OperandType::VALUE ||
                   o.type_ == OperandType::VECTOR);
            // 1d tensors have the syntax {0}
            bracket_state.open_group = -1;
            advance(s, pos);
        } else if (c == ')') {
            ASSERT(o.type_ == OperandType::PARAM);
            advance(s, pos);
            return o;
        } else if (c == '}') {
            ASSERT(o.optional_ || o.type_ == OperandType::VECTOR);
            advance(s, pos);
            in_brace_tuple = false;
        } else if (isAlnum(c)) {
            o.name_ += c;
            advance(s, pos);
        } else if (isWhitespace(c)) {
            advance(s, pos);
        } else if (c == '!') {
            ASSERT(!o.optionally_negated_);
            o.optionally_negated_ = true;
            advance(s, pos);
        } else if (c == '{') {
            if (o.name_.empty()) {
                ASSERT(pos + 1 < s.size());
                if (s[pos + 1] == '!') {
                    ASSERT(!o.optionally_negated_);
                    o.optionally_negated_ = true;
                    ASSERT(pos + 2 < s.size());
                    ASSERT(s[pos + 2] == '}');
                    advance(s, pos);
                    advance(s, pos);
                    advance(s, pos);
                } else {
                    o.type_ = OperandType::VECTOR;
                    in_brace_tuple = true;
                    advance(s, pos);
                }
            } else {
                if (s[pos + 1] == ',') {
                    return o;
                }
                o.modifiers_.push_back(parseModifierForm(s, pos));
            }
        } else if (c == '.') {
            if (in_brace_tuple) {
                o.name_ += c;
                advance(s, pos);
            } else {
                o.modifiers_.push_back(parseModifierForm(s, pos));
            }
        } else if (c == ',') {
            if (o.type_ == OperandType::PARAM || in_brace_tuple) {
                o.name_ += c;
                advance(s, pos);
            } else if (o.name_ == "_") {
                o.type_ = SINK;
                return o;
            } else {
                return o;
            }
        } else if (c == ';') {
            return o;
        } else if (c == '+') {
            advance(s, pos);
            advanceWhitespace(s, pos);
            std::string ns;
            while (s[pos] == '-' || isAlnum(s[pos])) {
                ns += s[pos];
                advance(s, pos);
            }
            ASSERT(!ns.empty());
            o.offset_ = ns;
        } else if (c == '|') {
            advance(s, pos);
            std::string ns;
            while (isAlnum(s[pos])) {
                ns += s[pos];
                advance(s, pos);
            }
            ASSERT(!ns.empty());
            o.name_ += "|" + ns;
        } else {
            ASSERT_MSG(false, "Unexpected character '" + s[pos] + "'\n" +
                                  snippet(s, pos));
        }
    }
}

std::shared_ptr<InstructionForm> InstructionForm::parseInstructionForm(
    std::string s, unsigned& pos) {
    ASSERT(!s.empty());
    advanceWhitespace(s, pos);

    ASSERT_MSG(isAlnum(s[pos]),
               "Unexpected character '" + s[pos] + "'\n" + snippet(s, pos));

    unsigned starting_pos = pos;

    auto i = std::make_shared<InstructionForm>();

    while (isAlnum(s[pos]) && pos + 1 < s.size()) {
        advance(s, pos);
        // A label ends at its colon, even with no space before its
        // instruction (PTX ISA 9.4, "Source Format" and "Statements")
        if (s[pos - 1] == ':') break;
    }
    ASSERT(pos > starting_pos);

    i->opcode_ = s.substr(starting_pos, pos - starting_pos);
    if (i->opcode_.back() == ':') {
        i->opcode_ = "label";
        return i;
    }

    // A '{' not followed by '.' opens a vector operand, as in .b32{%r1, %r2}.
    while (s[pos] == '.' || (s[pos] == '{' && s[pos + 1] == '.')) {
        i->modifiers_.push_back(parseModifierForm(s, pos));
    }

    advanceWhitespace(s, pos);
    // Also take a modifier after a space, as in add.s32 .sat.
    while (s[pos] == '.') {
        i->modifiers_.push_back(parseModifierForm(s, pos));
        advanceWhitespace(s, pos);
    }

    if (s[pos] == ';') {
        i->string_ = s.substr(starting_pos, pos - starting_pos);
        if (pos + 1 < s.size()) {
            advance(s, pos);
        }
        return i;
    }

    OperandBracketState bracket_state;
    while (true) {
        i->operands_.push_back(parseOperandForm(s, pos, bracket_state));

        if (s[pos] == ',' || s[pos] == '{' || s[pos] == '}') {
            continue;
        } else if (s[pos] == ';') {
            ASSERT_MSG(bracket_state.open_group == -1,
                       "Unclosed '[' in instruction form\n"
                       "Expected: ']' before the terminating ';'\n" +
                           snippet(s, pos));
            i->string_ = s.substr(starting_pos, pos - starting_pos);
            if (pos + 1 < s.size()) {
                advance(s, pos);
            }
            // out() << "Parsed '" << i->string_ << "'\n";
            return i;
        } else {
            ASSERT_MSG(false, "Unexpected character " + s[pos]);
        }
    }
}

std::set<std::string> parseOptionList(std::string s, unsigned& pos) {
    std::set<std::string> options;

    ASSERT(s[pos] == '{');
    advance(s, pos);

    advanceWhitespace(s, pos);

    std::string option;
    while (true) {
        if (s[pos] == '.') {
            // skip the initial '.'.  A few options do have '.' in the
            // middle, e.g., fence.proxy.proxykind with .proxykind=async.global,
            // but hack around them
            ASSERT_MSG(option.empty(), "Period within modifier option?");
            advance(s, pos);
        } else if (isAlnum(s[pos])) {
            option += s[pos];
            advance(s, pos);
        } else if (s[pos] == '{') {
            std::set<std::string> suboptions = parseOptionList(s, pos);
            ASSERT(!suboptions.empty());
            if (!option.empty()) {
                options.insert(option);
            }
            for (auto& i : suboptions) {
                options.insert(option + i);
            }
            option.clear();
        } else if (s[pos] == ',' || isWhitespace(s[pos])) {
            if (!option.empty()) {
                options.insert(option);
                option.clear();
            }
            advance(s, pos);
        } else if (s[pos] == '}') {
            if (!option.empty()) {
                options.insert(option);
            }
            advance(s, pos);
            return options;
        } else {
            ASSERT_MSG(false, "Unexpected character '" + s[pos] + "'");
        }
    }
}

void parseOption(std::string s, unsigned& pos, InstructionForm* i) {
    ASSERT(s[pos] == '.');
    advance(s, pos);

    std::string name;
    while (isAlnum(s[pos])) {
        name += s[pos];
        advance(s, pos);
    }
    ASSERT(!name.empty());

    auto r = i->options_.insert({name, {}});
    ASSERT_MSG(r.second, "Duplicate option name");

    std::string msg =
        "Parser Error, unexpected space ' ' in instruction form:\n" +
        quote(i->string_);
    ASSERT_MSG(s[pos] == ' ', msg);
    advanceWhitespace(s, pos);

    ASSERT(s[pos] == '=');
    advance(s, pos);

    advanceWhitespace(s, pos);

    std::set<std::string> options = parseOptionList(s, pos);
    ASSERT(!options.empty());
    for (auto& option : options) {
        ASSERT(!option.empty());
        i->options_[name].insert(option);
    }

    // Occasionally the semicolon is missing
    if (s[pos] == ';') {
        advance(s, pos);
    }
}

void parseOptions(std::string s, InstructionForm* i, unsigned& pos) {
    advanceWhitespace(s, pos);

    while (true) {
        if (pos == s.size()) {
            return;
        } else if (isWhitespace(s[pos])) {
            if (pos == s.size() - 1) {
                return;
            }
            advanceWhitespace(s, pos);
        } else if (s[pos] == '.') {
            parseOption(s, pos, i);
        } else {
            return;
        }
    }
}

std::map<std::string, std::shared_ptr<InstructionForm>>
InstructionForm::parseInstructionForms(std::string s) {
    unsigned pos = 0;
    std::map<std::string, std::shared_ptr<InstructionForm>> forms;

    while (pos + 1 < s.size()) {
        while (isWhitespace(s[pos])) {
            if (pos + 1 < s.size()) {
                advanceWhitespace(s, pos);
            } else {
                return forms;
            }
        }

        if (s[pos] == '.') {
            ASSERT(!forms.empty());
            unsigned pos_after_options = 0;
            for (auto& i : forms) {
                unsigned options_pos = pos;
                parseOptions(s, i.second.get(), options_pos);
                pos_after_options = options_pos;
            }
            pos = pos_after_options;
        } else {
            std::shared_ptr<InstructionForm> form =
                parseInstructionForm(s, pos);
            auto r = forms.insert({form->string_, std::move(form)});
            ASSERT(r.second);
        }
    }

    return forms;
}

void InstructionForm::registerInstructionForms(std::string s) {
    auto forms = parseInstructionForms(s);
    forms_.insert(forms.begin(), forms.end());
}

MatchResult InstructionParser::parseInstruction(
    std::string s, unsigned& pos, std::shared_ptr<InstructionForm> t,
    int cuda_line, int ptx_line, std::string thread) {
    auto i = std::make_shared<Instruction>(s, t, cuda_line, ptx_line);

    unsigned start = pos;

    if (s[pos] == '@') {
        advance(s, pos);
        if (s[pos] == '!') {
            i->predicate_ += s[pos];
            advance(s, pos);
        }
        while (s[pos] == '%' || s[pos] == '_' || isalnum(s[pos])) {
            i->predicate_ += s[pos];
            advance(s, pos);
        }
        advanceWhitespace(s, pos);
    }

    std::shared_ptr<InstructionForm> f =
        InstructionForm::parseInstructionForm(s, pos);
    if (f->opcode_ != "label" && f->opcode_ != t->opcode_) {
        return MatchAttempt{MatchFailReason::OpcodeMismatch};
    }
    i->opcode_ = f->opcode_;

    if (i->opcode_ == "label") {
        i->form_.reset();
        i->string_ = s.substr(start, pos - start);
        return i;
    }

    unsigned m = 0;
    unsigned ti = 0;
    for (auto& t_mod_form : t->modifiers_) {
        unsigned slot = ti++;
        std::string t_mod = t_mod_form.name_;
        if (m >= f->modifiers_.size()) {
            if (t_mod_form.optional_) {
                i->modifiers_[t_mod] = "";
                continue;
            } else {
                // Ran out of modifiers with a required one still unmatched.
                auto o = t->options_.find(t_mod);
                MatchAttempt a;
                a.reason_ = MatchFailReason::MissingRequiredMod;
                a.depth_ = slot;
                a.missing_mod_ = t_mod;
                a.missing_is_option_set_ = (o != t->options_.end());
                a.allowed_ = (o != t->options_.end()) ? &o->second : nullptr;
                a.form_ = t;
                a.instr_text_ = s.substr(start, pos - start);
                return a;
            }
        }

        std::string f_mod = f->modifiers_[m].name_;

        auto o = t->options_.find(t_mod);

        if (f_mod == t_mod) {
            ASSERT(o == t->options_.end());
            i->modifiers_[t_mod] = f_mod;
            m++;
        } else if (o != t->options_.end()) {
            auto& options = o->second;
            if (options.find(f_mod) != options.end()) {
                i->modifiers_[t_mod] = f_mod;
                m++;
            } else if (t_mod_form.optional_) {
                i->modifiers_[t_mod] = "";
            } else {
                // Supplied modifier is not a valid required modifier.
                MatchAttempt a;
                a.reason_ = MatchFailReason::WrongOrExtraModifier;
                a.depth_ = slot;
                a.form_ = t;
                return a;
            }
        } else {
            if (t_mod_form.optional_) {
                i->modifiers_[t_mod] = "";
            } else {
                // Supplied modifier isn't the required literal modifier.
                MatchAttempt a;
                a.reason_ = MatchFailReason::WrongOrExtraModifier;
                a.depth_ = slot;
                a.form_ = t;
                return a;
            }
        }
    }

    if (m != f->modifiers_.size()) {
        // Extra modifiers the form didn't consume.
        MatchAttempt a;
        a.reason_ = MatchFailReason::WrongOrExtraModifier;
        a.depth_ = m;
        a.form_ = t;
        return a;
    }

    for (unsigned o = 0; o < f->operands_.size(); o++) {
        if (o >= t->operands_.size()) {
            // out() << "Too many operands\n";
            MatchAttempt a;
            a.reason_ = MatchFailReason::OperandIssue;
            a.form_ = t;
            return a;
        }
        OperandForm& f_op = f->operands_[o];
        OperandForm& t_op = t->operands_[o];
        // An array element a[i] is also an address operand.
        bool element =
            !f_op.index_.empty() && t_op.type_ == OperandType::ADDRESS;
        if (t_op.type_ != f_op.type_ && !element) {
            // out() << "Operand type mismatch\n";
            MatchAttempt a;
            a.reason_ = MatchFailReason::OperandIssue;
            a.form_ = t;
            return a;
        }

        // FIXME this is a hack
        // It works for "tid.x" etc
        // It doesn't work for ".unified"
        for (auto& i : f_op.modifiers_) {
            f_op.name_ += "." + i.name_;
        }

        i->operands_[t_op.name_] = {f_op.name_,
                                    element ? t_op.type_ : f_op.type_,
                                    f_op.optionally_negated_,
                                    stoi(f_op.offset_),
                                    {},
                                    f_op.index_};
    }
    for (unsigned o = f->operands_.size(); o < t->operands_.size(); o++) {
        OperandForm& t_op = t->operands_[o];
        if (!t_op.optional_) {
            // Missing a required operand -- invalid regardless of
            // --experimental.
            std::string line_pos =
                thread.empty()
                    ? "line " + std::to_string(ptx_line)
                    : "thread " + thread + ":line " + std::to_string(ptx_line);
            ASSERT_MSG(false,
                       "Parser Error!\n" + BOLD("Instruction: ") +
                           quote(s.substr(start, pos - start)) + "\n" +
                           BOLD("Line: ") + line_pos + ".\n" + BOLD("Form: ") +
                           quote(t->string_) + "\n" + BOLD("Problem: ") +
                           "Missing required operand " + quote(t_op.name_) +
                           ".\n" + BOLD("Expected: ") + "Operand " +
                           quote(t_op.name_) + " to be supplied.\n" +
                           BOLD("Actual: ") + "Operand not supplied.\n" +
                           BOLD("Fix: ") + "Supply the missing operand.\n" +
                           snippet(s, start));
        }
        i->operands_[t_op.name_] = {""};
    }

    i->string_ = s.substr(start, pos - start);

    return i;
}

std::shared_ptr<Instruction> InstructionParser::parseInstruction(
    std::string s, unsigned& pos, int cuda_line, int ptx_line,
    std::string thread) {
    std::shared_ptr<Instruction> i =
        parseInstructionImpl(std::move(s), pos, cuda_line, ptx_line, thread);
    if (i) {
        validateMbarrierSemScope(i.get(), thread);
        validateAtomOpType(i.get(), thread);
    }
    return i;
}

std::shared_ptr<Instruction> InstructionParser::parseInstructionImpl(
    std::string s, unsigned& pos, int cuda_line, int ptx_line,
    std::string thread) {
    MatchAttempt best;
    bool have_best = false;
    for (auto i : InstructionForm::forms_) {
        unsigned p = pos;
        MatchResult r =
            parseInstruction(s, p, i.second, cuda_line, ptx_line, thread);
        if (auto* inst = std::get_if<std::shared_ptr<Instruction>>(&r)) {
            pos = p;
            return *inst;
        }
        const MatchAttempt& attempt = std::get<MatchAttempt>(r);
        // Closest form lacking a required modifier (deepest slot; tie: string).
        if (attempt.reason_ == MatchFailReason::MissingRequiredMod) {
            if (!have_best || attempt.depth_ > best.depth_ ||
                (attempt.depth_ == best.depth_ &&
                 attempt.form_->string_ < best.form_->string_)) {
                best = attempt;
                have_best = true;
            }
        }
    }
    // Strict matching is positional; retry with modifiers in any order.
    if (auto inst = parseInstructionRelaxed(s, pos, cuda_line, ptx_line, thread,
                                            best, have_best)) {
        return inst;
    }
    // No form matched: report the closest missing required modifier, else
    // generic.
    if (have_best) {
        std::string mod = "." + best.missing_mod_;
        std::string expected;
        if (best.missing_is_option_set_ && best.allowed_) {
            std::string vals;
            for (const auto& v : *best.allowed_) {
                vals += (vals.empty() ? "" : ", ") + v;
            }
            expected = "one of { " + vals + " } required.";
        } else {
            expected = quote(mod) + " required.";
        }
        std::string line_pos =
            thread.empty()
                ? "line " + std::to_string(ptx_line)
                : "thread " + thread + ":line " + std::to_string(ptx_line);
        ASSERT_MSG(false, "Parser Error!\n" + BOLD("Instruction: ") +
                              quote(best.instr_text_) + "\n" + BOLD("Line: ") +
                              line_pos + ".\n" + BOLD("Form: ") +
                              quote(best.form_->string_) + "\n" +
                              BOLD("Problem: ") + "Missing required modifier " +
                              quote(mod) + ".\n" + BOLD("Expected: ") +
                              expected + "\n" + BOLD("Actual: ") +
                              "Modifier not supplied.\n" + BOLD("Fix: ") +
                              "Supply the missing " + quote(mod) +
                              " modifier.\n" + snippet(s, pos));
    }
    return nullptr;
}

std::shared_ptr<Instruction> InstructionParser::parseInstructionRelaxed(
    std::string s, unsigned& pos, int cuda_line, int ptx_line,
    std::string thread, MatchAttempt& best, bool& have_best) {
    std::shared_ptr<Instruction> best_inst;
    unsigned best_pos = pos;
    int best_fixed = -1;

    // A duplicated-slot conflict, reported if nothing else matches.
    bool have_dup = false;
    std::shared_ptr<InstructionForm> dup_form;
    std::string dup_text, dup_slot, dup_have, dup_extra;

    // The closest form missing only a required modifier, surfaced only if no
    // form matched its modifiers completely (else the problem is elsewhere).
    MatchAttempt miss;
    bool have_miss = false;
    bool modifiers_complete = false;

    // Try every form; keep the best order-independent match.
    for (auto& entry : InstructionForm::forms_) {
        std::shared_ptr<InstructionForm> t = entry.second;
        unsigned p = pos;
        unsigned start = p;
        auto i = std::make_shared<Instruction>(s, t, cuda_line, ptx_line);

        // Skip an optional predicate.
        if (s[p] == '@') {
            advance(s, p);
            if (s[p] == '!') {
                i->predicate_ += s[p];
                advance(s, p);
            }
            while (s[p] == '%' || s[p] == '_' || isalnum(s[p])) {
                i->predicate_ += s[p];
                advance(s, p);
            }
            advanceWhitespace(s, p);
        }

        std::shared_ptr<InstructionForm> f =
            InstructionForm::parseInstructionForm(s, p);
        if (f->opcode_ != t->opcode_) {
            continue;
        }
        i->opcode_ = f->opcode_;

        // Assign each modifier to the first slot that accepts it, any order,
        // and note unfilled required slots. A missing option value (.type) is a
        // genuine omission; a missing fixed literal (.arrive) means a different
        // instruction was intended, so that stays a generic error.
        std::vector<bool> used(f->modifiers_.size(), false);
        int fixed = 0;
        bool missing_fixed = false;
        bool missing_opt = false;
        unsigned missing_slot = 0;
        std::string missing_name;
        const std::set<std::string>* missing_allowed = nullptr;
        unsigned slot = 0;
        for (auto& t_mod_form : t->modifiers_) {
            const std::string& t_mod = t_mod_form.name_;
            auto o = t->options_.find(t_mod);
            bool is_option = (o != t->options_.end());
            // First unconsumed token this slot accepts.
            int match_idx = -1;
            for (unsigned k = 0; k < f->modifiers_.size(); k++) {
                if (used[k]) {
                    continue;
                }
                const std::string& tok = f->modifiers_[k].name_;
                bool accepts =
                    is_option ? (o->second.count(tok) > 0) : (tok == t_mod);
                if (accepts) {
                    match_idx = (int)k;
                    break;
                }
            }
            if (match_idx == -1) {
                i->modifiers_[t_mod] = "";
                if (!t_mod_form.optional_) {
                    if (!is_option) {
                        missing_fixed = true;
                    } else if (!missing_opt) {
                        missing_opt = true;
                        missing_slot = slot;
                        missing_name = t_mod;
                        missing_allowed = &o->second;
                    }
                }
            } else {
                i->modifiers_[t_mod] = f->modifiers_[match_idx].name_;
                used[match_idx] = true;
                if (!is_option) {
                    fixed++;
                }
            }
            slot++;
        }

        // A leftover token is an unknown or extra modifier; note a duplicate of
        // an already-filled slot for a specific error.
        bool leftover = false;
        for (unsigned k = 0; k < f->modifiers_.size(); k++) {
            if (used[k]) {
                continue;
            }
            leftover = true;
            if (have_dup) {
                continue;
            }
            const std::string& tok = f->modifiers_[k].name_;
            // Find the filled slot this leftover token duplicates.
            for (auto& mf : t->modifiers_) {
                auto o = t->options_.find(mf.name_);
                bool accepts = (o != t->options_.end())
                                   ? (o->second.count(tok) > 0)
                                   : (mf.name_ == tok);
                auto it = i->modifiers_.find(mf.name_);
                if (!accepts || it == i->modifiers_.end() ||
                    it->second.empty()) {
                    continue;
                }
                have_dup = true;
                dup_form = t;
                dup_text = s.substr(start, p - start);
                dup_slot = mf.name_;
                dup_have = it->second;
                dup_extra = tok;
                break;
            }
        }
        // An unknown/extra modifier, or a missing mnemonic literal, means this
        // form isn't the intended one.
        if (leftover || missing_fixed) {
            continue;
        }
        // All tokens consumed but a required option value is missing: remember
        // the closest such form (deepest slot; tie: string).
        if (missing_opt) {
            if (!have_miss || missing_slot > miss.depth_ ||
                (missing_slot == miss.depth_ &&
                 t->string_ < miss.form_->string_)) {
                miss.reason_ = MatchFailReason::MissingRequiredMod;
                miss.depth_ = missing_slot;
                miss.missing_mod_ = missing_name;
                miss.missing_is_option_set_ = true;
                miss.allowed_ = missing_allowed;
                miss.form_ = t;
                miss.instr_text_ = s.substr(start, p - start);
                have_miss = true;
            }
            continue;
        }
        // This form's modifiers are fully satisfied; only operands remain.
        modifiers_complete = true;

        // Operands stay positional; reject the form on any issue.
        bool ops_ok = true;
        for (unsigned o = 0; o < f->operands_.size(); o++) {
            if (o >= t->operands_.size()) {
                ops_ok = false;
                break;
            }
            OperandForm& f_op = f->operands_[o];
            OperandForm& t_op = t->operands_[o];
            bool element =
                !f_op.index_.empty() && t_op.type_ == OperandType::ADDRESS;
            if (t_op.type_ != f_op.type_ && !element) {
                ops_ok = false;
                break;
            }
            // Fold operand-attached modifiers into the operand name.
            for (auto& mod : f_op.modifiers_) {
                f_op.name_ += "." + mod.name_;
            }
            i->operands_[t_op.name_] = {f_op.name_,
                                        element ? t_op.type_ : f_op.type_,
                                        f_op.optionally_negated_,
                                        stoi(f_op.offset_),
                                        {},
                                        f_op.index_};
        }
        // Any operands the form didn't supply must be optional.
        for (unsigned o = f->operands_.size();
             ops_ok && o < t->operands_.size(); o++) {
            if (!t->operands_[o].optional_) {
                ops_ok = false;
                break;
            }
            i->operands_[t->operands_[o].name_] = {""};
        }
        if (!ops_ok) {
            continue;
        }
        i->string_ = s.substr(start, p - start);

        // Best fixed-mnemonic match wins; ties keep the first.
        if (fixed > best_fixed) {
            best_inst = i;
            best_pos = p;
            best_fixed = fixed;
        }
    }

    if (best_inst) {
        pos = best_pos;
        return best_inst;
    }

    // Nothing matched: report a duplicate modifier if we saw one.
    if (have_dup) {
        std::string line_pos =
            thread.empty()
                ? "line " + std::to_string(ptx_line)
                : "thread " + thread + ":line " + std::to_string(ptx_line);
        ASSERT_MSG(
            false,
            "Parser Error!\n" + BOLD("Instruction: ") + quote(dup_text) + "\n" +
                BOLD("Line: ") + line_pos + ".\n" + BOLD("Form: ") +
                quote(dup_form->string_) + "\n" + BOLD("Problem: ") +
                "Duplicate " + quote("." + dup_slot) + " modifier.\n" +
                BOLD("Expected: ") + "at most one " + quote("." + dup_slot) +
                " value.\n" + BOLD("Actual: ") + "both " + quote(dup_have) +
                " and " + quote(dup_extra) + ".\n" + BOLD("Fix: ") +
                "Remove one of the conflicting modifiers.\n" + snippet(s, pos));
    }

    // Surface a missing-required-modifier only if no form matched its modifiers
    // completely, then let the caller raise its targeted diagnostic.
    if (have_miss && !modifiers_complete &&
        (!have_best || miss.depth_ > best.depth_ ||
         (miss.depth_ == best.depth_ &&
          miss.form_->string_ < best.form_->string_))) {
        best = miss;
        have_best = true;
    }
    return nullptr;
}

std::shared_ptr<Instruction> InstructionParser::parseInstruction(std::string s,
                                                                 int cuda_line,
                                                                 int ptx_line) {
    unsigned pos = 0;
    return parseInstruction(s, pos, cuda_line, ptx_line);
}

void InstructionParser::testParseInstruction(std::string s) {
    std::shared_ptr<Instruction> i = parseInstruction(s);
    ASSERT_MSG(i, "Failed to parse '" + s + "'");
    out() << i->toString() << "\n";
}

std::string Instruction::toString() {
    std::stringstream s;

    s << "'" << string_ << "' {\n";
    if (!predicate_.empty()) {
        s << "  @" << predicate_ << "\n";
    }
    s << "  " << opcode_ << "\n\n";
    for (auto& i : modifiers_) {
        s << "  " << i.first << " = " << i.second << "\n";
    }
    s << "\n";
    for (auto& i : operands_) {
        s << "  " << i.first << " = ";
        switch (i.second.type_) {
        case OperandType::ADDRESS:
            s << "[";
            break;
        case OperandType::PARAM:
            s << "(";
            break;
        case OperandType::VALUE:
        case OperandType::SINK:
            break;
        case OperandType::VECTOR:
            s << "{";
            break;
        }

        if (i.second.negated_) {
            s << "!";
        }
        s << i.second.name_;
        if (i.second.offset_ != 0) {
            s << "+" << i.second.offset_;
        }

        switch (i.second.type_) {
        case OperandType::ADDRESS:
            s << "]";
            break;
        case OperandType::PARAM:
            s << ")";
            break;
        case OperandType::VALUE:
        case OperandType::SINK:
            break;
        case OperandType::VECTOR:
            s << "}";
            break;
        }
        s << "\n";
    }
    s << "}\n";

    return s.str();
}

bool Instruction::hasOperand(std::string operand) const {
    auto i = operands_.find(operand);
    if (i == operands_.end()) {
        return false;
    }
    if (i->second.name_.empty()) {
        return false;
    }
    return true;
}

}  // namespace ptx
}  // namespace rubigi
