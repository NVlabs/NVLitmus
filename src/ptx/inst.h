// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <optional>
#include <set>
#include <string_view>
#include <variant>

#include "common.h"

namespace rubigi {
namespace ptx {

struct ModifierForm {
    std::string name_;
    bool optional_ = false;
};

enum OperandType {
    VALUE,
    ADDRESS,
    PARAM,   // ret-param or param-list
    SINK,    // the underscore
    VECTOR,  // tensormap syntax
};

struct OperandForm {
    std::string name_;
    bool optional_ = false;
    bool optionally_negated_ = false;
    std::string offset_;
    // i of an array element a[i] (PTX ISA 9.4, "Arrays as Operands")
    std::string index_;
    OperandType type_ = OperandType::VALUE;

    // not common, but e.g., see "ld d, [a]{.unified}"
    std::vector<ModifierForm> modifiers_;
};

// Tracks the currently open [ ... ] bracket group across the per-operand
// parseOperandForm calls of one instruction form.
struct OperandBracketState {
    int open_group = -1;
    int next_group = 0;
};

struct Operand {
    std::string name_;
    OperandType type_ = OperandType::VALUE;
    bool negated_ = false;
    int offset_ = 0;

    // not common, but e.g., see "ld d, [a]{.unified}"
    std::set<std::string> modifiers_;

    // the register index of an array element a[r] (PTX ISA 9.4, "Arrays as
    // Operands")
    std::string index_;

    inline static bool isLiteral(const std::string& s) {
        return s.length() > 0 &&
               (isdigit(s.at(0)) ||
                (s.size() > 1 && s.at(0) == '-' && isdigit(s.at(1))));
    }
};

struct InstructionForm {
    std::string string_;
    std::string opcode_;
    std::vector<ModifierForm> modifiers_;
    std::vector<OperandForm> operands_;
    std::map<std::string, std::set<std::string>> options_;

    static std::map<std::string, std::shared_ptr<InstructionForm>> forms_;
    static std::shared_ptr<InstructionForm> parseInstructionForm(std::string s,
                                                                 unsigned& pos);
    static void init();

    // parse instruction forms from a string and return
    static std::map<std::string, std::shared_ptr<InstructionForm>>
    parseInstructionForms(std::string s);

  private:
    static OperandForm parseOperandForm(std::string s, unsigned& pos,
                                        OperandBracketState& bracket_state);

    // parse instruction forms from a string and register them in the `forms_`
    // map
    static void registerInstructionForms(std::string s);
};

struct Instruction {
    Instruction(std::string s, std::shared_ptr<InstructionForm> form,
                int cuda_line, int ptx_line)
        : string_(s),
          form_(std::move(form)),
          cuda_line_(cuda_line),
          ptx_line_(ptx_line) {}

    std::string string_;
    std::shared_ptr<InstructionForm> form_;
    int cuda_line_;
    int ptx_line_;

    std::string predicate_;
    std::string opcode_;
    std::map<std::string, std::string> modifiers_;
    std::map<std::string, Operand> operands_;
    std::string toString();

    bool hasOperand(std::string operand) const;
};

inline constexpr std::array<std::string_view, 3> ASSERTION_OPCODES = {
    "assert", "permit", "assume"};

bool isAssertionOpcode(std::string_view opcode);

std::string instrFailMsg(std::optional<const Instruction*> i,
                         const std::string& position, std::string problem,
                         std::string exp, std::string act, std::string fix);

// Why/how-far a form match failed, for reporting the closest missing modifier.
enum class MatchFailReason {
    OpcodeMismatch,
    MissingRequiredMod,
    WrongOrExtraModifier,
    OperandIssue,
};

struct MatchAttempt {
    MatchFailReason reason_ = MatchFailReason::OpcodeMismatch;
    unsigned depth_ = 0;  // template modifier slot reached before failing
    std::string missing_mod_;
    bool missing_is_option_set_ = false;
    const std::set<std::string>* allowed_ = nullptr;  // into form's options_
    std::shared_ptr<InstructionForm> form_;
    std::string instr_text_;
};

// A per-form match either succeeds (the parsed instruction) or fails (why).
using MatchResult = std::variant<std::shared_ptr<Instruction>, MatchAttempt>;

class InstructionParser {
  public:
    std::shared_ptr<Instruction> parseInstruction(std::string s,
                                                  int cuda_line = 0,
                                                  int ptx_line = 0);
    std::shared_ptr<Instruction> parseInstruction(std::string s, unsigned& pos,
                                                  int cuda_line = 0,
                                                  int ptx_line = 0,
                                                  std::string thread = "");
    void testParseInstruction(std::string s);

  private:
    std::shared_ptr<Instruction> parseInstructionImpl(std::string s,
                                                      unsigned& pos,
                                                      int cuda_line,
                                                      int ptx_line,
                                                      std::string thread);

    MatchResult parseInstruction(std::string s, unsigned& pos,
                                 std::shared_ptr<InstructionForm> t,
                                 int cuda_line, int ptx_line,
                                 std::string thread);

    // Fallback when strict matching fails: modifiers in any order. Feeds any
    // missing-required-modifier finding back into best/have_best so the caller
    // can report the same targeted diagnostic as the strict pass.
    std::shared_ptr<Instruction> parseInstructionRelaxed(
        std::string s, unsigned& pos, int cuda_line, int ptx_line,
        std::string thread, MatchAttempt& best, bool& have_best);
};

}  // namespace ptx
}  // namespace rubigi
