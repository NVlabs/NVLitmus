// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "ptx/parser.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <optional>
#include <set>
#include <string_view>

#include "ptx/ptx.h"

#define DEBUG_LEXER 0
#define DEBUG_PARSER 0

namespace rubigi {
namespace ptx {

namespace {

class Token {
  public:
    Token(unsigned line, unsigned col, std::string str)
        : line_(line), col_(col), str_(str) {}
    unsigned line_;
    unsigned col_;
    std::string str_;
};

class Parser {
  public:
    Parser() : current_token_(0, 0, "") {
        static bool instruction_forms_initialized = []() {
            if (InstructionForm::forms_.empty()) {
                InstructionForm::init();
            }
            return true;
        }();
        (void)instruction_forms_initialized;
    }

    std::shared_ptr<Program> parse(std::string text, bool simpleptx,
                                   std::string layout = "") {
        text_ = text;
        pos_ = 0;
        line_ = 1;
        col_ = 1;
        loc_line_ = -1;
        macro_id_ = 0;
        current_token_ = Token(0, 0, "");
        simpleptx_ = simpleptx;
        layout_ = layout;

        test_ = std::make_shared<Program>();
        if (simpleptx) {
            if (dump_parser_) {
                out() << "Parsing SimplePTX test.\n";
            }
            test_->all_objects_declared_ = false;
            parseSimplePTXTest();
        } else {
            if (dump_parser_) {
                out() << "Parsing PTX test.\n";
            }
            test_->all_objects_declared_ = true;
            parseTest();
            // With --layout, launch only .entry kernels (PTX ISA 9.4,
            // .entry).
            auto& g = test_->grids_;
            if (!layout_.empty() &&
                std::any_of(g.begin(), g.end(),
                            [](auto& x) { return x.kernel_; })) {
                g.erase(std::remove_if(g.begin(), g.end(),
                                       [](auto& x) { return !x.kernel_; }),
                        g.end());
            }
        }
        if (dump_parser_) {
            out() << "Parsing Finished.\n";
        }
        return test_;
    }

  private:
    std::string text_;
    unsigned pos_;
    unsigned line_;
    unsigned col_;
    int loc_line_;
    bool simpleptx_;
    std::string layout_;          // --layout Nblocks_Mthreads, "" if unset
    std::set<std::string> names;  // names of all grids

    unsigned macro_id_;

    Token current_token_;

    std::shared_ptr<Program> test_;

    InstructionParser instruction_parser_;

    char getChar() {
        if (pos_ >= text_.size()) {
            return '\0';
        } else {
            return text_[pos_];
        }
    }

    void nextChar() {
        char c = getChar();
        pos_++;
        col_++;
        if (c == '\n' || c == '\r') {
            line_++;
            col_ = 1;
        }
    }

    std::string snippet() {
        auto pre = text_.rfind('\n', pos_);
        if (pre == std::string::npos) {
            pre = 0;
        }
        auto post = text_.find('\n', pos_);
        if (post == std::string::npos) {
            post = text_.size();
        }

        std::string r = text_.substr(pre, post - pre);
        for (unsigned i = 0; i < r.size(); i++) {
            if (r[i] == '\t') {
                r[i] = ' ';
            }
        }

        r += '\n';
        for (unsigned i = pre; i + 1 < pos_; i++) {
            r += ' ';
        }
        r += "^\n";

        return r;
    }

    bool isNameChar(char c) const {
        static std::string chars = "$%_.:";
        return isalnum(c) || (chars.find(c) != std::string::npos);
    }

    Token getToken(bool is_comment = true) {
        while (isspace(getChar())) {
            nextChar();
        }

        char c = getChar();

        if (c == '#') {  // cpp line marker
            while (c != '\n' && c != '\0') {
                nextChar();
                c = getChar();
            }
            return getToken(is_comment);
        }

        // Check for comments
        if (c == '/') {
            nextChar();
            c = getChar();
            if (c != '/') {
                return Token(line_, col_ - 1, "/");
            }

            // sometimes the PTX has file strings with // which are not comments
            // we must return only if not in a string
            // luckily we do not depend on file names in any meaningful way...
            // Found a double-slash comment
            while (is_comment) {
                nextChar();
                c = getChar();
                if (c == '\0') {
                    return Token(0, 0, "");
                }
                if (c == '\n') {
                    // Tail recursion: restart on the next line
                    return getToken();
                }
            }
        }

        Token t(line_, col_ - 1, "");

        while (true) {
            c = getChar();

            if (c == '\0') {
                return Token(0, 0, "");
            }

            if (!t.str_.empty() && !isNameChar(c)) {
#if DEBUG_LEXER
                out() << "Breaking at non-name-char " << quote(c) << "\n";
#endif
                break;
            }

            t.str_ += c;
#if DEBUG_LEXER
            out() << "Parsed " << quote(c) << "\n";
#endif

            nextChar();

            if (!isNameChar(c)) {
#if DEBUG_LEXER
                out() << "Breaking after non-name-char " << quote(c) << "\n";
#endif
                break;
            }
        }

        // Reattach a signed exponent split off a decimal float literal: the
        // loop stops "1e"/"4.25e" at the exponent's +/- sign. Decimal only
        // (digit-leading, no 0x.. hex) and only when a digit follows the sign.
        if (!t.str_.empty() && (t.str_.back() == 'e' || t.str_.back() == 'E') &&
            isdigit((unsigned char)t.str_[0]) &&
            t.str_.find_first_of("xX") == std::string::npos &&
            (getChar() == '+' || getChar() == '-') && pos_ + 1 < text_.size() &&
            isdigit((unsigned char)text_[pos_ + 1])) {
            t.str_ += getChar();
            nextChar();
            while (isdigit((unsigned char)getChar())) {
                t.str_ += getChar();
                nextChar();
            }
        }

#if DEBUG_LEXER
        out() << "Token: " << quote(t.str_) << " (pre-whitespace)\n";
#endif

        bool space = false;
        std::string stripped;
        for (auto x : t.str_) {
            if (isspace(x)) {
                space = true;
            } else {
                if (space) {
                    stripped += " ";
                }
                space = false;
                stripped += x;
            }
        }
        t.str_ = stripped;

#if DEBUG_PARSER
        out() << "Token: " << quote(t.str_) << "\n";
#if DEBUG_LEXER
        out() << "\n";
#endif
#endif
        ASSERT_MSG(!t.str_.empty(),
                   "Parser Error! Token is empty after removing whitespace.\n" +
                       snippet());

        return t;
    }

    void expect(std::string s) {
        Token t = currentToken();
        if (t.str_ != s) {
            raise("Parser Error! Expected " + quote(s) + ", but received " +
                  quote(t.str_) + "\n" + snippet());
        }
        accept(s);
    }

    void raise(std::string msg, unsigned line, unsigned col) {
        RAISE(msg + "\non line " + std::to_string(line) + ", col " +
              std::to_string(col));
    }

    void raise(std::string msg) {
        raise(msg, currentToken().line_, currentToken().col_);
    }

    Token currentToken(bool is_comment = true) {
        if (current_token_.line_ == 0) {
            current_token_ = getToken(is_comment);
        }
        return current_token_;
    }

    bool accept(std::string s, bool is_comment = true) {
        bool lexed_fresh = (current_token_.line_ == 0);
        unsigned spos = pos_;
        unsigned sline = line_;
        unsigned scol = col_;
        Token stok = current_token_;
        if (currentToken(is_comment).str_ != s) {
            if (lexed_fresh) {
                pos_ = spos;
                line_ = sline;
                col_ = scol;
            }
            current_token_ = stok;
            return false;
        }
        current_token_.line_ = 0;
        return true;
    }

    bool is_var(std::string s) {
        if (s.empty()) {
            return true;
        }
        const char* start = s.c_str();
        char* end = nullptr;
        errno = 0;
        (void)std::strtoull(start, &end, 0);
        if (end == start) {
            return true;
        }
        if (errno == ERANGE) {
            raise(std::string("Parser Error! Integer out of range.\n") +
                  BOLD("Problem: ") + "Value exceeds 64-bit range.\n" +
                  BOLD("Line: ") + std::to_string(line_) + ".\n" +
                  BOLD("Expected: ") +
                  " integer or hex literal in 64-bit range.\n" +
                  BOLD("Actual: ") + " integer " + quote(s) +
                  " is outside the range." + snippet());
        }
        return false;
    }

    std::string getString(bool is_comment = true) {
        std::string s = currentToken(is_comment).str_;
        accept(s, is_comment);

        // parse negative numbers as a single token
        if (s == "-") {
            std::string n = currentToken(is_comment).str_;
            if (!n.empty() && isdigit(n[0])) {
                s += n;
                accept(n);
            }
        }

        return s;
    }

    int64_t getInt() {
        return getIntFromString(getString());
    }

    int64_t getIntFromString(std::string s) {
        size_t pos = 0;
        int64_t val = stollOrUnsigned(s, &pos, intLiteralBase(s));
        if (pos == 0) {
            raise(std::string("Parser Error! non-integer value.\n") +
                  BOLD("Problem: ") + "Bad value string " + quote(s) + ".\n" +
                  BOLD("Line: ") + std::to_string(line_) + ".\n" +
                  BOLD("Expected: ") +
                  " integer or hex literal (FP literals need a float type).\n" +
                  BOLD("Actual: ") + quote(s) + snippet());
        }
        if (pos != s.size()) {
            raise(std::string("Parser Error! non-integer value.\n") +
                  BOLD("Problem: ") + "Bad value string " + quote(s) + ".\n" +
                  BOLD("Line: ") + std::to_string(line_) + ".\n" +
                  BOLD("Expected: ") +
                  " integer or hex literal (FP literals need a float type).\n" +
                  BOLD("Actual: ") + quote(s) + snippet());
        }
        if (errno == ERANGE) {
            raise(std::string("Parser Error! Integer out of range.\n") +
                  BOLD("Problem: ") + "Value exceeds 64-bit range.\n" +
                  BOLD("Line: ") + std::to_string(line_) + ".\n" +
                  BOLD("Expected: ") +
                  " integer or hex literal in 64-bit range.\n" +
                  BOLD("Actual: ") + " integer " + quote(s) +
                  " is outside the range." + snippet());
        }
        return val;
    }

    std::string getIntAsString() {
        std::string s = getString();
        (void)getIntFromString(s);
        return s;
    }

    void parseParamList(Grid& g) {
        while (true) {
            if (!accept(".param") && !accept(".reg")) {
                std::string tok = currentToken().str_;
                raise(std::string("Parser Error! Expected '.param' or "
                                  "'.reg', but received ") +
                      quote(tok) + ".\n" + BOLD("Line: ") +
                      std::to_string(line_) + ".\n" + BOLD("Problem: ") +
                      "Unexpected token in function parameter list.\n" +
                      BOLD("Expected: ") +
                      "'.param' or '.reg' starting each parameter.\n" +
                      BOLD("Actual: ") + quote(tok) + ".\n" + BOLD("Fix: ") +
                      "Prefix the parameter with '.param' or '.reg'." +
                      snippet());
            }
            Object o = parseDecl("param");
            g.params_.insert({o.name_, o});
            if (accept(")")) {
                break;
            } else {
                expect(",");
            }
        }
    }

    void parseFunction(bool global) {
        if (accept("(")) {
            if (!accept(")")) {
                if (!accept(".param") && !accept(".reg")) {
                    std::string tok = currentToken().str_;
                    raise(std::string("Parser Error! Expected '.param' or "
                                      "'.reg', but received ") +
                          quote(tok) + ".\n" + BOLD("Line: ") +
                          std::to_string(line_) + ".\n" + BOLD("Problem: ") +
                          "Unexpected token in function return-value list.\n" +
                          BOLD("Expected: ") +
                          "'.param' or '.reg' starting the return value.\n" +
                          BOLD("Actual: ") + quote(tok) + ".\n" +
                          BOLD("Fix: ") +
                          "Prefix the return value with '.param' or '.reg'." +
                          snippet());
                }
                parseDecl("param");
                expect(")");

                if (global) {
                    UNIMPLEMENTED("global function parameters on line " +
                                  std::to_string(line_) + "\n" + snippet());
                }
            }
        }

        std::string name = getString();
        std::string name_at =
            " on line " + std::to_string(line_) + "\n" + snippet();
        Grid g(name, layout_);
        g.kernel_ = global;

        // we do not necessarily need params in simpleptx funcs
        // allow func(params,params,etc...) { or func {
        if (simpleptx_) {
            if (accept("(")) {
                if (!accept(")")) {
                    parseParamList(g);
                }
            }
        } else {
            expect("(");
            if (!accept(")")) {
                parseParamList(g);
            }
        }

        if (accept(".maxntid")) {
            // x, y, z, with y/z optional
            getInt();
            if (accept(",")) {
                getInt();
                if (accept(",")) {
                    getInt();
                }
            }
        }

        if (accept(".minnctapersm")) {
            getInt();
        }

        if (accept(".maxclusterrank")) {
            getInt();
        }

        if (accept("{")) {
            parseGrid(g);
#if DEBUG_PARSER
            out() << "Parsed grid " << quote(name) << "\n";
#endif
            bool unique_name = names.find(name) != names.end() &&
                               name != "__assert_fail" &&
                               name != "__assertfail" && name != "__permit" &&
                               name != "__unreachable";
            ASSERT_MSG(!unique_name, "Two grids use the same name (" +
                                         quote(name) + ")" + name_at);
            names.insert(name);
            test_->grids_.push_back(std::move(g));
        } else {
            // only a declaration
            expect(";");
        }
    }

    void parseTest() {
        expect(".version");
        getString();  // major.minor

        expect(".target");
        getString();
        if (accept(",")) {
            expect("debug");
        }

        expect(".address_size");
        std::string address_size = getString();
        ASSERT_MSG(address_size == "64",
                   "Parser Error! Address sizes other than 64 not supported on "
                   "PTX line " +
                       std::to_string(line_) + ", col " + std::to_string(col_) +
                       ".\n" + snippet());

        while (true) {
            splitDirective();
            if (accept(".extern")) {
                if (accept(".func")) {
                    parseFunction(false);
                } else if (accept(".shared")) {
                    parseDecl("shared");
                } else {
                    UNIMPLEMENTED("extern on line " + std::to_string(line_) +
                                  "\n" + snippet());
                }
            } else if (accept(".global")) {
                parseDecl("global");
            } else if (accept(".shared")) {
                parseDecl("shared");
            } else if (accept(".visible")) {
            } else if (accept(".entry")) {
                parseFunction(true);
            } else if (accept(".func")) {
                parseFunction(false);
            } else if (accept(".file")) {
                getString();  // number
                expect("\"");
                while (!accept("\"", false)) {
                    getString(false);
                }
            } else if (accept(".section")) {
                getString();  // name
                expect("{");
                while (!accept("}")) {
                    getString();
                }
            } else if (accept(".weak")) {
                if (accept(".func")) {
                    parseFunction(false);
                }
            } else if (accept("")) {
                return;
            } else {
                raise(std::string("Parser Error! Unexpected keyword ") +
                      quote(currentToken().str_) + ".\n" + snippet());
            }
        }
    }

    void parseSimplePTXTest() {
        std::vector<PendingReg> pending_regs;

        while (true) {
            if (accept("")) {
                break;
            } else if (accept(".global")) {
                parseDecl("global");
            } else if (accept(".shared")) {
                parseDecl("shared");
            } else if (accept(".shared::cta")) {
                parseDecl("shared::cta");
            } else if (accept(".shared::cluster")) {
                parseDecl("shared::cluster");
            } else if (accept(".alias")) {
                raise("Parser Error! Aliases are not supported.");
            } else if (accept(".reg")) {
                parseRegInitialValue(pending_regs);
            } else if (accept("allow")) {
                parseCompoundAssert(false);
            } else if (accept("forbid")) {
                parseCompoundAssert(true);
            } else {
                parseFunction(true);
            }
        }

        for (auto& pr : pending_regs) {
            bool found = false;
            for (auto& g : test_->grids_) {
                if (g.name_ == pr.thread_name) {
                    g.regs_.push_back(
                        Reg(pr.type, pr.reg_name, pr.initial_value));
                    found = true;
                    break;
                }
            }
            std::string grid_names;
            for (auto& g : test_->grids_) {
                if (!grid_names.empty()) grid_names += ", ";
                grid_names += quote(g.name_);
            }
            std::string msg =
                BOLD("Problem: ") + "Top-level .reg declaration references " +
                quote(pr.thread_name) +
                " which is not a thread in the program.\n" +
                BOLD("Expected: ") +
                "Thread name matching one of: " + grid_names + ".\n" +
                BOLD("Actual: ") + quote(pr.thread_name) +
                " does not match any thread.\n" + BOLD("Fix: ") +
                "Use a thread name that exists in the program, e.g. " +
                quote(".reg ." + pr.type + " " + test_->grids_[0].name_ + ":" +
                      pr.reg_name + " = " + pr.initial_value + ";") +
                ".";
            ASSERT_MSG(found, msg);
        }
    }

    Object parseDecl(std::string space) {
        if (dump_parser_) {
            out() << "Parsing declaration on line " << line_;
        }
        int explicit_align = -1;
        if (accept(".align")) {
            explicit_align = getInt();
        }

        std::string type = getString();
        if (type.at(0) != '.') {
            std::string hint = "Did you mean '." + type + "'?";
            raise("Parser Error! Unknown type " + quote(type) + ".\n" + hint +
                  ".\n" + snippet());
        }

        type = type.substr(1);
        ASSERT_MSG(type != "mbarrier.b64" || space == "shared" ||
                       space == "shared::cta",
                   "Parser Error! mbarrier.b64 in ." + space +
                       "; only .shared and .shared::cta are valid.\n" +
                       BOLD("Line: ") + std::to_string(line_) + "." +
                       snippet());
        unsigned align =
            explicit_align > 0 ? (unsigned)explicit_align : typeSizeBytes(type);
        align = std::max(align, 1u);  // typeSizeBytes("pred") == 0

        bool valid_tma_space =
            type != "tma.b1024" || space == "global" || space == "shared::cta";
        ASSERT_MSG(
            valid_tma_space,
            std::string("Parser Error! .tma.b1024 in invalid state space.\n") +
                BOLD("Problem: ") + ".tma.b1024 declared in ." + space + ".\n" +
                BOLD("Line: ") + std::to_string(line_) + ".\n" +
                BOLD("Expected: ") + ".global or .shared::cta.\n" +
                BOLD("Actual: ") + "." + space + ".\n" + BOLD("Fix: ") +
                "Declare the descriptor in .global or .shared::cta." +
                snippet());

        ASSERT_MSG(
            space != "shared::cluster",
            std::string("Parser Error! .shared::cluster is not a valid state "
                        "space for a variable declaration.\n") +
                BOLD("Problem: ") + ".shared::cluster used to declare ." +
                type + " variable.\n" + BOLD("Line: ") + std::to_string(line_) +
                ".\n" + BOLD("Expected: ") + ".shared or .shared::cta.\n" +
                BOLD("Actual: ") + ".shared::cluster.\n" + BOLD("Fix: ") +
                "Declare with .shared or .shared::cta; use .shared::cluster "
                "only as an instruction operand (e.g. ld/st/cp.async/mapa) to "
                "reach another CTA's shared memory." +
                snippet());
        std::vector<std::string> initial_locs;
        initial_locs.push_back(getString());

        unsigned size = 1;
        bool is_array = false;
        if (accept("[")) {
            is_array = true;
            if (accept("]")) {
                std::string msg =
                    BOLD("Problem: ") + "Unsized " + quote(type) + " array " +
                    quote(initial_locs[0]) + " is not supported.\n" +
                    BOLD("Line: ") + "line " + std::to_string(line_) + "\n" +
                    BOLD("Expected: ") +
                    "Array declaration of fixed size (as an integer).\n" +
                    BOLD("Actual: ") +
                    "Array declaration has no size parameter in brackets.\n" +
                    BOLD("Fix: ") + "Specify size of array.\n" + snippet();
                UNIMPLEMENTED(msg);
            } else {
                size = getInt();
                expect("]");
            }
        }
        std::vector<unsigned> sizes{size};
        while (space != "param" && accept(",")) {
            initial_locs.push_back(getString());
            unsigned sz = 1;
            if (accept("[")) {
                sz = (unsigned)getInt();
                expect("]");
            }
            sizes.push_back(sz);
        }

        std::string initial_value;
        std::string tma_vaddr_var;
        if (accept("=")) {
            ASSERT_MSG(initial_locs.size() == 1,
                       std::string("Parser Error! Initializer is not supported "
                                   "with comma-separated declarators.\n") +
                           BOLD("Line: ") + std::to_string(line_) + ".\n" +
                           BOLD("Problem: ") +
                           "Comma-separated declarators combined with an "
                           "'=' initializer is ambiguous: which declarator "
                           "does the initializer bind to?\n" +
                           BOLD("Expected: ") +
                           "A single declarator with initializer, or a "
                           "comma-separated list with no initializer.\n" +
                           BOLD("Actual: ") +
                           std::to_string(initial_locs.size()) +
                           " declarators followed by '='.\n" + BOLD("Fix: ") +
                           "Split into one declaration per name, or drop the "
                           "initializer." +
                           snippet());
            // Consume chained `id = id = ...` prefix (simpleptx only) before
            // dispatching, so chained named-field initialisers like
            // `a = b = ( ... )` work.
            if (!is_array) {
                while (true) {
                    std::string s = currentToken().str_;
                    // Avoid is_var here: it raises on out-of-range
                    // and would shift the reported column away from what the
                    // scalar path produces. A numeric literal starts with a
                    // digit or sign; anything else is treated as a candidate
                    // chained id (which the accept("=") below either
                    // confirms or rolls back).
                    if (s.empty() || s == "(") break;
                    char c0 = s[0];
                    if (isdigit((unsigned char)c0) || c0 == '-' || c0 == '+')
                        break;
                    unsigned save_pos = pos_;
                    unsigned save_line = line_;
                    unsigned save_col = col_;
                    Token save_tok = current_token_;
                    accept(s);
                    if (!accept("=")) {
                        pos_ = save_pos;
                        line_ = save_line;
                        col_ = save_col;
                        current_token_ = save_tok;
                        break;
                    }
                    initial_locs.push_back(s);
                    sizes.push_back(size);
                    ASSERT_MSG(simpleptx_,
                               "Multiple declaration syntax 'x = y = ... = "
                               "...' is supported in --simpleptx mode only.");
                }
            }
            if (accept("(")) {
                ASSERT_MSG(
                    !is_array,
                    std::string("Parser Error! Named-field initialiser is "
                                "not supported on arrays.\n") +
                        BOLD("Problem: ") + "Type ." + type +
                        " declared as an array of " + std::to_string(size) +
                        " with a named-field initialiser; this would pack a "
                        "single scalar into a multi-element object.\n" +
                        BOLD("Line: ") + std::to_string(line_) + ".\n" +
                        BOLD("Expected: ") +
                        "Scalar declaration (no '[N]') for named-field "
                        "initialisers.\n" +
                        BOLD("Actual: ") + "Array of " + std::to_string(size) +
                        " with '( ... )' initialiser.\n" + BOLD("Fix: ") +
                        "Drop '[N]' and declare a single " + type +
                        ", or use a scalar/array literal initialiser." +
                        snippet());
                ASSERT_MSG(
                    simpleptx_,
                    std::string("Parser Error! Named-field initialiser is "
                                "simpleptx-only.\n") +
                        BOLD("Problem: ") +
                        "Named-field '( ... )' initialiser is only "
                        "available in --simpleptx mode.\n" +
                        BOLD("Line: ") + std::to_string(line_) + ".\n" +
                        BOLD("Expected: ") +
                        "--simpleptx (or --sptx) flag, or a scalar/array "
                        "initialiser.\n" +
                        BOLD("Actual: ") +
                        "Named-field syntax in non-simpleptx mode.\n" +
                        BOLD("Fix: ") +
                        "Run with --simpleptx, or initialise the descriptor "
                        "at runtime instead." +
                        snippet());
                if (type == "mbarrier.b64") {
                    // Count ranges for .layout::v0 (PTX ISA 9.4, "Contents of
                    // the mbarrier object"); phase is a parity, 0 or 1
                    // (PTX ISA 9.4, mbarrier.test_wait / mbarrier.try_wait).
                    using TB = TransactionBarrier;
                    const int64_t max_pending =
                        (int64_t{1} << TB::PENDING_BITS) - 1;
                    const int64_t max_expected =
                        (int64_t{1} << TB::EXPECTED_BITS) - 1;
                    const int64_t max_tx =
                        (int64_t{1} << (TB::TX_BITS - 1)) - 1;
                    auto checkRange = [&](const std::string& fld, int64_t v,
                                          int64_t lo, int64_t hi) {
                        const std::string range = "[" + std::to_string(lo) +
                                                  ", " + std::to_string(hi) +
                                                  "]";
                        ASSERT_MSG(
                            lo <= v && v <= hi,
                            std::string("Parser Error! Field out of range.\n") +
                                BOLD("Problem: ") + "Field '" + fld +
                                "' must be in " + range + ".\n" +
                                BOLD("Line: ") + std::to_string(line_) + ".\n" +
                                BOLD("Expected: ") + "Value in " + range +
                                ".\n" + BOLD("Actual: ") + std::to_string(v) +
                                ".\n" + BOLD("Fix: ") + "Use a value in " +
                                range + "." + snippet());
                    };
                    uint64_t phase = 0, arv_cnt = 0, trans_cnt = 0,
                             expected_arv_cnt = 0;
                    std::set<std::string> seen;
                    if (accept(")")) {
                        raise(std::string("Parser Error! Empty mbarrier "
                                          "initialiser.\n") +
                              BOLD("Problem: ") +
                              "Named-field '( ... )' initialiser requires at "
                              "least one field.\n" +
                              BOLD("Line: ") + std::to_string(line_) + ".\n" +
                              BOLD("Expected: ") +
                              "One or more of: phase, arriveCount, "
                              "txCount, expectedCount.\n" +
                              BOLD("Actual: ") + "empty '()'.\n" +
                              BOLD("Fix: ") +
                              "List at least one field, e.g. "
                              "( expectedCount = 1 )." +
                              snippet());
                    }
                    while (true) {
                        std::string field = getString();
                        ASSERT_MSG(
                            !seen.count(field),
                            std::string("Parser Error! Duplicate field in "
                                        "mbarrier initialiser.\n") +
                                BOLD("Problem: ") + "Field '" + field +
                                "' specified more than once.\n" +
                                BOLD("Line: ") + std::to_string(line_) + ".\n" +
                                BOLD("Expected: ") +
                                "Each named field at most once.\n" +
                                BOLD("Actual: ") + "'" + field +
                                "' appears at least twice.\n" + BOLD("Fix: ") +
                                "Remove the duplicate." + snippet());
                        seen.insert(field);
                        expect("=");
                        int64_t v = getInt();
                        ASSERT_MSG(
                            v >= 0 || field == "txCount",
                            std::string("Parser Error! Negative value in "
                                        "mbarrier initialiser.\n") +
                                BOLD("Problem: ") + "Field '" + field +
                                "' got a negative value.\n" + BOLD("Line: ") +
                                std::to_string(line_) + ".\n" +
                                BOLD("Expected: ") + "Non-negative integer.\n" +
                                BOLD("Actual: ") + std::to_string(v) + ".\n" +
                                BOLD("Fix: ") + "Use a non-negative literal." +
                                snippet());
                        if (field == "phase") {
                            checkRange(field, v, 0, 1);
                            phase = v;
                        } else if (field == "arriveCount") {
                            checkRange(field, v, 0, max_pending);
                            arv_cnt = v;
                        } else if (field == "txCount") {
                            checkRange(field, v, -max_tx, max_tx);
                            // Two's complement; packed() keeps the low
                            // TX_BITS bits.
                            trans_cnt = (uint64_t)v;
                        } else if (field == "expectedCount") {
                            checkRange(field, v, 1, max_expected);
                            expected_arv_cnt = v;
                        } else {
                            raise(std::string("Parser Error! Unknown mbarrier "
                                              "field.\n") +
                                  BOLD("Problem: ") + "'" + field +
                                  "' is not a recognised mbarrier "
                                  "field.\n" +
                                  BOLD("Line: ") + std::to_string(line_) +
                                  ".\n" + BOLD("Expected: ") +
                                  "One of: phase, arriveCount, "
                                  "txCount, expectedCount.\n" +
                                  BOLD("Actual: ") + "'" + field + "'.\n" +
                                  BOLD("Fix: ") +
                                  "Use a recognised field "
                                  "name." +
                                  snippet());
                        }
                        if (accept(")")) {
                            break;
                        }
                        expect(",");
                    }
                    // PTX ISA 9.4, mbarrier.init: sets pending ==
                    // expected == count. Default arriveCount to expectedCount
                    // so the declarative form mirrors the freshly-initialised
                    // state.
                    if (!seen.count("arriveCount")) {
                        arv_cnt = expected_arv_cnt;
                    }
                    // Invariant: pending arrival count never exceeds expected
                    // (the model only decrements pending from expected;
                    // nothing in the mbarrier op set produces arv > expected).
                    ASSERT_MSG(
                        arv_cnt <= expected_arv_cnt,
                        std::string("Parser Error! mbarrier initial state is "
                                    "unreachable.\n") +
                            BOLD("Problem: ") +
                            "arriveCount > expectedCount; in the NVLitmus "
                            "model the "
                            "pending arrival count never exceeds the expected "
                            "arrival count.\n" +
                            BOLD("Line: ") + std::to_string(line_) + ".\n" +
                            BOLD("Expected: ") +
                            "arriveCount <= expectedCount.\n" +
                            BOLD("Actual: ") + "arriveCount = " +
                            std::to_string(arv_cnt) + ", expectedCount = " +
                            std::to_string(expected_arv_cnt) + ".\n" +
                            BOLD("Fix: ") +
                            "Set arriveCount <= expectedCount, or omit "
                            "arriveCount to default to expectedCount." +
                            snippet());
                    initial_value = std::to_string(TransactionBarrier::packed(
                        phase, arv_cnt, trans_cnt, expected_arv_cnt));
                } else if (type == "tma.b1024") {
                    // The elemtype codes and names, for error messages.
                    auto elemtypeRange = [] {
                        return "[0, " +
                               std::to_string(Tensormap::NUM_ELEMTYPES - 1) +
                               "]";
                    };
                    auto elemtypeNames = [] {
                        std::string names;
                        for (unsigned code = 0; code < Tensormap::NUM_ELEMTYPES;
                             ++code) {
                            names += (code ? ", " : "") +
                                     Tensormap::elemtypeName(code);
                        }
                        return names;
                    };
                    std::vector<std::pair<Tensormap::Field, uint64_t>> values;
                    std::set<std::string> seen;
                    if (accept(")")) {
                        raise(std::string("Parser Error! Empty tensormap "
                                          "initialiser.\n") +
                              BOLD("Problem: ") +
                              "Named-field '( ... )' initialiser requires at "
                              "least one field.\n" +
                              BOLD("Line: ") + std::to_string(line_) + ".\n" +
                              BOLD("Expected: ") +
                              "One or more of: global_address, rank, elemtype, "
                              "box_dim, global_dim, element_stride.\n" +
                              BOLD("Actual: ") + "empty '()'.\n" +
                              BOLD("Fix: ") +
                              "List at least one field, e.g. "
                              "( elemtype = u8 )." +
                              snippet());
                    }
                    while (true) {
                        std::string field = getString();
                        bool unique_field = !seen.count(field);
                        ASSERT_MSG(
                            unique_field,
                            std::string("Parser Error! Duplicate field in "
                                        "tensormap initialiser.\n") +
                                BOLD("Problem: ") + "Field '" + field +
                                "' specified more than once.\n" +
                                BOLD("Line: ") + std::to_string(line_) + ".\n" +
                                BOLD("Expected: ") +
                                "Each named field at most once.\n" +
                                BOLD("Actual: ") + "'" + field +
                                "' appears at least twice.\n" + BOLD("Fix: ") +
                                "Remove the duplicate." + snippet());
                        seen.insert(field);
                        if (!Tensormap::fieldByName(field)) {
                            raise(std::string("Parser Error! Unknown tensormap "
                                              "field.\n") +
                                  BOLD("Problem: ") + "'" + field +
                                  "' is not a recognised tensormap "
                                  "field.\n" +
                                  BOLD("Line: ") + std::to_string(line_) +
                                  ".\n" + BOLD("Expected: ") +
                                  "One of: global_address, rank, "
                                  "elemtype, box_dim, global_dim, "
                                  "element_stride.\n" +
                                  BOLD("Actual: ") + "'" + field + "'.\n" +
                                  BOLD("Fix: ") +
                                  (field.size() > 1 && field[0] == '.'
                                       ? "Write the field name without the "
                                         "leading '.': '" +
                                             field.substr(1) + "'."
                                       : std::string(
                                             "Use a recognised field name.")) +
                                  snippet());
                        }
                        expect("=");
                        if (field == "global_address") {
                            std::string val_tok = getString();
                            bool is_variable = is_var(val_tok);
                            ASSERT_MSG(
                                is_variable,
                                std::string("Parser Error! tensormap "
                                            "global_address must be a "
                                            "variable name.\n") +
                                    BOLD("Problem: ") +
                                    "global_address accepts only a "
                                    "previously-declared variable name; "
                                    "integer literals are not allowed.\n" +
                                    BOLD("Line: ") + std::to_string(line_) +
                                    ".\n" + BOLD("Expected: ") +
                                    "A variable identifier.\n" +
                                    BOLD("Actual: ") + "'" + val_tok + "'.\n" +
                                    BOLD("Fix: ") +
                                    "Declare a variable (e.g. .global .u8 "
                                    "x[..] = ..;) and reference it by name." +
                                    snippet());
                            bool declared_variable =
                                test_->objects_.count(val_tok) > 0;
                            ASSERT_MSG(
                                declared_variable,
                                std::string("Parser Error! Unknown variable "
                                            "referenced as "
                                            "global_address.\n") +
                                    BOLD("Problem: ") + "Variable '" + val_tok +
                                    "' is not declared.\n" + BOLD("Line: ") +
                                    std::to_string(line_) + ".\n" +
                                    BOLD("Expected: ") +
                                    "A previously-declared variable name.\n" +
                                    BOLD("Actual: ") + "'" + val_tok + "'.\n" +
                                    BOLD("Fix: ") +
                                    "Declare the variable before "
                                    "referencing it." +
                                    snippet());
                            const std::string& vaddr_space =
                                test_->objects_.at(val_tok).space_;
                            bool global_variable = vaddr_space == "global";
                            ASSERT_MSG(
                                global_variable,
                                std::string("Parser Error! tensormap "
                                            "global_address must reference a "
                                            ".global variable.\n") +
                                    BOLD("Problem: ") + "Variable '" + val_tok +
                                    "' is declared in ." + vaddr_space +
                                    "; the tensor a tensormap describes is in "
                                    "global memory.\n" +
                                    BOLD("Line: ") + std::to_string(line_) +
                                    ".\n" + BOLD("Expected: ") +
                                    ".global variable.\n" + BOLD("Actual: ") +
                                    "." + vaddr_space + " variable '" +
                                    val_tok + "'.\n" + BOLD("Fix: ") +
                                    "Declare the referenced variable in "
                                    ".global." +
                                    snippet());
                            tma_vaddr_var = val_tok;
                            if (accept(")")) {
                                break;
                            }
                            expect(",");
                            continue;
                        }
                        std::string val_tok = getString();
                        if (field == "elemtype" && !val_tok.empty() &&
                            !isdigit((unsigned char)val_tok[0]) &&
                            val_tok[0] != '-') {
                            std::optional<unsigned> code =
                                Tensormap::elemtypeCode(val_tok);
                            bool known_elemtype = code.has_value();
                            ASSERT_MSG(
                                known_elemtype,
                                std::string("Parser Error! Unknown tensormap "
                                            "elemtype.\n") +
                                    BOLD("Problem: ") + "'" + val_tok +
                                    "' is not a tensormap element type.\n" +
                                    BOLD("Line: ") + std::to_string(line_) +
                                    ".\n" + BOLD("Expected: ") +
                                    "A PTX tensormap element type (" +
                                    elemtypeNames() + ") or a code in " +
                                    elemtypeRange() + ".\n" + BOLD("Actual: ") +
                                    "'" + val_tok + "'.\n" + BOLD("Fix: ") +
                                    "Use a listed type name or its code." +
                                    snippet());
                            val_tok = std::to_string(*code);
                        }
                        int64_t v = getIntFromString(val_tok);
                        bool non_negative = v >= 0;
                        ASSERT_MSG(
                            non_negative,
                            std::string("Parser Error! Negative value in "
                                        "tensormap initialiser.\n") +
                                BOLD("Problem: ") + "Field '" + field +
                                "' got a negative value.\n" + BOLD("Line: ") +
                                std::to_string(line_) + ".\n" +
                                BOLD("Expected: ") + "Non-negative integer.\n" +
                                BOLD("Actual: ") + std::to_string(v) + ".\n" +
                                BOLD("Fix: ") + "Use a non-negative literal." +
                                snippet());
                        uint64_t uv = (uint64_t)v;
                        if (field == "rank") {
                            bool rank_check = uv <= 4;
                            ASSERT_MSG(
                                rank_check,
                                std::string(
                                    "Parser Error! tensormap rank field "
                                    "not in range [0, 4].\n") +
                                    BOLD("Problem: ") +
                                    "rank is the number of dimensions minus "
                                    "one, so it is in [0, 4] (1-D to "
                                    "5-D).\n" +
                                    BOLD("Line: ") + std::to_string(line_) +
                                    ".\n" + BOLD("Expected: ") +
                                    "rank is in [0, 4].\n" + BOLD("Actual: ") +
                                    "rank is " + std::to_string(uv) + ".\n" +
                                    BOLD("Fix: ") +
                                    "Use rank = 0 for a 1-D tensor." +
                                    snippet());
                            bool one_d_tensor_only = uv == 0;
                            ASSERT_MSG(
                                one_d_tensor_only,
                                std::string(
                                    "Parser Error! tensormap rank > 0 is "
                                    "unimplemented.\n") +
                                    BOLD("Problem: ") +
                                    "rank is the number of dimensions minus "
                                    "one; only 1-D tensors (rank = 0) are "
                                    "implemented.\n" +
                                    BOLD("Line: ") + std::to_string(line_) +
                                    ".\n" + BOLD("Expected: ") +
                                    "rank is 0.\n" + BOLD("Actual: ") +
                                    "rank is " + std::to_string(uv) + ".\n" +
                                    BOLD("Fix: ") + "Use rank = 0." +
                                    snippet());
                        } else if (field == "elemtype") {
                            bool valid_elemtype = uv < Tensormap::NUM_ELEMTYPES;
                            ASSERT_MSG(
                                valid_elemtype,
                                std::string(
                                    "Parser Error! tensormap elemtype not "
                                    "in range ") +
                                    elemtypeRange() + ".\n" +
                                    BOLD("Problem: ") +
                                    "elemtype is a type name or a code in " +
                                    elemtypeRange() + ".\n" + BOLD("Line: ") +
                                    std::to_string(line_) + ".\n" +
                                    BOLD("Expected: ") + "elemtype is in " +
                                    elemtypeRange() + ".\n" + BOLD("Actual: ") +
                                    "elemtype is " + std::to_string(uv) +
                                    ".\n" + BOLD("Fix: ") +
                                    "Use a type name such as s32, or a code "
                                    "in " +
                                    elemtypeRange() + "." + snippet());
                        } else if (field == "box_dim" ||
                                   field == "global_dim") {
                            // new_val is .b32 (PTX ISA 9.4, tensormap.replace).
                            bool in_range = uv < (1ull << 32);
                            ASSERT_MSG(
                                in_range,
                                std::string("Parser Error! tensormap ") +
                                    field + " out of range.\n" +
                                    BOLD("Problem: ") + field +
                                    " must be in [0, 4294967295].\n" +
                                    BOLD("Line: ") + std::to_string(line_) +
                                    ".\n" + BOLD("Expected: ") + field +
                                    " in [0, 4294967295].\n" +
                                    BOLD("Actual: ") + field + " is " +
                                    std::to_string(uv) + ".\n" + BOLD("Fix: ") +
                                    "Use a value in [0, 4294967295]." +
                                    snippet());
                        } else if (field == "element_stride") {
                            bool element_stride_is_one = uv == 1;
                            ASSERT_MSG(
                                element_stride_is_one,
                                std::string("Parser Error! tensormap "
                                            "element_stride must be 1.\n") +
                                    BOLD("Problem: ") +
                                    "Only an element_stride of 1 is "
                                    "implemented.\n" +
                                    BOLD("Line: ") + std::to_string(line_) +
                                    ".\n" + BOLD("Expected: ") +
                                    "element_stride is 1.\n" +
                                    BOLD("Actual: ") + "element_stride is " +
                                    std::to_string(uv) + ".\n" + BOLD("Fix: ") +
                                    "Use element_stride = 1." + snippet());
                        }
                        values.emplace_back(*Tensormap::fieldByName(field), uv);
                        if (accept(")")) {
                            break;
                        }
                        expect(",");
                    }
                    initial_value = Tensormap::declaredValue(values);
                } else {
                    raise(std::string("Parser Error! Named-field initialiser "
                                      "used with unsupported type.\n") +
                          BOLD("Problem: ") +
                          "Named-field '( ... )' initialiser is only supported "
                          "for .mbarrier.b64 and .tma.b1024 declarations.\n" +
                          BOLD("Line: ") + std::to_string(line_) + ".\n" +
                          BOLD("Expected: ") +
                          "Type .mbarrier.b64 or .tma.b1024.\n" +
                          BOLD("Actual: ") + "Type ." + type + ".\n" +
                          BOLD("Fix: ") +
                          "Use a supported type tag, or initialise with a "
                          "scalar/array literal." +
                          snippet());
                }
            } else if (size > 1) {
                expect("{");
                while (true) {
                    uint64_t v = getInt();
                    for (unsigned b = 0; b < typeSizeBytes(type); b++) {
                        initial_value.push_back(b < 8 ? (char)(v >> (8 * b))
                                                      : 0);
                    }
                    if (accept("}")) {
                        break;
                    } else {
                        expect(",");
                    }
                }
            } else {
                // Chain prefix `x = y = ...` already consumed above; only
                // the final scalar value remains.
                initial_value = getString();
                // No mixing: a float type needs a float literal; an integer
                // type rejects float literals (getIntFromString, below).
                if (isFloatType(type) && !looksLikeFpLiteral(initial_value)) {
                    raise(std::string("Parser Error! non-float value for "
                                      "float type.\n") +
                          BOLD("Problem: ") + "Type ." + type +
                          " requires a floating-point literal; got " +
                          quote(initial_value) + ".\n" + BOLD("Line: ") +
                          std::to_string(line_) + ".\n" + BOLD("Expected: ") +
                          "A float literal (e.g. 1.0, -2.5, 0f3F800000).\n" +
                          BOLD("Actual: ") + quote(initial_value) + ".\n" +
                          BOLD("Fix: ") +
                          "Use a float literal or a 0f/0d hex float." +
                          snippet());
                }
                convertFpInitializer(initial_value, type);
                (void)getIntFromString(initial_value);
            }
        }

        if (space != "param") {
            expect(";");
        } else {
            while (isspace(getChar())) {
                nextChar();
            }
            if (getChar() == ';') {
                nextChar();
            }
        }

        Object o(space, type, align, initial_locs[0], sizes[0], initial_value,
                 line_);
        o.tma_vaddr_var_ = tma_vaddr_var;
        for (size_t i = 0; i < initial_locs.size(); ++i) {
            const auto& name = initial_locs[i];
            Object obj(space, type, align, name, sizes[i], initial_value,
                       line_);
            obj.tma_vaddr_var_ = tma_vaddr_var;
            if (space != "param") {
                auto r = test_->objects_.insert({name, obj});
                bool duplicate_declaration = r.second;
                ASSERT_MSG(duplicate_declaration,
                           "Parser Error! Duplicate object " + name +
                               " on line " + std::to_string(line_) + ", col " +
                               std::to_string(col_) + ".");
            }
        }
        if (dump_parser_) {
            out() << ", parsed " << quote(o.to_string()) << ".\n";
        }
        return o;
    }

    struct PendingReg {
        std::string thread_name, reg_name, type, initial_value;
    };

    std::string regDeclString(
        const std::string& type,
        const std::vector<std::pair<std::string, std::string>>& pairs,
        const std::string& value) {
        std::string decl = ".reg ." + type + " ";
        for (size_t i = 0; i < pairs.size(); i++) {
            if (i > 0) decl += " = ";
            decl += pairs[i].first + ":" + pairs[i].second;
        }
        decl += " = " + value + ";";
        return decl;
    }

    void validateRegValue(
        const std::string& s, const std::string& type,
        const std::vector<std::pair<std::string, std::string>>& pairs) {
        // errno-based: catch (const T&) is unreliable under -fno-rtti.
        int base = intLiteralBase(s);
        const char* start = s.c_str();
        char* end = nullptr;
        errno = 0;
        (void)std::strtoull(start, &end, base);
        size_t pos = (size_t)(end - start);
        if (end == start || pos != s.size()) {
            std::string decl = regDeclString(type, pairs, s);
            raise(std::string("Parser Error! non-integer value.\n") +
                  BOLD("Declaration: ") + decl + "\n" + BOLD("Problem: ") +
                  "Bad value string " + quote(s) + ".\n" + BOLD("Line: ") +
                  std::to_string(line_) + ".\n" + BOLD("Expected: ") +
                  " integer or hex literal (FP literals need a float type).\n" +
                  BOLD("Actual: ") + quote(s) + snippet());
        }
        if (errno == ERANGE) {
            std::string decl = regDeclString(type, pairs, s);
            raise(std::string("Parser Error! Integer out of range.\n") +
                  BOLD("Declaration: ") + decl + "\n" + BOLD("Problem: ") +
                  "Value exceeds 64-bit range.\n" + BOLD("Line: ") +
                  std::to_string(line_) + ".\n" + BOLD("Expected: ") +
                  " integer or hex literal in 64-bit range.\n" +
                  BOLD("Actual: ") + " integer " + quote(s) +
                  " is outside the range." + snippet());
        }
    }

    void parseRegInitialValue(std::vector<PendingReg>& pending_regs) {
        std::string type = getString();
        if (type.at(0) != '.') {
            raise("Parser Error! Unknown type " + quote(type) + ".\n" +
                  snippet());
        }
        type = type.substr(1);

        std::vector<std::pair<std::string, std::string>> thread_reg_pairs;
        thread_reg_pairs.push_back(splitThreadReg(getString()));

        std::string initial_value;
        expect("=");
        while (true) {
            std::string const_or_var = getString();
            bool fp_literal =
                isFloatType(type) && looksLikeFpLiteral(const_or_var);
            convertFpInitializer(const_or_var, type);
            const char* tstart = const_or_var.c_str();
            char* tend = nullptr;
            errno = 0;
            (void)std::strtoull(tstart, &tend, 0);
            bool numeric = (tend != tstart);
            if (!numeric) {
                thread_reg_pairs.push_back(splitThreadReg(const_or_var));
                expect("=");
            } else {
                // No mixing: a float register needs a float literal value.
                if (isFloatType(type) && !fp_literal) {
                    raise(std::string("Parser Error! non-float value for float "
                                      "type.\n") +
                          BOLD("Problem: ") + "Register type ." + type +
                          " requires a floating-point literal.\n" +
                          BOLD("Line: ") + std::to_string(line_) + ".\n" +
                          BOLD("Expected: ") +
                          "A float literal (e.g. 1.0, 0f3F800000).\n" +
                          BOLD("Fix: ") +
                          "Use a float literal or a 0f/0d hex float." +
                          snippet());
                }
                validateRegValue(const_or_var, type, thread_reg_pairs);
                initial_value = const_or_var;
                break;
            }
        }
        expect(";");

        for (auto& [thread, reg] : thread_reg_pairs) {
            pending_regs.push_back({thread, reg, type, initial_value});
        }
    }

    std::pair<std::string, std::string> splitThreadReg(std::string token) {
        auto colon = token.rfind(':');
        ASSERT_MSG(colon != std::string::npos,
                   "Parser Error! Expected 'thread:register' syntax, got " +
                       quote(token) + ".\n" + snippet());
        return {token.substr(0, colon), token.substr(colon + 1)};
    }

    // .reg.u32 is .reg .u32: directives and types each start with a dot (PTX
    // ISA 9.4, "Directive Statements" and "Fundamental Types")
    void splitDirective() {
        std::string op = currentToken().str_;
        size_t dot = op.find('.', 1);
        if (op[0] == '.' && dot != std::string::npos) {
            pos_ -= op.size() - dot;
            col_ -= op.size() - dot;
            current_token_.str_.resize(dot);
        }
    }

    void parseDirective(Grid& g) {
        if (dump_parser_) {
            out() << "Parsing directive on line " << line_ << ".\n";
        }
        splitDirective();
        std::string op = getString();
        if (op == ".loc") {
            std::string file = getString();
            int line = getInt();
            getInt();  // col
            if (getChar() == ',') {
                expect(",");
                expect("function_name");
                getString();
                expect(",");
                expect("inlined_at");
                getString();  // file
                getString();  // line
                getString();  // col
                if (file == "1") {
                    loc_line_ = line;
                }
            } else {
                loc_line_ = line;
            }
        } else if (op == ".reg") {
            int vec = 1;
            if (accept(".v2")) {
                vec = 2;
            } else if (accept(".v4")) {
                vec = 4;
            }
            std::string type = getString();
            if (!(type.size() > 1 && type[0] == '.')) {
                pos_ -= type.size();  // correct the cursor(^) location in
                                      // `snippet()`
                std::string msg =
                    BOLD("Line: ") + "line " + std::to_string(line_) + ".\n" +
                    BOLD("Problem: ") +
                    "Register declaration type must start with a dot.\n" +
                    BOLD("Expected: ") + "Format " +
                    quote(".reg .<type> <reg name>") + ".\n" +
                    BOLD("Actual: ") + quote(type) + ".\n" + BOLD("Fix: ") +
                    "Add the leading dot to the register type, e.g. " +
                    quote(".reg .u32 r0") + ".\n" + snippet();
                ASSERT_MSG(false, msg);
            }
            type = type.substr(1);
            do {
                std::string reg = getString();
                if (getChar() == '<') {
                    expect("<");
                    int n = getInt();
                    for (int i = 0; i < n; i++) {
                        std::string r = reg + std::to_string(i);
                        g.regs_.push_back(Reg(type, r, vec));
                    }
                    expect(">");
                } else {
                    g.regs_.push_back(Reg(type, reg, vec));
                }
            } while (accept(","));
            expect(";");
        } else if (op == ".param") {
            Object o = parseDecl("param");
            g.local_params_.insert({o.name_, o});
            // .param .b32 a, b[2]; declares both (PTX ISA 9.4, "Variable
            // Declarations")
            while (accept(",")) {
                o.name_ = getString();
                o.length_ = 1;
                if (accept("[")) {
                    o.length_ = getInt();
                    expect("]");
                }
                g.local_params_.insert({o.name_, o});
                accept(";");
            }
        } else if (op == ".shared") {
            parseDecl("shared");
        } else if (op == ".local") {
            parseDecl("local");
        } else if (op == ".global") {
            parseDecl("global");
        } else if (op == ".callprototype") {
            // Only indirect calls use it (PTX ISA 9.4, .callprototype).
            while (getString() != ";" && getChar()) {
            }
        }
    }

    Instruction* parseCustom(Grid& g, std::string s) {
        if (dump_parser_) {
            out() << ", parsing custom instruction on line " << line_;
        }
        unsigned pos = 0;
        std::shared_ptr<Instruction> i = instruction_parser_.parseInstruction(
            s + "\n", pos, loc_line_, line_, g.thread_ids_.first_.threadName());
        ASSERT_MSG(i, "Parser Error! Unknown or unsupported PTX instruction " +
                          quote(i->string_) + " on line " +
                          std::to_string(i->ptx_line_) + ", col " +
                          std::to_string(col_) + ".\n" + snippet());
        g.insts_.push_back(i);
        if ((dump_parser_) && i) {
            out() << ", parsed " << quote(i->string_) << ".\n";
        }
        return i.get();
    }

    static std::map<std::string, std::string> cmpops_;

    void parseMacroSetp(Grid& g, std::string pred) {
        Instruction* i = parseInstruction(g);
        ASSERT_MSG(i, "Parser Error! Unknown or unsupported PTX instruction " +
                          quote(i->string_) + " on line " +
                          std::to_string(i->ptx_line_) + ", col " +
                          std::to_string(col_) + ".\n" + snippet());

        std::string cmpop = getToken().str_;
        cmpop += getChar();
        nextChar();
        auto it = cmpops_.find(cmpop);
        if (it == cmpops_.end()) {
            raise("Parser Error! Unknown compare op " + quote(cmpop) + ".\n" +
                  snippet());
        }
        std::string setp_cmpop = it->second;

        std::string type = i->modifiers_.at("type");
        std::string output = i->operands_.at("d").name_;
        std::string value = getToken().str_;

        parseCustom(g, "setp." + setp_cmpop + "." + type + " " + pred + ", " +
                           output + ", " + value + ";");
    }

    Grid* findGridForRegister(const std::string& reg_name, unsigned stmt_line,
                              const std::string& stmt_src) {
        auto matchesOperandName = [&](const std::string& op_name) {
            if (op_name == reg_name) return true;
            // Vector aggregate operand `name` exposes field aliases
            // `name.x/.y/.z/.w` (and `.r/.g/.b/.a`) once split downstream.
            if (reg_name.size() > op_name.size() + 1 &&
                reg_name.compare(0, op_name.size(), op_name) == 0 &&
                reg_name[op_name.size()] == '.') {
                return true;
            }
            if (op_name.find(',') == std::string::npos) return false;
            std::string token;
            auto check = [&]() {
                size_t b = token.find_first_not_of(" \t");
                size_t e = token.find_last_not_of(" \t");
                std::string t =
                    (b == std::string::npos) ? "" : token.substr(b, e - b + 1);
                token.clear();
                return t == reg_name;
            };
            for (char c : op_name) {
                if (c == ',') {
                    if (check()) return true;
                } else {
                    token += c;
                }
            }
            return check();
        };
        Grid* found = nullptr;
        for (auto& g : test_->grids_) {
            bool in_grid = false;
            for (auto& inst : g.insts_) {
                if (in_grid) break;
                for (auto& op : inst->operands_) {
                    if (matchesOperandName(op.second.name_)) {
                        in_grid = true;
                        break;
                    }
                }
            }
            if (!in_grid) continue;
            if (found == nullptr) {
                found = &g;
            } else {
                std::string msg =
                    BOLD("Assertion: ") + quote(stmt_src) + ".\n" +
                    BOLD("Line: ") + "line " + std::to_string(stmt_line) +
                    ".\n" + BOLD("Problem: ") + "Register " + quote(reg_name) +
                    " in allow/forbid statement is ambiguous.\n" +
                    BOLD("Expected: ") +
                    "Register used in exactly one thread.\n" +
                    BOLD("Actual: ") + "Found in both " + quote(found->name_) +
                    " and " + quote(g.name_) + ".\n" + BOLD("Fix: ") +
                    "Use unique register names across threads "
                    "referenced by allow/forbid.";
                ASSERT_MSG(false, msg);
            }
        }
        return found;
    }

    void parseCompoundAssert(bool is_forbid) {
        unsigned stmt_line = line_;
        auto ls = text_.rfind('\n', pos_);
        ls = (ls == std::string::npos) ? 0 : ls + 1;
        auto le = text_.find('\n', pos_);
        if (le == std::string::npos) le = text_.size();
        std::string stmt_src = text_.substr(ls, le - ls);
        auto first = stmt_src.find_first_not_of(" \t\r");
        auto last = stmt_src.find_last_not_of(" \t\r");
        if (first != std::string::npos)
            stmt_src = stmt_src.substr(first, last - first + 1);
        expect("(");

        CompoundAssertStmt stmt;
        stmt.line = stmt_line;
        stmt.source = stmt_src;
        stmt.is_forbid = is_forbid;

        std::vector<AssertExpr> current_clause;

        auto isRegName = [](const std::string& s) {
            return !s.empty() && (isalpha(s[0]) || s[0] == '_' || s[0] == '%');
        };

        auto isObjectName = [&](const std::string& s) {
            return test_->objects_.find(s) != test_->objects_.end();
        };

        while (true) {
            AssertExpr expr;
            expr.lhs = getString();
            if (isObjectName(expr.lhs)) {
                expr.lhs_kind = ExprKind::Loc;
            } else if (isRegName(expr.lhs)) {
                expr.lhs_kind = ExprKind::Reg;
            } else {
                std::string msg =
                    BOLD("Assertion: ") + quote(stmt_src) + ".\n" +
                    BOLD("Line: ") + "line " + std::to_string(stmt_line) +
                    ".\n" + BOLD("Problem: ") +
                    "Left-hand side of allow/forbid comparison must be a "
                    "register or memory location, not a literal.\n" +
                    BOLD("Expected: ") +
                    "A register (e.g. r0) or memory location.\n" +
                    BOLD("Actual: ") + quote(expr.lhs) + ".\n" + BOLD("Fix: ") +
                    "Move the literal to the right-hand side of the "
                    "comparison.";
                ASSERT_MSG(false, msg);
            }

            std::string cmpop = getToken().str_;
            cmpop += getChar();
            nextChar();
            auto it = cmpops_.find(cmpop);
            if (it == cmpops_.end()) {
                std::string msg =
                    BOLD("Assertion: ") + quote(stmt_src) + ".\n" +
                    BOLD("Line: ") + "line " + std::to_string(stmt_line) +
                    ".\n" + BOLD("Problem: ") + "Unknown compare op " +
                    quote(cmpop) + " in allow/forbid statement.\n" +
                    BOLD("Expected: ") + "One of ==, !=, <, >, <=, >=.\n" +
                    BOLD("Actual: ") + quote(cmpop) + ".\n" + BOLD("Fix: ") +
                    "Use a valid comparison operator.";
                ASSERT_MSG(false, msg);
            }
            expr.op = it->second;

            std::string rhs = getString();
            if (isObjectName(rhs)) {
                expr.rhs = rhs;
                expr.rhs_kind = ExprKind::Loc;
            } else if (isRegName(rhs)) {
                expr.rhs = rhs;
                expr.rhs_kind = ExprKind::Reg;
            } else if (looksLikeFpLiteral(rhs)) {
                // Converted to the comparison width's bit-pattern at model
                // build.
                expr.rhs = rhs;
            } else {
                expr.rhs = rhs;
                // errno-based: catch (const T&) is unreliable under -fno-rtti
                // on Homebrew clang + macOS libc++. stollOrUnsigned never
                // throws; check pos/errno explicitly.
                int base = intLiteralBase(rhs);
                size_t pos = 0;
                errno = 0;
                (void)stollOrUnsigned(rhs, &pos, base);
                if (pos == 0 || pos != rhs.size() || errno == ERANGE) {
                    std::string msg =
                        BOLD("Assertion: ") + quote(stmt_src) + ".\n" +
                        BOLD("Line: ") + "line " + std::to_string(stmt_line) +
                        ".\n" + BOLD("Problem: ") + "Non-integer value " +
                        quote(rhs) + " in allow/forbid statement.\n" +
                        BOLD("Expected: ") +
                        "Integer or hex literal (e.g. 0, 1, 0xFF).\n" +
                        BOLD("Actual: ") + quote(rhs) + ".\n" + BOLD("Fix: ") +
                        "Use an integer literal or a register name.";
                    ASSERT_MSG(false, msg);
                }
            }
            current_clause.push_back(expr);

            if (accept(")")) {
                stmt.clauses.push_back(current_clause);
                break;
            }

            if (accept("&")) {
                expect("&");
            } else if (accept("|")) {
                expect("|");
                stmt.clauses.push_back(current_clause);
                current_clause.clear();
            } else {
                std::string got = currentToken().str_;
                std::string msg =
                    BOLD("Assertion: ") + quote(stmt_src) + ".\n" +
                    BOLD("Line: ") + "line " + std::to_string(stmt_line) +
                    ".\n" + BOLD("Problem: ") +
                    "Unknown boolean operator in allow/forbid statement.\n" +
                    BOLD("Expected: ") + "'&&' or '||'.\n" + BOLD("Actual: ") +
                    quote(got) + ".\n" + BOLD("Fix: ") +
                    "Use '&&' or '||' to combine expressions.";
                ASSERT_MSG(false, msg);
            }
        }

        for (auto& clause : stmt.clauses) {
            for (auto& expr : clause) {
                auto validateReg = [&](const std::string& reg_name) {
                    Grid* g =
                        findGridForRegister(reg_name, stmt_line, stmt_src);
                    std::string grid_names;
                    for (auto& grid : test_->grids_) {
                        if (!grid_names.empty()) grid_names += ", ";
                        grid_names += quote(grid.name_);
                    }
                    std::string msg =
                        BOLD("Assertion: ") + quote(stmt_src) + ".\n" +
                        BOLD("Line: ") + "line " + std::to_string(stmt_line) +
                        ".\n" + BOLD("Problem: ") + "Register " +
                        quote(reg_name) +
                        " in allow/forbid statement is not present in any "
                        "thread.\n" +
                        BOLD("Expected: ") +
                        "Register used in at least one of: " + grid_names +
                        ".\n" + BOLD("Actual: ") + quote(reg_name) +
                        " not found in any thread's instructions.\n" +
                        BOLD("Fix: ") +
                        "Use a register name that appears in a thread.";
                    ASSERT_MSG(g != nullptr, msg);
                };
                if (expr.lhs_kind == ExprKind::Reg) {
                    validateReg(expr.lhs);
                }
                if (expr.rhs_kind == ExprKind::Reg) {
                    validateReg(expr.rhs);
                }
            }
        }

        test_->compound_asserts_.push_back(stmt);
    }

    void parseMacroAssertion(Grid& g, std::string op_type) {
        if (dump_parser_) {
            out() << "Parsing assertion macro on line " << line_ << ".\n";
        }
        Instruction* i = parseInstruction(g);
        ASSERT_MSG(i, "Parser Error! Unknown or unsupported PTX instruction " +
                          quote(i->string_) + " on line " +
                          std::to_string(i->ptx_line_) + ", col " +
                          std::to_string(col_) + ".\n" + snippet());

        std::string cmpop = getToken().str_;
        cmpop += getChar();
        nextChar();
        auto it = cmpops_.find(cmpop);
        if (it == cmpops_.end()) {
            raise("Parser Error! Unknown compare op " + quote(cmpop) + ".\n" +
                  snippet());
        }
        std::string setp_cmpop = it->second;

        std::string type = i->modifiers_.at("type");
        std::string output = i->operands_.at("d").name_;
        // getString() merges a leading unary '-' with the number (getToken
        // would drop it), so negative FP/int literals survive.
        std::string value = getString();
        convertFpInitializer(value, type);

        bool permit = op_type == "permit";

        while (true) {
            if (!permit || !accept("|")) break;
            std::string alt = getString();
            convertFpInitializer(alt, type);
            value += "|" + alt;
        }
        parseCustom(g, op_type + "." + setp_cmpop + "." + type + " " + output +
                           ", " + value + ";");
    }

    void advancePosTo(size_t target) {
        ASSERT_MSG(pos_ <= target,
                   "advancePosTo: would move backwards\n" + snippet());
        while (pos_ < target) {
            nextChar();
        }
    }

    bool macroKeywordAt(std::string_view kw) const {
        size_t n = kw.size();
        if (pos_ + n > text_.size()) {
            return false;
        }
        if (text_.compare(pos_, n, kw) != 0) {
            return false;
        }
        if (pos_ + n < text_.size() && isNameChar(text_[pos_ + n])) {
            return false;
        }
        return true;
    }

    Instruction* tryParseMacroCall(Grid& g) {
        struct Macro {
            std::string_view kw;
            bool allow_braces;
        };
        static constexpr auto macros = [] {
            std::array<Macro, ASSERTION_OPCODES.size() + 1> result{};
            result.front() = {"while", true};
            for (std::size_t i = 0; i < ASSERTION_OPCODES.size(); ++i) {
                result[i + 1] = {ASSERTION_OPCODES[i], false};
            }
            return result;
        }();
        for (const auto& m : macros) {
            std::string kw(m.kw);
            if (!macroKeywordAt(kw)) {
                continue;
            }
            size_t after_kw = pos_ + kw.size();
            size_t i = after_kw;
            while (i < text_.size() && (text_[i] == ' ' || text_[i] == '\t')) {
                i++;
            }
            if (i < text_.size() && text_[i] == '(') {
                advancePosTo(i + 1);
                current_token_.line_ = 0;
                return parseMacro(g, m.allow_braces, kw);
            }
            advancePosTo(i);
            std::string got;
            if (i >= text_.size() || text_[i] == '\n' || text_[i] == '\r') {
                got = "end of line";
            } else {
                got = std::string(1, text_[i]);
            }
            RAISE(std::string("Expect '(' after ") + quote(kw) + ", got " +
                  quote(got) + "\n" + snippet() + "on line " +
                  std::to_string(line_) + ", col " + std::to_string(col_));
        }
        return nullptr;
    }

    Instruction* parseMacro(Grid& g, bool allow_braces,
                            const std::string& macro) {
        if (dump_parser_) {
            out() << ", parsing macro on line " << line_;
        }
        Instruction* i = nullptr;

        if (macro == "while") {
            /*
             * LOOP:
             * <condition>
             * setp.<cmpop>.<type> %ptmp, %result, <value>
             * @%ptmp bra LOOP
             */
            std::string label = "WHILE_LOOP_" + std::to_string(macro_id_);
            std::string pred = "%ploop" + std::to_string(macro_id_);
            macro_id_++;

            parseCustom(g, label + ":");
            parseMacroSetp(g, pred);
            i = parseCustom(g, "@" + pred + " bra " + label + ";");
        } else if (isAssertionOpcode(macro)) {
            /*
             * <condition>
             * <assertion-opcode>.<cmpop>.<type> %result, <value>
             */
            parseMacroAssertion(g, macro);
        } else {
            UNIMPLEMENTED("Macro " + quote(macro) + " on line " +
                          std::to_string(line_) + "\n" + snippet());
        }

        current_token_.line_ = 0;
        expect(")");

        std::string t = getToken().str_;
        if (t == "{") {
            if (!allow_braces) {
                raise("Parser Error! Expected ;\n" + snippet());
            }
            expect("}");
        } else if (t == ";") {
            // pass
        } else {
            raise("Parser Error! Expected {} or ;" + snippet());
        }

        if ((dump_parser_) && i) {
            out() << ", parsed " << quote(i->string_) << ".\n";
        }
        return i;
    }

    Instruction* parseInstruction(Grid& g) {
        if (dump_parser_) {
            out() << "- Parsing instruction on line " << line_;
        }
        unsigned pos_before_macro = pos_;
        Instruction* mac = tryParseMacroCall(g);
        if (pos_ != pos_before_macro) {
            current_token_.line_ = 0;
            return mac;
        }

        unsigned pos = pos_;
        std::shared_ptr<Instruction> i = instruction_parser_.parseInstruction(
            text_, pos, loc_line_, line_, g.thread_ids_.first_.threadName());
        if (!i) {
            unsigned end = text_.find('\n', pos_);
            ASSERT_MSG(
                i, "Parser Error! Unknown or unsupported PTX instruction " +
                       quote(text_.substr(pos_, end - pos_)) + " on line " +
                       std::to_string(line_) + ", col " + std::to_string(col_) +
                       ".\n" + snippet());
        }

        // An array element a[i] is i elements past a (PTX ISA 9.4,
        // "Arrays as Operands"): a constant moves the offset, and a register,
        // plus or minus a constant, is added as the instruction runs.
        for (auto& [_, op] : i->operands_) {
            if (op.index_.empty()) continue;
            const Object* a = nullptr;
            for (auto* m : {&test_->objects_, &g.params_, &g.local_params_}) {
                if (m->count(op.name_)) a = &m->at(op.name_);
            }
            size_t k = Operand::isLiteral(op.index_)
                           ? 0
                           : op.index_.find_first_of("+-", 1);
            std::string n = k == std::string::npos ? "0" : op.index_.substr(k);
            if (n[0] == '+') n.erase(0, 1);
            if (n.back() == 'U') n.pop_back();
            size_t p = 0;
            int64_t v = stollOrUnsigned(n, &p, intLiteralBase(n));
            ASSERT_MSG(a && p == n.size() && (k == 0 || a->space_ != "param"),
                       "Parser Error! Unsupported array element " +
                           quote(op.name_ + "[" + op.index_ + "]") +
                           " on line " + std::to_string(line_) + ".\n" +
                           snippet());
            op.offset_ += (int)(v * typeSizeBytes(a->type_));
            op.index_ = op.index_.substr(0, k);
        }

        // Catch this parser up to the instruction parser
        while (pos_ < pos) {
            nextChar();
        }
        current_token_.line_ = 0;

        g.insts_.push_back(i);
        if ((dump_parser_) && i) {
            out() << ", parsed " << quote(i->string_) << ".\n";
        }
        return i.get();
    }

    void parseGrid(Grid& g) {
        if (dump_parser_) {
            out() << "Parsing grid on line " << line_ << ": " << quote(g.name_)
                  << ".\n";
        }
        unsigned brace_depth = 0;
        std::vector<unsigned> blocks{0};
        unsigned next_block = 0;
        std::vector<std::vector<unsigned>> scopes(g.insts_.size(), blocks);
        while (true) {
            scopes.resize(g.insts_.size(), blocks);
            switch (getChar()) {
            case '.':
                parseDirective(g);
                break;
            case ' ':
            case '\t':
            case '\n':
                nextChar();
                break;
            case '/':
                nextChar();
                ASSERT_MSG(getChar() == '/',
                           "Parser Error! Expected '//', got '/' on  line " +
                               std::to_string(line_) + ", col " +
                               std::to_string(col_) + ".\n");
                while (getChar() != '\n') {
                    nextChar();
                }
                nextChar();
                break;
            case '#':
                while (getChar() != '\n' && getChar() != '\0') {
                    nextChar();
                }
                break;
            case '{':
                brace_depth++;
                blocks.push_back(++next_block);
                nextChar();
                break;
            case '}':
                if (brace_depth == 0) {
                    nextChar();
                    scopeLabels(g, scopes);
                    return;
                }
                brace_depth--;
                blocks.pop_back();
                nextChar();
                break;
            default:
                parseInstruction(g);
            }
        }
    }

    // A label is local to its { } block.
    static void scopeLabels(Grid& g,
                            const std::vector<std::vector<unsigned>>& scopes) {
        auto label = [](const Instruction& i) {
            return i.string_.substr(0, i.string_.size() - 1);
        };
        std::set<std::pair<unsigned, std::string>> defined;
        for (size_t k = 0; k < g.insts_.size(); k++) {
            if (g.insts_[k]->opcode_ == "label") {
                defined.insert({scopes[k].back(), label(*g.insts_[k])});
            }
        }
        for (size_t k = 0; k < g.insts_.size(); k++) {
            Instruction& i = *g.insts_[k];
            if (i.opcode_ == "label" && scopes[k].back()) {
                i.string_ =
                    label(i) + "%" + std::to_string(scopes[k].back()) + ":";
            } else if (i.opcode_ == "bra") {
                std::string& t = i.operands_.at("tgt").name_;
                for (auto b = scopes[k].rbegin(); b != scopes[k].rend(); ++b) {
                    if (defined.count({*b, t})) {
                        if (*b) t += "%" + std::to_string(*b);
                        break;
                    }
                }
            }
        }
    }
};

std::map<std::string, std::string> Parser::cmpops_ = {
    {"==", "eq"}, {"!=", "ne"}, {"<=", "le"},
    {">=", "ge"}, {"< ", "lt"}, {"> ", "gt"},
};

}  // namespace

std::shared_ptr<Program> parsePTX(std::string text, bool simpleptx,
                                  std::string layout) {
    return Parser().parse(text, simpleptx, layout);
}

}  // namespace ptx
}  // namespace rubigi
