// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "telemetry.h"

namespace rubigi {

Telemetry::Telemetry() {
    this->telemetry_sources = std::map<Source, std::string>({
        {Source::Analysis, "analysis"},
        {Source::Compiler, "compiler"},
        {Source::Parser, "parser"},
        {Source::Solver, "solver"},
    });

    std::for_each(this->telemetry_sources.cbegin(),
                  this->telemetry_sources.cend(), [&](auto s) {
                      auto k = std::get<0>(s);
                      std::string tk = telemetry_sources.at(k);
                      this->telemetry_data[tk] =
                          std::vector<std::chrono::duration<double>>();
                  });
}

void Telemetry::push_data(Telemetry::Source s,
                          std::chrono::duration<double> t) {
    telemetry_data[telemetry_sources.at(s)].push_back(t);
}

void Telemetry::push_query_data(std::string s,
                                std::chrono::duration<double> t) {
    telemetry_data[s].push_back(t);
}

static std::chrono::duration<double> sum_durations(
    const std::vector<std::chrono::duration<double>>& v) {
    std::chrono::duration<double> t(0.0);
    for (const auto& d : v) t += d;
    return t;
}

void Telemetry::print_all(std::ostream& out,
                          std::chrono::duration<double> nvlitmus_duration) {
    std::set<std::string> source_names;
    for (const auto& [_, name] : telemetry_sources) source_names.insert(name);

    // Sources (analysis, compiler, parser); the solver is skipped.
    for (const auto& [src, name] : telemetry_sources) {
        if (name == "solver") continue;
        auto it = telemetry_data.find(name);
        if (it == telemetry_data.end()) continue;
        auto t = sum_durations(it->second);
        out << "  " << t.count() << "s (" << (t / nvlitmus_duration) * 100.0
            << "%) on " << name << "\n";
    }

    // Queries.
    for (const auto& [key, durations] : telemetry_data) {
        if (source_names.count(key)) continue;
        auto t = sum_durations(durations);
        out << "  " << t.count() << "s (" << (t / nvlitmus_duration) * 100.0
            << "%) on " << key << "\n";
    }

    // Solver total.
    auto solver_it = telemetry_data.find("solver");
    if (solver_it != telemetry_data.end()) {
        auto total_solver = sum_durations(solver_it->second);
        out << "  " << total_solver.count() << "s ("
            << (total_solver / nvlitmus_duration) * 100.0 << "%) on solver\n";
    }
}

}  // namespace rubigi
