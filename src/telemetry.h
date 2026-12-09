// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <chrono>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace rubigi {

class Telemetry {
  public:
    enum Source {
        Analysis,
        Compiler,
        Parser,
        Solver,
    };

    Telemetry();
    void push_data(Source s, std::chrono::duration<double> t);
    void push_query_data(std::string s, std::chrono::duration<double> t);
    void print_all(std::ostream& out,
                   std::chrono::duration<double> nvlitmus_duration);

  private:
    std::map<std::string, std::vector<std::chrono::duration<double>>>
        telemetry_data;
    std::map<Source, std::string> telemetry_sources;
};

}  // namespace rubigi
