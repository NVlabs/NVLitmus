// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include <unordered_map>

#include "graphviz.h"

namespace rubigi {
namespace ptx {

class AxiomaticModel;
struct Program;

class AxiomaticModelDebug {
  public:
    AxiomaticModelDebug(AxiomaticModel* p) : parent_(p) {}
    ~AxiomaticModelDebug();
    void debugMbarrierUse();
    GVGraph graph(bool dynamic_edges);
    void toHTML(std::string title, std::string outcome_str,
                std::unordered_map<std::string, const std::string&> fields);
    void toJSON(std::string title, std::string outcome_str,
                std::unordered_map<std::string, const std::string&> fields,
                const Program* program = nullptr,
                const z3::model* solution = nullptr);

  private:
    AxiomaticModel* parent_;
};

}  // namespace ptx
}  // namespace rubigi
