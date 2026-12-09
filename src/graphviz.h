// SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <iostream>
#include <set>

#include "relation.h"

namespace rubigi {

class GVGraph {
  public:
    /**
     * If `r` is an arity-1 Relation, add each Atom in `r` as a graph node with
     * label `label`.
     * If `r` is an arity-2 Relation, add each edge source Atom in `r` as a
     * graph node with label `label`=<dst node>
     */
    void labelNodes(Relation r, std::string label);

    /**
     * Add edges to the graph with the specified properties.  `r` must have
     * arity 2.
     */
    void labelEdges(Relation r, std::string label, std::string color = "",
                    bool constraint = false, bool splines = true);

    /**
     * Add each Atom `i` in `r` as a graph node with label `label`=`m[i]`.  `r`
     * must have arity 1.
     */
    void labelAttr(Relation r, std::unordered_map<Atom, z3::expr>& m,
                   std::string label);
    /**
     * Add each Atom `i` in `r` as a graph node with label `label`=`m[i]`.  `r`
     * must have arity 1.
     */
    void labelAttr(Relation r, std::unordered_map<Atom, std::string>& m,
                   std::string label);

    /**
     * For each edge `i` in `r`, assign the source node to a graph cluster
     * associated with the destination node.  `r` must have arity 2.
     */
    void labelClusters(Relation r);

    /**
     * For each edge `i` in `r`, assign the source node to a graph subcluster
     * associated with the destination node, and labeled with `labels[dst]`. `r`
     * must have arity 2.
     */
    void labelSubclusters(
        Relation r,
        const std::unordered_map<std::string, std::string>& labels = {});

    /**
     * Dump the graph to Graphviz (dot) format
     */
    std::string toGraphviz();

    /**
     * Write the graph to an SVG file.  If `filename` is provided, use it.  If
     * not, use rubigi::tempFile("svg").
     */
    std::string dumpSVG(std::string filename = "");

  private:
    struct GVNode {
        std::string name;
        std::vector<std::string> labels;
        std::string cluster;
        std::string toString() const;
    };

    struct GVEdge {
        std::string src, dst;
        std::string label;
        std::string color;
        bool constraint;
        bool splines;
        std::string toString() const;
    };

    struct Subcluster {
        std::set<std::string> nodes_;
        std::string label_;
    };

    std::unordered_map<std::string, GVNode> nodes;
    std::vector<GVEdge> edges;
    std::unordered_map<std::string, Subcluster> subclusters;
    std::unordered_map<std::string, std::string> subcluster;
};

}  // namespace rubigi
