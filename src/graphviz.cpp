// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "graphviz.h"

#include <filesystem>
#include <fstream>
#include <optional>
#include <set>

#include "common.h"
#include "relation.h"

namespace rubigi {

void GVGraph::labelNodes(Relation r, std::string label) {
    for (auto i : r) {
        Bool c = i.condition();

        if (i.arity() == 1) {
            Atom a = i.key();
            nodes[a].name = a;
            if (c.is_true()) {
                nodes[a].labels.push_back(label);
            } else {
                nodes[a].labels.push_back(label + "?");
            }
        } else if (i.arity() == 2) {
            Atoms as = i.keys();
            if (c.is_true()) {
                nodes[as[0]].name = as[0];
                nodes[as[0]].labels.push_back(label + "=" + as[1]);
            }
        }
    }
}

void GVGraph::labelEdges(Relation r, std::string label, std::string color,
                         bool constraint, bool splines) {
    for (auto i : r) {
        Bool c = i.condition();

        ASSERT(i.arity() == 2);
        Atoms as = i.keys();
        if (c.is_true()) {
            edges.push_back(
                GVEdge{as[0], as[1], label, color, constraint, splines});
        }
    }
}

void GVGraph::labelAttr(Relation r, std::unordered_map<Atom, z3::expr>& m,
                        std::string label) {
    for (auto i : r) {
        Bool c = i.condition();

        ASSERT(i.arity() == 1);
        Atom a = i.key();
        if (c.is_true()) {
            nodes[a].name = a;
            nodes[a].labels.push_back(label + "=" + toShortString(m.at(a)));
        }
    }
}

void GVGraph::labelAttr(Relation r, std::unordered_map<Atom, std::string>& m,
                        std::string label) {
    for (auto i : r) {
        Bool c = i.condition();

        ASSERT(i.arity() == 1);
        Atom a = i.key();
        if (c.is_true()) {
            nodes[a].name = a;
            nodes[a].labels.push_back(label + "=" + m.at(a));
        }
    }
}

void GVGraph::labelClusters(Relation r) {
    for (auto i : r) {
        nodes[i.keys().at(0)].cluster = i.keys().at(1);
    }
}

void GVGraph::labelSubclusters(
    Relation r, const std::unordered_map<std::string, std::string>& labels) {
    for (auto i : r) {
        std::string c = i.keys().at(0);
        std::string p = i.keys().at(1);
        subcluster[c] = p;
        subcluster[p] = p;
        subclusters[p].nodes_.insert(c);
        subclusters[p].nodes_.insert(p);

        auto it = labels.find(p);
        if (it != labels.end()) {
            subclusters[p].label_ = it->second;
        }
    }
}

std::string GVGraph::GVNode::toString() const {
    ASSERT(!name.empty());

    std::string result;
    result += "  " + name + " [";

    result += "label=\"" + name + "\\n";
    for (auto& i : labels) {
        result += i + "\\n";
    }
    result.pop_back();
    result.pop_back();
    result += "\"";

    result += ",shape=rect];\n";

    return result;
}

std::string GVGraph::GVEdge::toString() const {
    std::string result;
    if (!splines) {
        result += "  splines=false;\n";
    }

    result += "  " + src + " -> " + dst + " [";

    if (!label.empty()) {
        result += "label=\"" + label + "\"";
    }

    if (!color.empty()) {
        result += ",color=" + color + ",fontcolor=" + color;
    }

    result += ",constraint=" + std::string(constraint ? "true" : "false");

    result += "];\n";

    if (!splines) {
        result += "  splines=true;\n";
    }

    return result;
}

std::string GVGraph::toGraphviz() {
    std::string gv = "digraph G {\n";
    gv += "newrank=true;\n";
    std::unordered_map<std::string, std::vector<std::string>> clusters;
    for (auto& i : nodes) {
        clusters[i.second.cluster].push_back(i.first);
    }
    for (auto c : clusters) {
        if (!c.first.empty()) {
            gv += "subgraph cluster_" + c.first + " {\n";
            gv += "style=filled; color=black; fillcolor=lightgrey;\n";
            gv += "label=\"" + c.first + "\";\n";
        }

        std::set<std::string> c_subclusters;
        for (auto& i : c.second) {
            auto sc = subcluster.find(i);
            if (sc == subcluster.end()) {
                gv += nodes.at(i).toString();
            } else {
                c_subclusters.insert(sc->second);
            }
        }

        for (auto& s : c_subclusters) {
            gv += "subgraph cluster_" + s + " {\n";
            auto& sc = subclusters.at(s);

            if (sc.label_.empty()) {
                gv += "label=\"" + s + "\";\n";
            } else {
                gv += "label=\"" + sc.label_ + "\";\n";
            }
            gv +=
                "style=\"filled,dashed\"; color=black; fillcolor=lightgreen;\n";

            for (auto& j : sc.nodes_) {
                gv += nodes.at(j).toString();
            }
            gv += "};\n";
        }

        if (!c.first.empty()) {
            gv += "}\n";
        }
    }

    for (auto& i : edges) {
        gv += i.toString();
    }

    gv += "}\n";

    return gv;
}

std::string GVGraph::dumpSVG(std::string filename) {
    if (filename.empty()) {
        filename = tempFile("svg", "Rendered graph");
        if (filename.empty()) {
            return "";
        }
    }

    std::filesystem::path path(filename);
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }

    const std::optional<std::string> graph_file =
        createTemporaryFile(tempPath() + "/rubigi_graphviz_XXXXXX.gv", 3);
    ASSERT_MSG(graph_file.has_value(),
               "Could not create temporary Graphviz input file");
    {
        std::ofstream output(*graph_file);
        output << toGraphviz();
        output.close();
        if (!output.good()) {
            std::filesystem::remove(*graph_file);
            ASSERT_MSG(false, "Could not write temporary Graphviz input file");
        }
    }

    const int result =
        runCommand({"dot", "-Tsvg", "-o", filename, *graph_file});
    std::filesystem::remove(*graph_file);
    ASSERT_MSG(result == 0, "graphviz command failed");

    return filename;
}

}  // namespace rubigi
