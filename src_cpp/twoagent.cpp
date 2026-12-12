// A faithful C++ port of pairdual/twoagent.py -- the node-limited two-agent CBS
// that produces every pair weight in this method.
//
// The Python file remains the reference implementation.  This one exists only
// to answer a question about wall time, so the requirement is not "fast" but
// "identical": for every pair it must return the same bound, the same status
// and the same expansion count as the Python.  That is stricter than returning
// the same optimum, because at the node limit the reported bound is the
// minimum over the OPEN list, which depends on the order nodes were expanded
// in.  So the ordering rules are copied rather than improved:
//
//   * low level  -- heap key (f, -t, v), matching Python's tuple comparison;
//                   neighbors visited as nbr_list[v] then the wait move;
//                   a state's parent is fixed at first discovery.
//   * high level -- heap key (cost, conflict count, insertion counter).
//
// scripts/52_validate_cpp_pairs.py checks all three outputs against the Python
// on every pair of a sample and refuses to accept a single disagreement.
#include <algorithm>
#include <cstdint>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

constexpr int64_t kInf = 1 << 29;
constexpr int64_t kTShift = 1 << 20;

constexpr int kOptimal = 0;
constexpr int kLimit = 1;
constexpr int kUnsolvable = 2;

struct Constraint {
    int type;  // 0 = vertex (v,t), 1 = edge (u,v,t)
    int u, v, t;
};

struct LowKey {
    int64_t f;
    int64_t negt;
    int32_t v;
    // Python compares the tuple (f, -t, v) with a min-heap.
    bool operator>(const LowKey& o) const {
        if (f != o.f) return f > o.f;
        if (negt != o.negt) return negt > o.negt;
        return v > o.v;
    }
};

// Space-time A* for one agent under `cons`; empty result means no path.
bool plan(const std::vector<int>& off, const std::vector<int>& dat, int n,
          int start, int goal, const int* h,
          const std::vector<Constraint>& cons, std::vector<int>* out) {
    std::unordered_set<int64_t> vcon;
    std::unordered_set<int64_t> econ;
    int64_t t_goal_min = 0, t_max_con = 0;
    for (const Constraint& c : cons) {
        if (c.type == 0) {
            vcon.insert(static_cast<int64_t>(c.v) * kTShift + c.t);
            if (c.v == goal && c.t >= t_goal_min) t_goal_min = c.t + 1;
            if (c.t > t_max_con) t_max_con = c.t;
        } else {
            econ.insert((static_cast<int64_t>(c.u) * kTShift + c.v) * kTShift + c.t);
            if (c.t > t_max_con) t_max_con = c.t;
        }
    }
    const int64_t t_cap = t_max_con + n + 2;

    out->clear();
    if (h[start] >= kInf) return false;
    if (vcon.count(static_cast<int64_t>(start) * kTShift)) return false;

    std::priority_queue<LowKey, std::vector<LowKey>, std::greater<LowKey>> open;
    std::unordered_map<int64_t, int64_t> parent;
    std::unordered_set<int64_t> closed;
    open.push({h[start], 0, start});

    while (!open.empty()) {
        const LowKey cur = open.top();
        open.pop();
        const int64_t t = -cur.negt;
        const int v = cur.v;
        const int64_t key = static_cast<int64_t>(v) * kTShift + t;
        if (closed.count(key)) continue;
        closed.insert(key);

        if (v == goal && t >= t_goal_min) {
            for (int64_t k = key;;) {
                out->push_back(static_cast<int>(k / kTShift));
                if (k % kTShift == 0) break;
                k = parent[k];
            }
            std::reverse(out->begin(), out->end());
            return true;
        }
        if (t >= t_max_con) {
            // No constraint applies past t_max_con, so descend the heuristic.
            std::vector<int> tail;
            int u = v;
            for (int hu = h[v]; hu > 0; --hu) {
                bool stepped = false;
                for (int i = off[u]; i < off[u + 1]; ++i) {
                    if (h[dat[i]] == hu - 1) { u = dat[i]; stepped = true; break; }
                }
                if (!stepped) return false;  // inconsistent heuristic
                tail.push_back(u);
            }
            std::vector<int> head;
            for (int64_t k = key;;) {
                head.push_back(static_cast<int>(k / kTShift));
                if (k % kTShift == 0) break;
                k = parent[k];
            }
            std::reverse(head.begin(), head.end());
            head.insert(head.end(), tail.begin(), tail.end());
            *out = head;
            return true;
        }
        if (t >= t_cap) continue;

        const int64_t nt = t + 1;
        // Python iterates nbr_list[v] + (v,): moves first, then the wait.
        for (int i = off[v]; i <= off[v + 1]; ++i) {
            const int u = (i == off[v + 1]) ? v : dat[i];
            const int64_t nkey = static_cast<int64_t>(u) * kTShift + nt;
            if (closed.count(nkey) || vcon.count(nkey)) continue;
            const int hu = h[u];
            if (hu >= kInf) continue;
            if (u != v &&
                econ.count((static_cast<int64_t>(v) * kTShift + u) * kTShift + nt))
                continue;
            if (parent.find(nkey) == parent.end()) {
                parent[nkey] = key;
                open.push({nt + hu, -nt, u});
            }
        }
    }
    return false;
}

// First conflict between two paths, and the total conflict count.
// Returns true when a conflict exists; `first` is then filled in.
bool conflicts(const std::vector<int>& p1, const std::vector<int>& p2,
               Constraint* first, int64_t* count) {
    const int e1 = static_cast<int>(p1.size()) - 1;
    const int e2 = static_cast<int>(p2.size()) - 1;
    const int horizon = std::max(e1, e2);
    int prev1 = p1[0], prev2 = p2[0];
    bool have = false;
    *count = 0;
    if (prev1 == prev2) {
        *first = {0, 0, prev1, 0};
        have = true;
        *count = 1;
    }
    for (int t = 1; t <= horizon; ++t) {
        const int a = (t <= e1) ? p1[t] : p1[e1];
        const int b = (t <= e2) ? p2[t] : p2[e2];
        if (a == b) {
            ++*count;
            if (!have) { *first = {0, 0, a, t}; have = true; }
        } else if (a == prev2 && b == prev1) {
            ++*count;
            if (!have) { *first = {1, prev1, a, t}; have = true; }
        }
        prev1 = a;
        prev2 = b;
    }
    return have;
}

struct Node {
    int64_t cost, count, tie;
    std::vector<int> p1, p2;
    std::vector<Constraint> c1, c2;
    bool operator>(const Node& o) const {
        if (cost != o.cost) return cost > o.cost;
        if (count != o.count) return count > o.count;
        return tie > o.tie;
    }
};

}  // namespace

extern "C" int solve_pair_c(
    const int* nbr_off, const int* nbr_dat, int n,
    int s1, int g1, const int* h1,
    int s2, int g2, const int* h2,
    int64_t node_limit,
    const int* root_p1, int len_p1,
    const int* root_p2, int len_p2,
    int64_t* out_bound, int* out_status, int64_t* out_expansions) {
    std::vector<int> off(nbr_off, nbr_off + n + 1);
    std::vector<int> dat(nbr_dat, nbr_dat + nbr_off[n]);

    *out_expansions = 0;
    if (g1 == g2) { *out_bound = kInf; *out_status = kUnsolvable; return 0; }

    std::vector<int> p1, p2;
    if (root_p1 != nullptr) p1.assign(root_p1, root_p1 + len_p1);
    else if (!plan(off, dat, n, s1, g1, h1, {}, &p1)) {
        *out_bound = kInf; *out_status = kUnsolvable; return 0;
    }
    if (root_p2 != nullptr) p2.assign(root_p2, root_p2 + len_p2);
    else if (!plan(off, dat, n, s2, g2, h2, {}, &p2)) {
        *out_bound = kInf; *out_status = kUnsolvable; return 0;
    }

    const int64_t root_cost =
        static_cast<int64_t>(p1.size()) - 1 + static_cast<int64_t>(p2.size()) - 1;
    Constraint first{};
    int64_t count = 0;
    if (!conflicts(p1, p2, &first, &count)) {
        *out_bound = root_cost; *out_status = kOptimal; return 0;
    }

    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> open;
    int64_t tie = 0;
    open.push({root_cost, count, tie, p1, p2, {}, {}});
    int64_t expansions = 0;

    while (!open.empty()) {
        if (expansions >= node_limit) {
            *out_bound = open.top().cost;
            *out_status = kLimit;
            *out_expansions = expansions;
            return 0;
        }
        const Node cur = open.top();
        open.pop();
        ++expansions;
        Constraint f{};
        int64_t ignored = 0;
        if (!conflicts(cur.p1, cur.p2, &f, &ignored)) {
            *out_bound = cur.cost;
            *out_status = kOptimal;
            *out_expansions = expansions;
            return 0;
        }
        Constraint new1{}, new2{};
        if (f.type == 0) {
            new1 = {0, 0, f.v, f.t};
            new2 = {0, 0, f.v, f.t};
        } else {
            new1 = {1, f.u, f.v, f.t};
            new2 = {1, f.v, f.u, f.t};
        }
        for (int agent = 0; agent < 2; ++agent) {
            std::vector<Constraint> cc1 = cur.c1, cc2 = cur.c2;
            std::vector<int> q1 = cur.p1, q2 = cur.p2;
            if (agent == 0) {
                cc1.push_back(new1);
                if (!plan(off, dat, n, s1, g1, h1, cc1, &q1)) continue;
            } else {
                cc2.push_back(new2);
                if (!plan(off, dat, n, s2, g2, h2, cc2, &q2)) continue;
            }
            const int64_t ncost = static_cast<int64_t>(q1.size()) - 1 +
                                  static_cast<int64_t>(q2.size()) - 1;
            Constraint nf{};
            int64_t ncount = 0;
            conflicts(q1, q2, &nf, &ncount);
            ++tie;
            open.push({ncost, ncount, tie, q1, q2, cc1, cc2});
        }
    }
    *out_bound = kInf;
    *out_status = kUnsolvable;
    *out_expansions = expansions;
    return 0;
}
