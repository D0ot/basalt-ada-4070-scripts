#!/usr/bin/env python3
"""
Compile-verified & multi-hop accuracy evaluation suite for Basalt `--relaxed-drafting`.

Evaluates `rd` thresholds (default: 0.0 [strictly lossless baseline], 0.40, 0.35, 0.30, 0.20)
across N seeds (default: 5 seeds = 42..46, T=0.6) on three orthogonal real-world agent axes:
  1. C++20 Compile & Unit-Test Pass@1 / Pass@k (8 algorithmic & systems problems compiled
     with `g++ -std=c++20 -O2` and executed against strict edge-case test harnesses).
  2. Long-Context Multi-Hop State-Ledger Tracking (4 deterministic 32K/64K-context state
     evolution & conditional rollback tasks where a single arithmetic slip fails Exact-Match).
  3. `<think>` + `<tool_call>` Schema & Guardrail Invariance (2 structured multi-parameter
     tool-calling tasks verifying 100% valid tool_calls JSON under thinking mode).

Usage:
  python3 tests/eval-relaxed-drafting.py --self-test
  python3 tests/eval-relaxed-drafting.py --mode gsq --build v12
  python3 tests/eval-relaxed-drafting.py --mode iq4 --build v12 --quick
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SCRIPT_PATH = Path(__file__).resolve()
ROOT_DIR = SCRIPT_PATH.parent.parent if SCRIPT_PATH.parent.name == "tests" else SCRIPT_PATH.parent


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Pass@k estimator (Chen et al., Codex 2021): 1 - C(n - c, k) / C(n, k)."""
    if n <= 0 or k <= 0:
        return 0.0
    if k > n:
        k = n
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def extract_cpp_code(text: str) -> str:
    """Extract C++ code from Markdown fenced blocks (preferring ```cpp / ```c++), handling 3-4 backticks and unclosed fences."""
    blocks = re.findall(r"`{3,4}(?:cpp|c\+\+|cc|cxx)?[^\n]*\n(.*?)`{3,4}", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=lambda b: len(b.strip())).strip()
    m_open = re.search(r"`{3,4}(?:cpp|c\+\+|cc|cxx)?[^\n]*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
    if m_open:
        return m_open.group(1).strip()
    return text.strip()


def strip_main_fn(code: str) -> str:
    """Remove any trailing example `int main(...)` if the model included one despite instructions."""
    m = re.search(r"\bint\s+main\s*\(", code)
    if not m:
        return code
    # Walk braces from `int main(` to strip only main()
    start = m.start()
    brace_open = code.find("{", m.end())
    if brace_open < 0:
        return code
    depth = 0
    in_str: Optional[str] = None
    esc = False
    for idx in range(brace_open, len(code)):
        ch = code[idx]
        if esc:
            esc = False
            continue
        if in_str:
            if ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ('"', "'"):
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return (code[:start] + "\n" + code[idx + 1 :]).strip()
    return code


@dataclass(frozen=True)
class CppProblem:
    pid: str
    title: str
    prompt: str
    test_harness: str
    reference_solution: str


CPP_PROBLEMS: List[CppProblem] = [
    CppProblem(
        pid="cpp01_constexpr_crc32",
        title="Compile-time & runtime IEEE 802.3 CRC-32",
        prompt=(
            "Write a self-contained C++20 header snippet (include necessary standard headers, NO `main()` function) "
            "implementing:\n"
            "  `constexpr uint32_t crc32_ieee(std::string_view data) noexcept;`\n"
            "using standard IEEE 802.3 reflected polynomial `0xEDB88320u`, initial value `0xFFFFFFFFu`, and final XOR "
            "`0xFFFFFFFFu`. It MUST work inside `static_assert` at compile time as well as at runtime. Wrap your code "
            "in a single ```cpp fenced block."
        ),
        test_harness=r"""
#include <cassert>
#include <cstdint>
#include <string>
#include <string_view>

static_assert(crc32_ieee("") == 0x00000000u);
static_assert(crc32_ieee("123456789") == 0xCBF43926u);
static_assert(crc32_ieee("The quick brown fox jumps over the lazy dog") == 0x414FA339u);

int main() {
    assert(crc32_ieee("") == 0x00000000u);
    assert(crc32_ieee("a") == 0xE8B7BE43u);
    assert(crc32_ieee("abc") == 0x352441C2u);
    assert(crc32_ieee("123456789") == 0xCBF43926u);
    std::string big(4096, '\xAB');
    const uint32_t c1 = crc32_ieee(big);
    assert(c1 == 0xA8795C0Bu);
    // Verify incremental consistency against known vector with embedded NUL bytes
    const char raw[] = {'\x00', '\xFF', '\x55', '\xAA', '\x00'};
    assert(crc32_ieee(std::string_view(raw, 5)) == 0x26B849D4u);
    return 0;
}
""",
        reference_solution=r"""
#include <cstddef>
#include <cstdint>
#include <string_view>

constexpr uint32_t crc32_ieee(std::string_view data) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (unsigned char ch : data) {
        crc ^= static_cast<uint32_t>(ch);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}
""",
    ),
    CppProblem(
        pid="cpp02_move_ring_queue",
        title="Bounded move-aware RingQueue<T, Cap>",
        prompt=(
            "Write a self-contained C++20 implementation (include necessary standard headers, NO `main()` function) "
            "of a fixed-capacity FIFO ring buffer:\n"
            "  `template <typename T, std::size_t Cap> requires (Cap > 0) class RingQueue`\n"
            "supporting move-only types like `std::unique_ptr<int>` AND non-default-constructible types, with methods:\n"
            "  - `bool try_push(const T& v)` (when copy-constructible)\n"
            "  - `bool try_push(T&& v)`\n"
            "  - `std::optional<T> try_pop()`\n"
            "  - `std::size_t size() const noexcept`\n"
            "  - `bool empty() const noexcept` and `bool full() const noexcept`\n"
            "Ensure destructors run accurately on popped and remaining elements when `RingQueue` is destroyed. "
            "Provide only a single ```cpp block."
        ),
        test_harness=r"""
#include <cassert>
#include <cstddef>
#include <memory>
#include <optional>
#include <utility>

struct LiveCounter {
    static inline int alive = 0;
    int val;
    explicit LiveCounter(int v) : val(v) { ++alive; }
    LiveCounter(const LiveCounter&) = delete;
    LiveCounter& operator=(const LiveCounter&) = delete;
    LiveCounter(LiveCounter&& o) noexcept : val(o.val) { o.val = -1; ++alive; }
    LiveCounter& operator=(LiveCounter&& o) noexcept { val = o.val; o.val = -1; return *this; }
    ~LiveCounter() { --alive; }
};

int main() {
    {
        RingQueue<LiveCounter, 4> q;
        assert(q.empty() && !q.full() && q.size() == 0);
        assert(!q.try_pop().has_value());
        for (int i = 1; i <= 4; ++i) assert(q.try_push(LiveCounter(i)));
        assert(q.full() && q.size() == 4);
        assert(!q.try_push(LiveCounter(99)));
        auto a = q.try_pop();
        auto b = q.try_pop();
        assert(a.has_value() && a->val == 1);
        assert(b.has_value() && b->val == 2);
        assert(q.try_push(LiveCounter(5)));
        assert(q.try_push(LiveCounter(6)));
        assert(q.full());
        int expected = 3;
        while (!q.empty()) {
            auto x = q.try_pop();
            assert(x.has_value() && x->val == expected++);
        }
        assert(expected == 7);
        assert(q.try_push(LiveCounter(100)));
        assert(q.try_push(LiveCounter(200)));
    }
    assert(LiveCounter::alive == 0);

    RingQueue<int, 3> qi;
    int lval = 42;
    assert(qi.try_push(lval));
    assert(qi.try_pop().value() == 42);
    return 0;
}
""",
        reference_solution=r"""
#include <cstddef>
#include <memory>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>

template <typename T, std::size_t Cap>
requires (Cap > 0)
class RingQueue {
public:
    RingQueue() noexcept = default;
    RingQueue(const RingQueue&) = delete;
    RingQueue& operator=(const RingQueue&) = delete;

    ~RingQueue() {
        while (!empty()) {
            (void) try_pop();
        }
    }

    bool try_push(const T& v) requires std::is_copy_constructible_v<T> {
        if (count_ == Cap) return false;
        std::construct_at(slot(tail_), v);
        tail_ = (tail_ + 1) % Cap;
        ++count_;
        return true;
    }

    bool try_push(T&& v) {
        if (count_ == Cap) return false;
        std::construct_at(slot(tail_), std::move(v));
        tail_ = (tail_ + 1) % Cap;
        ++count_;
        return true;
    }

    std::optional<T> try_pop() {
        if (count_ == 0) return std::nullopt;
        T* p = slot(head_);
        std::optional<T> out(std::move(*p));
        std::destroy_at(p);
        head_ = (head_ + 1) % Cap;
        --count_;
        return out;
    }

    std::size_t size() const noexcept { return count_; }
    bool empty() const noexcept { return count_ == 0; }
    bool full() const noexcept { return count_ == Cap; }

private:
    alignas(T) unsigned char storage_[Cap * sizeof(T)];
    std::size_t head_ = 0;
    std::size_t tail_ = 0;
    std::size_t count_ = 0;

    T* slot(std::size_t idx) noexcept {
        return std::launder(reinterpret_cast<T*>(storage_ + idx * sizeof(T)));
    }
};
""",
    ),
    CppProblem(
        pid="cpp03_interval_set",
        title="Half-open disjoint IntervalSet with coalescing & removal",
        prompt=(
            "Write a self-contained C++20 class `IntervalSet` (include standard headers, NO `main()` function) "
            "managing disjoint half-open integer intervals `[l, r)` (`int64_t`) with methods:\n"
            "  - `void add(int64_t l, int64_t r)` (no-op if `l >= r`; merges overlapping AND adjacent intervals)\n"
            "  - `void remove(int64_t l, int64_t r)` (no-op if `l >= r`; subtracts `[l, r)` from existing intervals)\n"
            "  - `bool contains(int64_t x) const`\n"
            "  - `int64_t total_length() const`\n"
            "  - `std::vector<std::pair<int64_t, int64_t>> intervals() const` (sorted ascending)\n"
            "All operations must run in $O(\\log N + K)$ time using `std::map`. Provide a single ```cpp block."
        ),
        test_harness=r"""
#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>

int main() {
    IntervalSet s;
    s.add(5, 5);
    s.add(10, 3);
    assert(s.total_length() == 0 && s.intervals().empty());
    s.add(10, 20);
    s.add(20, 30);  // adjacent -> [10, 30)
    s.add(0, 5);
    s.add(4, 12);   // bridges -> [0, 30)
    assert(s.total_length() == 30);
    assert((s.intervals() == std::vector<std::pair<int64_t, int64_t>>{{0, 30}}));
    assert(s.contains(0) && s.contains(29) && !s.contains(30) && !s.contains(-1));

    s.remove(10, 20);  // splits into [0, 10) and [20, 30)
    assert(s.total_length() == 20);
    assert(!s.contains(10) && !s.contains(19) && s.contains(9) && s.contains(20));
    s.remove(5, 25);   // trims both -> [0, 5) and [25, 30)
    assert((s.intervals() == std::vector<std::pair<int64_t, int64_t>>{{0, 5}, {25, 30}}));
    assert(s.total_length() == 10);
    s.remove(-100, 100);
    assert(s.total_length() == 0 && s.intervals().empty());
    return 0;
}
""",
        reference_solution=r"""
#include <algorithm>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

class IntervalSet {
public:
    void add(int64_t l, int64_t r) {
        if (l >= r) return;
        auto it = segs_.upper_bound(l);
        if (it != segs_.begin()) {
            auto prev = std::prev(it);
            if (prev->second >= l) {
                l = std::min(l, prev->first);
                r = std::max(r, prev->second);
                len_ -= (prev->second - prev->first);
                it = segs_.erase(prev);
            }
        }
        while (it != segs_.end() && it->first <= r) {
            r = std::max(r, it->second);
            len_ -= (it->second - it->first);
            it = segs_.erase(it);
        }
        segs_.emplace(l, r);
        len_ += (r - l);
    }

    void remove(int64_t l, int64_t r) {
        if (l >= r) return;
        auto it = segs_.upper_bound(l);
        if (it != segs_.begin()) {
            auto prev = std::prev(it);
            if (prev->second > l) it = prev;
        }
        std::vector<std::pair<int64_t, int64_t>> pieces;
        while (it != segs_.end() && it->first < r) {
            const int64_t a = it->first, b = it->second;
            len_ -= (b - a);
            it = segs_.erase(it);
            if (a < l) pieces.emplace_back(a, l);
            if (b > r) pieces.emplace_back(r, b);
        }
        for (const auto& [pa, pb] : pieces) {
            segs_.emplace(pa, pb);
            len_ += (pb - pa);
        }
    }

    bool contains(int64_t x) const {
        auto it = segs_.upper_bound(x);
        if (it == segs_.begin()) return false;
        --it;
        return x >= it->first && x < it->second;
    }

    int64_t total_length() const { return len_; }

    std::vector<std::pair<int64_t, int64_t>> intervals() const {
        return {segs_.begin(), segs_.end()};
    }

private:
    std::map<int64_t, int64_t> segs_;
    int64_t len_ = 0;
};
""",
    ),
    CppProblem(
        pid="cpp04_lru_ttl_cache",
        title="O(1) LruTtlCache<K, V> with expiration & capacity eviction",
        prompt=(
            "Write a self-contained C++20 class template `template <typename K, typename V> class LruTtlCache` "
            "(include standard headers, NO `main()` function) with:\n"
            "  - `explicit LruTtlCache(std::size_t capacity)` (`capacity >= 1`)\n"
            "  - `void put(const K& key, V value, int64_t now_ms, int64_t ttl_ms)` (`ttl_ms <= 0` means already expired: "
            "remove `key` if present and do not insert; an entry inserted at `now_ms` with `ttl_ms > 0` expires at "
            "`now_ms + ttl_ms`, meaning it is valid when `query_ms < now_ms + ttl_ms` and expired when "
            "`query_ms >= now_ms + ttl_ms`; before capacity eviction on insert, purge any expired entries first if "
            "full, otherwise evict the least-recently-used entry)\n"
            "  - `std::optional<V> get(const K& key, int64_t now_ms)` (returns `std::nullopt` and erases if expired; "
            "otherwise refreshes recency and returns value)\n"
            "Provide a single ```cpp block."
        ),
        test_harness=r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <string>

int main() {
    LruTtlCache<std::string, int> c(2);
    c.put("a", 1, 100, 50);   // expires at 150
    c.put("b", 2, 110, 100);  // expires at 210
    assert(c.get("a", 120).value() == 1);  // "a" is now MRU, "b" is LRU
    c.put("c", 3, 130, 100);  // neither expired at 130 -> evicts LRU "b"
    assert(!c.get("b", 130).has_value());
    assert(c.get("a", 149).value() == 1);
    assert(!c.get("a", 150).has_value());  // expired at 150!

    c.put("d", 4, 150, 10);   // expires at 160
    // Cache now has {"c" (exp 230), "d" (exp 160)}. Make "d" MRU at 155:
    assert(c.get("d", 155).value() == 4);
    // Insert "e" at 165: "d" is expired at 165 even though it was MRU, so "d" MUST be purged instead of evicting live "c"!
    c.put("e", 5, 165, 100);
    assert(c.get("c", 165).value() == 3);
    assert(c.get("e", 165).value() == 5);
    assert(!c.get("d", 165).has_value());

    c.put("e", 99, 170, 0);   // ttl <= 0 removes existing key
    assert(!c.get("e", 170).has_value());
    return 0;
}
""",
        reference_solution=r"""
#include <cstddef>
#include <cstdint>
#include <list>
#include <optional>
#include <unordered_map>
#include <utility>

template <typename K, typename V>
class LruTtlCache {
public:
    explicit LruTtlCache(std::size_t capacity) : cap_(capacity ? capacity : 1) {}

    void put(const K& key, V value, int64_t now_ms, int64_t ttl_ms) {
        if (auto it = map_.find(key); it != map_.end()) {
            order_.erase(it->second);
            map_.erase(it);
        }
        if (ttl_ms <= 0) return;
        if (map_.size() >= cap_) {
            for (auto lit = order_.begin(); lit != order_.end();) {
                if (now_ms >= lit->exp_ms) {
                    map_.erase(lit->key);
                    lit = order_.erase(lit);
                } else {
                    ++lit;
                }
            }
        }
        if (map_.size() >= cap_ && !order_.empty()) {
            map_.erase(order_.back().key);
            order_.pop_back();
        }
        order_.push_front(Node{key, std::move(value), now_ms + ttl_ms});
        map_[order_.front().key] = order_.begin();
    }

    std::optional<V> get(const K& key, int64_t now_ms) {
        auto it = map_.find(key);
        if (it == map_.end()) return std::nullopt;
        auto lit = it->second;
        if (now_ms >= lit->exp_ms) {
            order_.erase(lit);
            map_.erase(it);
            return std::nullopt;
        }
        order_.splice(order_.begin(), order_, lit);
        return lit->val;
    }

private:
    struct Node {
        K key;
        V val;
        int64_t exp_ms;
    };
    std::size_t cap_;
    std::list<Node> order_;
    std::unordered_map<K, typename std::list<Node>::iterator> map_;
};
""",
    ),
    CppProblem(
        pid="cpp05_lex_topo_sort",
        title="Lexicographically smallest topological sort with cycle & duplicate-edge handling",
        prompt=(
            "Write a self-contained C++20 function (include standard headers, NO `main()` function):\n"
            "  `std::optional<std::vector<int>> lex_smallest_topo(int n, const std::vector<std::pair<int, int>>& edges);`\n"
            "for vertices `0 .. n-1` and directed edges `u -> v` (duplicate edges and self-loops may appear). Return "
            "the lexicographically smallest topological permutation of `0 .. n-1`, or `std::nullopt` if any cycle "
            "exists (or `n == 0` -> empty vector). Provide a single ```cpp block."
        ),
        test_harness=r"""
#include <cassert>
#include <optional>
#include <utility>
#include <vector>

int main() {
    assert(lex_smallest_topo(0, {}).value().empty());
    auto r1 = lex_smallest_topo(5, {{3, 1}, {3, 1}, {2, 4}, {0, 4}});
    // Available initially: 0, 2, 3 -> pick 0 -> pick 2 -> pick 3 -> unlocks 1 -> pick 1 -> pick 4
    assert((r1.value() == std::vector<int>{0, 2, 3, 1, 4}));

    auto r2 = lex_smallest_topo(4, {{2, 0}, {1, 0}});
    // Available: 1, 2, 3 -> 1, then 2, then 0, then 3!
    assert((r2.value() == std::vector<int>{1, 2, 0, 3}));

    assert(!lex_smallest_topo(3, {{0, 1}, {1, 2}, {2, 0}}).has_value());
    assert(!lex_smallest_topo(2, {{1, 1}}).has_value());  // self-loop
    return 0;
}
""",
        reference_solution=r"""
#include <algorithm>
#include <functional>
#include <optional>
#include <queue>
#include <utility>
#include <vector>

std::optional<std::vector<int>> lex_smallest_topo(int n, const std::vector<std::pair<int, int>>& edges) {
    if (n <= 0) return std::vector<int>{};
    std::vector<std::vector<int>> adj(n);
    for (const auto& [u, v] : edges) {
        if (u < 0 || u >= n || v < 0 || v >= n) return std::nullopt;
        if (u == v) return std::nullopt;
        adj[u].push_back(v);
    }
    std::vector<int> indeg(n, 0);
    for (int u = 0; u < n; ++u) {
        auto& g = adj[u];
        std::sort(g.begin(), g.end());
        g.erase(std::unique(g.begin(), g.end()), g.end());
        for (int v : g) ++indeg[v];
    }
    std::priority_queue<int, std::vector<int>, std::greater<int>> pq;
    for (int i = 0; i < n; ++i) {
        if (indeg[i] == 0) pq.push(i);
    }
    std::vector<int> order;
    order.reserve(n);
    while (!pq.empty()) {
        int u = pq.top();
        pq.pop();
        order.push_back(u);
        for (int v : adj[u]) {
            if (--indeg[v] == 0) pq.push(v);
        }
    }
    if ((int) order.size() != n) return std::nullopt;
    return order;
}
""",
    ),
    CppProblem(
        pid="cpp06_strict_utf8",
        title="RFC 3629 strict UTF-8 decoder rejecting overlongs & surrogates",
        prompt=(
            "Write a self-contained C++20 function (include standard headers, NO `main()` function):\n"
            "  `std::optional<std::vector<char32_t>> decode_utf8_strict(std::string_view s);`\n"
            "implementing strict RFC 3629 UTF-8 decoding: reject truncated sequences, stray continuation bytes, "
            "overlong encodings (e.g. `C0 80`, `E0 80 80`, `F0 80 80 80`), UTF-16 surrogates (`U+D800 .. U+DFFF`), "
            "and code points above `U+10FFFF` by returning `std::nullopt`. Provide a single ```cpp block."
        ),
        test_harness=r"""
#include <cassert>
#include <optional>
#include <string_view>
#include <vector>

int main() {
    auto ok = decode_utf8_strict("A\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x9A\x80");
    assert(ok.has_value());
    assert((ok.value() == std::vector<char32_t>{U'A', U'\u00E9', U'\u4E2D', U'\U0001F680'}));

    // Embedded NUL is valid U+0000
    assert((decode_utf8_strict(std::string_view("\x00", 1)).value() == std::vector<char32_t>{0}));
    // Overlongs MUST fail
    assert(!decode_utf8_strict("\xC0\x80").has_value());
    assert(!decode_utf8_strict("\xC1\xBF").has_value());
    assert(!decode_utf8_strict("\xE0\x9F\xBF").has_value());
    assert(!decode_utf8_strict("\xF0\x8F\xBF\xBF").has_value());
    // Surrogates U+D800 (ED A0 80) and U+DFFF (ED BF BF) MUST fail
    assert(!decode_utf8_strict("\xED\xA0\x80").has_value());
    assert(!decode_utf8_strict("\xED\xBF\xBF").has_value());
    // Boundary valid U+D7FF (ED 9F BF) and U+E000 (EE 80 80) and U+10FFFF (F4 8F BF BF)
    assert(decode_utf8_strict("\xED\x9F\xBF").value()[0] == 0xD7FFu);
    assert(decode_utf8_strict("\xEE\x80\x80").value()[0] == 0xE000u);
    assert(decode_utf8_strict("\xF4\x8F\xBF\xBF").value()[0] == 0x10FFFFu);
    // U+110000 (F4 90 80 80) and truncated sequences MUST fail
    assert(!decode_utf8_strict("\xF4\x90\x80\x80").has_value());
    assert(!decode_utf8_strict("\xE4\xB8").has_value());
    assert(!decode_utf8_strict("\x80").has_value());
    return 0;
}
""",
        reference_solution=r"""
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

std::optional<std::vector<char32_t>> decode_utf8_strict(std::string_view s) {
    std::vector<char32_t> out;
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char32_t>(b0));
            ++i;
            continue;
        }
        int len = 0;
        uint32_t cp = 0, min_cp = 0;
        if ((b0 & 0xE0u) == 0xC0u) {
            len = 2; cp = b0 & 0x1Fu; min_cp = 0x80u;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            len = 3; cp = b0 & 0x0Fu; min_cp = 0x800u;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            len = 4; cp = b0 & 0x07u; min_cp = 0x10000u;
        } else {
            return std::nullopt;
        }
        if (i + static_cast<std::size_t>(len) > n) return std::nullopt;
        for (int k = 1; k < len; ++k) {
            const uint8_t bk = static_cast<uint8_t>(s[i + k]);
            if ((bk & 0xC0u) != 0x80u) return std::nullopt;
            cp = (cp << 6) | (bk & 0x3Fu);
        }
        if (cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
            return std::nullopt;
        }
        out.push_back(static_cast<char32_t>(cp));
        i += static_cast<std::size_t>(len);
    }
    return out;
}
""",
    ),
    CppProblem(
        pid="cpp07_dijkstra_path",
        title="64-bit Dijkstra shortest path with exact route reconstruction",
        prompt=(
            "Write a self-contained C++20 function (include standard headers, NO `main()` function):\n"
            "  `std::pair<int64_t, std::vector<int>> shortest_path(int n, const std::vector<std::tuple<int, int, int64_t>>& edges, int src, int dst);`\n"
            "for a directed non-negative weighted graph on vertices `0 .. n-1`. Return `{min_dist, path_from_src_to_dst}` "
            "when reachable (if `src == dst`, `{0, {src}}`), or `{-1, {}}` when unreachable or indices invalid. "
            "Provide a single ```cpp block."
        ),
        test_harness=r"""
#include <cassert>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

int main() {
    std::vector<std::tuple<int, int, int64_t>> edges = {
        {0, 1, 10}, {0, 2, 3}, {2, 1, 4}, {1, 3, 2}, {2, 3, 8}, {3, 4, 7}
    };
    auto [d1, p1] = shortest_path(5, edges, 0, 4);
    assert(d1 == 16);
    assert((p1 == std::vector<int>{0, 2, 1, 3, 4}));

    auto [d2, p2] = shortest_path(5, edges, 3, 3);
    assert(d2 == 0 && (p2 == std::vector<int>{3}));

    auto [d3, p3] = shortest_path(5, edges, 4, 0);
    assert(d3 == -1 && p3.empty());
    return 0;
}
""",
        reference_solution=r"""
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>

std::pair<int64_t, std::vector<int>> shortest_path(
    int n, const std::vector<std::tuple<int, int, int64_t>>& edges, int src, int dst) {
    if (n <= 0 || src < 0 || src >= n || dst < 0 || dst >= n) return {-1, {}};
    if (src == dst) return {0, {src}};
    std::vector<std::vector<std::pair<int, int64_t>>> adj(n);
    for (const auto& [u, v, w] : edges) {
        if (u >= 0 && u < n && v >= 0 && v < n && w >= 0) adj[u].emplace_back(v, w);
    }
    constexpr int64_t INF = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> dist(n, INF);
    std::vector<int> parent(n, -1);
    using State = std::pair<int64_t, int>;
    std::priority_queue<State, std::vector<State>, std::greater<State>> pq;
    dist[src] = 0;
    pq.emplace(0, src);
    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();
        if (d != dist[u]) continue;
        if (u == dst) break;
        for (auto [v, w] : adj[u]) {
            if (d + w < dist[v]) {
                dist[v] = d + w;
                parent[v] = u;
                pq.emplace(dist[v], v);
            }
        }
    }
    if (dist[dst] >= INF) return {-1, {}};
    std::vector<int> path;
    for (int cur = dst; cur != -1; cur = parent[cur]) path.push_back(cur);
    std::reverse(path.begin(), path.end());
    return {dist[dst], std::move(path)};
}
""",
    ),
    CppProblem(
        pid="cpp08_arith_parser",
        title="Recursive-descent 64-bit arithmetic evaluator with unary +/- & error safety",
        prompt=(
            "Write a self-contained C++20 function (include standard headers, NO `main()` function):\n"
            "  `std::optional<int64_t> eval_arith(std::string_view expr);`\n"
            "evaluating 64-bit integer arithmetic expressions with whitespace, nested parentheses `( ... )`, unary `+` "
            "and `-` (including chained unary like `--5` or `3 * -2`), and left-associative binary `+`, `-`, `*`, `/` "
            "(C++ integer division truncating toward zero). Return `std::nullopt` on empty input, malformed syntax, "
            "unmatched parentheses, trailing garbage, or division by zero (including `INT64_MIN / -1`). Provide a "
            "single ```cpp block."
        ),
        test_harness=r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <string_view>

int main() {
    assert(eval_arith(" 2 + 3 * 4 ").value() == 14);
    assert(eval_arith("(2 + 3) * -4").value() == -20);
    assert(eval_arith("--7 + -(-3)").value() == 10);
    assert(eval_arith("100 / -3").value() == -33);
    assert(eval_arith("20 - 5 - 3").value() == 12);
    assert(eval_arith("((42))").value() == 42);

    assert(!eval_arith("").has_value());
    assert(!eval_arith("   ").has_value());
    assert(!eval_arith("10 / (5 - 5)").has_value());
    assert(!eval_arith("(1 + 2").has_value());
    assert(!eval_arith("1 + 2)").has_value());
    assert(!eval_arith("1 + * 2").has_value());
    assert(!eval_arith("12 34").has_value());
    return 0;
}
""",
        reference_solution=r"""
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace arith_detail {
struct Parser {
    std::string_view s;
    std::size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    }

    std::optional<int64_t> parse_expr() {
        auto lhs = parse_term();
        if (!lhs) return std::nullopt;
        while (true) {
            skip_ws();
            if (pos >= s.size() || (s[pos] != '+' && s[pos] != '-')) break;
            char op = s[pos++];
            auto rhs = parse_term();
            if (!rhs) return std::nullopt;
            if (op == '+') *lhs = static_cast<int64_t>(static_cast<uint64_t>(*lhs) + static_cast<uint64_t>(*rhs));
            else *lhs = static_cast<int64_t>(static_cast<uint64_t>(*lhs) - static_cast<uint64_t>(*rhs));
        }
        return lhs;
    }

    std::optional<int64_t> parse_term() {
        auto lhs = parse_unary();
        if (!lhs) return std::nullopt;
        while (true) {
            skip_ws();
            if (pos >= s.size() || (s[pos] != '*' && s[pos] != '/')) break;
            char op = s[pos++];
            auto rhs = parse_unary();
            if (!rhs) return std::nullopt;
            if (op == '*') {
                *lhs = static_cast<int64_t>(static_cast<uint64_t>(*lhs) * static_cast<uint64_t>(*rhs));
            } else {
                if (*rhs == 0) return std::nullopt;
                if (*lhs == std::numeric_limits<int64_t>::min() && *rhs == -1) return std::nullopt;
                *lhs /= *rhs;
            }
        }
        return lhs;
    }

    std::optional<int64_t> parse_unary() {
        skip_ws();
        if (pos >= s.size()) return std::nullopt;
        if (s[pos] == '+') {
            ++pos;
            return parse_unary();
        }
        if (s[pos] == '-') {
            ++pos;
            auto v = parse_unary();
            if (!v) return std::nullopt;
            if (*v == std::numeric_limits<int64_t>::min()) return std::nullopt;
            return -(*v);
        }
        return parse_primary();
    }

    std::optional<int64_t> parse_primary() {
        skip_ws();
        if (pos >= s.size()) return std::nullopt;
        if (s[pos] == '(') {
            ++pos;
            auto v = parse_expr();
            if (!v) return std::nullopt;
            skip_ws();
            if (pos >= s.size() || s[pos] != ')') return std::nullopt;
            ++pos;
            return v;
        }
        if (!std::isdigit(static_cast<unsigned char>(s[pos]))) return std::nullopt;
        std::size_t start = pos;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
        int64_t val = 0;
        auto [ptr, ec] = std::from_chars(s.data() + start, s.data() + pos, val);
        if (ec != std::errc{} || ptr != s.data() + pos) return std::nullopt;
        return val;
    }
};
}  // namespace arith_detail

std::optional<int64_t> eval_arith(std::string_view expr) {
    arith_detail::Parser p{expr, 0};
    auto v = p.parse_expr();
    if (!v) return std::nullopt;
    p.skip_ws();
    if (p.pos != expr.size()) return std::nullopt;
    return v;
}
""",
    ),
]


_EXEC_TMP_BASE: Optional[Path] = None


def _pick_exec_tmp_base() -> Optional[Path]:
    global _EXEC_TMP_BASE
    if _EXEC_TMP_BASE is not None:
        return _EXEC_TMP_BASE
    candidates = [
        Path(tempfile.gettempdir()),
        Path.home() / ".cache" / "basalt_rd_eval",
        ROOT_DIR / ".cache_rd_eval",
    ]
    for base in candidates:
        try:
            base.mkdir(parents=True, exist_ok=True)
            probe = base / f".exec_probe_{os.getpid()}"
            probe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            probe.chmod(0o755)
            rc = subprocess.run([str(probe)], capture_output=True, timeout=3).returncode
            probe.unlink(missing_ok=True)
            if rc == 0:
                _EXEC_TMP_BASE = base
                return base
        except Exception:
            try:
                probe.unlink(missing_ok=True)  # type: ignore[possibly-undefined]
            except Exception:
                pass
    return None


def compile_and_test_cpp(gxx: str, candidate_code: str, harness: str, timeout_s: float = 15.0) -> Tuple[bool, bool, str]:
    """Returns (compiled_ok, passed_tests, diagnostic)."""
    cleaned = strip_main_fn(extract_cpp_code(candidate_code))
    full_src = cleaned + "\n\n// ---- Unit Test Harness ----\n" + harness + "\n"
    exec_base = _pick_exec_tmp_base()
    with tempfile.TemporaryDirectory(prefix="basalt_rd_cpp_", dir=str(exec_base) if exec_base else None) as td:
        src_p = Path(td) / "solution.cpp"
        bin_p = Path(td) / "solution_test"
        src_p.write_text(full_src, encoding="utf-8")
        try:
            comp = subprocess.run(
                [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", str(src_p), "-o", str(bin_p)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, False, "compile timeout"
        if comp.returncode != 0:
            raw_err = (comp.stderr or comp.stdout).strip()
            err_lines = [ln for ln in raw_err.splitlines() if "error:" in ln or "fatal error:" in ln]
            concise = err_lines[0] if err_lines else raw_err
            return False, False, concise[:400]
        try:
            bin_p.chmod(0o755)
            run = subprocess.run(
                [str(bin_p)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return True, False, "runtime timeout (infinite loop or deadlock)"
        except OSError as exc:
            return True, False, f"exec OSError: {exc}"
        if run.returncode != 0:
            return True, False, f"exit={run.returncode}: {(run.stderr or run.stdout).strip()[:300]}"
        return True, True, "OK"


def build_multihop_ledger_case(case_idx: int, approx_tokens: int = 32768) -> Tuple[str, Dict[str, int]]:
    """
    Generates a deterministic ~32K/64K-token C++/telemetry log containing 10 dispersed
    state-mutation directives across registers R0, R1, R2, R3 with conditional rules.
    """
    rng = random.Random(10007 + case_idx * 977)
    regs = {"R0": 120 + case_idx * 17, "R1": 85 + case_idx * 13, "R2": 210 - case_idx * 11, "R3": 50 + case_idx * 7}
    init_regs = dict(regs)
    events: List[Tuple[int, str]] = []

    reg_names = ["R0", "R1", "R2", "R3"]
    for step in range(1, 11):
        op_type = step % 4
        a = reg_names[(step + case_idx) % 4]
        b = reg_names[(step + case_idx + 1) % 4]
        delta = rng.randint(11, 69)
        if op_type == 1:
            regs[a] += delta
            stmt = f"[LEDGER-STEP-{step:02d}] ADD {delta} TO {a}."
        elif op_type == 2:
            regs[a] -= delta
            regs[b] += (delta // 2)
            stmt = f"[LEDGER-STEP-{step:02d}] SUBTRACT {delta} FROM {a}, AND ADD {delta // 2} TO {b}."
        elif op_type == 3:
            if regs[a] % 2 != 0:
                regs[a] += 19
                regs[b] -= 7
            else:
                regs[a] -= 8
                regs[b] += 13
            stmt = (
                f"[LEDGER-STEP-{step:02d}] IF {a} IS CURRENTLY ODD, ADD 19 TO {a} AND SUBTRACT 7 FROM {b}; "
                f"OTHERWISE (IF {a} IS EVEN), SUBTRACT 8 FROM {a} AND ADD 13 TO {b}."
            )
        else:
            xfer = abs(regs[b]) % 23 + 5
            regs[a] += xfer
            regs[b] -= xfer
            stmt = (
                f"[LEDGER-STEP-{step:02d}] COMPUTE k = (ABS({b}) MOD 23) + 5, THEN ADD k TO {a} AND SUBTRACT k FROM {b}."
            )
        events.append((step, stmt))

    # Each filler module is ~95 tokens; scale block count to match approx_tokens
    n_blocks = max(60, approx_tokens // 95)
    inject_positions = {int((i + 1) * n_blocks / (len(events) + 1)): events[i] for i in range(len(events))}

    chunks: List[str] = [
        "You are auditing an engine state trace embedded inside C++20 telemetry modules.\n"
        f"INITIAL REGISTER STATE (before STEP-01): R0 = {init_regs['R0']}, R1 = {init_regs['R1']}, "
        f"R2 = {init_regs['R2']}, R3 = {init_regs['R3']}.\n"
        "Find all 10 `[LEDGER-STEP-01]` .. `[LEDGER-STEP-10]` directives in chronological order, apply every rule "
        "carefully step-by-step, and end your final response with a single JSON object on its own line in the exact "
        'format: `{"R0": <int>, "R1": <int>, "R2": <int>, "R3": <int>}`.\n\n'
    ]
    for blk in range(n_blocks):
        chunks.append(
            f"// Telemetry shard {blk:04d} (checksum=0x{(blk * 0x9E3779B9) & 0xFFFFFFFF:08x})\n"
            f"struct WindowMetric_{blk:04d} {{ int slot = {blk % 8}; double verify_ms = {8.15 + (blk % 17) * 0.11:.2f}; "
            f"int accepted = {(blk * 3) % 7}; uint64_t kv_cells = {4096 + blk * 16}ull; }};\n"
        )
        if blk in inject_positions:
            _, directive = inject_positions[blk]
            chunks.append(f"\n/* >>> {directive} <<< */\n\n")

    chunks.append(
        "\nNow compute the final values of R0, R1, R2, and R3 after `[LEDGER-STEP-10]` and output the final JSON "
        '`{"R0": ..., "R1": ..., "R2": ..., "R3": ...}`.'
    )
    return "".join(chunks), regs


def check_ledger_answer(content: str, expected: Dict[str, int]) -> Tuple[bool, str]:
    matches = re.findall(r"\{[^{}]*\"R0\"[^{}]*\}", content, flags=re.DOTALL)
    if not matches:
        return False, "missing JSON object with R0..R3"
    try:
        parsed = json.loads(matches[-1])
    except json.JSONDecodeError as exc:
        return False, f"invalid JSON: {exc}"
    got = {k: parsed.get(k) for k in ("R0", "R1", "R2", "R3")}
    ok = all(isinstance(got[k], int) and not isinstance(got[k], bool) and got[k] == expected[k] for k in expected)
    return ok, f"got={got}, expected={expected}"


TOOL_CASES: List[Dict[str, Any]] = [
    {
        "tid": "tool01_moe_ablation_runner",
        "prompt": (
            "We observed `dl = 2.38` (`198.6 tok/s`) on `GSQ-RCO-IQ3_XXS` at `13.8K` context and want to run a "
            "seeded ABBA ablation comparing `BASALT_HC8_FFN_Q8=1` vs `0` on port `18094` with `seed=42` and "
            "`max_tokens=1536`. Think briefly first, then invoke the `schedule_abba_benchmark` tool with the exact "
            "parameters."
        ),
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "schedule_abba_benchmark",
                    "description": "Schedule a deterministic ABBA speculative decoding ablation benchmark.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "model_pack": {"type": "string"},
                            "env_flag": {"type": "string"},
                            "port": {"type": "integer"},
                            "seed": {"type": "integer"},
                            "max_tokens": {"type": "integer"},
                        },
                        "required": ["model_pack", "env_flag", "port", "seed", "max_tokens"],
                    },
                },
            }
        ],
        "expect_fn": "schedule_abba_benchmark",
        "expect_kv": {"env_flag": "BASALT_HC8_FFN_Q8", "port": 18094, "seed": 42, "max_tokens": 1536},
    },
    {
        "tid": "tool02_kv_budget_planner",
        "prompt": (
            "Calculate how many full 32,768-token blocks fit inside a 262,144-token `int8` KV pool when 2 concurrent "
            "slots share the pool equally (per-slot cap), then call `configure_kv_arena` with `total_context=262144`, "
            "`parallel_slots=2`, `blocks_per_slot` equal to that exact integer, and `kv_format=\"int8\"`."
        ),
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "configure_kv_arena",
                    "description": "Configure elastic KV pool geometry for concurrent decode slots.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "total_context": {"type": "integer"},
                            "parallel_slots": {"type": "integer"},
                            "blocks_per_slot": {"type": "integer"},
                            "kv_format": {"type": "string"},
                        },
                        "required": ["total_context", "parallel_slots", "blocks_per_slot", "kv_format"],
                    },
                },
            }
        ],
        "expect_fn": "configure_kv_arena",
        "expect_kv": {"total_context": 262144, "parallel_slots": 2, "blocks_per_slot": 4, "kv_format": "int8"},
    },
]


def validate_tool_call_response(tool_calls: List[Dict[str, Any]], case: Dict[str, Any]) -> Tuple[bool, str]:
    if not tool_calls:
        return False, "no tool_calls emitted"
    tc = tool_calls[0]
    fn = (tc.get("function") or {}).get("name", "")
    raw_args = (tc.get("function") or {}).get("arguments", "")
    if fn != case["expect_fn"]:
        return False, f"wrong function name {fn!r} != {case['expect_fn']!r}"
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except json.JSONDecodeError as exc:
        return False, f"invalid tool JSON arguments: {exc}"
    if not isinstance(args, dict):
        return False, "tool arguments not a JSON object"
    for k, v in case["expect_kv"].items():
        got = args.get(k)
        if isinstance(v, str):
            if not isinstance(got, str) or v.lower() not in got.lower():
                return False, f"arg {k!r}: got {got!r}, expected substring {v!r}"
        else:
            if got != v:
                return False, f"arg {k!r}: got {got!r} != {v!r}"
    return True, f"valid ({fn}: {args})"


def find_engine_log(srv_log: Path) -> Optional[Path]:
    if not srv_log.exists():
        return None
    try:
        txt = srv_log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.search(r"\[server\] engine log:\s*(\S+)", txt)
    if m:
        p = Path(m.group(1))
        if p.exists():
            return p
    return None


def parse_server_metrics(
    srv_log: Path,
    offset: int,
    eng_log: Optional[Path] = None,
    eng_offset: int = 0,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    time.sleep(0.15)
    srv_data = ""
    if srv_log.exists():
        try:
            srv_data = srv_log.read_bytes()[offset:].decode("utf-8", errors="replace")
        except OSError:
            pass
    eng_data = ""
    if eng_log and eng_log.exists():
        try:
            eng_data = eng_log.read_bytes()[eng_offset:].decode("utf-8", errors="replace")
        except OSError:
            pass
    combined = eng_data + "\n" + srv_data

    # Exact engine line: `prompt ... tokens = ... , 1024 generated in 4120 ms (248.5 tok/s), drafts accepted 610 of 1023`
    m_eng = re.findall(
        r"(\d+)\s+generated\s+in\s+(\d+)\s+ms\s+\(([\d.]+)\s+tok/s\),\s*drafts\s+accepted\s+(\d+)\s+of\s+(\d+)",
        combined,
    )
    if m_eng:
        gen_sum = sum(int(x[0]) for x in m_eng)
        ms_sum = sum(int(x[1]) for x in m_eng)
        acc_sum = sum(int(x[3]) for x in m_eng)
        wins = max(gen_sum - acc_sum, 1)
        out["server_decode_tps"] = (1000.0 * gen_sum / ms_sum) if ms_sum > 0 else float(m_eng[-1][2])
        out["server_dl"] = gen_sum / wins
        out["draft_accepted"] = float(acc_sum)

    # Server request-lines summary: `[server] s0 done  pp=... tg=1024 248.5t/s acc=60% dl=2.5 ...`
    m_done = re.findall(
        r"\[server\]\s+s\d+\s+done\s+pp=\d+/\d+c(?:\s+[\d.]+s(?:\s+[\d.]+t/s)?)?\s+"
        r"tg=(\d+)(?:\s+([\d.]+)t/s)?(?:\s+acc=(\d+)%)?(?:\s+dl=([\d.]+))?",
        srv_data,
    )
    if m_done:
        last = m_done[-1]
        if "server_decode_tps" not in out and last[1]:
            out["server_decode_tps"] = float(last[1])
        if "server_dl" not in out and last[3]:
            out["server_dl"] = float(last[3])

    # Engine relaxed-drafting line: `relaxed drafting 0.35: 84 of the 610 accepted drafts were kept by it`
    m_rk = re.findall(r"relaxed drafting\s+[\d.]+:\s+(\d+)\s+of\s+the\s+(\d+)\s+accepted drafts were kept by it", combined)
    if m_rk:
        out["relaxed_kept"] = float(sum(int(x[0]) for x in m_rk))
        out["relaxed_accepted"] = float(sum(int(x[1]) for x in m_rk))
    return out


def chat_completion(
    port: int,
    model_id: str,
    prompt: str,
    temp: float,
    seed: int,
    max_tokens: int,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "top_p": 0.95,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if tools:
        body["tools"] = tools

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first: Optional[float] = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    tc_map: Dict[int, Dict[str, Any]] = {}
    usage: Dict[str, Any] = {}
    finish_reason: str = ""

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            if choices[0].get("finish_reason"):
                finish_reason = str(choices[0]["finish_reason"])
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            cc = delta.get("content") or ""
            tcs = delta.get("tool_calls") or []
            if (rc or cc or tcs) and t_first is None:
                t_first = time.perf_counter()
            if rc:
                reasoning_parts.append(rc)
            if cc:
                content_parts.append(cc)
            for tc in tcs:
                idx = int(tc.get("index", 0))
                cur = tc_map.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    cur["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    cur["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    cur["function"]["arguments"] += fn["arguments"]

    t1 = time.perf_counter()
    comp_tokens = int(usage.get("completion_tokens") or 0)
    dec_dur = max(1e-6, t1 - (t_first if t_first is not None else t0))
    client_tps = (max(0, comp_tokens - 1) / dec_dur) if comp_tokens > 1 else 0.0
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tc_map[k] for k in sorted(tc_map)],
        "completion_tokens": comp_tokens,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "finish_reason": finish_reason,
        "ttft_s": (t_first - t0) if t_first is not None else (t1 - t0),
        "client_decode_tps": client_tps,
    }


def wait_server_ready(port: int, proc: subprocess.Popen[Any], log_path: Path, timeout_s: float = 180.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:] if log_path.exists() else ""
            raise RuntimeError(f"Server exited prematurely (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as mr:
                        return json.loads(mr.read().decode("utf-8"))["data"][0]["id"]
        except Exception:
            time.sleep(1.0)
    raise TimeoutError(f"Server on port {port} did not become healthy within {timeout_s}s")


def stop_server(proc: Optional[subprocess.Popen[Any]]) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_self_test(gxx: str) -> int:
    print(f"[self-test] Compiler: {gxx}")
    for prob in CPP_PROBLEMS:
        comp_ok, test_ok, diag = compile_and_test_cpp(gxx, f"```cpp\n{prob.reference_solution}\n```", prob.test_harness)
        if not (comp_ok and test_ok):
            print(f"[self-test] FAIL on reference {prob.pid}: compiled={comp_ok} passed={test_ok} diag={diag}", file=sys.stderr)
            return 1
        print(f"[self-test] PASS {prob.pid} ({prob.title})")

    # Verify negative detection (deliberately broken CRC32 and compile error)
    c_bad, t_bad, _ = compile_and_test_cpp(
        gxx,
        "#include <cstdint>\n#include <string_view>\nconstexpr uint32_t crc32_ieee(std::string_view) noexcept { return 1u; }",
        CPP_PROBLEMS[0].test_harness,
    )
    assert not t_bad, "Broken CRC32 must fail static_assert/test harness"

    # Verify Pass@k estimator
    assert abs(pass_at_k(5, 0, 1) - 0.0) < 1e-9
    assert abs(pass_at_k(5, 5, 5) - 1.0) < 1e-9
    assert abs(pass_at_k(5, 2, 1) - 0.4) < 1e-9
    assert abs(pass_at_k(5, 1, 5) - 1.0) < 1e-9

    # Verify deterministic multi-hop ledger generator & checker
    for idx in range(4):
        prompt, ans = build_multihop_ledger_case(idx, approx_tokens=8192)
        assert "[LEDGER-STEP-01]" in prompt and "[LEDGER-STEP-10]" in prompt
        ok, _ = check_ledger_answer(f"Final answer:\n{json.dumps(ans)}", ans)
        assert ok
        bad_ans = dict(ans)
        bad_ans["R2"] += 1
        ok_bad, _ = check_ledger_answer(json.dumps(bad_ans), ans)
        assert not ok_bad
    print("[self-test] PASS 4x multi-hop state-ledger generators & exact-match verifiers")

    # Verify tool_call validator
    for tcase in TOOL_CASES:
        mock_tc = [{"function": {"name": tcase["expect_fn"], "arguments": json.dumps(tcase["expect_kv"] | {"model_pack": "gsq"})}}]
        ok_t, _ = validate_tool_call_response(mock_tc, tcase)
        assert ok_t
        bad_tc = [{"function": {"name": tcase["expect_fn"], "arguments": "{broken json"}}]
        ok_bt, _ = validate_tool_call_response(bad_tc, tcase)
        assert not ok_bt
    print("[self-test] PASS <tool_call> schema & guardrail verifiers")
    print("[self-test] ALL CHECKS PASSED.")
    return 0


def render_markdown_report(results: Dict[str, Any], out_md: Path) -> None:
    lines: List[str] = [
        "# Basalt-Ada `relaxed-drafting` Accuracy vs. Throughput Evaluation (`iter/v12`)",
        "",
        f"- **Generated At**: `{results['timestamp']}`",
        f"- **Preset / Build**: `mode={results['mode']}` · `build={results['build']}` · `temperature={results['temperature']}`",
        f"- **Seeds**: `{results['seeds']}` · **C++20 Compiler**: `{results['compiler']}` · **Max Tokens**: `{results.get('max_tokens', 4096)}` · **Ledger Context**: `~{results['ledger_tokens']} tokens`",
        "",
        "## 1. Pareto Summary Across `relaxed-drafting` Thresholds",
        "",
        "> Polarity reminder: `cv->draft_prob(a) >= P` accepts a draft token only when the target model assigns it probability `>= P` (outside `<tool_call>` and non-special tokens `< 248044`). **`P = 0.0` is 100% strictly lossless**; larger `P` (`0.40`) is stricter, smaller `P` (`0.20`) is looser.",
        "",
        "| `rd` (`P`) | C++20 Compile % | C++20 `Pass@1` | C++20 `Pass@k` | Multi-Hop Ledger EM | `<tool_call>` Valid % | Mean Decode `tok/s` | Mean `server_dl` | `relaxed_kept` % | Speedup vs `rd=0.0` |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    base_tps = 0.0
    for row in results["thresholds"]:
        if row["rd"] == 0.0:
            base_tps = row["mean_tps"]
            break
    k_val = len(results["seeds"])
    for row in results["thresholds"]:
        sp = f"{row['mean_tps'] / base_tps:.3f}x" if base_tps > 0 else "—"
        dl_s = f"{row['mean_dl']:.2f}" if row["mean_dl"] > 0 else "—"
        rk_pct = row.get("relaxed_kept_pct", 0.0)
        rk_s = f"{rk_pct*100:.1f}%" if row["rd"] > 0.0 else "0.0%"
        lines.append(
            f"| **`{row['rd']:.2f}`** | {row['cpp_compile_rate']*100:.1f}% | **{row['cpp_pass_at_1']*100:.1f}%** | "
            f"**{row['cpp_pass_at_k']*100:.1f}%** (`k={k_val}`) | **{row['ledger_em']*100:.1f}%** | "
            f"**{row['tool_valid_rate']*100:.1f}%** | **{row['mean_tps']:.1f}** | {dl_s} | {rk_s} | {sp} |"
        )
    lines.extend([
        "",
        "## 2. Per-Problem C++20 Unit-Test Breakdown",
        "",
        "| Problem ID | Title | " + " | ".join(f"`rd={r['rd']:.2f}`" for r in results["thresholds"]) + " |",
        "| :--- | :--- | " + " | ".join(":---:" for _ in results["thresholds"]) + " |",
    ])
    for prob in CPP_PROBLEMS:
        if prob.pid not in results["problem_ids"]:
            continue
        cells = []
        for row in results["thresholds"]:
            st = row["per_cpp"].get(prob.pid, {"passed": 0, "total": 0})
            cells.append(f"`{st['passed']}/{st['total']}`")
        lines.append(f"| `{prob.pid}` | {prob.title} | " + " | ".join(cells) + " |")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate Basalt relaxed-drafting accuracy vs decode throughput.")
    ap.add_argument("--self-test", action="store_true", help="Compile & run all 8 golden C++20 reference harnesses and unit checks offline.")
    ap.add_argument("--mode", default="gsq", help="run-qwen4.sh preset mode (default: gsq)")
    ap.add_argument("--build", default="v20", help="Basalt-Ada build version directory (default: v20)")
    ap.add_argument("--port", type=int, default=18095, help="Temporary local HTTP port (default: 18095)")
    ap.add_argument("--rds", default="0.0,0.40,0.35,0.30,0.20", help="Comma-separated relaxed-drafting thresholds (0.0 = lossless)")
    ap.add_argument("--seeds", default="42,43,44,45,46", help="Comma-separated integer seeds")
    ap.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature (default: 0.6)")
    ap.add_argument("--max-tokens", type=int, default=6144, help="Max completion tokens per task (default: 6144)")
    ap.add_argument("--reasoning-budget", type=int, default=3072, help="Max thinking tokens before wrapping up to answer (default: 3072, 0=uncapped)")
    ap.add_argument("--ledger-tokens", type=int, default=32768, help="Approximate prompt length for multi-hop ledger tasks (default: 32768)")
    ap.add_argument("--quick", action="store_true", help="Fast smoke evaluation (rds=0.0,0.35,0.20, 2 seeds, 4 C++ tasks, 2 ledgers)")
    ap.add_argument("--compiler", default="", help="C++20 compiler binary (auto-detects g++-15 or g++)")
    ap.add_argument("--out-md", default="", help="Output Markdown report path (default: docs/reports/basalt_ada_relaxed_drafting_eval_<build>_<mode>_<scripts12>_<engine12>.md)")
    ap.add_argument("--out-json", default="", help="Output JSON report path (default: matching .json in docs/reports/)")
    args = ap.parse_args()

    gxx = args.compiler or shutil.which("g++-15") or shutil.which("g++")
    if not gxx:
        print("ERROR: No C++20 compiler (g++-15 or g++) found in PATH.", file=sys.stderr)
        return 2

    if args.self_test:
        return run_self_test(gxx)

    def _git_sha12(repo: Path) -> str:
        try:
            r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True)
            return r.stdout.strip()[:12] if r.returncode == 0 and r.stdout.strip() else "unknown"
        except OSError:
            return "unknown"

    def _resolve_build_dir(repo: Path, sel: str) -> Path:
        if os.path.isabs(sel):
            return Path(sel)
        if sel == "bin":
            return repo / "bin"
        if sel.startswith("build-"):
            return repo / sel
        if sel.isdigit():
            return repo / f"build-v{sel}"
        if sel.startswith("v"):
            return repo / f"build-{sel}"
        return repo / sel

    _bdir_repo = ROOT_DIR / "Basalt-Ada"
    if not (_bdir_repo / ".git").exists() and (ROOT_DIR.parent / "Basalt-Ada" / ".git").exists():
        _bdir_repo = ROOT_DIR.parent / "Basalt-Ada"
    _s_sha12 = _git_sha12(ROOT_DIR)
    _e_sha12 = _git_sha12(_bdir_repo)
    _binfo = _resolve_build_dir(_bdir_repo, args.build) / "BUILD_INFO.txt"
    if _binfo.is_file():
        _m = re.search(r"^engine_commit=([0-9a-fA-F]{12})", _binfo.read_text(encoding="utf-8", errors="replace"), flags=re.M)
        if _m:
            _e_sha12 = _m.group(1)[:12]
    _build_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", args.build).strip("_") or "build"
    if not args.out_md:
        args.out_md = str(ROOT_DIR / "docs" / "reports" / f"basalt_ada_relaxed_drafting_eval_{_build_tag}_{args.mode}_{_s_sha12}_{_e_sha12}.md")
    if not args.out_json:
        args.out_json = str(Path(args.out_md).with_suffix(".json"))

    rds = [float(x) for x in (["0.0", "0.35", "0.20"] if args.quick and args.rds == "0.0,0.40,0.35,0.30,0.20" else args.rds.split(","))]
    seeds = [int(x) for x in (["42", "43"] if args.quick and args.seeds == "42,43,44,45,46" else args.seeds.split(","))]
    cpp_suite = CPP_PROBLEMS[:4] if args.quick else CPP_PROBLEMS
    n_ledgers = 2 if args.quick else 4

    run_script = ROOT_DIR / "run-qwen4.sh"
    if not run_script.exists():
        print(f"ERROR: {run_script} not found.", file=sys.stderr)
        return 2

    work_dir = Path(tempfile.mkdtemp(prefix="basalt_rd_eval_"))
    all_rows: List[Dict[str, Any]] = []

    for rd in rds:
        srv_log = work_dir / f"srv_rd_{rd:.2f}.log"
        cmd = [
            str(run_script), "--build", args.build, args.mode,
            "--port", str(args.port), "--request-lines", "--idle-sleep", "0",
            "--conversation-cache-disk-mib", "0",
        ]
        if args.reasoning_budget > 0:
            cmd.extend(["--reasoning-budget-tokens", str(args.reasoning_budget)])
        if rd > 0.0:
            cmd.extend(["--relaxed-drafting", f"{rd:.2f}"])

        print(f"\n=== Evaluating relaxed-drafting = {rd:.2f} ({'strictly lossless' if rd == 0.0 else 'lossy threshold'}) ===")
        proc: Optional[subprocess.Popen[Any]] = None
        try:
            with srv_log.open("w", encoding="utf-8") as lf:
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
            model_id = wait_server_ready(args.port, proc, srv_log)
            eng_log = find_engine_log(srv_log)

            cpp_compiled = 0
            cpp_total = 0
            cpp_passed_total = 0
            cpp_truncated = 0
            per_cpp: Dict[str, Dict[str, int]] = {}
            pass_at_k_list: List[float] = []
            tps_samples: List[float] = []
            dl_samples: List[float] = []
            relaxed_kept_sum = 0
            relaxed_acc_sum = 0

            for prob in cpp_suite:
                c_pass = 0
                for sd in seeds:
                    if eng_log is None:
                        eng_log = find_engine_log(srv_log)
                    off = srv_log.stat().st_size if srv_log.exists() else 0
                    eng_off = eng_log.stat().st_size if (eng_log and eng_log.exists()) else 0
                    resp = chat_completion(args.port, model_id, prob.prompt, args.temperature, sd, args.max_tokens)
                    s_met = parse_server_metrics(srv_log, off, eng_log, eng_off)
                    tps = s_met.get("server_decode_tps") or resp["client_decode_tps"]
                    if tps > 0:
                        tps_samples.append(tps)
                    if s_met.get("server_dl"):
                        dl_samples.append(s_met["server_dl"])
                    relaxed_kept_sum += int(s_met.get("relaxed_kept", 0))
                    relaxed_acc_sum += int(s_met.get("relaxed_accepted") or s_met.get("draft_accepted") or 0)
                    if resp.get("finish_reason") == "length":
                        cpp_truncated += 1
                    comp_ok, test_ok, diag = compile_and_test_cpp(gxx, resp["content"], prob.test_harness)
                    cpp_total += 1
                    if comp_ok:
                        cpp_compiled += 1
                    if test_ok:
                        c_pass += 1
                        cpp_passed_total += 1
                    print(
                        f"  [C++20] {prob.pid} seed={sd}: compile={comp_ok} pass={test_ok} "
                        f"tok={resp['completion_tokens']} end={resp.get('finish_reason','?')} "
                        f"tps={tps:.1f} dl={s_met.get('server_dl', 0.0):.2f} ({diag[:80]})"
                    )
                per_cpp[prob.pid] = {"passed": c_pass, "total": len(seeds)}
                pass_at_k_list.append(pass_at_k(len(seeds), c_pass, len(seeds)))

            ledger_hits = 0
            ledger_total = 0
            for lidx in range(n_ledgers):
                lprompt, lexp = build_multihop_ledger_case(lidx, approx_tokens=args.ledger_tokens)
                for sd in seeds[: (1 if args.quick else 2)]:
                    if eng_log is None:
                        eng_log = find_engine_log(srv_log)
                    off = srv_log.stat().st_size if srv_log.exists() else 0
                    eng_off = eng_log.stat().st_size if (eng_log and eng_log.exists()) else 0
                    resp = chat_completion(args.port, model_id, lprompt, args.temperature, sd, args.max_tokens)
                    s_met = parse_server_metrics(srv_log, off, eng_log, eng_off)
                    tps = s_met.get("server_decode_tps") or resp["client_decode_tps"]
                    if tps > 0:
                        tps_samples.append(tps)
                    if s_met.get("server_dl"):
                        dl_samples.append(s_met["server_dl"])
                    relaxed_kept_sum += int(s_met.get("relaxed_kept", 0))
                    relaxed_acc_sum += int(s_met.get("relaxed_accepted") or s_met.get("draft_accepted") or 0)
                    ok_l, ldiag = check_ledger_answer(resp["content"], lexp)
                    ledger_total += 1
                    if ok_l:
                        ledger_hits += 1
                    print(f"  [Ledger-{lidx+1}] seed={sd}: EM={ok_l} tps={tps:.1f} dl={s_met.get('server_dl', 0.0):.2f} ({ldiag})")

            tool_hits = 0
            tool_total = 0
            for tcase in TOOL_CASES:
                for sd in seeds[: (1 if args.quick else 2)]:
                    if eng_log is None:
                        eng_log = find_engine_log(srv_log)
                    off = srv_log.stat().st_size if srv_log.exists() else 0
                    eng_off = eng_log.stat().st_size if (eng_log and eng_log.exists()) else 0
                    resp = chat_completion(
                        args.port, model_id, tcase["prompt"], args.temperature, sd, 1024, tools=tcase["tools"]
                    )
                    s_met = parse_server_metrics(srv_log, off, eng_log, eng_off)
                    tps = s_met.get("server_decode_tps") or resp["client_decode_tps"]
                    if tps > 0:
                        tps_samples.append(tps)
                    if s_met.get("server_dl"):
                        dl_samples.append(s_met["server_dl"])
                    relaxed_kept_sum += int(s_met.get("relaxed_kept", 0))
                    relaxed_acc_sum += int(s_met.get("relaxed_accepted") or s_met.get("draft_accepted") or 0)
                    ok_t, tdiag = validate_tool_call_response(resp["tool_calls"], tcase)
                    tool_total += 1
                    if ok_t:
                        tool_hits += 1
                    print(f"  [Tool] {tcase['tid']} seed={sd}: valid={ok_t} ({tdiag})")

            all_rows.append({
                "rd": rd,
                "cpp_compile_rate": cpp_compiled / max(1, cpp_total),
                "cpp_pass_at_1": cpp_passed_total / max(1, cpp_total),
                "cpp_pass_at_k": sum(pass_at_k_list) / max(1, len(pass_at_k_list)),
                "cpp_truncated": cpp_truncated,
                "cpp_total": cpp_total,
                "ledger_em": ledger_hits / max(1, ledger_total),
                "tool_valid_rate": tool_hits / max(1, tool_total),
                "mean_tps": sum(tps_samples) / max(1, len(tps_samples)),
                "mean_dl": sum(dl_samples) / len(dl_samples) if dl_samples else 0.0,
                "relaxed_kept": relaxed_kept_sum,
                "relaxed_accepted": relaxed_acc_sum,
                "relaxed_kept_pct": (relaxed_kept_sum / relaxed_acc_sum) if relaxed_acc_sum > 0 else 0.0,
                "per_cpp": per_cpp,
            })
            # Checkpoint report after each threshold so partial progress survives disconnects
            _partial = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "mode": args.mode,
                "build": args.build,
                "temperature": args.temperature,
                "seeds": seeds,
                "compiler": gxx,
                "max_tokens": args.max_tokens,
                "reasoning_budget": args.reasoning_budget,
                "ledger_tokens": args.ledger_tokens,
                "problem_ids": [p.pid for p in cpp_suite],
                "thresholds": all_rows,
            }
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(_partial, indent=2) + "\n", encoding="utf-8")
            render_markdown_report(_partial, Path(args.out_md))
        finally:
            stop_server(proc)
            time.sleep(2.0)

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "mode": args.mode,
        "build": args.build,
        "temperature": args.temperature,
        "seeds": seeds,
        "compiler": gxx,
        "max_tokens": args.max_tokens,
        "ledger_tokens": args.ledger_tokens,
        "problem_ids": [p.pid for p in cpp_suite],
        "thresholds": all_rows,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    render_markdown_report(summary, Path(args.out_md))
    print(f"\nSaved evaluation report to {args.out_md} and {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
