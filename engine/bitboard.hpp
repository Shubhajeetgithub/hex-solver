#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>

namespace hex {

constexpr int MAX_BOARD_N = 11;
constexpr int MAX_CELLS = 128;

enum class Player : uint8_t {
    NONE = 0,
    GREEN = 1,
    RED = 2
};

inline constexpr Player opponent(Player p) {
    return (p == Player::GREEN) ? Player::RED : (p == Player::RED ? Player::GREEN : Player::NONE);
}

struct Bitboard128 {
    uint64_t lo = 0;
    uint64_t hi = 0;

    constexpr Bitboard128() = default;
    constexpr Bitboard128(uint64_t l, uint64_t h) : lo(l), hi(h) {}

    static constexpr Bitboard128 from_bit(int idx) {
        if (idx < 64) {
            return Bitboard128(uint64_t(1) << idx, 0);
        }
        return Bitboard128(0, uint64_t(1) << (idx - 64));
    }

    inline void set(int idx) {
        if (idx < 64) lo |= (uint64_t(1) << idx);
        else hi |= (uint64_t(1) << (idx - 64));
    }

    inline void clear(int idx) {
        if (idx < 64) lo &= ~(uint64_t(1) << idx);
        else hi &= ~(uint64_t(1) << (idx - 64));
    }

    inline bool test(int idx) const {
        if (idx < 64) return (lo >> idx) & 1ULL;
        return (hi >> (idx - 64)) & 1ULL;
    }

    inline bool empty() const {
        return (lo | hi) == 0;
    }

    inline int popcount() const {
        return __builtin_popcountll(lo) + __builtin_popcountll(hi);
    }

    inline int ctz() const {
        if (lo != 0) return __builtin_ctzll(lo);
        if (hi != 0) return 64 + __builtin_ctzll(hi);
        return -1;
    }

    inline int pop_lsb() {
        if (lo != 0) {
            int idx = __builtin_ctzll(lo);
            lo &= (lo - 1);
            return idx;
        }
        if (hi != 0) {
            int idx = 64 + __builtin_ctzll(hi);
            hi &= (hi - 1);
            return idx;
        }
        return -1;
    }

    constexpr Bitboard128 operator|(const Bitboard128& o) const {
        return Bitboard128(lo | o.lo, hi | o.hi);
    }
    constexpr Bitboard128 operator&(const Bitboard128& o) const {
        return Bitboard128(lo & o.lo, hi & o.hi);
    }
    constexpr Bitboard128 operator^(const Bitboard128& o) const {
        return Bitboard128(lo ^ o.lo, hi ^ o.hi);
    }
    constexpr Bitboard128 operator~() const {
        return Bitboard128(~lo, ~hi);
    }

    inline Bitboard128& operator|=(const Bitboard128& o) {
        lo |= o.lo;
        hi |= o.hi;
        return *this;
    }
    inline Bitboard128& operator&=(const Bitboard128& o) {
        lo &= o.lo;
        hi &= o.hi;
        return *this;
    }

    constexpr bool operator==(const Bitboard128& o) const {
        return lo == o.lo && hi == o.hi;
    }
    constexpr bool operator!=(const Bitboard128& o) const {
        return lo != o.lo || hi != o.hi;
    }
};

struct BridgeLink {
    int partner = -1;
    int carrier1 = -1;
    int carrier2 = -1;
};

struct BoardGeometry {
    int n = 9;
    int num_cells = 81;
    Bitboard128 valid_mask{};
    Bitboard128 green_top{};
    Bitboard128 green_bottom{};
    Bitboard128 red_left{};
    Bitboard128 red_right{};

    std::array<Bitboard128, MAX_CELLS> neighbors{};
    std::array<uint8_t, MAX_CELLS> cell_r{};
    std::array<uint8_t, MAX_CELLS> cell_c{};
    std::array<int, MAX_CELLS> center_score{};

    // Up to 6 two-bridge virtual connection links per cell
    std::array<std::array<BridgeLink, 6>, MAX_CELLS> bridges{};
    std::array<uint8_t, MAX_CELLS> bridge_count{};

    void init(int board_n) {
        n = std::clamp(board_n, 1, MAX_BOARD_N);
        num_cells = n * n;
        valid_mask = Bitboard128{};
        green_top = Bitboard128{};
        green_bottom = Bitboard128{};
        red_left = Bitboard128{};
        red_right = Bitboard128{};
        neighbors.fill(Bitboard128{});
        cell_r.fill(0);
        cell_c.fill(0);
        center_score.fill(0);
        bridge_count.fill(0);

        static constexpr int dr[6] = {-1, -1, 0, 0, 1, 1};
        static constexpr int dc[6] = {0, 1, -1, 1, -1, 0};

        // 2-bridge offsets and their two shared carrier offsets
        struct BridgeDef {
            int br, bc;
            int c1r, c1c;
            int c2r, c2c;
        };
        static constexpr BridgeDef bdefs[6] = {
            {-2,  1, -1,  0, -1,  1},
            {-1,  2, -1,  1,  0,  1},
            { 1,  1,  0,  1,  1,  0},
            { 2, -1,  1,  0,  1, -1},
            { 1, -2,  1, -1,  0, -1},
            {-1, -1,  0, -1, -1,  0}
        };

        const double center = (n - 1) * 0.5;

        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                int idx = r * n + c;
                valid_mask.set(idx);
                cell_r[idx] = static_cast<uint8_t>(r);
                cell_c[idx] = static_cast<uint8_t>(c);

                if (r == 0) green_top.set(idx);
                if (r == n - 1) green_bottom.set(idx);
                if (c == 0) red_left.set(idx);
                if (c == n - 1) red_right.set(idx);

                double dr_c = r - center;
                double dc_c = c - center;
                // Hex-aware center proximity score (higher = closer to center)
                double dist2 = dr_c * dr_c + dc_c * dc_c + dr_c * dc_c * 0.5;
                center_score[idx] = std::max(0, 100 - static_cast<int>(std::round(dist2 * 4.0)));

                for (int d = 0; d < 6; ++d) {
                    int nr = r + dr[d];
                    int nc = c + dc[d];
                    if (nr >= 0 && nr < n && nc >= 0 && nc < n) {
                        neighbors[idx].set(nr * n + nc);
                    }
                }

                uint8_t bc_cnt = 0;
                for (const auto& bd : bdefs) {
                    int pr = r + bd.br, pc = c + bd.bc;
                    int c1r = r + bd.c1r, c1c = c + bd.c1c;
                    int c2r = r + bd.c2r, c2c = c + bd.c2c;
                    if (pr >= 0 && pr < n && pc >= 0 && pc < n &&
                        c1r >= 0 && c1r < n && c1c >= 0 && c1c < n &&
                        c2r >= 0 && c2r < n && c2c >= 0 && c2c < n) {
                        bridges[idx][bc_cnt++] = BridgeLink{
                            pr * n + pc,
                            c1r * n + c1c,
                            c2r * n + c2c
                        };
                    }
                }
                bridge_count[idx] = bc_cnt;
            }
        }
    }
};

struct HexBoard {
    BoardGeometry geo{};
    Bitboard128 green{};
    Bitboard128 red{};
    Player to_move = Player::GREEN;
    int move_count = 0;

    void init(int n) {
        geo.init(n);
        reset();
    }

    void reset() {
        green = Bitboard128{};
        red = Bitboard128{};
        to_move = Player::GREEN;
        move_count = 0;
    }

    void set_position(const uint8_t* cells, int n, Player next_player) {
        if (geo.n != n) {
            geo.init(n);
        }
        green = Bitboard128{};
        red = Bitboard128{};
        move_count = 0;
        for (int i = 0; i < geo.num_cells; ++i) {
            if (cells[i] == static_cast<uint8_t>(Player::GREEN)) {
                green.set(i);
                ++move_count;
            } else if (cells[i] == static_cast<uint8_t>(Player::RED)) {
                red.set(i);
                ++move_count;
            }
        }
        to_move = next_player;
    }

    inline Bitboard128 occupied() const {
        return green | red;
    }

    inline Bitboard128 empty_cells() const {
        return (~(green | red)) & geo.valid_mask;
    }

    inline bool is_legal(int idx) const {
        return idx >= 0 && idx < geo.num_cells && !occupied().test(idx);
    }

    inline void make_move(int idx, Player p) {
        if (p == Player::GREEN) green.set(idx);
        else red.set(idx);
        ++move_count;
        to_move = opponent(p);
    }

    inline void undo_move(int idx, Player p) {
        if (p == Player::GREEN) green.clear(idx);
        else red.clear(idx);
        --move_count;
        to_move = p;
    }

    inline const Bitboard128& stones_of(Player p) const {
        return (p == Player::GREEN) ? green : red;
    }

    // Fast bitboard wavefront flood-fill win detection
    bool check_win(Player p) const {
        const Bitboard128& stones = stones_of(p);
        const Bitboard128& start_edge = (p == Player::GREEN) ? geo.green_top : geo.red_left;
        const Bitboard128& target_edge = (p == Player::GREEN) ? geo.green_bottom : geo.red_right;

        Bitboard128 frontier = stones & start_edge;
        if (frontier.empty()) return false;
        if (!(frontier & target_edge).empty()) return true;

        Bitboard128 visited = frontier;
        while (!frontier.empty()) {
            Bitboard128 next{};
            Bitboard128 f = frontier;
            while (!f.empty()) {
                int idx = f.pop_lsb();
                next |= geo.neighbors[idx];
            }
            next &= stones;
            next &= ~visited;
            if (next.empty()) return false;
            if (!(next & target_edge).empty()) return true;
            visited |= next;
            frontier = next;
        }
        return false;
    }

    // Reconstructs shortest winning connected path for `p` using BFS.
    // Returns path length (0 if `p` has not won).
    int find_winning_path(Player p, int* out_path, int max_len) const {
        const Bitboard128& stones = stones_of(p);
        const Bitboard128& start_edge = (p == Player::GREEN) ? geo.green_top : geo.red_left;
        const Bitboard128& target_edge = (p == Player::GREEN) ? geo.green_bottom : geo.red_right;

        std::array<int, MAX_CELLS> parent{};
        parent.fill(-1);
        std::array<int, MAX_CELLS> queue{};
        int head = 0, tail = 0;
        Bitboard128 visited{};

        Bitboard128 starts = stones & start_edge;
        while (!starts.empty()) {
            int s = starts.pop_lsb();
            visited.set(s);
            queue[tail++] = s;
        }

        int end_node = -1;
        while (head < tail) {
            int curr = queue[head++];
            if (target_edge.test(curr)) {
                end_node = curr;
                break;
            }
            Bitboard128 nb = geo.neighbors[curr] & stones & ~visited;
            while (!nb.empty()) {
                int nxt = nb.pop_lsb();
                visited.set(nxt);
                parent[nxt] = curr;
                queue[tail++] = nxt;
            }
        }

        if (end_node == -1) return 0;

        std::array<int, MAX_CELLS> rev{};
        int len = 0;
        for (int cur = end_node; cur != -1; cur = parent[cur]) {
            rev[len++] = cur;
        }

        int copy_len = std::min(len, max_len);
        for (int i = 0; i < copy_len; ++i) {
            out_path[i] = rev[len - 1 - i];
        }
        return copy_len;
    }
};

} // namespace hex
