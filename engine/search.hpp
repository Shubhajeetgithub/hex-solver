#pragma once

#include "bitboard.hpp"
#include "evaluator.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <vector>

namespace hex {

constexpr int WIN_SCORE = 100000;
constexpr int INF_SCORE = 1000000;
constexpr int MAX_PLY = 64;

enum class TTFlag : uint8_t {
    NONE = 0,
    EXACT = 1,
    LOWER = 2,
    UPPER = 3
};

struct TTEntry {
    uint64_t key = 0;
    int32_t score = 0;
    int16_t depth = -1;
    uint8_t flag = 0;
    int8_t best_move = -1;
};

class SearchEngine {
public:
    static constexpr size_t TT_SIZE = 1 << 18; // 262,144 entries
    static constexpr size_t TT_MASK = TT_SIZE - 1;

    SearchEngine() : tt_(TT_SIZE) {}

    void reset_tt() {
        std::fill(tt_.begin(), tt_.end(), TTEntry{});
        for (auto& row : history_) row.fill(0);
        for (auto& row : killers_) row.fill(-1);
    }

    int find_best_move(HexBoard& board, const Evaluator& eval, int time_limit_ms, int max_depth) {
        Bitboard128 empty = board.empty_cells();
        if (empty.empty()) return -1;

        // If only 1 legal move, return immediately
        if (empty.popcount() == 1) {
            return empty.ctz();
        }

        const Player me = board.to_move;
        const Player opp = opponent(me);

        // 1. Check immediate 1-ply winning move for side to move
        {
            Bitboard128 cand = empty;
            while (!cand.empty()) {
                int m = cand.pop_lsb();
                board.make_move(m, me);
                bool won = board.check_win(me);
                board.undo_move(m, me);
                if (won) return m;
            }
        }

        // 2. Check opponent's 1-ply winning threats (forced block)
        std::array<int, MAX_CELLS> threats{};
        int threat_count = 0;
        {
            Bitboard128 cand = empty;
            while (!cand.empty()) {
                int m = cand.pop_lsb();
                board.make_move(m, opp);
                bool opp_won = board.check_win(opp);
                board.undo_move(m, opp);
                if (opp_won) {
                    threats[threat_count++] = m;
                }
            }
            board.to_move = me;
        }
        if (threat_count == 1) {
            return threats[0];
        }

        // Initialize search state
        start_time_ = std::chrono::steady_clock::now();
        time_limit_ms_ = std::max(1, time_limit_ms);
        stop_search_ = false;
        nodes_ = 0;

        for (auto& row : killers_) row.fill(-1);
        for (auto& row : history_) {
            for (int& h : row) h >>= 2; // age history
        }

        uint64_t root_hash = zobrist_.compute_hash(board);
        int depth_cap = std::clamp(max_depth, 1, 32);

        // Default fallback: first highest-center-score empty cell
        int best_move = pick_fallback_move(board, empty);
        int prev_score = 0;

        for (int depth = 1; depth <= depth_cap; ++depth) {
            int iter_best = -1;
            int alpha = -INF_SCORE;
            int beta = INF_SCORE;
            if (depth >= 3 && std::abs(prev_score) < 5000) {
                alpha = prev_score - 180;
                beta = prev_score + 180;
            }

            int score = negamax(board, eval, depth, 0, alpha, beta, root_hash, &iter_best);
            if (!stop_search_ && (score <= alpha || score >= beta)) {
                score = negamax(board, eval, depth, 0, -INF_SCORE, INF_SCORE, root_hash, &iter_best);
            }

            if (stop_search_) {
                if (iter_best != -1 && board.is_legal(iter_best)) {
                    best_move = iter_best;
                }
                break;
            }

            if (iter_best != -1 && board.is_legal(iter_best)) {
                best_move = iter_best;
                prev_score = score;
            }

            // Early exit if forced win/loss found
            if (score >= WIN_SCORE - MAX_PLY || score <= -(WIN_SCORE - MAX_PLY)) {
                break;
            }

            if (elapsed_ms() >= time_limit_ms_) {
                break;
            }
        }

        return best_move;
    }

    uint64_t last_nodes() const { return nodes_; }

private:
    ZobristTable zobrist_{};
    std::vector<TTEntry> tt_;
    std::array<std::array<int, 2>, MAX_PLY> killers_{};
    std::array<std::array<int, MAX_CELLS>, 2> history_{};

    std::chrono::steady_clock::time_point start_time_{};
    int time_limit_ms_ = 500;
    bool stop_search_ = false;
    uint64_t nodes_ = 0;

    inline int elapsed_ms() const {
        auto now = std::chrono::steady_clock::now();
        return static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count()
        );
    }

    inline void check_time() {
        if ((nodes_ & 1023ULL) == 0) {
            if (elapsed_ms() >= time_limit_ms_) {
                stop_search_ = true;
            }
        }
    }

    static int pick_fallback_move(const HexBoard& board, Bitboard128 empty) {
        int best = -1;
        int best_score = -1;
        while (!empty.empty()) {
            int idx = empty.pop_lsb();
            int s = board.geo.center_score[idx];
            if (s > best_score) {
                best_score = s;
                best = idx;
            }
        }
        return best;
    }

    // Score two-bridge threats and completions for move ordering
    int bridge_heuristic(const HexBoard& board, int idx, Player me) const {
        const Player opp = opponent(me);
        const Bitboard128& my_stones = board.stones_of(me);
        const Bitboard128& opp_stones = board.stones_of(opp);
        const Bitboard128 occ = my_stones | opp_stones;

        int score = 0;
        const int cnt = board.geo.bridge_count[idx];
        for (int i = 0; i < cnt; ++i) {
            const BridgeLink& bl = board.geo.bridges[idx][i];
            if (my_stones.test(bl.partner)) {
                // Completes/reinforces a 2-bridge for `me`
                if (!occ.test(bl.carrier1) && !occ.test(bl.carrier2)) {
                    score += 35;
                }
            }
        }

        // Urgent 2-bridge carrier defense: if `idx` is a shared neighbor of two of `me`'s
        // stones forming a 2-bridge whose other carrier was intruded by `opp`, prioritize `idx`.
        Bitboard128 nb_my = board.geo.neighbors[idx] & my_stones;
        Bitboard128 m_scan = nb_my;
        while (!m_scan.empty()) {
            int s1 = m_scan.pop_lsb();
            const int bcnt = board.geo.bridge_count[s1];
            for (int i = 0; i < bcnt; ++i) {
                const BridgeLink& bl = board.geo.bridges[s1][i];
                if (my_stones.test(bl.partner)) {
                    if (bl.carrier1 == idx && opp_stones.test(bl.carrier2)) {
                        score += 220;
                    } else if (bl.carrier2 == idx && opp_stones.test(bl.carrier1)) {
                        score += 220;
                    }
                }
            }
        }

        // Intrude on opponent's open 2-bridge
        Bitboard128 nb_opp = board.geo.neighbors[idx] & opp_stones;
        Bitboard128 o_scan = nb_opp;
        while (!o_scan.empty()) {
            int o1 = o_scan.pop_lsb();
            const int bcnt = board.geo.bridge_count[o1];
            for (int i = 0; i < bcnt; ++i) {
                const BridgeLink& bl = board.geo.bridges[o1][i];
                if (opp_stones.test(bl.partner)) {
                    if ((bl.carrier1 == idx && !occ.test(bl.carrier2)) ||
                        (bl.carrier2 == idx && !occ.test(bl.carrier1))) {
                        score += 45;
                    }
                }
            }
        }

        if (!nb_opp.empty()) {
            score += nb_opp.popcount() * 14;
        }
        if (!nb_my.empty()) {
            score += nb_my.popcount() * 12;
        }

        return score;
    }

    int generate_ordered_moves(
        const HexBoard& board,
        int ply,
        int tt_move,
        std::array<int, MAX_CELLS>& moves,
        int forced_only_count = 0
    ) const {
        Bitboard128 empty = board.empty_cells();
        const Player me = board.to_move;
        const int me_idx = (me == Player::GREEN) ? 0 : 1;

        struct ScoredMove {
            int move;
            int score;
        };
        std::array<ScoredMove, MAX_CELLS> scored{};
        int count = 0;

        if (forced_only_count > 0) {
            // Only forced moves were placed at the front of `moves`
            return forced_only_count;
        }

        while (!empty.empty()) {
            int idx = empty.pop_lsb();
            int s = 0;
            if (idx == tt_move) {
                s = 10000000;
            } else if (ply < MAX_PLY && killers_[ply][0] == idx) {
                s = 5000000;
            } else if (ply < MAX_PLY && killers_[ply][1] == idx) {
                s = 4000000;
            } else {
                s = history_[me_idx][idx]
                    + bridge_heuristic(board, idx, me) * 100
                    + board.geo.center_score[idx] * 10;
            }
            scored[count++] = ScoredMove{idx, s};
        }

        std::sort(scored.begin(), scored.begin() + count, [](const ScoredMove& a, const ScoredMove& b) {
            return a.score > b.score;
        });

        for (int i = 0; i < count; ++i) {
            moves[i] = scored[i].move;
        }
        return count;
    }

    int negamax(
        HexBoard& board,
        const Evaluator& eval,
        int depth,
        int ply,
        int alpha,
        int beta,
        uint64_t hash,
        int* out_best_move = nullptr
    ) {
        ++nodes_;
        check_time();
        if (stop_search_) return 0;

        const Player me = board.to_move;
        const Player opp = opponent(me);

        // Previous player might have just won
        if (board.check_win(opp)) {
            return -(WIN_SCORE - ply);
        }

        if (depth <= 0 || ply >= MAX_PLY) {
            return eval.evaluate_at_ply(board, ply);
        }

        // Probe Transposition Table
        TTEntry& tte = tt_[hash & TT_MASK];
        int tt_move = -1;
        if (tte.key == hash && tte.flag != static_cast<uint8_t>(TTFlag::NONE)) {
            tt_move = tte.best_move;
            if (tte.depth >= depth && ply > 0) {
                if (tte.flag == static_cast<uint8_t>(TTFlag::EXACT)) {
                    return tte.score;
                }
                if (tte.flag == static_cast<uint8_t>(TTFlag::LOWER) && tte.score >= beta) {
                    return tte.score;
                }
                if (tte.flag == static_cast<uint8_t>(TTFlag::UPPER) && tte.score <= alpha) {
                    return tte.score;
                }
            }
        }

        Bitboard128 empty = board.empty_cells();
        if (empty.empty()) {
            return eval.evaluate_at_ply(board, ply);
        }

        // 1-ply immediate win & forced-block check at internal nodes
        std::array<int, MAX_CELLS> moves{};
        int forced_count = 0;
        if (depth >= 2) {
            Bitboard128 cand = empty;
            while (!cand.empty()) {
                int m = cand.pop_lsb();
                board.make_move(m, me);
                bool won = board.check_win(me);
                board.undo_move(m, me);
                if (won) {
                    if (out_best_move) *out_best_move = m;
                    return WIN_SCORE - (ply + 1);
                }
            }

            // Check if opponent has a 1-ply win threat
            cand = empty;
            int threat_move = -1;
            int threat_cnt = 0;
            while (!cand.empty()) {
                int m = cand.pop_lsb();
                board.make_move(m, opp);
                bool opp_won = board.check_win(opp);
                board.undo_move(m, opp);
                if (opp_won) {
                    threat_move = m;
                    ++threat_cnt;
                    if (threat_cnt >= 2) break;
                }
            }
            board.to_move = me;
            if (threat_cnt == 1) {
                moves[0] = threat_move;
                forced_count = 1;
            }
        }

        int move_count = generate_ordered_moves(board, ply, tt_move, moves, forced_count);
        int orig_alpha = alpha;
        int best_move = moves[0];
        int best_score = -INF_SCORE;
        const int me_idx = (me == Player::GREEN) ? 0 : 1;

        for (int i = 0; i < move_count; ++i) {
            int m = moves[i];
            uint64_t next_hash = hash ^ zobrist_.piece_key(me, m) ^ zobrist_.side_key();
            board.make_move(m, me);

            int score = 0;
            if (i == 0) {
                score = -negamax(board, eval, depth - 1, ply + 1, -beta, -alpha, next_hash);
            } else {
                // Late Move Reductions (LMR) + Principal Variation Search (PVS)
                int reduction = (depth >= 3 && i >= 6 && forced_count == 0) ? 1 : 0;
                score = -negamax(board, eval, depth - 1 - reduction, ply + 1, -(alpha + 1), -alpha, next_hash);
                if (!stop_search_ && reduction > 0 && score > alpha) {
                    score = -negamax(board, eval, depth - 1, ply + 1, -(alpha + 1), -alpha, next_hash);
                }
                if (!stop_search_ && score > alpha && score < beta) {
                    score = -negamax(board, eval, depth - 1, ply + 1, -beta, -alpha, next_hash);
                }
            }

            board.undo_move(m, me);

            if (stop_search_) {
                if (out_best_move && i > 0) *out_best_move = best_move;
                return 0;
            }

            if (score > best_score) {
                best_score = score;
                best_move = m;
                if (score > alpha) {
                    alpha = score;
                    if (alpha >= beta) {
                        if (ply < MAX_PLY && killers_[ply][0] != m) {
                            killers_[ply][1] = killers_[ply][0];
                            killers_[ply][0] = m;
                        }
                        history_[me_idx][m] += depth * depth;
                        break;
                    }
                }
            }
        }

        if (out_best_move) *out_best_move = best_move;

        // Store in Transposition Table
        TTFlag flag = TTFlag::EXACT;
        if (best_score <= orig_alpha) flag = TTFlag::UPPER;
        else if (best_score >= beta) flag = TTFlag::LOWER;

        if (tte.key != hash || depth >= tte.depth) {
            tte.key = hash;
            tte.score = best_score;
            tte.depth = static_cast<int16_t>(depth);
            tte.flag = static_cast<uint8_t>(flag);
            tte.best_move = static_cast<int8_t>(best_move);
        }

        return best_score;
    }
};

} // namespace hex
