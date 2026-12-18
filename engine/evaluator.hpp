#pragma once

#include "bitboard.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hex {

constexpr uint32_t WEIGHT_MAGIC = 0x48455857U; // "HEXW"
constexpr uint32_t WEIGHT_VERSION = 1U;

enum class ArchId : uint32_t {
    NONE = 0,
    FCN_3X3_GAP = 1,
    HEX_RESNET_DUAL = 2
};

struct WeightHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t arch_id;
    uint32_t num_layers;
    uint32_t quantization; // 0 = float32
    uint32_t payload_bytes;
    uint32_t reserved0;
    uint32_t reserved1;
};

static_assert(sizeof(WeightHeader) == 32, "WeightHeader must be 32 bytes");

struct ConvLayer {
    uint32_t in_channels = 0;
    uint32_t out_channels = 0;
    std::vector<float> weights; // [out_c][in_c][3][3]
    std::vector<float> bias;    // [out_c]
};

class Evaluator {
public:
    bool has_weights() const { return has_weights_; }

    void clear_weights() {
        has_weights_ = false;
        layers_.clear();
        head_weights_.clear();
        head_bias_ = 0.0f;
    }

    bool load_weights(const uint8_t* data, size_t size) {
        clear_weights();
        if (!data || size < sizeof(WeightHeader)) {
            return false;
        }

        WeightHeader hdr{};
        std::memcpy(&hdr, data, sizeof(WeightHeader));

        if (hdr.magic != WEIGHT_MAGIC ||
            hdr.version != WEIGHT_VERSION ||
            (hdr.arch_id != static_cast<uint32_t>(ArchId::FCN_3X3_GAP) &&
             hdr.arch_id != static_cast<uint32_t>(ArchId::HEX_RESNET_DUAL)) ||
            hdr.quantization != 0 ||
            hdr.num_layers == 0 ||
            hdr.num_layers > 16) {
            return false;
        }

        arch_id_ = static_cast<ArchId>(hdr.arch_id);

        if (size != sizeof(WeightHeader) + static_cast<size_t>(hdr.payload_bytes)) {
            return false;
        }

        const uint8_t* ptr = data + sizeof(WeightHeader);
        const uint8_t* end = data + size;

        auto read_u32 = [&](uint32_t& out) -> bool {
            if (static_cast<size_t>(end - ptr) < sizeof(uint32_t)) return false;
            std::memcpy(&out, ptr, sizeof(uint32_t));
            ptr += sizeof(uint32_t);
            return true;
        };

        auto read_floats = [&](std::vector<float>& dst, size_t count) -> bool {
            size_t bytes = count * sizeof(float);
            if (static_cast<size_t>(end - ptr) < bytes) return false;
            dst.resize(count);
            std::memcpy(dst.data(), ptr, bytes);
            ptr += bytes;
            return true;
        };

        uint32_t expected_in = 4;
        std::vector<ConvLayer> parsed_layers(hdr.num_layers);

        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            uint32_t in_c = 0, out_c = 0;
            if (!read_u32(in_c) || !read_u32(out_c)) {
                return false;
            }
            if (in_c != expected_in || out_c == 0 || out_c > 256) {
                return false;
            }
            parsed_layers[l].in_channels = in_c;
            parsed_layers[l].out_channels = out_c;

            size_t w_count = static_cast<size_t>(out_c) * in_c * 9ULL;
            if (!read_floats(parsed_layers[l].weights, w_count)) return false;
            if (!read_floats(parsed_layers[l].bias, out_c)) return false;
            expected_in = out_c;
        }

        std::vector<float> head_w;
        const size_t head_dim = (arch_id_ == ArchId::HEX_RESNET_DUAL)
            ? static_cast<size_t>(expected_in) * 2ULL
            : static_cast<size_t>(expected_in);
        if (!read_floats(head_w, head_dim)) return false;
        if (static_cast<size_t>(end - ptr) != sizeof(float)) return false;
        float head_b = 0.0f;
        std::memcpy(&head_b, ptr, sizeof(float));

        layers_ = std::move(parsed_layers);
        head_weights_ = std::move(head_w);
        head_bias_ = head_b;
        has_weights_ = true;
        return true;
    }

    // Returns evaluation from `board.to_move`'s perspective
    int evaluate(const HexBoard& board) const {
        if (has_weights_) {
            return evaluate_fcn(board);
        }
        return evaluate_shortest_path(board);
    }

    // Fast search evaluation: applies loaded neural weights at shallow plies (ply <= 2)
    // as a strategic evaluation over 0-1 BFS, keeping deep tactical search at full speed.
    int evaluate_at_ply(const HexBoard& board, int ply) const {
        int sp = evaluate_shortest_path(board);
        if (has_weights_ && ply <= 2) {
            return sp + (evaluate_fcn(board) / 180);
        }
        return sp;
    }

    // Deterministic 0-1 BFS shortest-path potential difference
    int evaluate_shortest_path(const HexBoard& board) const {
        const Player me = board.to_move;
        const Player opp = opponent(me);

        int d_me = shortest_connection_dist(board, me);
        int d_opp = shortest_connection_dist(board, opp);

        constexpr int INF_DIST = 999;
        if (d_me == 0) return 9000;
        if (d_opp == 0) return -9000;
        if (d_me >= INF_DIST && d_opp < INF_DIST) return -8500;
        if (d_opp >= INF_DIST && d_me < INF_DIST) return 8500;

        int diff = (d_opp - d_me) * 120;

        // Subtle tie-breaker: center control & bridge potential
        int tie = 0;
        const Bitboard128& my_stones = board.stones_of(me);
        const Bitboard128& opp_stones = board.stones_of(opp);
        Bitboard128 m = my_stones;
        while (!m.empty()) {
            tie += board.geo.center_score[m.pop_lsb()] / 12;
        }
        Bitboard128 o = opp_stones;
        while (!o.empty()) {
            tie -= board.geo.center_score[o.pop_lsb()] / 12;
        }

        return diff + tie;
    }

private:
    bool has_weights_ = false;
    ArchId arch_id_ = ArchId::NONE;
    std::vector<ConvLayer> layers_{};
    std::vector<float> head_weights_{};
    float head_bias_ = 0.0f;
    mutable std::vector<float> buf_a_{};
    mutable std::vector<float> buf_b_{};
    mutable std::vector<float> buf_res_{};

    // 0-1 BFS shortest path between player's two borders
    static int shortest_connection_dist(const HexBoard& board, Player p) {
        const Bitboard128& own = board.stones_of(p);
        const Bitboard128& opp = board.stones_of(opponent(p));
        const Bitboard128& start_edge = (p == Player::GREEN) ? board.geo.green_top : board.geo.red_left;
        const Bitboard128& target_edge = (p == Player::GREEN) ? board.geo.green_bottom : board.geo.red_right;

        constexpr int INF = 999;
        std::array<int, MAX_CELLS> dist{};
        dist.fill(INF);

        // Circular deque of size 512 (power of 2)
        constexpr int QSIZE = 512;
        constexpr int QMASK = QSIZE - 1;
        std::array<int, QSIZE> dq{};
        int head = QSIZE / 2;
        int tail = QSIZE / 2;

        Bitboard128 starts = start_edge & ~opp;
        while (!starts.empty()) {
            int idx = starts.pop_lsb();
            int cost = own.test(idx) ? 0 : 1;
            dist[idx] = cost;
            if (cost == 0) {
                head = (head - 1) & QMASK;
                dq[head] = idx;
            } else {
                dq[tail] = idx;
                tail = (tail + 1) & QMASK;
            }
        }

        int best = INF;
        while (head != tail) {
            int curr = dq[head];
            head = (head + 1) & QMASK;
            int d = dist[curr];
            if (d >= best) continue;

            if (target_edge.test(curr)) {
                best = std::min(best, d);
                continue;
            }

            Bitboard128 nb = board.geo.neighbors[curr] & ~opp;
            while (!nb.empty()) {
                int nxt = nb.pop_lsb();
                int step = own.test(nxt) ? 0 : 1;
                int nd = d + step;
                if (nd < dist[nxt]) {
                    dist[nxt] = nd;
                    if (step == 0) {
                        head = (head - 1) & QMASK;
                        dq[head] = nxt;
                    } else {
                        dq[tail] = nxt;
                        tail = (tail + 1) & QMASK;
                    }
                }
            }
        }
        return best;
    }

    // Size-agnostic FCN forward pass over (N+2)x(N+2) padded board + GAP + linear head
    int evaluate_fcn(const HexBoard& board) const {
        const int n = board.geo.n;
        const int p = n + 2;
        const int pad_cells = p * p;

        const Player me = board.to_move;
        const Player opp = opponent(me);
        const Bitboard128& my_stones = board.stones_of(me);
        const Bitboard128& opp_stones = board.stones_of(opp);

        // Input tensor: 4 x (N+2) x (N+2)
        buf_a_.assign(4 * pad_cells, 0.0f);
        std::vector<float>& cur = buf_a_;
        auto at_cur = [&](int c, int r, int col) -> float& {
            return cur[(c * p + r) * p + col];
        };

        // Border padding encodes player connection goals:
        // If `me` is GREEN, `me` connects top/bottom (r=0, r=n+1), `opp` connects left/right (c=0, c=n+1).
        const bool me_is_green = (me == Player::GREEN);
        for (int i = 1; i <= n; ++i) {
            if (me_is_green) {
                at_cur(0, 0, i) = 1.0f;
                at_cur(0, n + 1, i) = 1.0f;
                at_cur(1, i, 0) = 1.0f;
                at_cur(1, i, n + 1) = 1.0f;
            } else {
                at_cur(0, i, 0) = 1.0f;
                at_cur(0, i, n + 1) = 1.0f;
                at_cur(1, 0, i) = 1.0f;
                at_cur(1, n + 1, i) = 1.0f;
            }
        }

        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                int idx = r * n + c;
                int pr = r + 1;
                int pc = c + 1;
                at_cur(3, pr, pc) = 1.0f;
                if (my_stones.test(idx)) {
                    at_cur(0, pr, pc) = 1.0f;
                } else if (opp_stones.test(idx)) {
                    at_cur(1, pr, pc) = 1.0f;
                } else {
                    at_cur(2, pr, pc) = 1.0f;
                }
            }
        }

        // Apply conv layers; each layer takes padded (N+2)x(N+2) -> N x N,
        // then re-pads with zeros if another conv layer follows.
        const size_t num_layers = layers_.size();
        const bool is_resnet = (arch_id_ == ArchId::HEX_RESNET_DUAL);
        std::vector<float>& next_buf = buf_b_;

        for (size_t l = 0; l < num_layers; ++l) {
            const ConvLayer& layer = layers_[l];
            const uint32_t in_c = layer.in_channels;
            const uint32_t out_c = layer.out_channels;
            const bool is_last = (l + 1 == num_layers);
            const bool add_skip = is_resnet && (l >= 2) && (l % 2 == 0) &&
                                  (buf_res_.size() == static_cast<size_t>(out_c) * pad_cells);

            next_buf.assign(static_cast<size_t>(out_c) * pad_cells, 0.0f);

            for (uint32_t oc = 0; oc < out_c; ++oc) {
                const float bias = layer.bias[oc];
                for (int r = 0; r < n; ++r) {
                    for (int c = 0; c < n; ++c) {
                        float sum = bias;
                        int pr = r + 1;
                        int pc = c + 1;
                        for (uint32_t ic = 0; ic < in_c; ++ic) {
                            const float* w = &layer.weights[((oc * in_c + ic) * 9)];
                            const float* in_plane = &cur[ic * pad_cells];
                            if (is_resnet) {
                                // 7-tap Hex-masked 3x3 (skips non-Hex corners (-1,-1) and (+1,+1))
                                const float* r_top = &in_plane[(pr - 1) * p + pc];
                                const float* r_mid = &in_plane[pr * p + pc];
                                const float* r_bot = &in_plane[(pr + 1) * p + pc];
                                sum += r_top[0] * w[1] + r_top[1] * w[2]
                                     + r_mid[-1] * w[3] + r_mid[0] * w[4] + r_mid[1] * w[5]
                                     + r_bot[-1] * w[6] + r_bot[0] * w[7];
                            } else {
                                for (int kr = -1; kr <= 1; ++kr) {
                                    int rr = pr + kr;
                                    const float* row_ptr = &in_plane[rr * p + pc];
                                    const float* wk = &w[(kr + 1) * 3];
                                    sum += row_ptr[-1] * wk[0] + row_ptr[0] * wk[1] + row_ptr[1] * wk[2];
                                }
                            }
                        }
                        const size_t out_idx = (static_cast<size_t>(oc) * p + pr) * p + pc;
                        if (add_skip) {
                            sum += buf_res_[out_idx];
                        }
                        if ((!is_last || is_resnet) && sum < 0.0f) sum = 0.0f;
                        next_buf[out_idx] = sum;
                    }
                }
            }
            cur.swap(next_buf);
            if (is_resnet && (l == 0 || add_skip)) {
                buf_res_ = cur;
            }
        }

        // Global Pooling over the N x N interior (Avg for v1, Avg+Max for v2 ResNet)
        const uint32_t last_c = layers_.back().out_channels;
        const float inv_area = 1.0f / static_cast<float>(n * n);
        float val = head_bias_;

        for (uint32_t c = 0; c < last_c; ++c) {
            float sum = 0.0f;
            float max_v = -1e9f;
            const float* plane = &cur[c * pad_cells];
            for (int r = 1; r <= n; ++r) {
                const float* row_ptr = &plane[r * p + 1];
                for (int col = 0; col < n; ++col) {
                    float v = row_ptr[col];
                    sum += v;
                    if (v > max_v) max_v = v;
                }
            }
            val += (sum * inv_area) * head_weights_[c];
            if (is_resnet) {
                val += max_v * head_weights_[last_c + c];
            }
        }

        float prob_score = std::tanh(val);
        return static_cast<int>(std::round(prob_score * 8000.0f));
    }
};

} // namespace hex
