#pragma once

#include "bitboard.hpp"
#include <array>
#include <cstdint>

namespace hex {

class ZobristTable {
public:
    ZobristTable() {
        uint64_t state = 0x9E3779B97F4A7C15ULL;
        for (int p = 0; p < 2; ++p) {
            for (int c = 0; c < MAX_CELLS; ++c) {
                piece_keys_[p][c] = splitmix64(state);
            }
        }
        side_key_ = splitmix64(state);
    }

    inline uint64_t piece_key(Player p, int cell) const {
        return piece_keys_[p == Player::GREEN ? 0 : 1][cell];
    }

    inline uint64_t side_key() const {
        return side_key_;
    }

    uint64_t compute_hash(const HexBoard& board) const {
        uint64_t h = 0;
        Bitboard128 g = board.green;
        while (!g.empty()) {
            h ^= piece_keys_[0][g.pop_lsb()];
        }
        Bitboard128 r = board.red;
        while (!r.empty()) {
            h ^= piece_keys_[1][r.pop_lsb()];
        }
        if (board.to_move == Player::RED) {
            h ^= side_key_;
        }
        return h;
    }

private:
    std::array<std::array<uint64_t, MAX_CELLS>, 2> piece_keys_{};
    uint64_t side_key_ = 0;

    static constexpr uint64_t splitmix64(uint64_t& x) {
        x += 0x9E3779B97F4A7C15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

} // namespace hex
