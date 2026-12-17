#include "bitboard.hpp"
#include "evaluator.hpp"
#include "search.hpp"

#include <cstdint>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define HEX_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define HEX_EXPORT
#endif

namespace {

hex::HexBoard g_board;
hex::Evaluator g_evaluator;
hex::SearchEngine g_search;
bool g_initialized = false;

void ensure_init(int n = 9) {
    if (!g_initialized) {
        g_board.init(n);
        g_initialized = true;
    }
}

} // namespace

extern "C" {

HEX_EXPORT void hex_init(int n) {
    g_board.init(n);
    g_search.reset_tt();
    g_initialized = true;
}

HEX_EXPORT void hex_set_board(const uint8_t* cells, int n, int next_player) {
    ensure_init(n);
    hex::Player p = (next_player == 2) ? hex::Player::RED : hex::Player::GREEN;
    if (cells != nullptr) {
        g_board.set_position(cells, n, p);
    } else {
        g_board.init(n);
        g_board.to_move = p;
    }
}

HEX_EXPORT int hex_load_weights(const uint8_t* data, int size) {
    if (data == nullptr || size <= 0) {
        g_evaluator.clear_weights();
        return 0;
    }
    return g_evaluator.load_weights(data, static_cast<size_t>(size)) ? 1 : 0;
}

HEX_EXPORT int hex_best_move(int time_limit_ms, int max_depth) {
    ensure_init();
    return g_search.find_best_move(g_board, g_evaluator, time_limit_ms, max_depth);
}

HEX_EXPORT int hex_check_win() {
    ensure_init();
    if (g_board.check_win(hex::Player::GREEN)) return 1;
    if (g_board.check_win(hex::Player::RED)) return 2;
    return 0;
}

HEX_EXPORT int hex_get_winning_path(int player, int* out_path, int max_len) {
    ensure_init();
    if (out_path == nullptr || max_len <= 0) return 0;
    hex::Player p = (player == 2) ? hex::Player::RED : hex::Player::GREEN;
    return g_board.find_winning_path(p, out_path, max_len);
}

} // extern "C"
