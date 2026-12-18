#include "../bitboard.hpp"
#include "../evaluator.hpp"
#include "../search.hpp"

#include <fstream>
#include <iostream>
#include <vector>

using namespace hex;

int main() {
    std::ifstream f("public/models/v2_resnet.bin", std::ios::binary);
    if (!f) {
        std::cerr << "Failed to open public/models/v2_resnet.bin\n";
        return 1;
    }
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    Evaluator eval_v0;
    Evaluator eval_v2;
    if (!eval_v2.load_weights(data.data(), data.size())) {
        std::cerr << "Failed to load v2_resnet.bin\n";
        return 1;
    }

    const int n = 9;
    const int games = 10;
    const int time_ms = 120;
    int v2_wins = 0;

    for (int g = 0; g < games; ++g) {
        HexBoard board;
        board.init(n);
        SearchEngine s_v0;
        SearchEngine s_v2;
        Player v2_side = (g % 2 == 0) ? Player::GREEN : Player::RED;

        // Slight opening variation per game
        int open_m = (n / 2) * n + (n / 2) + (g / 2) - 2;
        if (board.is_legal(open_m)) {
            board.make_move(open_m, Player::GREEN);
        }

        uint64_t nodes_v0 = 0, nodes_v2 = 0;
        int moves_v0 = 0, moves_v2 = 0;

        while (true) {
            if (board.check_win(Player::GREEN)) {
                if (v2_side == Player::GREEN) ++v2_wins;
                break;
            }
            if (board.check_win(Player::RED)) {
                if (v2_side == Player::RED) ++v2_wins;
                break;
            }

            int m = -1;
            if (board.to_move == v2_side) {
                m = s_v2.find_best_move(board, eval_v2, time_ms, 6);
                nodes_v2 += s_v2.last_nodes();
                ++moves_v2;
            } else {
                m = s_v0.find_best_move(board, eval_v0, time_ms, 6);
                nodes_v0 += s_v0.last_nodes();
                ++moves_v0;
            }
            if (m < 0 || !board.is_legal(m)) break;
            board.make_move(m, board.to_move);
        }

        std::cout << "Game " << (g + 1) << " (v2=" << (v2_side == Player::GREEN ? "G" : "R")
                  << ") | v0: " << moves_v0 << "m/" << (moves_v0 ? nodes_v0 / moves_v0 : 0)
                  << "n | v2: " << moves_v2 << "m/" << (moves_v2 ? nodes_v2 / moves_v2 : 0) << "n\n";
    }

    std::cout << "v2 vs v0: " << v2_wins << "/" << games << "\n";
    return 0;
}
