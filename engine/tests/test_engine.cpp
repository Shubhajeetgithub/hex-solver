#include "../bitboard.hpp"
#include "../evaluator.hpp"
#include "../search.hpp"
#include "../zobrist.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace hex;

static void test_win_detection_for_size(int n) {
    HexBoard board;
    board.init(n);

    // 1. Straight column for Green (top r=0 to bottom r=n-1)
    for (int r = 0; r < n; ++r) {
        assert(!board.check_win(Player::GREEN));
        board.make_move(r * n + (n / 2), Player::GREEN);
    }
    assert(board.check_win(Player::GREEN));
    assert(!board.check_win(Player::RED));

    std::vector<int> path(n * n);
    int len = board.find_winning_path(Player::GREEN, path.data(), static_cast<int>(path.size()));
    assert(len == n);

    // 2. Diagonal / zigzag path for Green using (-1, +1) / (+1, -1) hex adjacency
    board.reset();
    for (int r = 0; r < n; ++r) {
        int c = n - 1 - r; // (0, n-1), (1, n-2), ..., (n-1, 0): each step is (+1, -1), which is adjacent in Hex!
        board.make_move(r * n + c, Player::GREEN);
    }
    assert(board.check_win(Player::GREEN));
    assert(!board.check_win(Player::RED));

    // 3. Horizontal path for Red (left c=0 to right c=n-1)
    board.reset();
    for (int c = 0; c < n; ++c) {
        assert(!board.check_win(Player::RED));
        board.make_move((n / 2) * n + c, Player::RED);
    }
    assert(board.check_win(Player::RED));
    assert(!board.check_win(Player::GREEN));

    len = board.find_winning_path(Player::RED, path.data(), static_cast<int>(path.size()));
    assert(len == n);

    // 4. Non-adjacent diagonal (0,0), (1,1), (2,2)... is NOT connected in Hex
    board.reset();
    for (int i = 0; i < n; ++i) {
        board.make_move(i * n + i, Player::GREEN);
    }
    assert(!board.check_win(Player::GREEN));

    // 5. Full-board no-draw invariant (Hex theorem: a full board has exactly one winner)
    std::mt19937 rng(42 + static_cast<unsigned>(n));
    for (int trial = 0; trial < 20; ++trial) {
        board.reset();
        std::vector<int> perm(n * n);
        for (int i = 0; i < n * n; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < n * n; ++i) {
            Player p = (i % 2 == 0) ? Player::GREEN : Player::RED;
            board.make_move(perm[i], p);
        }
        bool g_win = board.check_win(Player::GREEN);
        bool r_win = board.check_win(Player::RED);
        assert(g_win != r_win); // Exactly one winner, never both, never neither
    }
}

static void test_forced_win_and_block(int n) {
    HexBoard board;
    Evaluator eval;
    SearchEngine search;

    // 1. 1-ply forced win for Green: missing only (n-1, 0)
    board.init(n);
    for (int r = 0; r < n - 1; ++r) {
        board.make_move(r * n + 0, Player::GREEN);
        board.make_move(r * n + (n - 1), Player::RED);
    }
    board.to_move = Player::GREEN;
    int win_move = search.find_best_move(board, eval, 200, 4);
    assert(win_move == (n - 1) * n + 0);

    // 2. 1-ply forced block for Green against Red's imminent win at (0, n-1)
    board.init(n);
    for (int c = 0; c < n - 1; ++c) {
        board.make_move(0 * n + c, Player::RED);
    }
    // Put Green stones on row 1 so Green doesn't have a 1-ply win
    board.make_move(1 * n + 1, Player::GREEN);
    board.to_move = Player::GREEN;
    int block_move = search.find_best_move(board, eval, 200, 4);
    assert(block_move == 0 * n + (n - 1));

    // 3. Alpha-Beta stability: never return an illegal move on mid-game boards
    std::mt19937 rng(1234 + static_cast<unsigned>(n));
    board.init(n);
    std::vector<int> perm(n * n);
    for (int i = 0; i < n * n; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int i = 0; i < n * 2; ++i) {
        Player p = (i % 2 == 0) ? Player::GREEN : Player::RED;
        board.make_move(perm[i], p);
    }
    if (!board.check_win(Player::GREEN) && !board.check_win(Player::RED)) {
        int m = search.find_best_move(board, eval, 150, 4);
        assert(board.is_legal(m));
    }
}

static void test_weight_loader_and_fcn() {
    Evaluator eval;

    // 1. Null / empty / truncated / bad magic -> clean fallback
    assert(!eval.load_weights(nullptr, 0));
    assert(!eval.has_weights());

    uint8_t tiny[8] = {0};
    assert(!eval.load_weights(tiny, sizeof(tiny)));
    assert(!eval.has_weights());

    WeightHeader bad_hdr{};
    bad_hdr.magic = 0xDEADBEEF;
    bad_hdr.version = WEIGHT_VERSION;
    bad_hdr.arch_id = static_cast<uint32_t>(ArchId::FCN_3X3_GAP);
    bad_hdr.num_layers = 1;
    assert(!eval.load_weights(reinterpret_cast<const uint8_t*>(&bad_hdr), sizeof(bad_hdr)));
    assert(!eval.has_weights());

    // 2. Valid minimal 1-layer FCN (4 -> 2 conv + GAP + 2->1 linear)
    std::vector<uint8_t> buf;
    auto append_bytes = [&](const void* src, size_t len) {
        const auto* p = reinterpret_cast<const uint8_t*>(src);
        buf.insert(buf.end(), p, p + len);
    };

    uint32_t in_c = 4, out_c = 2;
    std::vector<float> conv_w(out_c * in_c * 9, 0.05f);
    std::vector<float> conv_b(out_c, 0.01f);
    std::vector<float> head_w(out_c, 0.5f);
    float head_b = 0.0f;

    uint32_t payload_bytes = static_cast<uint32_t>(
        2 * sizeof(uint32_t) +
        conv_w.size() * sizeof(float) +
        conv_b.size() * sizeof(float) +
        head_w.size() * sizeof(float) +
        sizeof(float)
    );

    WeightHeader hdr{};
    hdr.magic = WEIGHT_MAGIC;
    hdr.version = WEIGHT_VERSION;
    hdr.arch_id = static_cast<uint32_t>(ArchId::FCN_3X3_GAP);
    hdr.num_layers = 1;
    hdr.quantization = 0;
    hdr.payload_bytes = payload_bytes;

    append_bytes(&hdr, sizeof(hdr));
    append_bytes(&in_c, sizeof(in_c));
    append_bytes(&out_c, sizeof(out_c));
    append_bytes(conv_w.data(), conv_w.size() * sizeof(float));
    append_bytes(conv_b.data(), conv_b.size() * sizeof(float));
    append_bytes(head_w.data(), head_w.size() * sizeof(float));
    append_bytes(&head_b, sizeof(head_b));

    assert(eval.load_weights(buf.data(), buf.size()));
    assert(eval.has_weights());

    // Verify size-agnostic evaluation works on N=9, 10, 11 without crashing or NaN
    for (int n : {9, 10, 11}) {
        HexBoard b;
        b.init(n);
        b.make_move(0, Player::GREEN);
        int score = eval.evaluate(b);
        assert(score >= -8000 && score <= 8000);
    }

    // Passing invalid weights after valid ones cleanly falls back
    assert(!eval.load_weights(tiny, sizeof(tiny)));
    assert(!eval.has_weights());

    // 3. Valid 3-layer HEX_RESNET_DUAL (4->4 stem + 1 residual block 4->4->4 + 8->1 dual head)
    std::vector<uint8_t> rbuf;
    auto rappend = [&](const void* src, size_t len) {
        const auto* p = reinterpret_cast<const uint8_t*>(src);
        rbuf.insert(rbuf.end(), p, p + len);
    };
    uint32_t rc = 4;
    std::vector<float> rw(rc * rc * 9, 0.02f);
    std::vector<float> rb(rc, 0.01f);
    std::vector<float> rhead_w(rc * 2, 0.25f);
    float rhead_b = 0.0f;

    uint32_t rpayload = static_cast<uint32_t>(
        3 * (2 * sizeof(uint32_t) + rw.size() * sizeof(float) + rb.size() * sizeof(float)) +
        rhead_w.size() * sizeof(float) +
        sizeof(float)
    );
    WeightHeader rhdr{};
    rhdr.magic = WEIGHT_MAGIC;
    rhdr.version = WEIGHT_VERSION;
    rhdr.arch_id = static_cast<uint32_t>(ArchId::HEX_RESNET_DUAL);
    rhdr.num_layers = 3;
    rhdr.quantization = 0;
    rhdr.payload_bytes = rpayload;

    rappend(&rhdr, sizeof(rhdr));
    for (int l = 0; l < 3; ++l) {
        rappend(&rc, sizeof(rc));
        rappend(&rc, sizeof(rc));
        rappend(rw.data(), rw.size() * sizeof(float));
        rappend(rb.data(), rb.size() * sizeof(float));
    }
    rappend(rhead_w.data(), rhead_w.size() * sizeof(float));
    rappend(&rhead_b, sizeof(rhead_b));

    assert(eval.load_weights(rbuf.data(), rbuf.size()));
    assert(eval.has_weights());
    for (int n : {9, 10, 11}) {
        HexBoard b;
        b.init(n);
        b.make_move(0, Player::GREEN);
        int score = eval.evaluate(b);
        assert(score >= -8000 && score <= 8000);
    }
}

int main() {
    for (int n : {9, 10, 11}) {
        test_win_detection_for_size(n);
        test_forced_win_and_block(n);
    }
    test_weight_loader_and_fcn();

    std::cout << "All C++ Hex engine tests passed for N=9, 10, 11!\n";
    return 0;
}
