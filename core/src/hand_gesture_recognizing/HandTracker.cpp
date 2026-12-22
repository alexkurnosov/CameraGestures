#include "HandTracker.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace {

struct Position { float x, y; };

Position meanPosition(const cg_handshot& shot) {
    float sx = 0.0f, sy = 0.0f;
    for (const auto& p : shot.landmarks) { sx += p.x; sy += p.y; }
    return {sx / 21.0f, sy / 21.0f};
}

// One way to match the frame's hands to the tracked slots: slot_of[h] is a
// tracked slot or -1.
struct Matching {
    std::array<int, HandTracker::kSlots> slot_of{-1, -1};
    float cost         = 0.0f; // total distance of the matched hands
    int   label_agree  = 0;    // matched hands whose label equals the slot's
    int   index_agree  = 0;    // matched hands whose MediaPipe index equals the slot's last one
};

} // namespace

void HandTracker::reset() {
    slots_ = {};
}

void HandTracker::assign(const cg_handshot* shots, int n, int* slots_out) {
    if (n <= 0) return;
    const double now = shots[0].timestamp;
    for (auto& s : slots_) {
        if (s.used && handLost(s.last_seen, now)) s = Slot{};
    }

    const int hands = std::min(n, kSlots);
    for (int h = hands; h < n; ++h) slots_out[h] = -1;

    std::array<Position, kSlots> pos{};
    for (int h = 0; h < hands; ++h) pos[h] = meanPosition(shots[h]);

    int tracked = 0;
    for (const auto& s : slots_) tracked += s.used ? 1 : 0;
    const int to_match = std::min(hands, tracked);

    // Every matching that pairs as many hands with tracked slots as possible.
    // With two slots there are at most two.
    std::vector<Matching> candidates;
    for (int a = -1; a < kSlots; ++a) {
        for (int b = -1; b < kSlots; ++b) {
            if (hands < 2 && b != -1) continue;
            if (a != -1 && !slots_[a].used) continue;
            if (b != -1 && !slots_[b].used) continue;
            if (a != -1 && a == b) continue;
            if ((a != -1) + (b != -1) != to_match) continue;
            Matching m;
            m.slot_of = {a, b};
            for (int h = 0; h < hands; ++h) {
                const int s = m.slot_of[h];
                if (s == -1) continue;
                m.cost += std::hypot(pos[h].x - slots_[s].x, pos[h].y - slots_[s].y);
                m.label_agree += shots[h].handedness == slots_[s].label ? 1 : 0;
                m.index_agree += h == slots_[s].last_index ? 1 : 0;
            }
            candidates.push_back(m);
        }
    }

    // Nearest wins. When the matchings are about as near as each other, the
    // hands are touching: the labels decide, then MediaPipe's order.
    float min_cost = candidates.front().cost;
    for (const auto& m : candidates) min_cost = std::min(min_cost, m.cost);
    const Matching* best = nullptr;
    for (const auto& m : candidates) {
        if (m.cost - min_cost >= kTouchingDistance) continue;
        if (!best
            || m.label_agree > best->label_agree
            || (m.label_agree == best->label_agree && m.index_agree > best->index_agree)) {
            best = &m;
        }
    }

    std::array<int, kSlots> slot_of = best->slot_of;
    for (int h = 0; h < hands; ++h) {
        if (slot_of[h] != -1) continue;
        for (int s = 0; s < kSlots; ++s) {
            const bool taken = slots_[s].used
                || std::find(slot_of.begin(), slot_of.end(), s) != slot_of.end();
            if (!taken) { slot_of[h] = s; break; }
        }
    }

    for (int h = 0; h < hands; ++h) {
        Slot& s = slots_[slot_of[h]];
        s.used       = true;
        s.last_seen  = now;
        s.x          = pos[h].x;
        s.y          = pos[h].y;
        s.label      = shots[h].handedness;
        s.last_index = h;
        slots_out[h] = slot_of[h];
    }
}
