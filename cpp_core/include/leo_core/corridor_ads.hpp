#pragma once

#include "leo_core/corridor_forwarding.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <queue>
#include <stdexcept>

namespace leo_core {

// Shadow control service. Public geometry determines the frozen tree. Only
// origin sampling and transport may consult physics beyond the local ports.
// Dynamic PAT, data already in service and ECN contention are approximated.
class CorridorAds {
    using Tree = std::map<unsigned, std::vector<unsigned>>;
    struct Ad {
        unsigned origin;
        std::uint64_t wave;
        Time g, x;
        std::uint8_t failed;
        std::shared_ptr<const Tree> tree;
    };
    struct Hop {
        Ad ad;
        unsigned eid, depth;
        double remaining;
        Time arrival;
        std::uint64_t serial;
        bool operator>(const Hop& other) const {
            return std::tie(arrival, serial) > std::tie(other.arrival, other.serial);
        }
    };
    struct Port {
        std::deque<Hop> fifo;
        std::uint64_t cancelled_before{};
        unsigned flights{};
    };

    ControlConfig control_;
    std::vector<unsigned> peers_;
    std::vector<Port> ports_;
    std::set<unsigned> active_;
    std::vector<std::map<unsigned, CorridorReceipt>> inbox_;
    std::priority_queue<Hop, std::vector<Hop>, std::greater<>> arrivals_;
    std::map<unsigned, std::shared_ptr<const Tree>> trees_;
    unsigned geometry_epoch_{};
    std::uint64_t wave_{}, serial_{}, interval_{}, last_tick_{UINT64_MAX};
    double bits_, buffer_;
    std::function<double(unsigned)> rate_, waiting_;
    std::function<bool(unsigned)> public_up_;
    std::function<Time(unsigned, Time)> propagation_;
    std::function<void(CorridorReceipt)> observe_;
    std::optional<std::vector<CorridorReceipt>> injected_;
    std::size_t cursor_{};

    std::shared_ptr<const Tree> tree(unsigned origin) {
        if (auto it = trees_.find(origin); it != trees_.end()) return it->second;
        auto children = std::make_shared<Tree>();
        std::set<unsigned> seen{origin};
        std::deque<std::pair<unsigned, unsigned>> todo{{origin, 0}};
        while (!todo.empty()) {
            const auto [u, depth] = todo.front();
            todo.pop_front();
            if (depth >= control_.vis_k) continue;
            std::vector<std::pair<unsigned, unsigned>> order;
            for (unsigned e = 4*u; e < 4*u+4; ++e)
                if (peers_[e] < inbox_.size() && public_up_(e)) order.emplace_back(peers_[e], e);
            std::ranges::sort(order);
            for (const auto& [v, e] : order) {
                if (!seen.insert(v).second) continue;
                (*children)[u].push_back(e);
                todo.emplace_back(v, depth+1);
            }
        }
        return trees_[origin] = children;
    }

    std::uint8_t alarms(unsigned u) const {
        std::uint8_t mask = 0;
        for (unsigned d = 0; d < 4; ++d)
            if (peers_[4*u+d] < inbox_.size() && !(rate_(4*u+d) > 0)) mask |= 1U << d;
        return mask;
    }

    void relay(const Ad& ad, unsigned u, unsigned depth) {
        auto it = ad.tree->find(u);
        if (it == ad.tree->end()) return;
        for (unsigned e : it->second) {
            if (!(rate_(e) > 0)) continue;
            auto& q = ports_[e].fifo;
            // Only the head has acquired the server.
            const double queued = q.empty() ? 0 : (q.size()-1) * bits_;
            if (buffer_ > 0 && bits_ > buffer_ - waiting_(e) - queued) continue;
            q.push_back({ad, e, depth+1, bits_, infinity, serial_++});
            active_.insert(e);
        }
    }

    void accept(CorridorReceipt r, Time raw) {
        if (r.receiver >= inbox_.size() || r.origin >= inbox_.size() ||
            !(r.generated <= r.received && r.received <= r.expires && r.generated < r.expires))
            throw std::invalid_argument("invalid corridor receipt");
        auto& cache = inbox_[r.receiver];
        if (auto it = cache.find(r.origin); it != cache.end() && it->second.generated >= r.generated)
            return;
        cache[r.origin] = r;
        if (observe_) observe_(r);
        if (on_arrival) on_arrival(r, raw);
    }

public:
    // Expose unrounded arrival alongside the actual reception boundary for fixtures.
    std::function<void(CorridorReceipt, Time)> on_arrival;

    CorridorAds(const SimConfig& sim, const CorridorConfig& cfg, const std::vector<unsigned>& peers,
                unsigned cells, double dt, std::function<double(unsigned)> rate,
                std::function<double(unsigned)> waiting, std::function<bool(unsigned)> public_up,
                std::function<Time(unsigned, Time)> propagation)
        : control_(sim.control), peers_(peers), ports_(peers.size()), inbox_(peers.size()/4),
          bits_(control_.packet_bits + (control_.enable_ddv ? 16. * cells : 0.)),
          buffer_(sim.links[0].buffer_bits), rate_(std::move(rate)), waiting_(std::move(waiting)),
          public_up_(std::move(public_up)), propagation_(std::move(propagation)),
          observe_(cfg.receipt_observer), injected_(cfg.injected_receipts) {
        if (injected_) {
            if (!std::ranges::is_sorted(*injected_, {}, &CorridorReceipt::received))
                throw std::invalid_argument("unordered injected receipts");
            return;
        }
        if (!control_.enabled) return;
        const double ticks = control_.interval_s / dt;
        if (control_.trigger != ControlTrigger::periodic ||
            sim.links[0].rate_model != RateModel::constant || !std::isfinite(ticks) ||
            ticks < .5 || ticks >= 0x1p63 || std::abs(ticks-std::round(ticks)) > 1e-9 ||
            !(bits_ > 0) || !(control_.ttl_s > 0))
            throw std::invalid_argument("Fluid ads require periodic constant-rate integral ticks");
        interval_ = std::llround(ticks);
    }

    // Rebind host-bound closures after copying CorridorAds into a cloned simulator.
    void rebind_callbacks(std::function<double(unsigned)> rate,
                          std::function<double(unsigned)> waiting,
                          std::function<bool(unsigned)> public_up,
                          std::function<Time(unsigned, Time)> propagation) {
        rate_ = std::move(rate);
        waiting_ = std::move(waiting);
        public_up_ = std::move(public_up);
        propagation_ = std::move(propagation);
    }

    FailedEdges known_failures(unsigned sat, Time t) const {
        FailedEdges failed;
        auto insert = [&](unsigned u, unsigned mask) {
            for (unsigned d = 0; d < 4; ++d)
                if ((mask & (1U << d)) && peers_[4*u+d] < inbox_.size())
                    failed.emplace(u, peers_[4*u+d]);
        };
        insert(sat, alarms(sat));
        for (const auto& [u, r] : inbox_.at(sat))
            if (u != sat && r.received <= t && t <= r.expires) insert(u, r.failed);
        return failed;
    }

    void boundary(std::uint64_t tick, Time b, bool terminal = false) {
        if (last_tick_ == tick) return;
        last_tick_ = tick;
        if (injected_) {
            while (cursor_ < injected_->size() && (*injected_)[cursor_].received <= b) {
                const auto& r = (*injected_)[cursor_++];
                accept(r, r.received);
            }
            return;
        }
        if (!control_.enabled) return;
        for (auto e : active_) {
            auto& port = ports_[e];
            if (!(rate_(e) > 0)) {
                port.fifo.clear();
                port.cancelled_before = serial_;
            } else {
                std::erase_if(port.fifo, [b](const Hop& h) { return h.ad.x < b; });
            }
        }
        while (!arrivals_.empty() && arrivals_.top().arrival <= b) {
            auto h = arrivals_.top();
            arrivals_.pop();
            auto& port = ports_[h.eid];
            --port.flights;
            if (h.serial < port.cancelled_before || h.ad.x < b || !(rate_(h.eid) > 0)) continue;
            const auto v = peers_[h.eid];
            accept({v, h.ad.origin, h.ad.g, b, h.ad.x, h.ad.failed}, h.arrival);
            relay(h.ad, v, h.depth); // Physical receipt relays even after a cache race.
        }
        std::erase_if(active_, [&](unsigned e) { return !ports_[e].flights && ports_[e].fifo.empty(); });
        if (terminal || tick / interval_ < wave_) return;
        const auto epoch = static_cast<unsigned>(std::floor(4*b));
        if (geometry_epoch_ != epoch) {
            trees_.clear();
            geometry_epoch_ = epoch;
        }
        const Time g = wave_ * control_.interval_s;
        for (unsigned u = 0; u < inbox_.size(); ++u)
            relay({u, wave_, g, g+control_.ttl_s, alarms(u), tree(u)}, u, 0);
        ++wave_;
    }

    void serialize(Time b, Time end) {
        for (auto e : active_) {
            auto& port = ports_[e];
            auto& q = port.fifo;
            if (q.empty()) continue;
            const double rate = rate_(e);
            Time c = b;
            while (!q.empty() && c < end) {
                auto& h = q.front();
                const Time finish = c + h.remaining / rate;
                if (finish > end) {
                    h.remaining -= (end-c)*rate;
                    break;
                }
                c = finish;
                h.arrival = c + propagation_(e, c) +
                    ((control_.extra_aoi_lag_per_hop || h.depth == 1) ? control_.extra_aoi_lag_s : 0.);
                if (h.arrival <= h.ad.x) {
                    arrivals_.push(std::move(h));
                    ++port.flights;
                }
                q.pop_front();
            }
        }
    }
};

} // namespace leo_core
