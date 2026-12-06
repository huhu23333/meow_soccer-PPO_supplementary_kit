// arena_soccer_linux.cpp —— 《2v2 足球》Linux 原生排位裁判（兼跨平台本地验证）
//
// 特性：
//   1. 同源 soccer.hpp 物理与协议，回放格式（SOCCER2V2-REPLAY 2）与第 8/13 期 Windows 原版 arena.exe 逐字节一致。
//   2. Linux 下接入现有 bubblewrap + cgroup v2 沙箱路线：
//      - 4 名球员（A1, A2, B1, B2）各独立进程 + 独立 cgroup v2（--cpu-cgroup）
//      - 步内严格串行逐人询问，消除多进程争核与 L2/L3 缓存抖动，单槽稳定占用 1 物理核
//      - 完整规则对齐：每步 10ms CPU、第 0 步 1000ms、墙钟 1000ms / 5000ms、空行忽略、
//        累计超时 30 次结束进程（timeout_limit）、单行 ≤1000 字节、总 stdout ≤8 MiB、单进程 1024 MiB 内存
//   3. 输出：
//      - 标准 SOCCER2V2-REPLAY 2 回放文件
//      - 统一排位平台 JSON 遥测（seats[0..1] 含队级统计与 players[0..1] 独立进程遥测，顶层含 score / goals / stalls / first_kick）
//
// 编译（Linux）：
//   g++ -std=c++17 -O2 -Wall -Wextra arena_soccer_linux.cpp -o arena_soccer_linux
// 编译（Windows 本地验证 / 对拍）：
//   g++ -std=c++17 -O2 -Wall -Wextra arena_soccer_linux.cpp -o arena_soccer_win.exe

#include "soccer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <grp.h>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

using soccer::Action;
using soccer::Config;
using soccer::Event;
using soccer::Game;
using soccer::i64;
using soccer::Obs;
using soccer::u64;

constexpr int N_PLAYERS = 4;
constexpr size_t MAX_STDERR_BYTES = 16384;
constexpr size_t MAX_STDOUT_TOTAL = 8 * 1024 * 1024;
constexpr size_t MAX_LINE_BYTES = 1000;
constexpr double REF_BENCH_MS = 180.0;

// ------------------------------------------------------------------ Helpers

std::string utf8_fix(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = 0;
        unsigned cp = 0;
        if (c < 0x80) len = 1, cp = c;
        else if ((c & 0xE0) == 0xC0) len = 2, cp = c & 0x1F;
        else if ((c & 0xF0) == 0xE0) len = 3, cp = c & 0x0F;
        else if ((c & 0xF8) == 0xF0) len = 4, cp = c & 0x07;
        bool ok = len > 0 && i + len <= n;
        for (size_t k = 1; ok && k < len; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0) != 0x80) ok = false;
            else cp = (cp << 6) | (cc & 0x3F);
        }
        if (ok) {
            if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000) ||
                cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
                ok = false;
            }
        }
        if (ok) {
            o.append(s, i, len);
            i += len;
        } else {
            o += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return o;
}

std::string json_escape(const std::string& raw) {
    const std::string s = utf8_fix(raw);
    std::string out;
    out.reserve(s.size() + 16);
    out += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20 || c == 0x7F) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += char(c);
                }
        }
    }
    out += '"';
    return out;
}

std::string num3(double v) {
    char b[32];
    std::snprintf(b, sizeof(b), "%.3f", v);
    return b;
}

std::string sanitize_replay_name(const std::string& raw) {
    std::string s = utf8_fix(raw);
    for (char& c : s) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',') c = '_';
    }
    return s.empty() ? "bot" : s;
}

#ifdef _WIN32
double win_cycles_per_ms() {
    static const double v = [] {
        LARGE_INTEGER f{}, q0{}, q1{};
        if (!QueryPerformanceFrequency(&f) || f.QuadPart <= 0) return 0.0;
        double best = 0.0;
        for (int rep = 0; rep < 3; ++rep) {
            ULONG64 c0 = 0, c1 = 0;
            QueryPerformanceCounter(&q0);
            if (!QueryThreadCycleTime(GetCurrentThread(), &c0)) return 0.0;
            do { QueryPerformanceCounter(&q1); } while (double(q1.QuadPart - q0.QuadPart) * 1000.0 / double(f.QuadPart) < 10.0);
            if (!QueryThreadCycleTime(GetCurrentThread(), &c1)) return 0.0;
            const double ms = double(q1.QuadPart - q0.QuadPart) * 1000.0 / double(f.QuadPart);
            if (ms > 0.0 && c1 > c0) best = std::max(best, double(c1 - c0) / ms);
        }
        return best;
    }();
    return v;
}
#endif

double now_wall_ms() {
    using Clock = std::chrono::steady_clock;
    static const auto t0 = Clock::now();
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

#ifndef _WIN32
std::vector<std::string> split_cmd(const std::string& cmd) {
    std::vector<std::string> out;
    std::string cur;
    bool in_sq = false, in_dq = false;
    for (size_t i = 0; i < cmd.size(); ++i) {
        char c = cmd[i];
        if (c == '\'' && !in_dq) {
            in_sq = !in_sq;
        } else if (c == '"' && !in_sq) {
            in_dq = !in_dq;
        } else if ((c == ' ' || c == '\t') && !in_sq && !in_dq) {
            if (!cur.empty()) {
                out.push_back(cur);
                cur.clear();
            }
        } else {
            cur += c;
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}
#endif

std::string fmt_event(const Event& e) {
    using namespace soccer;
    char b[200];
    switch (e.type) {
        case EV_KICKOFF:
            std::snprintf(b, sizeof b, "EV %lld kickoff %lld %lld %lld", e.t, e.a, e.b, e.c);
            break;
        case EV_KICK:
            std::snprintf(b, sizeof b, "EV %lld kick %lld %lld %lld %lld %lld %lld", e.t, e.a, e.b, e.c, e.d, e.e, e.f);
            break;
        case EV_GOAL:
            std::snprintf(b, sizeof b, "EV %lld goal %lld %lld %lld %lld %lld", e.t, e.a, e.b, e.c, e.d, e.e);
            break;
        case EV_STALL:
            std::snprintf(b, sizeof b, "EV %lld stall %lld", e.t, e.a);
            break;
        default:
            return "";
    }
    return b;
}

std::string state_line(const Game& g) {
    char b[400];
    int n = std::snprintf(b, sizeof b, "S %lld %lld %lld %lld %lld %lld %lld",
                          g.t, g.score[0], g.score[1], g.bx, g.by, g.bvx, g.bvy);
    for (int p = 0; p < N_PLAYERS; ++p) {
        n += std::snprintf(b + n, sizeof b - size_t(n), " %lld %lld %lld %lld %lld",
                           g.px[p], g.py[p], g.pvx[p], g.pvy[p], g.cd[p]);
    }
    return std::string(b, size_t(n));
}

bool is_blank_line(const std::string& line) {
    for (unsigned char c : line) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
    }
    return true;
}

double percentile_ms(const std::vector<double>& sorted_ms, double q) {
    if (sorted_ms.empty()) return 0.0;
    size_t idx = static_cast<size_t>(std::ceil(q * double(sorted_ms.size())));
    if (idx > 0) --idx;
    if (idx >= sorted_ms.size()) idx = sorted_ms.size() - 1;
    return sorted_ms[idx];
}

// ------------------------------------------------------------------ Soccer Technical Statistics
// Step-by-step Opta-style match telemetry (predict_ball 80-step physics).

struct BallPredDetail {
    int goal = 0;            // +1 right goal (team 0 scores), -1 left goal (team 1 scores), 0 none
    bool hit_right_near = false;
    bool hit_left_near = false;
};

BallPredDetail predict_ball_detail(const Config& cf, i64 bx, i64 by, i64 bvx, i64 bvy, int max_steps = 80) {
    BallPredDetail info;
    soccer::Wall walls[8];
    const int nw = soccer::make_walls(cf, walls);
    const i64 gy0 = cf.gy0(), gy1 = cf.gy1();
    i64 x = bx, y = by, vx = bvx, vy = bvy;
    for (int k = 1; k <= max_steps; ++k) {
        x += vx;
        y += vy;
        if (gy0 <= y && y <= gy1 && (x < 0 || x > cf.w)) {
            info.goal = x > cf.w ? 1 : -1;
            return info;
        }
        const unsigned hit =
            soccer::wall_collide(walls, nw, gy0, gy1, true, cf.rb, cf.e_wall_n, cf.e_wall_d, x, y, vx, vy);
        if (hit && k <= 30) {
            if ((hit & (1u << 1)) && y >= 1800 && y <= 6200) info.hit_right_near = true;
            if ((hit & (1u << 0)) && y >= 1800 && y <= 6200) info.hit_left_near = true;
        }
        vx = soccer::tdiv(vx * cf.bf_n, cf.bf_d);
        vy = soccer::tdiv(vy * cf.bf_n, cf.bf_d);
        if (vx == 0 && vy == 0) break;
    }
    return info;
}

struct TeamMatchStats {
    i64 goals = 0;
    i64 goals_against = 0;
    i64 non_og_goals = 0;
    i64 non_og_goals_against = 0;
    i64 poss_frames = 0;
    i64 poss_total = 0;
    i64 shots = 0;
    i64 shots_on_target = 0;
    i64 passes_completed = 0;
    i64 passes_intercepted = 0;
    i64 assists = 0;
    i64 saves = 0;
    i64 kicks = 0;

    i64 passes_attempted() const { return passes_completed + passes_intercepted; }
};

struct MatchStatsTracker {
    struct PendingKick {
        bool active = false;
        int team = -1;
        int player = -1;
        bool pred_sot = false;
        bool pred_off_target = false;
        bool is_clearance_cand = false;
        i64 t = 0;
        bool body_touched_by_team = false;
        bool counted_shot = false;
    };

    TeamMatchStats teams[2];
    PendingKick pk;
    int poss_team = -1;
    int last_passer_player[2] = {-1, -1};
    int last_pass_recv_player[2] = {-1, -1};
    i64 last_pass_t[2] = {-999, -999};
    int ball_heading_goal_for = 0;  // +1 right goal (team 0 scores), -1 left goal (team 1 scores)

    static i64 norm_x(const Config& cf, int team, i64 x) { return team == 1 ? cf.w - x : x; }
    static i64 norm_vx(int team, i64 vx) { return team == 1 ? -vx : vx; }

    void finalize_pending_kick() {
        if (!pk.active) return;
        const int T = pk.team;
        if (pk.pred_sot && !pk.counted_shot) {
            teams[T].shots++;
            teams[T].shots_on_target++;
            pk.counted_shot = true;
        } else if (pk.pred_off_target && !pk.counted_shot) {
            teams[T].shots++;
            pk.counted_shot = true;
        }
        pk.active = false;
    }

    void reset_play_state() {
        pk.active = false;
        poss_team = -1;
        last_passer_player[0] = last_passer_player[1] = -1;
        last_pass_recv_player[0] = last_pass_recv_player[1] = -1;
        last_pass_t[0] = last_pass_t[1] = -999;
        ball_heading_goal_for = 0;
    }

    void on_step(i64 step_t, i64 pre_bx, i64 pre_by, const Game& g, size_t ev_begin, size_t ev_end) {
        std::vector<Event> kicks_ev;
        std::vector<Event> touch_ev;
        Event goal_ev{};
        bool has_goal = false;
        bool has_stall = false;
        for (size_t ei = ev_begin; ei < ev_end; ++ei) {
            const Event& e = g.events[ei];
            if (e.type == soccer::EV_KICK) kicks_ev.push_back(e);
            else if (e.type == soccer::EV_TOUCH) touch_ev.push_back(e);
            else if (e.type == soccer::EV_GOAL) {
                goal_ev = e;
                has_goal = true;
            } else if (e.type == soccer::EV_STALL) {
                has_stall = true;
            }
        }
        const bool reset_occurred = has_goal || has_stall;

        // --- Process EV_KICK ---
        if (!kicks_ev.empty()) {
            int kick_teams_mask = 0;
            for (const auto& e : kicks_ev) {
                const int team = int(e.a) / 2;
                kick_teams_mask |= (1 << team);
                teams[team].kicks++;
            }
            const i64 post_k_bvx = kicks_ev[0].d;
            const i64 post_k_bvy = kicks_ev[0].e;
            const BallPredDetail pred = predict_ball_detail(g.cfg, pre_bx, pre_by, post_k_bvx, post_k_bvy, 80);

            if (pk.active) {
                const int prev_team = pk.team;
                const int prev_p = pk.player;
                if (kick_teams_mask == (1 << prev_team)) {
                    bool mate_kicked = false;
                    for (const auto& e : kicks_ev) {
                        if (int(e.a) != prev_p) mate_kicked = true;
                    }
                    if (mate_kicked) {
                        teams[prev_team].passes_completed++;
                        last_passer_player[prev_team] = prev_p;
                        last_pass_recv_player[prev_team] = prev_p ^ 1;
                        last_pass_t[prev_team] = step_t;
                    }
                    pk.active = false;
                } else {
                    const int opp_team = 1 - prev_team;
                    if (pk.pred_sot && !pk.counted_shot) {
                        teams[prev_team].shots++;
                        teams[prev_team].shots_on_target++;
                        pk.counted_shot = true;
                    } else if (pk.pred_off_target && !pk.counted_shot) {
                        teams[prev_team].shots++;
                        pk.counted_shot = true;
                    } else if (!pk.is_clearance_cand) {
                        teams[prev_team].passes_intercepted++;
                    }
                    const int goal_sign_against_opp = (prev_team == 0 ? 1 : -1);
                    const bool saved_now =
                        (ball_heading_goal_for == goal_sign_against_opp) && (pred.goal != goal_sign_against_opp);
                    if ((kick_teams_mask & (1 << opp_team)) && saved_now) {
                        teams[opp_team].saves++;
                    }
                    pk.active = false;
                }
            } else if (poss_team != -1 && kick_teams_mask == (1 << (1 - poss_team))) {
                const int opp_team = 1 - poss_team;
                const int goal_sign_against_opp = (poss_team == 0 ? 1 : -1);
                if (ball_heading_goal_for == goal_sign_against_opp && pred.goal != goal_sign_against_opp) {
                    teams[opp_team].saves++;
                }
            }

            ball_heading_goal_for = pred.goal;
            if (kick_teams_mask == 1 || kick_teams_mask == 2) {
                const int T = (kick_teams_mask == 1) ? 0 : 1;
                poss_team = T;
                const int kp = int(kicks_ev[0].a);
                const i64 ox = norm_x(g.cfg, T, pre_bx);
                const i64 kxn = norm_vx(T, post_k_bvx);
                const double spd = std::hypot(double(post_k_bvx), double(post_k_bvy));
                const int my_goal_sign = (T == 0 ? 1 : -1);
                pk.active = true;
                pk.team = T;
                pk.player = kp;
                pk.pred_sot = (pred.goal == my_goal_sign);
                pk.pred_off_target =
                    (!pk.pred_sot && spd >= 450.0 && (T == 0 ? pred.hit_right_near : pred.hit_left_near));
                pk.is_clearance_cand = (!pk.pred_sot && !pk.pred_off_target && ox <= 3500 && kxn > 0 && spd >= 500.0);
                pk.t = step_t;
                pk.body_touched_by_team = false;
                pk.counted_shot = false;
            } else {
                poss_team = -1;
                pk.active = false;
            }
        }

        // --- Process EV_TOUCH ---
        if (!touch_ev.empty()) {
            int touch_teams_mask = 0;
            for (const auto& e : touch_ev) {
                touch_teams_mask |= (1 << (int(e.a) / 2));
            }
            int post_touch_goal = 0;
            if (!reset_occurred) {
                post_touch_goal = predict_ball_detail(g.cfg, g.bx, g.by, g.bvx, g.bvy, 80).goal;
            } else if (has_goal) {
                post_touch_goal = (goal_ev.a == 0 ? 1 : -1);
            }

            if (pk.active) {
                const int prev_team = pk.team;
                if (touch_teams_mask == (1 << prev_team)) {
                    pk.body_touched_by_team = true;
                    bool mate_touched = false;
                    for (const auto& e : touch_ev) {
                        if (int(e.a) != pk.player) mate_touched = true;
                    }
                    if (mate_touched && step_t > pk.t && !has_goal) {
                        teams[prev_team].passes_completed++;
                        last_passer_player[prev_team] = pk.player;
                        last_pass_recv_player[prev_team] = pk.player ^ 1;
                        last_pass_t[prev_team] = step_t;
                        pk.active = false;
                    }
                } else if ((touch_teams_mask & (1 << (1 - prev_team))) && !has_goal) {
                    const int opp_team = 1 - prev_team;
                    const int goal_sign_for_prev = (prev_team == 0 ? 1 : -1);
                    const bool saved_now =
                        (ball_heading_goal_for == goal_sign_for_prev) && (post_touch_goal != goal_sign_for_prev);
                    if (pk.pred_sot && !pk.counted_shot) {
                        teams[prev_team].shots++;
                        teams[prev_team].shots_on_target++;
                        pk.counted_shot = true;
                    } else if (pk.pred_off_target && !pk.counted_shot) {
                        teams[prev_team].shots++;
                        pk.counted_shot = true;
                    } else if (!pk.is_clearance_cand) {
                        teams[prev_team].passes_intercepted++;
                    }
                    if (saved_now) {
                        teams[opp_team].saves++;
                    }
                    pk.active = false;
                }
            } else if (!has_goal && poss_team != -1 && touch_teams_mask == (1 << (1 - poss_team))) {
                const int opp_team = 1 - poss_team;
                const int goal_sign_for_prev = (poss_team == 0 ? 1 : -1);
                if (ball_heading_goal_for == goal_sign_for_prev && post_touch_goal != goal_sign_for_prev) {
                    teams[opp_team].saves++;
                }
            }

            if (touch_teams_mask == 1) poss_team = 0;
            else if (touch_teams_mask == 2) poss_team = 1;
            else poss_team = -1;
            ball_heading_goal_for = post_touch_goal;
        }

        // --- Record possession frame (only when one team clearly holds possession) ---
        if (poss_team == 0 || poss_team == 1) {
            teams[0].poss_total++;
            teams[1].poss_total++;
            teams[poss_team].poss_frames++;
        }

        // --- Process EV_GOAL / EV_STALL ---
        if (has_goal) {
            const int sc = int(goal_ev.a);
            const int conc = 1 - sc;
            const unsigned tmask = static_cast<unsigned>(goal_ev.e);
            const unsigned sc_mask = (sc == 0 ? 0x3u : 0xCu);
            const unsigned conc_mask = (conc == 0 ? 0x3u : 0xCu);
            const bool is_og = (tmask != 0 && (tmask & sc_mask) == 0 && (tmask & conc_mask) != 0);

            teams[sc].goals++;
            teams[conc].goals_against++;
            if (!is_og) {
                teams[sc].non_og_goals++;
                teams[conc].non_og_goals_against++;
                const bool kick_goal = (pk.active && pk.team == sc && !pk.body_touched_by_team);
                int scorer_seat = 0;
                if (kick_goal) {
                    if (!pk.counted_shot) {
                        teams[sc].shots++;
                        teams[sc].shots_on_target++;
                        pk.counted_shot = true;
                    }
                    scorer_seat = pk.player % 2;
                } else {
                    teams[sc].shots++;
                    teams[sc].shots_on_target++;
                    scorer_seat = (tmask & (1u << (2 * sc))) ? 0 : 1;
                }
                const int scorer_p = 2 * sc + scorer_seat;
                if (last_pass_recv_player[sc] == scorer_p && (step_t - last_pass_t[sc]) <= 30 &&
                    last_passer_player[sc] != scorer_p) {
                    teams[sc].assists++;
                }
            }
            reset_play_state();
        } else if (has_stall) {
            finalize_pending_kick();
            reset_play_state();
        }
    }

    void finish() { finalize_pending_kick(); }
};

void append_team_stats_json(std::ostringstream& js, const TeamMatchStats& st) {
    js << "{"
       << "\"goals\":" << st.goals << ","
       << "\"goals_against\":" << st.goals_against << ","
       << "\"non_og_goals\":" << st.non_og_goals << ","
       << "\"non_og_goals_against\":" << st.non_og_goals_against << ","
       << "\"poss_frames\":" << st.poss_frames << ","
       << "\"poss_total\":" << st.poss_total << ","
       << "\"shots\":" << st.shots << ","
       << "\"shots_on_target\":" << st.shots_on_target << ","
       << "\"passes_completed\":" << st.passes_completed << ","
       << "\"passes_attempted\":" << st.passes_attempted() << ","
       << "\"assists\":" << st.assists << ","
       << "\"saves\":" << st.saves << ","
       << "\"kicks\":" << st.kicks << "}";
}

bool analyze_replay_stream(std::istream& in, std::ostringstream& out_json, std::string& err_msg) {
    Config cfg;
    u64 seed = 0;
    int first_kick = 0;
    bool has_header = false;
    bool has_seed = false;
    std::vector<std::array<Action, N_PLAYERS>> actions;
    actions.reserve(1200);
    i64 end_a = -1, end_b = -1;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const char c0 = line[0];
        if (c0 >= '0' && c0 <= '9') {
            std::array<Action, N_PLAYERS> acts{};
            const char* s = line.c_str();
            char* p = nullptr;
            (void)std::strtoll(s, &p, 10);
            bool ok = true;
            for (int i = 0; i < N_PLAYERS; ++i) {
                while (*p && *p != '|') ++p;
                if (*p != '|') {
                    ok = false;
                    break;
                }
                ++p;
                acts[i].ax = std::strtoll(p, &p, 10);
                acts[i].ay = std::strtoll(p, &p, 10);
                acts[i].kx = std::strtoll(p, &p, 10);
                acts[i].ky = std::strtoll(p, &p, 10);
                acts[i].msg = std::strtoll(p, &p, 10);
                acts[i].ok = true;
            }
            if (ok) actions.push_back(acts);
        } else if (line.rfind("SOCCER2V2-REPLAY ", 0) == 0) {
            has_header = true;
        } else if (line.rfind("SEED ", 0) == 0) {
            seed = std::strtoull(line.c_str() + 5, nullptr, 10);
            has_seed = true;
        } else if (line.rfind("FIRST_KICK ", 0) == 0) {
            first_kick = std::atoi(line.c_str() + 11) ? 1 : 0;
        } else if (line.rfind("END ", 0) == 0) {
            long long ea = -1, eb = -1;
            if (std::sscanf(line.c_str() + 4, "%lld %lld", &ea, &eb) == 2) {
                end_a = ea;
                end_b = eb;
            }
        } else if (line.rfind("CFG ", 0) == 0) {
            std::istringstream iss(line.substr(4));
            std::string kv;
            while (iss >> kv) {
                const auto eq = kv.find('=');
                if (eq != std::string::npos) cfg.set(kv.substr(0, eq), kv.substr(eq + 1));
            }
        }
    }
    if (!has_header || !has_seed || actions.empty()) {
        err_msg = "Invalid or incomplete SOCCER2V2-REPLAY 2 input";
        return false;
    }

    Game g(cfg, seed, first_kick, true);
    MatchStatsTracker tracker;
    for (size_t ti = 0; ti < actions.size() && !g.over; ++ti) {
        const i64 step_t = g.t;
        const i64 pre_bx = g.bx;
        const i64 pre_by = g.by;
        const size_t ev_before = g.events.size();
        g.step(actions[ti].data());
        tracker.on_step(step_t, pre_bx, pre_by, g, ev_before, g.events.size());
    }
    tracker.finish();
    const bool score_match = (end_a < 0 || (g.score[0] == end_a && g.score[1] == end_b));

    out_json << "{"
             << "\"ok\":true,"
             << "\"steps\":" << g.t << ","
             << "\"score\":[" << g.score[0] << "," << g.score[1] << "],"
             << "\"score_match\":" << (score_match ? "true" : "false") << ","
             << "\"digest\":" << json_escape(g.digest()) << ","
             << "\"seats\":[{\"seat\":0,\"stats\":";
    append_team_stats_json(out_json, tracker.teams[0]);
    out_json << "},{\"seat\":1,\"stats\":";
    append_team_stats_json(out_json, tracker.teams[1]);
    out_json << "}]}";
    return true;
}

int run_analyze_replay(const std::string& path) {
    std::ostringstream out;
    std::string err;
    bool ok = false;
    if (path == "-") {
        ok = analyze_replay_stream(std::cin, out, err);
    } else {
        std::ifstream ifs(path);
        if (!ifs) {
            std::cout << "{\"ok\":false,\"error\":" << json_escape("Cannot open replay file") << "}\n";
            return 1;
        }
        ok = analyze_replay_stream(ifs, out, err);
    }
    if (!ok) {
        std::cout << "{\"ok\":false,\"error\":" << json_escape(err) << "}\n";
        return 1;
    }
    std::cout << out.str() << "\n";
    return 0;
}

int run_analyze_replay_batch() {
    std::string path;
    while (std::getline(std::cin, path)) {
        if (!path.empty() && path.back() == '\r') path.pop_back();
        if (path.empty()) continue;
        std::ostringstream out;
        std::string err;
        std::ifstream ifs(path);
        if (!ifs) {
            std::cout << "{\"ok\":false,\"path\":" << json_escape(path)
                      << ",\"error\":\"Cannot open replay file\"}\n"
                      << std::flush;
            continue;
        }
        if (analyze_replay_stream(ifs, out, err)) {
            std::cout << out.str() << "\n" << std::flush;
        } else {
            std::cout << "{\"ok\":false,\"path\":" << json_escape(path) << ",\"error\":" << json_escape(err) << "}\n"
                      << std::flush;
        }
    }
    return 0;
}

// ------------------------------------------------------------------ BotProc

struct FaultRec {
    i64 step = 0;
    std::string kind;    // timeout | invalid | crash | lost | timeout_limit | start_fail | output_limit | match_cpu_limit | oom
    std::string detail;
};

struct BotProc {
    std::string cmd;
    std::string name;
    i64 mem_mb = 1024;
    i64 stack_mb = 64;
    i64 match_cpu_ms = 15000;
    std::string cpu_cgroup;
    bool cpu_accounting_failed = false;

    bool alive_proc = false;
    bool retired = false;
    std::string status = "ok";   // ok | crash | lost | timeout_limit | start_fail | output_limit | match_cpu_limit | oom
    i64 dead_step = -1;
    int timeouts = 0;
    int invalid_count = 0;
    double first_cpu_ms = 0.0;
    double total_cpu_ms = 0.0;
    i64 max_rss_kb = 0;
    i64 early_rss_kb = 0;
    i64 late_rss_kb = 0;
    size_t stdout_bytes = 0;
    std::string stderr_buf;
    std::vector<double> step_cpu_ms;
    std::vector<int> step_wall_us;
    std::vector<FaultRec> faults;
    std::string read_buf;

#ifndef _WIN32
    pid_t pid = -1;
    int in_fd = -1;
    int out_fd = -1;
    int err_fd = -1;
    clockid_t cpu_clk{};
    bool has_cpu_clk = false;
#else
    HANDLE hProcess = nullptr;
    HANDLE hThread = nullptr;
    HANDLE hInWrite = nullptr;
    HANDLE hOutRead = nullptr;
    HANDLE hErrRead = nullptr;
#endif

    void append_stderr(const char* data, size_t len) {
        if (stderr_buf.size() >= MAX_STDERR_BYTES) return;
        size_t take = std::min(len, MAX_STDERR_BYTES - stderr_buf.size());
        stderr_buf.append(data, take);
    }

    double read_cpu_ms() {
#ifndef _WIN32
        if (!cpu_cgroup.empty()) {
            std::ifstream stat(cpu_cgroup + "/cpu.stat");
            std::string key;
            i64 value = 0;
            while (stat >> key >> value)
                if (key == "usage_usec") return double(value) / 1000.0;
            cpu_accounting_failed = true;
            return total_cpu_ms;
        }
        if (pid <= 0) return total_cpu_ms;
        if (!has_cpu_clk) {
            if (clock_getcpuclockid(pid, &cpu_clk) == 0) has_cpu_clk = true;
        }
        if (has_cpu_clk) {
            struct timespec ts{};
            if (clock_gettime(cpu_clk, &ts) == 0) {
                return double(ts.tv_sec) * 1000.0 + double(ts.tv_nsec) / 1e6;
            }
        }
        return total_cpu_ms;
#else
        if (!hProcess) return total_cpu_ms;
        ULONG64 cycles = 0;
        const double per_ms = win_cycles_per_ms();
        if (per_ms > 0.0 && QueryProcessCycleTime(hProcess, &cycles)) return double(cycles) / per_ms;
        FILETIME ct{}, et{}, kt{}, ut{};
        if (GetProcessTimes(hProcess, &ct, &et, &kt, &ut)) {
            auto to_ms = [](FILETIME f) {
                u64 v = (u64(f.dwHighDateTime) << 32) | f.dwLowDateTime;
                return double(v) / 10000.0;
            };
            return to_ms(kt) + to_ms(ut);
        }
        return total_cpu_ms;
#endif
    }

    i64 sample_rss_kb() {
#ifndef _WIN32
        if (!cpu_cgroup.empty()) {
            i64 current = 0, peak = 0;
            std::ifstream(cpu_cgroup + "/memory.current") >> current;
            std::ifstream(cpu_cgroup + "/memory.peak") >> peak;
            max_rss_kb = std::max(max_rss_kb, std::max(peak, current) / 1024);
            return current / 1024;
        }
        if (pid <= 0) return 0;
        std::string path = "/proc/" + std::to_string(pid) + "/status";
        std::ifstream ifs(path);
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.compare(0, 6, "VmRSS:") == 0) {
                i64 kb = 0;
                if (std::sscanf(line.c_str() + 6, "%lld", &kb) == 1) {
                    if (kb > max_rss_kb) max_rss_kb = kb;
                    return kb;
                }
            }
        }
        return 0;
#else
        return 0;
#endif
    }

    bool sandbox_oom() const {
#ifndef _WIN32
        if (!cpu_cgroup.empty()) {
            std::ifstream events(cpu_cgroup + "/memory.events");
            std::string key;
            i64 count = 0;
            while (events >> key >> count)
                if (key == "oom_kill") return count > 0;
        }
#endif
        return false;
    }

    bool start() {
#ifndef _WIN32
        auto args = split_cmd(cmd);
        if (args.empty()) return false;
        int p_in[2], p_out[2], p_err[2];
        if (pipe(p_in) != 0) return false;
        if (pipe(p_out) != 0) { close(p_in[0]); close(p_in[1]); return false; }
        if (pipe(p_err) != 0) { close(p_in[0]); close(p_in[1]); close(p_out[0]); close(p_out[1]); return false; }

        pid_t child = fork();
        if (child < 0) {
            close(p_in[0]); close(p_in[1]); close(p_out[0]); close(p_out[1]); close(p_err[0]); close(p_err[1]);
            return false;
        }
        if (child == 0) {
            dup2(p_in[0], STDIN_FILENO);
            dup2(p_out[1], STDOUT_FILENO);
            dup2(p_err[1], STDERR_FILENO);
            close(p_in[0]); close(p_in[1]);
            close(p_out[0]); close(p_out[1]);
            close(p_err[0]); close(p_err[1]);
            for (int fd = 3; fd < 256; ++fd) close(fd);

            (void)prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
            (void)prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);

            auto set_lim = [](int res, rlim_t soft, rlim_t hard) {
                struct rlimit rl{soft, hard};
                (void)setrlimit(res, &rl);
            };
            const rlim_t mem_bytes = static_cast<rlim_t>(std::max<i64>(64, mem_mb)) * 1024ULL * 1024ULL;
            const rlim_t stack_bytes = static_cast<rlim_t>(std::max<i64>(8, stack_mb)) * 1024ULL * 1024ULL;
            const rlim_t cpu_secs = static_cast<rlim_t>(std::max<i64>(5, (match_cpu_ms + 999) / 1000 + 5));
            set_lim(RLIMIT_AS, mem_bytes, mem_bytes);
            set_lim(RLIMIT_STACK, stack_bytes, stack_bytes);
            set_lim(RLIMIT_CORE, 0, 0);
            if (cpu_cgroup.empty()) set_lim(RLIMIT_FSIZE, 0, 0);
            set_lim(RLIMIT_CPU, cpu_secs, cpu_secs);
            set_lim(RLIMIT_NOFILE, 64, 64);

            std::vector<char*> argv;
            for (auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
            argv.push_back(nullptr);
            char* clean_env[] = {
                const_cast<char*>("PATH=/usr/bin:/bin"),
                const_cast<char*>("LANG=C.UTF-8"),
                nullptr
            };
            execve(argv[0], argv.data(), clean_env);
            _exit(127);
        }

        close(p_in[0]);
        close(p_out[1]);
        close(p_err[1]);
        in_fd = p_in[1];
        out_fd = p_out[0];
        err_fd = p_err[0];
        fcntl(in_fd, F_SETFL, O_NONBLOCK);
        fcntl(out_fd, F_SETFL, O_NONBLOCK);
        fcntl(err_fd, F_SETFL, O_NONBLOCK);
        pid = child;
        alive_proc = true;
        if (clock_getcpuclockid(pid, &cpu_clk) == 0) has_cpu_clk = true;
        return true;
#else
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;
        HANDLE inR = nullptr, inW = nullptr, outR = nullptr, outW = nullptr, errR = nullptr, errW = nullptr;
        if (!CreatePipe(&inR, &inW, &sa, 0) || !CreatePipe(&outR, &outW, &sa, 0) || !CreatePipe(&errR, &errW, &sa, 0)) {
            return false;
        }
        SetHandleInformation(inW, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(outR, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(errR, HANDLE_FLAG_INHERIT, 0);

        STARTUPINFOA si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = inR;
        si.hStdOutput = outW;
        si.hStdError = errW;

        PROCESS_INFORMATION pi{};
        std::string mutable_cmd = cmd;
        BOOL ok = CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
        CloseHandle(inR);
        CloseHandle(outW);
        CloseHandle(errW);
        if (!ok) {
            CloseHandle(inW);
            CloseHandle(outR);
            CloseHandle(errR);
            return false;
        }
        hProcess = pi.hProcess;
        hThread = pi.hThread;
        hInWrite = inW;
        hOutRead = outR;
        hErrRead = errR;
        alive_proc = true;
        return true;
#endif
    }

    bool write_all(const std::string& data, double deadline) {
        if (!alive_proc) return false;
#ifndef _WIN32
        const char* p = data.data();
        size_t left = data.size();
        while (left > 0) {
            if (now_wall_ms() >= deadline) return false;
            ssize_t n = ::write(in_fd, p, left);
            if (n < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    if (!cpu_cgroup.empty() && read_cpu_ms() > match_cpu_ms) return false;
                    drain_stderr_nonblock();
                    struct pollfd wait_pipe{in_fd, POLLOUT, 0};
                    ::poll(&wait_pipe, 1, 5);
                    continue;
                }
                return false;
            }
            p += n;
            left -= static_cast<size_t>(n);
        }
        return true;
#else
        (void)deadline;
        const char* p = data.data();
        size_t left = data.size();
        while (left > 0) {
            DWORD written = 0;
            if (!WriteFile(hInWrite, p, static_cast<DWORD>(left), &written, nullptr) || written == 0) return false;
            p += written;
            left -= written;
        }
        return true;
#endif
    }

    void drain_stderr_nonblock() {
#ifndef _WIN32
        if (err_fd < 0) return;
        char buf[1024];
        for (int reads = 0; reads < 16; ++reads) {
            ssize_t n = ::read(err_fd, buf, sizeof(buf));
            if (n > 0) append_stderr(buf, static_cast<size_t>(n));
            else {
                if (n == 0) { close(err_fd); err_fd = -1; }
                break;
            }
        }
#else
        if (!hErrRead) return;
        for (;;) {
            DWORD avail = 0;
            if (!PeekNamedPipe(hErrRead, nullptr, 0, nullptr, &avail, nullptr) || avail == 0) break;
            char buf[1024];
            DWORD got = 0;
            if (!ReadFile(hErrRead, buf, std::min<DWORD>(avail, sizeof(buf)), &got, nullptr) || got == 0) break;
            append_stderr(buf, got);
        }
#endif
    }

    enum class ReadStatus { OK, TIMEOUT_WALL, EOF_CRASH, OUTPUT_LIMIT, CPU_LIMIT };

    ReadStatus read_nonempty_line(std::string& line, double deadline) {
#ifdef _WIN32
        const double wait_t0 = now_wall_ms();
#endif
        for (;;) {
            auto pos = read_buf.find('\n');
            if (pos != std::string::npos) {
                size_t reply_bytes = pos;
                if (pos > 0 && read_buf[pos - 1] == '\r') --reply_bytes;
                if (reply_bytes > MAX_LINE_BYTES) return ReadStatus::OUTPUT_LIMIT;
                std::string cand = read_buf.substr(0, reply_bytes);
                read_buf.erase(0, pos + 1);
                if (is_blank_line(cand)) continue;  // RULES.md: 空行忽略
                line = std::move(cand);
                return ReadStatus::OK;
            }
            bool possible_crlf = read_buf.size() == MAX_LINE_BYTES + 1 && read_buf.back() == '\r';
            if (read_buf.size() > MAX_LINE_BYTES && !possible_crlf) return ReadStatus::OUTPUT_LIMIT;
            double rem = deadline - now_wall_ms();
            if (rem <= 0.0) return ReadStatus::TIMEOUT_WALL;
#ifndef _WIN32
            if (!cpu_cgroup.empty() && read_cpu_ms() > match_cpu_ms) return ReadStatus::CPU_LIMIT;
            struct pollfd pfds[2]{};
            pfds[0].fd = out_fd;
            pfds[0].events = POLLIN;
            pfds[1].fd = err_fd;
            pfds[1].events = POLLIN;
            int wait_ms = std::max(1, static_cast<int>(std::min(rem, 5.0)));
            int rc = ::poll(pfds, err_fd >= 0 ? 2 : 1, wait_ms);
            if (rc < 0) {
                if (errno == EINTR) continue;
                return ReadStatus::EOF_CRASH;
            }
            if (err_fd >= 0 && (pfds[1].revents & (POLLIN | POLLHUP))) drain_stderr_nonblock();
            if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
                char buf[2048];
                ssize_t n = ::read(out_fd, buf, sizeof(buf));
                if (n > 0) {
                    stdout_bytes += static_cast<size_t>(n);
                    if (stdout_bytes > MAX_STDOUT_TOTAL) return ReadStatus::OUTPUT_LIMIT;
                    read_buf.append(buf, static_cast<size_t>(n));
                } else if (n == 0) {
                    drain_stderr_nonblock();
                    return ReadStatus::EOF_CRASH;
                } else if (errno != EAGAIN && errno != EWOULDBLOCK) {
                    return ReadStatus::EOF_CRASH;
                }
            }
#else
            drain_stderr_nonblock();
            DWORD avail = 0;
            if (!PeekNamedPipe(hOutRead, nullptr, 0, nullptr, &avail, nullptr)) {
                return ReadStatus::EOF_CRASH;
            }
            if (avail > 0) {
                char buf[2048];
                DWORD got = 0;
                if (!ReadFile(hOutRead, buf, std::min<DWORD>(avail, sizeof(buf)), &got, nullptr) || got == 0) {
                    return ReadStatus::EOF_CRASH;
                }
                stdout_bytes += got;
                if (stdout_bytes > MAX_STDOUT_TOTAL) return ReadStatus::OUTPUT_LIMIT;
                read_buf.append(buf, got);
            } else {
                DWORD wr = WaitForSingleObject(hProcess, 0);
                if (wr == WAIT_OBJECT_0) {
                    if (!PeekNamedPipe(hOutRead, nullptr, 0, nullptr, &avail, nullptr) || avail == 0) {
                        drain_stderr_nonblock();
                        return ReadStatus::EOF_CRASH;
                    }
                } else {
                    if (now_wall_ms() - wait_t0 < 12.0) {
                        SwitchToThread();
                    } else {
                        Sleep(1);
                    }
                }
            }
#endif
        }
    }

    void kill_and_reap() {
        if (!alive_proc) return;
        drain_stderr_nonblock();
#ifndef _WIN32
        if (!cpu_cgroup.empty()) {
            std::ofstream kill_group(cpu_cgroup + "/cgroup.kill");
            kill_group << "1";
        }
        if (in_fd >= 0) { close(in_fd); in_fd = -1; }
        if (pid > 0) {
            kill(pid, SIGKILL);
            int st = 0;
            while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
            pid = -1;
        }
        drain_stderr_nonblock();
        if (out_fd >= 0) { close(out_fd); out_fd = -1; }
        if (err_fd >= 0) { close(err_fd); err_fd = -1; }
#else
        if (hInWrite) { CloseHandle(hInWrite); hInWrite = nullptr; }
        if (hProcess) {
            TerminateProcess(hProcess, 1);
            WaitForSingleObject(hProcess, 500);
            CloseHandle(hProcess);
            hProcess = nullptr;
        }
        if (hThread) { CloseHandle(hThread); hThread = nullptr; }
        drain_stderr_nonblock();
        if (hOutRead) { CloseHandle(hOutRead); hOutRead = nullptr; }
        if (hErrRead) { CloseHandle(hErrRead); hErrRead = nullptr; }
#endif
        alive_proc = false;
    }

    void retire(i64 step_t, const std::string& reason, const std::string& detail) {
        if (retired) return;
        retired = true;
        status = reason;
        dead_step = step_t;
        faults.push_back({step_t, reason, detail});
        kill_and_reap();
    }

    ~BotProc() { kill_and_reap(); }
};

int run_calib_bench() {
    Config cf;
    cf.steps = 50000;
    Game g(cf, 20261203ULL, 0, false);
    Action acts[N_PLAYERS]{};
    const double w0 = now_wall_ms();
    constexpr int NSTEPS = 50000;
    for (int s = 0; s < NSTEPS; ++s) {
        if (g.over) g = Game(cf, 20261203ULL + static_cast<u64>(s), s & 1, false);
        for (int p = 0; p < N_PLAYERS; ++p) {
            Obs o = g.observe(p);
            acts[p].ax = o.bx - o.pl[0].x;
            acts[p].ay = o.by - o.pl[0].y;
            acts[p].kx = (s % 7 == p) ? (cf.w - o.bx) : 0;
            acts[p].ky = (s % 7 == p) ? (cf.h / 2 - o.by) : 0;
            acts[p].msg = (s + p) & 255;
            acts[p].ok = true;
        }
        g.step(acts);
    }
    const double wall_ms = now_wall_ms() - w0;
    const double factor = std::max(0.25, wall_ms / REF_BENCH_MS);
    std::cout << "{\"ok\":true,\"engine_version\":\"soccer2v2-v2\",\"steps\":" << NSTEPS
              << ",\"wall_ms\":" << wall_ms << ",\"ref_ms\":" << REF_BENCH_MS
              << ",\"cpu_factor\":" << factor << ",\"digest\":" << json_escape(g.digest()) << "}\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);
#endif
    bool calib_bench = false;
    bool trace_wall = false;
    bool analyze_batch = false;
    std::string analyze_replay_path;
    std::string replay_path;
    std::string result_path;
    std::string map_id = "stadium";
    u64 seed = 1;
    int first_kick = 0;
    i64 max_steps = 1200;
    i64 step_ms = 10;
    i64 first_ms = 1000;
    i64 step_wall_ms = 1000;
    i64 first_wall_ms = 5000;
    i64 max_timeouts = 30;
    i64 match_cpu_ms = 15000;
    i64 match_wall_ms = 60000;
    i64 mem_mb = 1024;
    i64 stack_mb = 64;
    int retire_player = -1;
    i64 retire_step = -1;
    std::vector<std::string> bot_cmds;
    std::vector<std::string> bot_names;
    std::vector<std::string> bot_cgroups;
    std::vector<std::string> team_names;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--calib-bench") calib_bench = true;
        else if (a == "--trace-wall") trace_wall = true;
        else if (a == "--analyze-replay") analyze_replay_path = need("--analyze-replay");
        else if (a == "--analyze-replay-batch") analyze_batch = true;
        else if (a == "--map-id") map_id = need("--map-id");
        else if (a == "--replay") replay_path = need("--replay");
        else if (a == "--result") result_path = need("--result");
        else if (a == "--seed") seed = std::strtoull(need("--seed").c_str(), nullptr, 10);
        else if (a == "--first-kick") first_kick = std::atoi(need("--first-kick").c_str()) ? 1 : 0;
        else if (a == "--steps") max_steps = std::strtoll(need("--steps").c_str(), nullptr, 10);
        else if (a == "--step-ms") step_ms = std::strtoll(need("--step-ms").c_str(), nullptr, 10);
        else if (a == "--first-ms") first_ms = std::strtoll(need("--first-ms").c_str(), nullptr, 10);
        else if (a == "--step-wall-ms") step_wall_ms = std::strtoll(need("--step-wall-ms").c_str(), nullptr, 10);
        else if (a == "--first-wall-ms") first_wall_ms = std::strtoll(need("--first-wall-ms").c_str(), nullptr, 10);
        else if (a == "--max-timeouts") max_timeouts = std::strtoll(need("--max-timeouts").c_str(), nullptr, 10);
        else if (a == "--match-cpu-ms") match_cpu_ms = std::strtoll(need("--match-cpu-ms").c_str(), nullptr, 10);
        else if (a == "--match-wall-ms") match_wall_ms = std::strtoll(need("--match-wall-ms").c_str(), nullptr, 10);
        else if (a == "--mem-mb") mem_mb = std::strtoll(need("--mem-mb").c_str(), nullptr, 10);
        else if (a == "--stack-mb") stack_mb = std::strtoll(need("--stack-mb").c_str(), nullptr, 10);
        else if (a == "--bot") bot_cmds.push_back(need("--bot"));
        else if (a == "--name") bot_names.push_back(need("--name"));
        else if (a == "--team-name") team_names.push_back(need("--team-name"));
        else if (a == "--cpu-cgroup") bot_cgroups.push_back(need("--cpu-cgroup"));
        else if (a == "--retire-player") {
            std::string spec = need("--retire-player");
            auto at = spec.find('@');
            if (at != std::string::npos) {
                retire_player = std::atoi(spec.substr(0, at).c_str());
                retire_step = std::strtoll(spec.substr(at + 1).c_str(), nullptr, 10);
            }
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }

    if (calib_bench) return run_calib_bench();
    if (analyze_batch) return run_analyze_replay_batch();
    if (!analyze_replay_path.empty()) return run_analyze_replay(analyze_replay_path);

    if (bot_cmds.size() != N_PLAYERS) {
        std::cerr << "Expected 4 --bot arguments (A1, A2, B1, B2), got " << bot_cmds.size() << "\n";
        return 2;
    }
    if (!bot_cgroups.empty() && bot_cgroups.size() != N_PLAYERS) {
        std::cerr << "Supply 0 or 4 --cpu-cgroup arguments\n";
        return 2;
    }

    Config cf;
    if (max_steps > 0) cf.steps = max_steps;

    std::vector<std::unique_ptr<BotProc>> bots;
    bots.reserve(N_PLAYERS);
    for (int p = 0; p < N_PLAYERS; ++p) {
        auto bp = std::make_unique<BotProc>();
        bp->cmd = bot_cmds[p];
        bp->name = (p < static_cast<int>(bot_names.size()) && !bot_names[p].empty())
                       ? bot_names[p]
                       : ("p" + std::to_string(p));
        if (!bot_cgroups.empty()) bp->cpu_cgroup = bot_cgroups[p];
        bp->mem_mb = mem_mb;
        bp->stack_mb = stack_mb;
        bp->match_cpu_ms = match_cpu_ms;
        bots.push_back(std::move(bp));
    }

    std::string tname[2];
    tname[0] = (!team_names.empty() && !team_names[0].empty()) ? team_names[0] : bots[0]->name;
    tname[1] = (team_names.size() >= 2 && !team_names[1].empty()) ? team_names[1] : bots[2]->name;

    Game g(cf, seed, first_kick, true);

    const bool want_replay = !replay_path.empty();
    std::string rep;
    if (want_replay) {
        rep.reserve(1 << 19);
        rep += "SOCCER2V2-REPLAY 2\nCFG " + cf.cfg_line() + "\nSEED " + std::to_string(seed) +
               "\nFIRST_KICK " + std::to_string(first_kick) + "\n";
        for (int p = 0; p < N_PLAYERS; ++p) {
            rep += "PLAYER " + std::to_string(p) + " " + (p < 2 ? "A" : "B") + " " +
                   std::to_string(p % 2 + 1) + " " + sanitize_replay_name(bots[p]->name) + "\n";
        }
        rep += "LIMITS " + num3(double(step_ms)) + " " + num3(double(first_ms)) + "\n";
        rep += "STEPS " + std::to_string(cf.steps) + "\n";
    }

    size_t ev_done = 0;
    if (want_replay) {
        for (; ev_done < g.events.size(); ++ev_done) {
            const std::string s = fmt_event(g.events[ev_done]);
            if (!s.empty()) rep += s + "\n";
        }
    }

    const double match_t0 = now_wall_ms();
    const double match_deadline = match_t0 + double(match_wall_ms);

    // Spawn 4 player processes and send protocol headers
    for (int p = 0; p < N_PLAYERS; ++p) {
        if (!bots[p]->start()) {
            bots[p]->retire(0, "start_fail", "Failed to start bot process");
            continue;
        }
        const std::string hdr = soccer::protocol_header(cf, p % 2, step_ms, first_ms);
        if (!bots[p]->write_all(hdr, std::min(match_deadline, now_wall_ms() + double(first_wall_ms)))) {
            bots[p]->retire(0, "header_write_failed", "Pipe closed during header");
        }
    }

    size_t fault_done[N_PLAYERS] = {0, 0, 0, 0};
    struct GoalRec {
        i64 step;
        int team;
        int scorer;
        i64 sa;
        i64 sb;
    };
    std::vector<GoalRec> goal_recs;
    MatchStatsTracker stats_tracker;

    bool match_wall_exceeded = false;
    while (!g.over) {
        const i64 step_t = g.t;
        if (now_wall_ms() >= match_deadline) {
            match_wall_exceeded = true;
            break;
        }
        if (want_replay) rep += state_line(g) + "\n";

        if (retire_player >= 0 && retire_player < N_PLAYERS && step_t == retire_step && !bots[retire_player]->retired) {
            bots[retire_player]->retire(step_t, "injected_retire", "Injected preflight retire");
        }

        Action acts[N_PLAYERS]{};
        // Strictly serial per player inside each step to prevent intra-slot CPU contention
        for (int p = 0; p < N_PLAYERS; ++p) {
            BotProc& bp = *bots[p];
            if (bp.retired) {
                acts[p] = Action();
                acts[p].ok = true;  // retired players execute 0 0 0 0 0 cleanly without incrementing invalid
                continue;
            }
            const Obs ob = g.observe(p);
            const std::string obs_txt = soccer::protocol_step(ob);
            const double cpu_before = (step_t == 0) ? 0.0 : bp.read_cpu_ms();
            const double wall_before = now_wall_ms();
            const double wlim = (step_t == 0) ? double(first_wall_ms) : double(step_wall_ms);
            const double deadline = std::min(match_deadline, wall_before + wlim);
            if (!bp.write_all(obs_txt, deadline)) {
                if (bp.read_cpu_ms() > double(match_cpu_ms)) {
                    bp.retire(step_t, "match_cpu_limit", "Total match CPU budget exceeded");
                } else if (now_wall_ms() >= deadline) {
                    bp.retire(step_t, "lost", "Step wall timeout during input write");
                } else {
                    bp.retire(step_t, "crash", "Pipe closed during observation write");
                }
                acts[p] = Action();
                continue;
            }

            std::string reply;
            const double clim = (step_t == 0) ? double(first_ms) : double(step_ms);
            auto rs = bp.read_nonempty_line(reply, deadline);
            const double cpu_after = bp.read_cpu_ms();
            const double wall_dt = now_wall_ms() - wall_before;
            if (trace_wall) bp.step_wall_us.push_back(static_cast<int>(std::llround(wall_dt * 1000.0)));
            double step_cpu = cpu_after - cpu_before;
            if (step_cpu < 0.0) step_cpu = wall_dt;
            bp.total_cpu_ms = std::max(bp.total_cpu_ms + step_cpu, cpu_after);
            if (step_t == 0) bp.first_cpu_ms = step_cpu;
            bp.step_cpu_ms.push_back(step_cpu);

            if (step_t == 0 || step_t % 40 == 0) {
                i64 rss = bp.sample_rss_kb();
                if (step_t <= 80 && rss > bp.early_rss_kb) bp.early_rss_kb = rss;
                if (step_t >= 200 && rss > bp.late_rss_kb) bp.late_rss_kb = rss;
                if (rss > mem_mb * 1024) {
                    bp.retire(step_t, "oom", "Memory limit exceeded");
                    acts[p] = Action();
                    continue;
                }
            }

            if (rs == BotProc::ReadStatus::EOF_CRASH) {
                const std::string reason = bp.sandbox_oom() ? "oom" : "crash";
                bp.retire(step_t, reason, "Process ended before returning an action");
                acts[p] = Action();
                continue;
            }
            if (rs == BotProc::ReadStatus::OUTPUT_LIMIT) {
                bp.retire(step_t, "output_limit", "Stdout line or total volume exceeded limit");
                acts[p] = Action();
                continue;
            }
            if (rs == BotProc::ReadStatus::TIMEOUT_WALL) {
                bp.retire(step_t, "lost", "Step wall timeout exceeded");
                acts[p] = Action();
                continue;
            }
            if (rs == BotProc::ReadStatus::CPU_LIMIT || bp.total_cpu_ms > double(match_cpu_ms)) {
                bp.retire(step_t, "match_cpu_limit", "Total match CPU budget exceeded");
                acts[p] = Action();
                continue;
            }

            if (step_cpu > clim) {
                ++bp.timeouts;
                char msg[96];
                std::snprintf(msg, sizeof(msg), "%.1fms > %.1fms", step_cpu, clim);
                bp.faults.push_back({step_t, "timeout", msg});
                acts[p] = Action();
                if (max_timeouts > 0 && bp.timeouts >= max_timeouts) {
                    bp.retire(step_t, "timeout_limit", "Reached max timeout limit");
                }
                continue;
            }

            Action parsed = soccer::parse_action(reply);
            if (!parsed.ok) {
                ++bp.invalid_count;
                bp.faults.push_back({step_t, "invalid", reply.substr(0, 64)});
                acts[p] = Action();
                acts[p].ok = false;
            } else {
                acts[p] = parsed;
            }
        }

        if (now_wall_ms() >= match_deadline) {
            match_wall_exceeded = true;
            break;
        }

        i64 shown[N_PLAYERS][5];
        for (int p = 0; p < N_PLAYERS; ++p) {
            const Action& a = acts[p];
            const bool ok = a.ok && Game::action_in_range(a);
            i64 m = ok ? a.msg : 0;
            if (cf.msg_max < 0 || m < 0 || m > cf.msg_max) m = 0;
            shown[p][0] = ok ? a.ax : 0;
            shown[p][1] = ok ? a.ay : 0;
            shown[p][2] = ok ? a.kx : 0;
            shown[p][3] = ok ? a.ky : 0;
            shown[p][4] = m;
        }

        const i64 pre_bx = g.bx;
        const i64 pre_by = g.by;
        const size_t ev_before = g.events.size();
        g.step(acts);
        stats_tracker.on_step(step_t, pre_bx, pre_by, g, ev_before, g.events.size());

        for (size_t ei = ev_before; ei < g.events.size(); ++ei) {
            const Event& ev = g.events[ei];
            if (ev.type == soccer::EV_GOAL) {
                goal_recs.push_back({ev.t, int(ev.a), int(ev.b), ev.c, ev.d});
            }
        }

        if (want_replay) {
            std::string ln = std::to_string(step_t);
            for (int p = 0; p < N_PLAYERS; ++p) {
                ln += " |";
                for (int k = 0; k < 5; ++k) ln += " " + std::to_string(shown[p][k]);
            }
            rep += ln + "\n";
            for (; ev_done < g.events.size(); ++ev_done) {
                const std::string s = fmt_event(g.events[ev_done]);
                if (!s.empty()) rep += s + "\n";
            }
            for (int p = 0; p < N_PLAYERS; ++p) {
                const auto& F = bots[p]->faults;
                for (; fault_done[p] < F.size(); ++fault_done[p]) {
                    // Public replay fault lines never expose raw stdout or exact microsecond internals
                    rep += "F " + std::to_string(F[fault_done[p]].step) + " " + std::to_string(p) + " " +
                           F[fault_done[p]].kind + " " + F[fault_done[p]].kind + "\n";
                }
            }
        }
    }

    for (int p = 0; p < N_PLAYERS; ++p) bots[p]->kill_and_reap();
    stats_tracker.finish();
    for (const auto& bot : bots) {
        if (bot->cpu_accounting_failed) {
            std::cerr << "Could not measure sandbox CPU usage\n";
            return 2;
        }
    }

    if (want_replay) {
        rep += state_line(g) + "\n";
        rep += "END " + std::to_string(g.score[0]) + " " + std::to_string(g.score[1]) + " " + g.digest() + "\n";
        std::ofstream ofs(replay_path, std::ios::binary);
        if (!ofs) {
            std::cerr << "Failed to write replay file: " << replay_path << "\n";
            return 3;
        }
        ofs.write(rep.data(), static_cast<std::streamsize>(rep.size()));
        if (!ofs) {
            std::cerr << "Failed to flush replay file: " << replay_path << "\n";
            return 3;
        }
    }

    const double total_wall_ms = now_wall_ms() - match_t0;
    const int winner = (g.score[0] > g.score[1]) ? 0 : ((g.score[1] > g.score[0]) ? 1 : -1);
    const char* end_reason = match_wall_exceeded ? "match_wall_limit" : "time_up";

    struct PlayerStats {
        double p50 = 0.0;
        double p99 = 0.0;
        double max_ms = 0.0;
    };
    PlayerStats pstats[N_PLAYERS];
    for (int p = 0; p < N_PLAYERS; ++p) {
        const BotProc& bp = *bots[p];
        // Keep sub-0.1 ms samples in the summaries. The private chart still uses tenths of a millisecond.
        std::vector<double> regular;
        if (bp.step_cpu_ms.size() > 1) {
            regular.assign(bp.step_cpu_ms.begin() + 1, bp.step_cpu_ms.end());
            std::sort(regular.begin(), regular.end());
        }
        pstats[p].p50 = percentile_ms(regular, 0.50);
        pstats[p].p99 = percentile_ms(regular, 0.99);
        pstats[p].max_ms = regular.empty() ? bp.first_cpu_ms : regular.back();
    }

    std::ostringstream js;
    js << "{"
       << "\"ok\":true,"
       << "\"engine_version\":\"soccer2v2-v2\","
       << "\"mode\":0,"
       << "\"map_id\":" << json_escape(map_id) << ","
       << "\"seed\":" << seed << ","
       << "\"first_kick\":" << first_kick << ","
       << "\"steps\":" << g.t << ","
       << "\"winner\":" << winner << ","
       << "\"end_reason\":" << json_escape(end_reason) << ","
       << "\"digest\":" << json_escape(g.digest()) << ","
       << "\"wall_ms\":" << total_wall_ms << ","
       << "\"effective_step_ms\":" << step_ms << ","
       << "\"score\":[" << g.score[0] << "," << g.score[1] << "],"
       << "\"stalls\":" << g.stalls << ","
       << "\"goals\":[";
    for (size_t i = 0; i < goal_recs.size(); ++i) {
        if (i > 0) js << ",";
        js << "{\"step\":" << goal_recs[i].step
           << ",\"team\":" << goal_recs[i].team
           << ",\"scorer\":" << goal_recs[i].scorer
           << ",\"score\":[" << goal_recs[i].sa << "," << goal_recs[i].sb << "]}";
    }
    js << "],\"seats\":[";

    for (int team = 0; team < 2; ++team) {
        if (team > 0) js << ",";
        const int p0 = team * 2;
        const int p1 = team * 2 + 1;
        const BotProc& b0 = *bots[p0];
        const BotProc& b1 = *bots[p1];

        const i64 team_goals = g.score[team];
        const i64 team_kicks = g.kicks[p0] + g.kicks[p1];
        const bool team_retired = b0.retired || b1.retired;
        std::string team_retire_reason;
        if (b0.retired) team_retire_reason = b0.status;
        else if (b1.retired) team_retire_reason = b1.status;

        const double team_first_ms = std::max(b0.first_cpu_ms, b1.first_cpu_ms);
        const double team_total_ms = b0.total_cpu_ms + b1.total_cpu_ms;
        const double team_p50 = std::max(pstats[p0].p50, pstats[p1].p50);
        const double team_p99 = std::max(pstats[p0].p99, pstats[p1].p99);
        const double team_max = std::max(pstats[p0].max_ms, pstats[p1].max_ms);
        const i64 team_rss = std::max(b0.max_rss_kb, b1.max_rss_kb);
        const i64 team_early_rss = std::max(b0.early_rss_kb, b1.early_rss_kb);
        const i64 team_late_rss = std::max(b0.late_rss_kb, b1.late_rss_kb);

        std::string combined_stderr;
        if (!b0.stderr_buf.empty()) combined_stderr += "[p" + std::to_string(p0) + "] " + b0.stderr_buf;
        if (!b1.stderr_buf.empty()) {
            if (!combined_stderr.empty()) combined_stderr += "\n";
            combined_stderr += "[p" + std::to_string(p1) + "] " + b1.stderr_buf;
        }
        if (combined_stderr.size() > MAX_STDERR_BYTES) combined_stderr.resize(MAX_STDERR_BYTES);

        const size_t max_len = std::max(b0.step_cpu_ms.size(), b1.step_cpu_ms.size());

        js << "{"
           << "\"seat\":" << team << ","
           << "\"name\":" << json_escape(tname[team]) << ","
           << "\"goals\":" << team_goals << ","
           << "\"kills\":" << team_goals << ","
           << "\"kicks\":" << team_kicks << ","
           << "\"stats\":";
        append_team_stats_json(js, stats_tracker.teams[team]);
        js << ","
           << "\"alive\":" << (team_retired ? 0 : 1) << ","
           << "\"retired\":" << (team_retired ? "true" : "false") << ","
           << "\"retire_reason\":" << json_escape(team_retire_reason) << ","
           << "\"first_cpu_ms\":" << team_first_ms << ","
           << "\"total_cpu_ms\":" << team_total_ms << ","
           << "\"p50_step_ms\":" << team_p50 << ","
           << "\"p99_step_ms\":" << team_p99 << ","
           << "\"max_step_ms\":" << team_max << ","
           << "\"max_rss_kb\":" << team_rss << ","
           << "\"early_rss_kb\":" << team_early_rss << ","
           << "\"late_rss_kb\":" << team_late_rss << ","
           << "\"faults\":[";
        bool first_f = true;
        for (int p : {p0, p1}) {
            for (const auto& f : bots[p]->faults) {
                if (!first_f) js << ",";
                first_f = false;
                js << "[" << f.step << "," << json_escape(f.kind) << ","
                   << json_escape("p" + std::to_string(p) + ": " + f.detail) << "]";
            }
        }
        js << "],\"step_cpu_ms_x10\":[";
        for (size_t si = 0; si < max_len; ++si) {
            if (si > 0) js << ",";
            const double v0 = si < b0.step_cpu_ms.size() ? b0.step_cpu_ms[si] : 0.0;
            const double v1 = si < b1.step_cpu_ms.size() ? b1.step_cpu_ms[si] : 0.0;
            js << std::llround(std::max(v0, v1) * 10.0);
        }
        js << "],\"stderr\":" << json_escape(combined_stderr) << ",\"players\":[";
        for (int slot = 0; slot < 2; ++slot) {
            if (slot > 0) js << ",";
            const int p = team * 2 + slot;
            const BotProc& bp = *bots[p];
            js << "{"
               << "\"slot\":" << slot << ","
               << "\"player_idx\":" << p << ","
               << "\"name\":" << json_escape(bp.name) << ","
               << "\"kicks\":" << g.kicks[p] << ","
               << "\"status\":" << json_escape(bp.status) << ","
               << "\"dead_step\":" << bp.dead_step << ","
               << "\"retired\":" << (bp.retired ? "true" : "false") << ","
               << "\"retire_reason\":" << json_escape(bp.retired ? bp.status : "") << ","
               << "\"timeouts\":" << bp.timeouts << ","
               << "\"invalid\":" << bp.invalid_count << ","
               << "\"first_cpu_ms\":" << bp.first_cpu_ms << ","
               << "\"total_cpu_ms\":" << bp.total_cpu_ms << ","
               << "\"p50_step_ms\":" << pstats[p].p50 << ","
               << "\"p99_step_ms\":" << pstats[p].p99 << ","
               << "\"max_step_ms\":" << pstats[p].max_ms << ","
               << "\"max_rss_kb\":" << bp.max_rss_kb << ","
               << "\"faults\":[";
            for (size_t fi = 0; fi < bp.faults.size(); ++fi) {
                if (fi > 0) js << ",";
                js << "[" << bp.faults[fi].step << "," << json_escape(bp.faults[fi].kind) << ","
                   << json_escape(bp.faults[fi].detail) << "]";
            }
            js << "],\"step_cpu_ms_x10\":[";
            for (size_t si = 0; si < bp.step_cpu_ms.size(); ++si) {
                if (si > 0) js << ",";
                js << std::llround(bp.step_cpu_ms[si] * 10.0);
            }
            js << "]";
            if (trace_wall) {
                js << ",\"step_wall_us\":[";
                for (size_t si = 0; si < bp.step_wall_us.size(); ++si) {
                    if (si > 0) js << ",";
                    js << bp.step_wall_us[si];
                }
                js << "]";
            }
            js << ",\"stderr\":" << json_escape(bp.stderr_buf) << "}";
        }
        js << "]}";
    }
    js << "]}\n";

    if (!result_path.empty()) {
        std::ofstream ofs(result_path, std::ios::binary);
        if (!ofs) {
            std::cerr << "Failed to write result file: " << result_path << "\n";
            return 3;
        }
        ofs << js.str();
    } else {
        std::cout << js.str();
    }
    return 0;
}
