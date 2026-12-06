// 2v2 足球 · 最小可编译起步模板（C++17）
// 同一份程序会启动 2 个独立进程控制本队 0 号（前锋/开球位）与 1 号（后卫）球员。
// 开局读 7 行参数（第 7 行 IDX = 0 或 1）；每步读 6 行局面，输出 "AX AY KX KY MSG" 并刷新。
// 视角永远是"自己向右进攻"（对方球门 x = W，我方球门 x = 0）。
// 可选 #include "soccer.hpp" 做精确物理模拟（soccer::predict_ball / soccer::Game）。

#include <cmath>
#include <iostream>
#include <string>

struct P { long long x, y, vx, vy, cd; };

int main() {
    std::ios::sync_with_stdio(false);
    std::string magic;
    long long ver = 0;
    long long W, H, GOAL, CHAMFER, RP, RB;
    long long ACC_MAX, PF_N, PF_D, BF_N, BF_D;
    long long KICK_MAX, KICK_REACH, KICK_COOLDOWN;
    long long ew_n, ew_d, eb_n, eb_d, ep_n, ep_d;
    long long STEPS, STALL, MSG_MAX;
    long long IDX, STEP_MS, FIRST_MS;
    if (!(std::cin >> magic >> ver)) return 0;
    std::cin >> W >> H >> GOAL >> CHAMFER >> RP >> RB;
    std::cin >> ACC_MAX >> PF_N >> PF_D >> BF_N >> BF_D;
    std::cin >> KICK_MAX >> KICK_REACH >> KICK_COOLDOWN;
    std::cin >> ew_n >> ew_d >> eb_n >> eb_d >> ep_n >> ep_d;
    std::cin >> STEPS >> STALL >> MSG_MAX;
    std::cin >> IDX >> STEP_MS >> FIRST_MS;

    long long T, LEFT, MY, OPP, MATE_MSG;
    long long bx, by, bvx, bvy;
    P pl[4];  // 0 自己，1 队友，2、3 对手
    while (std::cin >> T >> LEFT >> MY >> OPP >> MATE_MSG >> bx >> by >> bvx >> bvy) {
        for (auto& p : pl) std::cin >> p.x >> p.y >> p.vx >> p.vy >> p.cd;
        const P& me = pl[0];

        // 0 号主攻追球，1 号兼顾后场协防（球进我方半场时上抢，否则站防线）
        double tx = double(bx + bvx);
        double ty = double(by + bvy);
        if (IDX == 1 && bx > W / 2) {
            tx = double(W / 4);
            ty = double(H / 2) + (double(by) - double(H / 2)) * 0.4;
        }
        double dx = tx - double(me.x), dy = ty - double(me.y);
        double d = std::hypot(dx, dy);
        long long ax = 0, ay = 0;
        if (d > 1.0) {
            ax = std::llround(dx / d * double(ACC_MAX));
            ay = std::llround(dy / d * double(ACC_MAX));
        }

        // 够得着且冷却就绪：朝对方球门中心全力踢
        long long kx = 0, ky = 0;
        long long ddx = bx - me.x, ddy = by - me.y;
        if (me.cd == 0 && ddx * ddx + ddy * ddy <= KICK_REACH * KICK_REACH) {
            double gx = double(W - bx), gy = double(H / 2 - by);
            double g = std::hypot(gx, gy);
            if (g > 1.0) {
                kx = std::llround(gx / g * double(KICK_MAX));
                ky = std::llround(gy / g * double(KICK_MAX));
            }
        }

        std::cout << ax << ' ' << ay << ' ' << kx << ' ' << ky << ' ' << 0 << std::endl;
    }
    return 0;
}
