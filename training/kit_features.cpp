// 把 env_raw 的 30 个整数还原为官方 Obs，再交给与 env_obs 相同的特征函数。
#include <cstddef>
#include <cstdint>
#include <new>

#include "soccer.hpp"
#include "nnfeat.hpp"

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

API int kit_features_batch(const std::int64_t* raw, std::size_t count, float* out) noexcept {
    static_assert(nnf::OBS_DIM == 48, "Python output shape must match nnf::OBS_DIM");
    const soccer::Config cfg;
    try {
        for (std::size_t row = 0; row < count; ++row, raw += 30, out += nnf::OBS_DIM) {
            soccer::Obs o;
            o.t = raw[0];
            o.left = raw[1];
            o.my_score = raw[2];
            o.opp_score = raw[3];
            o.mate_msg = raw[4];
            o.bx = raw[5];
            o.by = raw[6];
            o.bvx = raw[7];
            o.bvy = raw[8];
            for (int i = 0; i < 4; ++i) {
                const auto* player = raw + 9 + 5 * i;
                o.pl[i] = {player[0], player[1], player[2], player[3], player[4]};
            }
            o.idx = static_cast<int>(raw[29]);
            nnf::features(cfg, o, out);
        }
    } catch (const std::bad_alloc&) {
        return -1;
    }
    return 0;
}
