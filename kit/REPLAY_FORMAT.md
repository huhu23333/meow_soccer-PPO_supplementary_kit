# SOCCER2V2-REPLAY 2 回放格式说明

每局足球回放是 UTF-8 纯文本（线上 `/api/rank/replays/{match_id}.txt.gz` 以 gzip 压缩提供，单局原始文本约 200–300 KB，gzip 后约 35–55 KB）。可直接拖入选手包的 `viewer.html` 离线播放。

```text
SOCCER2V2-REPLAY 2
CFG W=12000 H=8000 GOAL=2000 ... MSG_MAX=255
SEED 5
FIRST_KICK 0
PLAYER 0 A 1 teamA
PLAYER 1 A 2 teamA
PLAYER 2 B 1 teamB
PLAYER 3 B 2 teamB
LIMITS 10.000 1000.000
STEPS 1200
EV 0 kickoff 0 6000 3547
S 0 0 0 6000 3547 0 0 5500 3547 0 0 0 2000 3670 0 0 0 7500 3990 0 0 0 10000 3670 0 0 0
0 | 40 0 -265 -141 0 | -39 9 0 0 0 | 38 -11 0 0 0 | -39 9 0 0 0
EV 0 kick 0 -265 -141 -265 -141 1
...
EV 53 goal 0 1 1 0 2
EV 54 kickoff 1 6000 3627
F 12 3 timeout timeout
...
S 1200 10 4 ...
END 10 4 c6c0adf235065b3c
```

## 行类型

- `S <t> <scoreA> <scoreB> <bx> <by> <bvx> <bvy> <p0_x y vx vy cd> <p1...> <p2...> <p3...>`：第 `t` 步开始时的场地状态。
- `<t> | <ax ay kx ky msg> | ... | ... | ...`：4 名球员（0=A1, 1=A2, 2=B1, 3=B2）在各自视角下实际执行的合法化动作。
- `EV <t> kickoff <team> <bx> <by>`：开球事件。
- `EV <t> kick <player> <kx> <ky> <nvx> <nvy> <n_kickers>`：有效踢球事件（场地坐标）。
- `EV <t> goal <team> <last_touch> <scoreA> <scoreB> <touch_mask>`：进球事件（`last_touch` 为唯一最后触球球员号或 `-1`）。
- `EV <t> stall <steps>`：连续 300 步无有效踢球重开。
- `F <t> <player> <kind> <detail>`：公开故障行（`timeout` / `invalid` / `crash` / `lost` / `timeout_limit` / `output_limit` / `match_cpu_limit` / `oom`）。
- `END <scoreA> <scoreB> <digest16hex>`：终局比分与状态 SHA-1 前 16 位摘要。
