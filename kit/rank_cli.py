#!/usr/bin/env python3
"""2v2 足球排位赛命令行：试打、提交、查进度、拉对局、回放、看榜。仅用 Python 标准库。

用法：
  export MEOW_TOKEN=meow_xxx
  python rank_cli.py me --game soccer_2v2
  python rank_cli.py test player.cpp --game soccer_2v2 --opp ai:soccer:midfield
  python rank_cli.py submit player.cpp --game soccer_2v2 --note "v1" --wait
  python rank_cli.py status [version_id] --game soccer_2v2 [--wait]
  python rank_cli.py board --game soccer_2v2 [--around-me]
  python rank_cli.py opponents --game soccer_2v2 [--q 关键词]
  python rank_cli.py matches --game soccer_2v2 [--mine] [--page 1]
  python rank_cli.py replay <match_id> [-o out.txt]
  python rank_cli.py logs <match_id>
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = os.environ.get("MEOW_ARENA", "https://arena.meowllm.top").rstrip("/")
TOKEN = os.environ.get("MEOW_TOKEN", "")
DEFAULT_GAME = os.environ.get("MEOW_GAME", "soccer_2v2")
RUNNING = ("queued", "compiling", "preflight")


def request(method: str, path: str, body: dict | None = None, *, raw: bool = False, auth: bool = True):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    for _ in range(4):
        req = urllib.request.Request(BASE + path, data=data, method=method)
        req.add_header("Accept-Encoding", "gzip")
        req.add_header("User-Agent", "meow-rank-cli/2")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if auth and TOKEN:
            req.add_header("Authorization", "Bearer " + TOKEN)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    payload = gzip.decompress(payload)
                return payload if raw else json.loads(payload.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            text = exc.read()
            if exc.headers.get("Content-Encoding") == "gzip":
                text = gzip.decompress(text)
            try:
                err = json.loads(text.decode("utf-8"))
            except ValueError:
                err = {"code": str(exc.code), "message": text.decode("utf-8", "replace")[:300]}
            if exc.code == 429:
                wait = int(exc.headers.get("Retry-After") or err.get("retry_after") or 5)
                if 0 < wait <= 120:
                    print(f"[限流] {err.get('message', '')}，{wait}s 后重试", file=sys.stderr)
                    time.sleep(wait)
                    continue
            print(f"错误 {exc.code} {err.get('code', '')}：{err.get('message', '')}", file=sys.stderr)
            if err.get("hint"):
                print("提示：" + str(err["hint"]), file=sys.stderr)
            raise SystemExit(2) from None
        except urllib.error.URLError as exc:
            print(f"连不上 {BASE}：{exc.reason}", file=sys.stderr)
            raise SystemExit(3) from None
    raise SystemExit(2)


def show(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def main() -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--game", default=argparse.SUPPRESS, help=f"游戏 ID（默认 {DEFAULT_GAME}）")
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="输出原始 JSON")

    p = argparse.ArgumentParser(description="2v2 足球排位赛 CLI", parents=[common])
    p.set_defaults(game=DEFAULT_GAME, json=False)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("me", parents=[common], help="当前账号与该游戏下的 Bot 状态")

    pt = sub.add_parser("test", parents=[common], help="线上试打一局")
    pt.add_argument("file", help="C++17 源码路径")
    pt.add_argument("--opp", default="ai:soccer:midfield", help="对手 bot_id（默认 ai:soccer:midfield）")
    pt.add_argument("--seed", type=int)
    pt.add_argument("--swap", action="store_true")

    ps = sub.add_parser("submit", parents=[common], help="提交新版本参加排位")
    ps.add_argument("file", help="C++17 源码路径")
    ps.add_argument("--note", default="")
    ps.add_argument("--bot-name")
    ps.add_argument("--force", action="store_true")
    ps.add_argument("--wait", action="store_true")

    pst = sub.add_parser("status", parents=[common], help="查询提交状态")
    pst.add_argument("version_id", nargs="?")
    pst.add_argument("--wait", action="store_true")

    pb = sub.add_parser("board", parents=[common], help="查看天梯榜")
    pb.add_argument("--only", default="all", choices=("all", "players", "official"))
    pb.add_argument("--page", type=int, default=1)
    pb.add_argument("--page-size", type=int, default=30)
    pb.add_argument("--around-me", action="store_true")

    po = sub.add_parser("opponents", parents=[common], help="查看可选对手")
    po.add_argument("--q", default="")

    pm = sub.add_parser("matches", parents=[common], help="查看对局列表")
    pm.add_argument("--mine", action="store_true")
    pm.add_argument("--bot-id", default="")
    pm.add_argument("--page", type=int, default=1)

    pr = sub.add_parser("replay", parents=[common], help="下载某局回放")
    pr.add_argument("match_id")
    pr.add_argument("-o", "--out")

    pl = sub.add_parser("logs", parents=[common], help="查看自己在该局的私密调试日志")
    pl.add_argument("match_id")

    a = p.parse_args()
    g = a.game

    if a.cmd == "me":
        res = request("GET", f"/api/rank/auth/me?game={urllib.parse.quote(g)}")
        if a.json:
            show(res)
            return 0
        u = res.get("user") or {}
        b = res.get("bot")
        print(f"用户：{u.get('nick')} (@{u.get('github_login')})  游戏：{g}")
        if b:
            print(f"Bot：{b['name']} ({b['id']})  当前版本：{b.get('active_version_id')}  名次：{b.get('rank')}")
        else:
            print("该游戏下尚未提交 Bot。")
        return 0

    if a.cmd == "test":
        src = open(a.file, encoding="utf-8").read()
        body = {"game_id": g, "lang": "cpp17", "source": src, "opponent_bot_id": a.opp, "swap_seats": bool(a.swap)}
        if a.seed is not None:
            body["seed"] = a.seed
        res = request("POST", "/api/rank/test-games?wait=25", body)
        while res["status"] in ("queued", "running"):
            res = request("GET", f"/api/rank/test-games/{res['test_game_id']}?wait=25")
        if a.json:
            show(res)
            return 0
        print(f"试打 {res['test_game_id']}：{res['status']}  seed={res['seed']}  对手={res.get('opponent_name')}")
        if res.get("result"):
            r = res["result"]
            if r.get("score"):
                print(f"比分：{r['score'][0]} : {r['score'][1]}  步数={r.get('steps')}  winner_seat={r.get('winner_seat')}")
            elif r.get("compile_diag"):
                print("编译失败：", r["compile_diag"].get("summary"))
        return 0

    if a.cmd == "submit":
        src = open(a.file, encoding="utf-8").read()
        body = {"game_id": g, "lang": "cpp17", "source": src, "note": a.note, "force": bool(a.force)}
        if a.bot_name:
            body["bot_name"] = a.bot_name
        res = request("POST", "/api/rank/submissions", body)
        if not a.wait:
            show(res) if a.json else print(f"已提交 {res['version_id']}（Bot {res['bot_id']}）状态={res['state']}")
            return 0
        vid = res["version_id"]
        while True:
            st = request("GET", f"/api/rank/submissions/{vid}?wait=25")
            if st["state"] not in RUNNING:
                show(st) if a.json else print(f"{vid} 最终状态：{st['state']}")
                return 0 if st["state"] == "active" else 1
            if not a.json:
                print(f"{vid} 状态：{st['state']} ...", flush=True)

    if a.cmd == "status":
        vid = a.version_id
        if not vid:
            me = request("GET", f"/api/rank/auth/me?game={urllib.parse.quote(g)}")
            vid = me.get("latest_version_id")
            if not vid:
                raise SystemExit("尚未在该游戏提交版本")
        while True:
            st = request("GET", f"/api/rank/submissions/{vid}" + ("?wait=25" if a.wait else ""))
            if not a.wait or st["state"] not in RUNNING:
                show(st) if a.json else print(f"{vid} v{st.get('version_no')} {st['state']} games={st.get('games_done')}")
                return 0

    if a.cmd == "board":
        qs = urllib.parse.urlencode({
            "game": g, "only": a.only, "page": a.page, "page_size": a.page_size,
            **({"around_me": "1"} if a.around_me else {}),
        })
        res = request("GET", f"/api/rank/leaderboard?{qs}", auth=a.around_me)
        if a.json:
            show(res)
            return 0
        for e in res["entries"]:
            print(f"#{e['rank']:3d}  {e['rating']:7.1f} ±{round(e['se']*1.96):3d}  {e['name']} ({e['bot_id']})  {e['games_played']}局")
        return 0

    if a.cmd == "opponents":
        qs = urllib.parse.urlencode({"game": g, "q": a.q, "page_size": 50})
        res = request("GET", f"/api/rank/opponents?{qs}", auth=False)
        if a.json:
            show(res)
            return 0
        for o in res["opponents"]:
            print(f"{o['bot_id']:24s}  {o['rating']:7.1f}  {o['name']}")
        return 0

    if a.cmd == "matches":
        params = {"game": g, "page": a.page, "page_size": 20}
        if a.mine:
            params["mine"] = "1"
        if a.bot_id:
            params["bot_id"] = a.bot_id
        res = request("GET", f"/api/rank/matches?{urllib.parse.urlencode(params)}", auth=a.mine)
        if a.json:
            show(res)
            return 0
        for m in res["matches"]:
            s0, s1 = m["seats"][0]["name"], m["seats"][1]["name"]
            sc = m.get("score")
            sc_str = f"{sc[0]}:{sc[1]}" if sc else f"w={m['winner_seat']}"
            print(f"{m['match_id']}  {s0} vs {s1}  {sc_str}  seed={m['seed']}")
        return 0

    if a.cmd == "replay":
        raw = request("GET", f"/api/rank/replays/{a.match_id}.txt.gz", raw=True, auth=False)
        text = gzip.decompress(raw)
        out = a.out or f"{a.match_id}.replay.txt"
        open(out, "wb").write(text)
        print(f"回放已保存至 {out}（{len(text)} 字节，用 viewer.html 打开）")
        return 0

    if a.cmd == "logs":
        res = request("GET", f"/api/rank/matches/{a.match_id}/logs")
        show(res)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
