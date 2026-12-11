#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["optuna>=4.0", "scipy", "tomli-w>=1.0"]
# ///
"""pahcer + Optuna で main.cpp の PARAM(...) を調整する.

  uv run tune.py                 探索する (Ctrl-C でいつ止めてもよい。同じ条件なら次回は続きから)
  uv run tune.py apply           最良値を main.cpp の PARAM のデフォルト値に書き戻す
  uv run tune.py show            study 一覧・上位 trial・重要度を表示

主なオプション:
  --only A,B       一部のパラメータだけ調整する (他はデフォルト値で固定)
  -n N / --timeout 30m           試行回数 / 時間で打ち切る
  --threads N      並列数 (既定は pahcer_config.toml の値)
  --seeds 0:50     使う seed の範囲 (半開区間。既定は pahcer_config.toml の値)
  --new            条件が同じでも新しい study を作る
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import traceback
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import optuna
import tomli_w
from optuna.study import StudyDirection
from optuna.trial import TrialState

# ===== コンテストごとに確認する設定 =====
SOURCE = Path("main.cpp")
PAHCER_CONFIG = Path("pahcer_config.toml")
BINARY = "./a.out"  # compile_steps が生成し、test_steps が実行するバイナリ
TIME_LIMIT: float | None = None  # 秒。超えたケースは失敗扱い (並列実行で遅くなる分の余裕込みで設定)
# "score": 生スコアの平均 (pahcer_config.toml の objective に従い最大化 / 最小化)
# "relative": 相対スコアの平均 (開始時点の best_scores.json 基準、常に最大化)
OBJECTIVE = "score"
# =======================================

ENV_PREFIX = "TUNE_"
WORK = Path(".tune")
STORAGE = f"sqlite:///{WORK / 'optuna.db'}"
WARM_START_TOP_K = 5  # 新しい study を作るとき、前回 study の上位何件を最初に試すか
P_THRESHOLD = 0.1  # WilcoxonPruner の有意水準
PRUNE_STARTUP_STEPS = 10  # このケース数を見るまでは枝刈りしない

optuna.logging.set_verbosity(optuna.logging.ERROR)
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="optuna")  # 重要度計算などの細かい警告


class Abort(Exception):
    pass


def die(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


def sha(s: str | bytes) -> str:
    return hashlib.sha1(s.encode() if isinstance(s, str) else s).hexdigest()


# ---------------------------------------------------------------------------
# main.cpp の PARAM(...) の解析
# ---------------------------------------------------------------------------

INT_TYPES = {
    "int", "long", "long long", "lint", "ll", "short", "unsigned", "unsigned int", "unsigned long long",
    "size_t", "int32_t", "int64_t", "uint32_t", "uint64_t", "ull",
}  # fmt: skip
FLOAT_TYPES = {"double", "float", "long double"}


class ParamError(Exception):
    pass


@dataclass
class Param:
    name: str
    kind: str  # "int" | "float" | "bool"
    default: int | float | bool
    span: tuple[int, int]  # デフォルト値リテラルの位置 (apply で書き換える)
    line: int
    lo: int | float | None = None
    hi: int | float | None = None
    log: bool = False
    step: int | float | None = None
    choices: list | None = None
    ctype: str = ""  # C++ の型 (空白を正規化したもの)
    start: int = 0  # 最初の引数の始まりの位置
    end: int = 0  # 最後の引数の終わりの位置 (範囲指定の終わり)

    @property
    def tunable(self) -> bool:
        return self.choices is not None or self.lo is not None

    def spec(self) -> dict:
        return {k: getattr(self, k) for k in ("name", "kind", "lo", "hi", "log", "step", "choices")}

    def describe(self) -> str:
        if self.choices is not None:
            return "{" + ", ".join(self.disp(c) for c in self.choices) + "}"
        if self.lo is None:
            return "固定"
        s = f"{self.kind} [{self.disp(self.lo)}, {self.disp(self.hi)}]"
        if self.log:
            s += " log"
        if self.step:
            s += f" step={self.disp(self.step)}"
        return s

    def suggest(self, trial: optuna.Trial):
        if self.choices is not None:
            return trial.suggest_categorical(self.name, self.choices)
        if self.kind == "int":
            return trial.suggest_int(self.name, self.lo, self.hi, step=self.step or 1, log=self.log)
        return trial.suggest_float(self.name, self.lo, self.hi, step=self.step, log=self.log)

    def project(self, v):
        """v を探索空間内に収める (warm start 用)。"""
        if self.choices is not None:
            for c in self.choices:
                if c == v:
                    return c
            return self.default if self.default in self.choices else self.choices[0]
        if not isinstance(v, (int, float)):
            v = self.default
        v = min(max(v, self.lo), self.hi)
        if self.step:
            v = self.lo + round((v - self.lo) / self.step) * self.step
            while v > self.hi:
                v -= self.step
        return int(round(v)) if self.kind == "int" else float(v)

    def contains(self, v) -> bool:
        """v がこの探索空間でそのまま表せるか (範囲内で、step の格子上にあるか)。"""
        if self.choices is not None:
            return v in self.choices
        if not self.lo <= v <= self.hi:
            return False
        if self.step:
            k = (v - self.lo) / self.step
            return abs(k - round(k)) < 1e-9
        return True

    def env_value(self, v) -> str:
        if self.kind == "bool":
            return "1" if v else "0"
        if self.kind == "int":
            return str(int(v))
        return repr(float(v))

    def src_value(self, v) -> str:
        """main.cpp に書き戻すリテラル (評価した値をそのまま表す)。"""
        if self.kind == "bool":
            return "true" if v else "false"
        if self.kind == "int":
            return str(int(v))
        v = float(v)
        if self.step:
            v = round(v, 12)  # 0.30000000000000004 のような格子の誤差を落とす
        return repr(v)

    def disp(self, v) -> str:
        """表示用 (実数は有効数字 6 桁)。"""
        if self.kind == "float":
            return f"{float(v):.6g}"
        return self.src_value(v)


def parse_literal(s: str, kind: str):
    t = s.strip().replace("'", "")
    if kind == "bool":
        if t in ("true", "1"):
            return True
        if t in ("false", "0"):
            return False
        raise ParamError(f"bool のリテラルではありません: {s}")
    if re.fullmatch(r"[+-]?0[0-9]+[uUlL]*", t):
        raise ParamError(f"8 進数リテラルには対応していません: {s}")
    try:
        v: int | float = int(re.sub(r"[uUlL]+$", "", t), 0)
    except ValueError:
        try:
            v = float(re.sub(r"[fFlL]$", "", t))
        except ValueError:
            raise ParamError(f"数値リテラルだけが書けます: {s}") from None
    if kind == "int":
        if isinstance(v, float):
            if not v.is_integer():
                raise ParamError(f"整数ではありません: {s}")
            v = int(v)
        return v
    return float(v)


def split_args(text: str, i: int) -> list[tuple[int, int]]:
    """text[i] は 'PARAM(' の直後。トップレベルのカンマで区切った各引数の (begin, end) を返す。"""
    depth, begin, spans = 0, i, []
    while i < len(text):
        c = text[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                spans.append((begin, i))
                break
            depth -= 1
        elif c == "," and depth == 0:
            spans.append((begin, i))
            begin = i + 1
        i += 1
    else:
        raise ParamError("閉じ括弧が見つかりません")
    result = []
    for b, e in spans:
        while b < e and text[b].isspace():
            b += 1
        while e > b and text[e - 1].isspace():
            e -= 1
        result.append((b, e))
    return result


def make_param(text: str, spans: list[tuple[int, int]], line: int) -> Param:
    args = [text[b:e] for b, e in spans]
    if len(args) < 3:
        raise ParamError("PARAM(型, 名前, デフォルト値, ...) の形で書いてください")
    ctype = " ".join(args[0].replace("const", "").split())
    if ctype in INT_TYPES:
        kind = "int"
    elif ctype in FLOAT_TYPES:
        kind = "float"
    elif ctype == "bool":
        kind = "bool"
    else:
        raise ParamError(f"未対応の型です: {args[0]}")
    name = args[1]
    if not re.fullmatch(r"[A-Za-z_]\w*", name):
        raise ParamError(f"名前が不正です: {name}")
    p = Param(
        name, kind, parse_literal(args[2], kind), spans[2], line, ctype=ctype, start=spans[0][0], end=spans[-1][1]
    )
    rest = args[3:]
    if not rest:
        return p
    if rest[0].startswith("{"):
        if len(rest) != 1 or not rest[0].endswith("}"):
            raise ParamError("カテゴリカルは {a, b, c} の形で書いてください")
        p.choices = [parse_literal(x, kind) for x in rest[0][1:-1].split(",") if x.strip()]
        if not p.choices:
            raise ParamError("選択肢が空です")
        if len({repr(c) for c in p.choices}) != len(p.choices):
            raise ParamError("選択肢が重複しています")
        return p
    if kind == "bool":
        raise ParamError("bool は {false, true} の形で書いてください")
    if len(rest) < 2:
        raise ParamError("範囲は 下限, 上限 の 2 つを書いてください")
    p.lo, p.hi = parse_literal(rest[0], kind), parse_literal(rest[1], kind)
    for flag in rest[2:]:
        f = flag.replace(" ", "")
        if f == "log":
            p.log = True
        elif f.startswith("step="):
            p.step = parse_literal(f[5:], kind)
        else:
            raise ParamError(f"未知の指定です: {flag} (log と step=... だけが書けます)")
    if p.lo > p.hi:
        raise ParamError("下限が上限より大きいです")
    if p.log and p.lo <= 0:
        raise ParamError("log を指定するときは下限を正にしてください")
    if p.log and p.step:
        raise ParamError("log と step は同時に指定できません")
    if p.step is not None and p.step <= 0:
        raise ParamError("step は正にしてください")
    return p


def parse_params(text: str) -> list[Param]:
    params: list[Param] = []
    for m in re.finditer(r"^[ \t]*PARAM[ \t]*\(", text, re.M):
        line = text.count("\n", 0, m.start()) + 1
        try:
            params.append(make_param(text, split_args(text, m.end()), line))
        except ParamError as e:
            raise ParamError(f"{SOURCE}:{line}: {e}") from None
    seen: dict[str, int] = {}
    for p in params:
        if p.name in seen:
            raise ParamError(f"{SOURCE}:{p.line}: {p.name} は {seen[p.name]} 行目と重複しています")
        seen[p.name] = p.line
    return params


def read_source() -> str:
    with SOURCE.open(newline="") as f:  # 改行コード (CRLF など) をそのまま保つ
        return f.read()


def write_source(text: str) -> None:
    with SOURCE.open("w", newline="") as f:
        f.write(text)


def load_params() -> tuple[str, list[Param]]:
    text = read_source()
    try:
        return text, parse_params(text)
    except ParamError as e:
        die(str(e))
        raise


# ---------------------------------------------------------------------------
# pahcer まわり
# ---------------------------------------------------------------------------


def load_pahcer_config() -> dict:
    with PAHCER_CONFIG.open("rb") as f:
        return tomllib.load(f)


def path_pattern(p: str) -> re.Pattern:
    """正規化済みのパス p そのものに一致する正規表現 (先頭の ./ は有っても無くてもよい)。"""
    return re.compile(r"(?<![\w.\-/])(?:\./)?" + re.escape(p) + r"(?![\w.\-/])")


def isolatable(conf: dict) -> bool:
    # current_dir を使う step があると相対パスの基準が変わり、書き換えが正しくできない
    return not any("current_dir" in st for st in conf["test"].get("test_steps", []))


def build_and_snapshot(conf: dict) -> dict[str, str]:
    """compile_steps を実行し、test_steps が使う実行ファイルを .tune/bin/ にコピーする。

    返り値は 元のパス (正規化済み) -> コピー先。チューニング中に通常の pahcer run がビルドし直しても
    (ビジュアライザの rm / mv を含む)、チューニングはコピーを使うので影響を受けない。
    """
    for st in conf["test"].get("compile_steps", []):
        cmd = [st["program"], *st.get("args", [])]
        r = subprocess.run(cmd, cwd=st.get("current_dir"), capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stdout + r.stderr)
            die(f"コンパイルに失敗しました: {' '.join(cmd)}")
    if not Path(BINARY).is_file():
        die(f"{BINARY} がありません (tune.py の BINARY を確認してください)")
    progs = [os.path.normpath(BINARY)]
    for st in conf["test"].get("test_steps", []):
        prog = st.get("program", "")
        if "/" in prog and not os.path.isabs(prog) and Path(prog).is_file():
            n = os.path.normpath(prog)
            if n not in progs:
                progs.append(n)
    bin_dir = WORK / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    snap: dict[str, str] = {}
    for i, n in enumerate(progs):
        name = Path(n).name
        if any(Path(v).name == name for v in snap.values()):
            name = f"{i}_{name}"
        dst = bin_dir / name
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copy2(n, tmp)
        os.replace(tmp, dst)
        snap[n] = dst.as_posix()
    return snap


def write_derived_config(conf: dict, seeds: tuple[int, int], threads: int, snap: dict[str, str]) -> Path:
    """チューニング用の pahcer 設定を作る。

    実行ファイルはスナップショット、出力ファイルと best_scores.json は .tune/ 配下に差し替えるので、
    チューニング中に通常の pahcer run をしても互いに干渉しない。
    """
    d = copy.deepcopy(conf)
    t = d["test"]
    t["start_seed"], t["end_seed"] = seeds
    t["threads"] = threads
    t["out_dir"] = (WORK / "pahcer").as_posix()
    t["compile_steps"] = []
    steps = t.get("test_steps", [])
    if not isolatable(conf):
        print(
            "warning: current_dir を使う test_steps があるため、実行ファイルと出力先を .tune/ に分けません。"
            "チューニング中は通常の pahcer run をしないでください"
        )
    else:
        subs = dict(snap)
        outs: list[str] = []
        for st in steps:
            for k in ("stdout", "stderr"):
                if isinstance(st.get(k), str):
                    n = os.path.normpath(st[k])
                    if n not in outs and n not in subs:
                        outs.append(n)
        for i, n in enumerate(outs):
            if "{" in os.path.dirname(n):
                print(f"warning: 出力先 {n} はディレクトリ名に変数を含むため .tune/ に分けません")
                continue
            new = WORK / "io" / str(i)
            new.mkdir(parents=True, exist_ok=True)
            subs[n] = (new / os.path.basename(n)).as_posix()
        pats = [(path_pattern(old), new) for old, new in sorted(subs.items(), key=lambda kv: -len(kv[0]))]

        def sub(s: str) -> str:
            for pat, rep in pats:
                s = pat.sub(lambda _: rep, s)
            return s

        for st in steps:
            for k in ("program", "stdin", "stdout", "stderr"):
                if isinstance(st.get(k), str):
                    st[k] = sub(st[k])
            if "args" in st:
                st["args"] = [sub(a) for a in st["args"]]
    path = WORK / "pahcer_config.toml"
    path.write_text(tomli_w.dumps(d))
    return path


def snapshot_best_scores(conf: dict, seeds: tuple[int, int], objective: str) -> str:
    src = Path(conf["test"].get("out_dir", "./pahcer")) / "best_scores.json"
    dst = WORK / "pahcer" / "best_scores.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes() if src.exists() else b""
    if data:
        dst.write_bytes(data)
    else:
        dst.unlink(missing_ok=True)
    if objective == "relative":
        best = json.loads(data) if data else {}
        missing = [s for s in range(*seeds) if f"{s:04}" not in best and str(s) not in best]
        if len(missing) == seeds[1] - seeds[0]:
            die("best_scores.json に対象 seed のベストスコアがありません。先に pahcer run を一度実行するか、--objective score を使ってください")
        if missing:
            print(f"warning: {len(missing)} 個の seed が best_scores.json に無く、その相対スコアは常に 100 になります")
    return sha(data)


def stop(proc: subprocess.Popen) -> None:
    """pahcer と、その子プロセス (解答・ビジュアライザ) をまとめて止める。"""
    if proc.poll() is not None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(3)
            return
        except subprocess.TimeoutExpired:
            pass


def tail(path: Path, n: int = 20) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


# ---------------------------------------------------------------------------
# study まわり
# ---------------------------------------------------------------------------


def study_summaries() -> list:
    """study の一覧 (最後に実行した順。最後の要素が apply / show の既定の対象)。"""
    if not (WORK / "optuna.db").exists():
        return []
    sums = optuna.get_all_study_summaries(STORAGE, include_best_trial=False)
    return sorted(sums, key=lambda s: s.user_attrs.get("last_run") or s.user_attrs.get("created", ""))


def study_tuned(study: optuna.Study) -> list[str]:
    """その study で調整したパラメータ名。"""
    if "tuned" in study.user_attrs:
        return list(study.user_attrs["tuned"])
    for t in study.get_trials(deepcopy=False):
        if t.params:
            return list(t.params)
    return []


def context_hash(text: str, params: list[Param], tuned: set[str]) -> str:
    """評価結果に影響する main.cpp の内容のハッシュ。

    各 PARAM を「型, 名前, 値」(調整対象は値も伏せる) に置き換え、空白をまとめてから計算する。
    調整対象外のパラメータの値・型やコードが変わると変わる。apply による調整対象の値の書き換え、
    範囲の変更、桁揃えなど空白だけの変更では変わらない。
    """
    for p in sorted(params, key=lambda p: -p.start):
        value = "@" if p.name in tuned else p.src_value(p.default)
        text = text[: p.start] + f"{p.ctype},{p.name},{value}" + text[p.end :]
    return sha(" ".join(text.split()))


def is_max(study: optuna.Study) -> bool:
    return study.direction == StudyDirection.MAXIMIZE


def full_trials(study: optuna.Study) -> list:
    """全ケースを評価し終えた trial (枝刈りされたものを除く)。"""
    n = study.user_attrs.get("n_cases")
    return [
        t
        for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        if t.user_attrs.get("n_cases") == n
    ]


def ranked_full_trials(study: optuna.Study) -> list:
    return sorted(full_trials(study), key=lambda t: t.value, reverse=is_max(study))


def best_full_trial(study: optuna.Study):
    ts = ranked_full_trials(study)
    return ts[0] if ts else None


def default_trial(study: optuna.Study):
    for t in full_trials(study):
        if t.user_attrs.get("origin") == "default":
            return t
    return None


def load_study_by_name(name: str | None) -> optuna.Study:
    sums = study_summaries()
    if not sums:
        die("study がありません。先に uv run tune.py を実行してください")
    if name is None:
        name = sums[-1].study_name
    elif name not in {s.study_name for s in sums}:
        die(f"study {name} がありません")
    return optuna.load_study(study_name=name, storage=STORAGE)


def requeue_interrupted(study: optuna.Study) -> None:
    """中断された enqueue 済み trial (デフォルト値・warm start) をもう一度キューに入れる。

    Ctrl-C なら FAIL、端末を閉じるなどで強制終了されたなら RUNNING のまま残る。
    他の tune.py は動いていない (ロック) ので、RUNNING の trial も中断の残りとみなす。
    """
    trials = study.get_trials(deepcopy=False)
    stale = (TrialState.FAIL, TrialState.RUNNING)
    done = [t.params for t in trials if t.state not in stale] + [
        t.system_attrs.get("fixed_params") for t in trials if t.state == TrialState.WAITING
    ]
    for t in trials:
        if t.state in stale and "origin" in t.user_attrs and t.params not in done:
            study.enqueue_trial(t.params, user_attrs={"origin": t.user_attrs["origin"]})
            done.append(t.params)


def open_study(fp: str, tuned: list[Param], maximize: bool, meta: dict, force_new: bool):
    sampler = optuna.samplers.TPESampler(multivariate=True)
    pruner = optuna.pruners.WilcoxonPruner(p_threshold=P_THRESHOLD, n_startup_steps=PRUNE_STARTUP_STEPS)
    sums = study_summaries()
    if not force_new:
        for s in reversed(sums):
            if s.user_attrs.get("fingerprint") == fp:
                study = optuna.load_study(study_name=s.study_name, storage=STORAGE, sampler=sampler, pruner=pruner)
                requeue_interrupted(study)
                return study, "同じ条件の study の続きから再開"

    name = datetime.now().strftime("%Y%m%d-%H%M%S")
    study = optuna.create_study(
        study_name=name,
        storage=STORAGE,
        direction="maximize" if maximize else "minimize",
        sampler=sampler,
        pruner=pruner,
    )
    for k, v in {**meta, "fingerprint": fp, "created": datetime.now().isoformat()}.items():
        study.set_user_attr(k, v)
    defaults = {p.name: p.project(p.default) for p in tuned}
    study.enqueue_trial(defaults, user_attrs={"origin": "default"})

    # warm start: 過去の study の上位 (全ケース評価済み) を今の探索空間に当てはめて最初に試す。
    # その study に無いパラメータは main.cpp の現在値にする。引き継ぎ元は、デフォルト値と異なる候補を持つ
    # study のうち、今の調整対象と共通のパラメータが最も多いもの (同数なら最後に実行したもの)。
    names = {p.name for p in tuned}
    source, overlap, picks = None, 0, []
    for s in sums:  # 最後に実行した順なので、同数なら後のものが勝つ
        prev = optuna.load_study(study_name=s.study_name, storage=STORAGE)
        ov = len(names & set(study_tuned(prev)))
        if not ov or ov < overlap:
            continue
        cand: list[tuple[dict, int]] = []
        for t in ranked_full_trials(prev)[:WARM_START_TOP_K]:
            params = {p.name: p.project(t.params.get(p.name, p.default)) for p in tuned}
            if params != defaults and all(params != c for c, _ in cand):
                cand.append((params, t.number))
        if cand:
            source, overlap, picks = prev, ov, cand
    if source is None:
        return study, "新しい study: デフォルト値から開始"
    for params, number in picks:
        study.enqueue_trial(params, user_attrs={"origin": f"warm:{source.study_name}#{number}"})
    return study, f"新しい study: デフォルト値 + study {source.study_name} (共通パラメータ {overlap} 個) の上位 {len(picks)} 件から開始"


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def make_objective(tuned: list[Param], n_cases: int, objective: str, tl: float | None, maximize: bool, config: Path):
    # WA / RE / TL 超過のケースの値。最大化なら 0 点、最小化なら巨大なペナルティ
    fail_value = 0.0 if maximize else 1e18
    cmd = [
        "pahcer", "run", "--json", "--shuffle", "--no-compile", "--no-result-file", "--freeze-best-scores",
        "--setting-file", str(config),
    ]  # fmt: skip
    base_env = {k: v for k, v in os.environ.items() if not k.startswith(ENV_PREFIX)}
    log_path = WORK / "pahcer_stderr.log"

    def run_trial(trial: optuna.Trial) -> float:
        params = {p.name: p.suggest(trial) for p in tuned}
        env = {**base_env, **{ENV_PREFIX + p.name: p.env_value(params[p.name]) for p in tuned}}
        # デフォルト値の trial は比較の基準なので枝刈りしない
        prunable = trial.user_attrs.get("origin") != "default"
        values: dict[int, float] = {}
        n_err = n_tle = 0
        max_time = 0.0
        pruned = False
        t0 = time.monotonic()
        with log_path.open("w") as errf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf, env=env, text=True, start_new_session=True)
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    try:
                        r = json.loads(line)
                        seed = int(r["seed"])
                    except (ValueError, TypeError, KeyError):
                        continue  # ケースの結果ではない行
                    et = float(r.get("execution_time") or 0.0)
                    max_time = max(max_time, et)
                    raw = r.get("relative_score" if objective == "relative" else "score")
                    if r.get("error_message") or raw is None:
                        n_err += 1
                        v = fail_value
                    elif tl is not None and et > tl:
                        n_tle += 1
                        v = fail_value
                    else:
                        v = float(raw)
                    values[seed] = v
                    trial.report(v, seed)
                    if prunable and trial.should_prune():
                        pruned = True
                        break
                if not pruned:
                    proc.wait()
            finally:
                stop(proc)

        n = len(values)
        mean = sum(values.values()) / n if n else float("nan")
        attrs = dict(n_cases=n, mean=mean, errors=n_err, tle=n_tle, max_time=max_time, elapsed=time.monotonic() - t0)
        for k, v in attrs.items():
            trial.set_user_attr(k, v)
        if n == 0 or (not pruned and n < n_cases):
            raise Abort(f"pahcer の実行に失敗しました (終了コード {proc.returncode})。{log_path}:\n{tail(log_path)}")
        if trial.user_attrs.get("origin") == "default" and n_err:
            raise Abort(f"デフォルト値で {n_err} ケースがエラーになりました。解答か設定を確認してください")
        if n_err == n and not full_trials(trial.study):
            raise Abort("全ケースがエラーになりました。解答か設定を確認してください")
        if pruned:
            # 途中平均を返して TPE に結果を伝える (optuna-sample と同じ)。
            # ただし部分評価の trial が best にならないよう、best を超える場合は TrialPruned にする。
            try:
                best = trial.study.best_value
            except ValueError:
                best = None
            if best is not None and (mean > best if maximize else mean < best):
                raise optuna.TrialPruned()
        return mean

    return run_trial


def fmt_params(params: dict, by_name: dict[str, Param]) -> str:
    return "  ".join(f"{k}={by_name[k].disp(v) if k in by_name else v}" for k, v in params.items())


def make_callback(by_name: dict[str, Param]):
    def on_trial_end(study: optuna.Study, ft: optuna.trial.FrozenTrial) -> None:
        if ft.state == TrialState.FAIL:
            return
        ua = ft.user_attrs
        total = study.user_attrs["n_cases"]
        n = ua.get("n_cases", 0)
        best = best_full_trial(study)
        mark = "*" if best is not None and best.number == ft.number else " "
        status = f"{n}/{total}" if n == total else f"{n}/{total} pruned"
        notes = "".join(f" {k} {ua[k]}" for k in ("errors", "tle") if ua.get(k))
        best_s = f"best {best.value:.4f}" if best is not None else ""
        print(
            f"#{ft.number:<4}{mark} {ua.get('mean', float('nan')):12.4f}  {status:<14} "
            f"{ua.get('elapsed', 0):5.1f}s  maxT {ua.get('max_time', 0):.2f}s{notes}  {best_s:<16} | "
            f"{fmt_params(ft.params, by_name)}"
        )

    return on_trial_end


def print_summary(study: optuna.Study, by_name: dict[str, Param]) -> None:
    trials = study.get_trials(deepcopy=False)
    n_full = len(full_trials(study))
    n_pruned = sum(1 for t in trials if t.state in (TrialState.COMPLETE, TrialState.PRUNED)) - n_full
    print(f"\nstudy {study.study_name}: 全ケース評価 {n_full} 件, 枝刈り {n_pruned} 件")
    best = best_full_trial(study)
    if best is None:
        print("全ケースを評価し終えた trial がまだありません")
        return
    base = default_trial(study)
    diff = f"  (デフォルト値 {base.value:.4f} から {best.value - base.value:+.4f})" if base else ""
    print(f"最良: trial #{best.number}  {best.value:.4f}{diff}")
    for k, v in best.params.items():
        p = by_name.get(k)
        cur = p.disp(p.default) if p else "?"
        new = p.disp(v) if p else str(v)
        print(f"  {k:<20} {cur:>12} -> {new}")
    print("main.cpp に反映するには: uv run tune.py apply")


def parse_duration(s: str) -> float:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([smh]?)", s)
    if not m:
        die(f"時間の指定が不正です: {s} (例: 90s, 30m, 1.5h)")
    return float(m[1]) * {"": 1, "s": 1, "m": 60, "h": 3600}[m[2]]


def parse_seeds(s: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+):(\d+)", s)
    if not m or int(m[1]) >= int(m[2]):
        die(f"seed 範囲の指定が不正です: {s} (例: 0:50)")
    return int(m[1]), int(m[2])


def raise_interrupt(signum, frame) -> None:
    raise KeyboardInterrupt


def cmd_run(args) -> None:
    # 端末を閉じた・kill されたときも Ctrl-C と同じく pahcer とその子プロセスを止めてから終わる
    signal.signal(signal.SIGTERM, raise_interrupt)
    signal.signal(signal.SIGHUP, raise_interrupt)
    if shutil.which("pahcer") is None:
        die("pahcer が見つかりません (PATH を確認してください)")
    WORK.mkdir(exist_ok=True)
    (WORK / ".gitignore").write_text("*\n")
    lock = (WORK / "run.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        die("別の tune.py が実行中です")

    text, params = load_params()
    by_name = {p.name: p for p in params}
    tuned = [p for p in params if p.tunable]
    if args.only:
        names = [s.strip() for s in args.only.split(",") if s.strip()]
        for s in names:
            if s not in by_name:
                die(f"--only: {s} という PARAM はありません")
            if not by_name[s].tunable:
                die(f"--only: {s} には範囲が書かれていません")
        tuned = [p for p in tuned if p.name in names]
    if not tuned:
        die(f"{SOURCE} に調整対象の PARAM(型, 名前, 値, 下限, 上限) がありません")

    conf = load_pahcer_config()
    t = conf["test"]
    objective = args.objective or OBJECTIVE
    tl = args.tl if args.tl is not None else TIME_LIMIT
    seeds = parse_seeds(args.seeds) if args.seeds else (int(t["start_seed"]), int(t["end_seed"]))
    threads = args.threads if args.threads is not None else int(t.get("threads", 0))
    n_cases = seeds[1] - seeds[0]
    maximize = objective == "relative" or conf["problem"]["objective"] == "Max"

    best_hash = snapshot_best_scores(conf, seeds, objective)
    print("コンパイル中...")
    snap = build_and_snapshot(conf)
    if read_source() != text:
        die(f"コンパイル中に {SOURCE} が変更されました。もう一度実行してください")
    config = write_derived_config(conf, seeds, threads, snap)

    pahcer_part = {"problem": conf.get("problem"), "compile": t.get("compile_steps"), "test": t.get("test_steps")}
    context = context_hash(text, params, {p.name for p in tuned})
    fp_src = {
        "source": context,
        "space": [p.spec() for p in tuned],
        "best_scores": best_hash if objective == "relative" else None,  # 生スコアなら基準は無関係
        "seeds": list(seeds),
        "objective": objective,
        "time_limit": tl,
        "threads": threads,  # 並列数で実行速度 (時間で打ち切る解法の反復回数) が変わる
        "pahcer": sha(json.dumps(pahcer_part, sort_keys=True)),
    }
    fp = sha(json.dumps(fp_src, sort_keys=True))[:16]
    meta = {
        "n_cases": n_cases,
        "seeds": list(seeds),
        "objective": objective,
        "tuned": [p.name for p in tuned],
        "context": context,  # apply 時に main.cpp が変わっていないか確かめる
    }
    study, how = open_study(fp, tuned, maximize, meta, args.new)
    study.set_user_attr("last_run", datetime.now().isoformat())  # apply / show の既定の対象になる

    print(f"\n探索するパラメータ ({len(tuned)}):")
    for p in tuned:
        warn = ""
        if not p.contains(p.default):
            warn = f"  (warning: 現在値が探索空間に無いので {p.disp(p.project(p.default))} として試します)"
        elif p.step and p.choices is None and not p.contains(p.hi):
            warn = "  (warning: 上限が step の格子に乗っていないので、上限より手前までしか試しません)"
        print(f"  {p.name:<20} {p.disp(p.default):>12}  {p.describe()}{warn}")
    fixed = [p.name for p in params if p not in tuned]
    if fixed:
        print(f"固定: {', '.join(fixed)}")
    obj_s = "相対スコアの平均 (最大化)" if objective == "relative" else f"スコアの平均 ({'最大化' if maximize else '最小化'})"
    print(f"seed {seeds[0]}..{seeds[1] - 1} ({n_cases} ケース), threads {threads or 'auto'}, 目的関数: {obj_s}, TL: {tl or 'なし'}")
    print(f"study {study.study_name}: {how}\n")

    objective_fn = make_objective(tuned, n_cases, objective, tl, maximize, config)
    try:
        study.optimize(
            objective_fn,
            n_trials=args.n_trials,
            timeout=parse_duration(args.timeout) if args.timeout else None,
            callbacks=[make_callback(by_name)],
        )
    except KeyboardInterrupt:
        print("\n中断しました")
    except Abort as e:
        print(f"\n中止しました: {e}", file=sys.stderr)
    except Exception:
        traceback.print_exc()
        print("\n予期しないエラーで中止しました", file=sys.stderr)
    print_summary(study, by_name)


# ---------------------------------------------------------------------------
# apply / show
# ---------------------------------------------------------------------------


def cmd_apply(args) -> None:
    study = load_study_by_name(args.study)
    best = best_full_trial(study)
    if best is None:
        die(f"study {study.study_name} に全ケースを評価し終えた trial がありません (--study で別の study を指定できます)")
    text, params = load_params()
    by_name = {p.name: p for p in params}
    edits = []
    for k, v in best.params.items():
        p = by_name.get(k)
        if p is None:
            print(f"warning: {k} は {SOURCE} にもうありません")
            continue
        new = p.src_value(v)
        if new != p.src_value(p.default):
            edits.append((p, text[p.span[0] : p.span[1]], new))
    print(f"study {study.study_name} の trial #{best.number} ({best.value:.4f})")
    context = study.user_attrs.get("context")
    if context is None:
        print("note: この study には実行時の main.cpp の記録がないため、組み合わせを確認できません")
    elif context != context_hash(text, params, set(study_tuned(study))):
        print(
            "warning: この study を実行した後に main.cpp が変わっています (調整対象外のパラメータの値かコード)。\n"
            "         書き戻す値は今の main.cpp との組み合わせでは評価されていません。"
            "uv run tune.py で今の状態から調整し直すと確実です"
        )
    if not edits:
        print("変更はありません")
        return
    for p, old, new in sorted(edits, key=lambda e: -e[0].span[0]):
        text = text[: p.span[0]] + new + text[p.span[1] :]
    for p, old, new in edits:
        print(f"  {SOURCE}:{p.line}  {p.name}: {old} -> {new}")
    if args.dry_run:
        print("(--dry-run なので書き込みません)")
    else:
        write_source(text)


def cmd_show(args) -> None:
    sums = study_summaries()
    if not sums:
        die("study がありません")
    print("studies (最後に実行した順):")
    for s in sums:
        st = optuna.load_study(study_name=s.study_name, storage=STORAGE)
        best = best_full_trial(st)
        best_s = f"best {best.value:.4f} (#{best.number})" if best else "-"
        mark = "  <- apply / show の既定の対象" if s is sums[-1] else ""
        print(
            f"  {s.study_name}  trials {s.n_trials:4d}  {best_s:<24}  seeds {s.user_attrs.get('seeds')}  "
            f"{','.join(study_tuned(st))}{mark}"
        )
    study = load_study_by_name(args.study)
    _, params = load_params()
    by_name = {p.name: p for p in params}
    print(f"\nstudy {study.study_name} の上位 {args.top} 件 (全ケース評価済み):")
    for t in ranked_full_trials(study)[: args.top]:
        origin = t.user_attrs.get("origin", "").split(":")[0]  # default / warm
        print(f"  #{t.number:<4} {t.value:12.4f}  {origin:<8} | {fmt_params(t.params, by_name)}")
    try:
        imp = optuna.importance.get_param_importances(
            study, evaluator=optuna.importance.PedAnovaImportanceEvaluator()
        )
        print("\n重要度 (PED-ANOVA):")
        for k, v in imp.items():
            print(f"  {k:<20} {v:.3f}")
    except Exception:
        pass


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="run", choices=["run", "apply", "show"])
    ap.add_argument("--only", help="調整するパラメータ (カンマ区切り)")
    ap.add_argument("-n", "--n-trials", type=int, help="試行回数")
    ap.add_argument("--timeout", help="探索時間 (例: 30m)")
    ap.add_argument("--threads", type=int, help="pahcer の並列数")
    ap.add_argument("--seeds", help="seed 範囲 (半開区間。例: 0:50)")
    ap.add_argument("--objective", choices=["relative", "score"], help=f"目的関数 (既定: {OBJECTIVE})")
    ap.add_argument("--tl", type=float, help=f"この秒数を超えたケースを 0 点扱いにする (既定: {TIME_LIMIT})")
    ap.add_argument("--new", action="store_true", help="条件が同じでも新しい study を作る")
    ap.add_argument("--study", help="apply / show の対象 study (既定: 最新)")
    ap.add_argument("--dry-run", action="store_true", help="apply: 書き込まずに変更点だけ表示する")
    ap.add_argument("--top", type=int, default=10, help="show: 表示する件数")
    args = ap.parse_args()
    for f in (SOURCE, PAHCER_CONFIG):
        if not f.exists():
            die(f"{f} がありません。プロジェクトのルートで実行してください")
    {"run": cmd_run, "apply": cmd_apply, "show": cmd_show}[args.command](args)


if __name__ == "__main__":
    main()
