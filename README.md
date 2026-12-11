# AHC

## パラメータ調整 (Optuna + pahcer)

`main.cpp` で調整したい定数を `PARAM` で宣言する。範囲を書いたものが探索対象になる。

```cpp
PARAM(int,    BEAM, 300, 50, 2000, log);  // 整数・対数一様 (step=K も可)
PARAM(double, T0,   2e3, 1e1, 1e5, log);  // 実数・対数一様
PARAM(double, R,    0.3, 0.0, 1.0);       // 実数・一様
PARAM(int,    MODE, 1,   {0, 1, 2});      // カテゴリカル
PARAM(int,    K,    4);                   // 範囲なし = 固定
```

- グローバルか関数内に書く (名前は一意に)。手元では環境変数 `TUNE_<NAME>` で上書きでき、提出時 (`ONLINE_JUDGE`) は `constexpr`。
- 書けるのはリテラルだけ (8 進数は不可)。型は整数系 / `double` / `float` / `bool` (`bool` は `{false, true}`)。1 行に 1 つ、行頭から書く。コメントや `#if 0` の中の PARAM 行も読まれる。
- 手元では実行時定数なので、提出版 (`constexpr`) より少し遅い。グローバルの PARAM は、それを使うグローバル変数より前に書く (手元では動的初期化になるため)。

```sh
uv run tune.py                      # 探索 (Ctrl-C でいつ止めてもよい)
uv run tune.py --only T0,BEAM       # 一部だけ調整
uv run tune.py apply                # 最良値を main.cpp の PARAM に書き戻す (実行中でも可)
uv run tune.py show                 # study 一覧・上位 trial・重要度
```

- コンテスト開始時に `tune.py` 冒頭の `TIME_LIMIT` (超えたら失敗扱い) と `OBJECTIVE` を確認する。
- 目的関数の既定は生スコアの平均 (`pahcer_config.toml` の objective に従い最大化 / 最小化)。WA・TL 超過のケースは、最大化なら 0 点、最小化なら巨大なペナルティ。
- `--objective relative` で相対スコアの平均。基準は開始時点の `pahcer/best_scores.json` なので、先に一度 `pahcer run` しておく。
- 解答・ビジュアライザなどの実行ファイル、出力先、best_scores は `.tune/` にコピーして使うので、調整中に通常の `pahcer run` をしても干渉しない (CPU は取り合う)。ただし test_steps に `current_dir` があると分けられない。
- 同じ条件 (main.cpp・探索範囲・seed 範囲・並列数・目的関数・TL。relative なら best_scores も) なら続きから再開。main.cpp は空白の違いや調整対象の値・範囲の違いを無視して比べる。ヘッダーや Makefile の変更は見ないので、変えたら `--new` を付ける。
- 条件が変わると新しい study を作り、デフォルト値と、共通パラメータが最も多い過去の study の上位 5 件から始める。
- `apply` / `show` の対象は最後に実行した study (`--study` で指定も可)。その study の実行後に main.cpp (調整対象外の値やコード) が変わっていると、書き戻す値は今のコードと一緒には評価されていないので警告が出る。
- 並列数は `--threads`。時間で打ち切る解法は E コアで遅くなるので、精度重視なら P コア数程度に。
- 初回は uv が optuna などを入れるので、コンテスト前に一度 `uv run tune.py --help` しておく。
