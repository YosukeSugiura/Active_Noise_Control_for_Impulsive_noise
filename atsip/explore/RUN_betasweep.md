# 実行手順：betasweep（正規化の記憶と再収束の診断）

`betasweep.py` を実行し、途中経過と結果をこのブランチ `atsip/beta-sweep` に push する。作業ディレクトリは `atsip/explore`。

## 準備

1. 既存の作業ツリーに未コミットの変更があれば触らず、別のディレクトリに clone して使う。
2. Python 3.11 以降で numpy、scipy、numba が使えることを確認する。なければ、このリポジトリ専用の仮想環境に入れる。共用の環境は変更しない。
3. `python betasweep.py check` を実行する。「check M=512 ok」と「check M=1024 ok」の両方が出なければ、出力全文を報告して止まる。

## 実行

4. 空きコア数を確認し、並列数は最大 8、かつ空きコア数以下にする。`nice -n 10` を付ける。
5. 次を順に、セッションから切り離して（nohup または tmux）実行する。ログは `out/betasweep_log.txt`。

   ```
   python betasweep.py run --stage 1 --procs 8    # 320 条件
   python betasweep.py run --stage 2 --procs 8    # 120 条件
   ```

   止まったら同じコマンドで再開できる。同じ箇所で 2 回失敗したら、エラー全文を報告して止まる。
6. 起動したらすぐ手を離し、問い合わせに答えられる状態にする。進捗は `out/betasweep/PROGRESS.txt`。
7. 約 10 分ごとに `python betasweep.py report` を実行し、`RESULTS_betasweep.md` と `out/betasweep/PROGRESS.txt` を commit、push する。

## 完了後

8. 440 条件がそろっていることを確認し、report を実行して、`RESULTS_betasweep.md` と `out/betasweep/` の JSON を commit、push する。
9. 下の基準で判定し、結果を `JUDGE_betasweep.md` に書いて push する。基準は結果を見てから変えない。

### 判定（M=512、P5-early-cap、mode=all）

続行：次の 4 つを、同じ 1 つの β がすべて満たす。中止：どの β も満たさない。

- (a) II300 と a120 の両方で、J16 か J64 の対応差の平均が −2 dB 以下、かつ 95% 区間の上限が 0 未満
- (b) G の J16 と J64 の悪化が 0.5 dB 以内
- (c) 4 騒音すべてで last の悪化が 0.1 dB 以内
- (d) 発散の件数が β=0.05 より増えない

### 判定とは分けて書くこと

- M=1024 でも同じ β が満たすか
- 残響時間 0.13、0.26、0.39 s で、post1s が最良の β がどう動くか。式 β=1−10^(−6B/(RT·fs)) の予測は 0.57、0.35、0.25
- インパルスの大きさ（II100 と II300）で最良の β が変わるか
- TP-always-cap でも同じ傾向か

## 禁止

既存ファイルと `betasweep.py` の変更、パラメータや seed の追加、他のブランチへの push、force push、他人のプロセスの停止。
