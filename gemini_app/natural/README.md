# Gemini アプリでの判定

続きの対と Claude Code の報告文 (data/eval_natural.jsonl、391本) を、Gemini アプリで判定してもらうためのファイル。

## やること
1. `batch-01.md` 〜 `batch-14.md` を1つずつ、**毎回新しいチャット**に添付 (または中身を貼り付け) して送る。
   - 新しいチャットにするのは、前のファイルの本文や判定に引きずられないようにするため。
   - 同じ冒頭から書いた3本 (人間・Opus・Sonnet) は別々のファイルに入れてあり、どれを誰が書いたかは書いていない。
2. 返ってきた答え (1行1つの JSON) を、そのまま `answers/batch-01.txt` のように同じ番号で保存する。
   - 途中で止まったら「続けて」と頼み、続きも同じファイルに足す。
   - 28行そろわなくても大丈夫。取り込むときに足りない本数を表示する。
3. プッシュしてもらえれば、こちらで取り込んで採点する:

```
python scripts/gemini_app_batches.py import gemini_app/natural --replay runs/p1/opus-0.3.0/replay --out runs/p1/gemini-app/replay
iwakan check data/eval_natural.jsonl --field text --context-field scene --model replay:runs/p1/gemini-app/replay --prompt-version 0.3.0 --out runs/p1/gemini-app/r1.jsonl
python scripts/pair_eval.py data/pairs.jsonl gemini=runs/p1/gemini-app/r1.jsonl
```
