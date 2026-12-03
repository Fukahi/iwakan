# iwakan (仮称)

AIが書いた日本語を渡すと、不自然な箇所を文字位置で示し、分類・理由・修正例を返す CLI 兼 Python ライブラリです。
総合点ではなく「どこが・なぜ不自然か」を返します。分類は14項目です (`iwakan taxonomy`)。

状態: v0.1 の開発中です。

## 使い方

```bash
pip install -e .
export GEMINI_API_KEY=...   # 標準の判定役 (Gemini)。ANTHROPIC_API_KEY / OPENAI_API_KEY でも動きます

iwakan check "指摘を直して、dev に出し直しました。"
iwakan check reply.txt --context "恋人どうしの会話。話し手は気が強く、ため口"
cat reply.txt | iwakan check - --json
iwakan check outputs.jsonl --field text --context-field scene --out report.jsonl --concurrency 8
iwakan compare a.txt b.txt --context "エンジニア向けの開発報告"
iwakan estimate outputs.jsonl --price-in 3 --price-out 15
iwakan rules report.jsonl results/ --min-count 3 > writing-rules.md
iwakan taxonomy
```

APIキーなしで処理の流れだけを確かめるには `--model mock` を使います (決まった言い回しを拾うだけのモックで、診断能力はありません)。

| オプション | 役割 |
| --- | --- |
| `--model` / `--base-url` | ジャッジの差し替え。`gemini:<モデル>`、`anthropic:<モデル>`、`openai:<モデル>`、`agy:<モデル>` (Antigravity CLI)、`replay:<フォルダ>`。ローカルモデルは `--base-url http://localhost:11434/v1 --model <モデル>`。`--base-url` の接続先には `OPENAI_API_KEY` を送らず、`IWAKAN_API_KEY` (`--api-key-env` で変更可) を送る |
| `--judges a,b,c` | 複数ジャッジの多数決。過半数が指摘した箇所だけを残す (`--min-votes` で変更)。`agy:`・`gemini:`・`anthropic:` と明示した指定には `--base-url` を使わないので、ローカルモデルと混ぜられる |
| `--only L1,R1` / `--skip D4` / `--use tech` | 分類の絞り込み。`--use` は用途 (同梱の分類表では chat / fiction / tech。`--taxonomy` の分類表の用途も使える) の既定で分類を無効にする |
| `--context` | 場面や人物設定。R1 と C1 は context がないと判定しない |
| `--fail-on 2` | 重さ2以上の指摘があれば終了コード1。JSONL で判定できなかった行が1件でもあれば、指摘の有無にかかわらず終了コード2。CI 用 |
| `--text` | 入力をファイル名として扱わず、文字列そのものとして診断する |
| `--prompt-version` / `--max-chars` | プロンプトのバージョン (既定 0.3.0) と、長文を分けるときの上限の字数 (既定 2000) |
| `--max-cost 1.00` | 見積もりが上限 (USD) を超えたら実行しない。単価は `--price-in` / `--price-out` (USD / 100万トークン) で渡す |
| `--source-model` | 診断対象の生成元。ジャッジと同じ系列なら警告する |
| `--no-cache` | キャッシュ (`~/.cache/iwakan/`) を使わない |

## 判定役

`--model` を省くと、Gemini の gemini-4-neon を思考レベル medium で使います (表記は `gemini-4-neon-medium`)。思考レベルは `--model gemini-4-neon-high` のように末尾で指定します。

使える接続先は次のとおりです。`--model` で選ぶか、省いたときは上から順に見つかったものを使います。

1. **Gemini API** (標準): `GEMINI_API_KEY` (または `GOOGLE_API_KEY`)。
2. **Anthropic API**: `ANTHROPIC_API_KEY`。
3. **OpenAI API、または OpenAI 互換のサーバー**: `OPENAI_API_KEY`。ローカルモデルや互換サービスは `--base-url` で指定します (キーの渡し方は上の表)。
4. **Antigravity CLI (agy)** (任意): 手元に `agy` コマンドがあれば、APIキーなしで `--model agy:gemini-4-neon-medium` として使えます。省略時は、Antigravity CLI があれば Gemini API より先に使います。

Anthropic や OpenAI の結果は標準の判定役とは傾向が違うことがあるので、比較用として扱ってください。思考レベルの送り方や出力の上限などの細かい動きは [docs/architecture.md](docs/architecture.md)、プロンプトの版ごとの変更と既知の誤検出は [CHANGELOG.md](CHANGELOG.md) にあります。

## 費用の目安 (Gemini API)

本文は既定で2,000字ごとに分けて判定します。呼び出し1回ごとに指示と分類表と例 (約4,000トークン) が乗るため、費用はおおむね2,000字ごとに増えます。長い文書は `--max-chars` を大きくすると呼び出しが減って安くなりますが、見落としが増えるかは確かめていません。

Gemini API で1文書を診断したときの実測です (`--max-chars 7000`)。括弧の中はモデルを呼んだ回数です。

| 文書 | gemini-3.8-flash | gemini-4-neon |
| --- | ---: | ---: |
| 1,043字 | $0.0077 (1回) | $0.1402 (2回) |
| 5,060字 | $0.0065 (1回) | $0.0797 (1回) |
| 20,085字 | $0.0205 (4回) | $0.4020 (6回) |

測定の条件、計算のしかた、単価は [docs/cost.md](docs/cost.md) にあります。実行前の概算は `iwakan estimate` で出せます (単価は `--price-in` / `--price-out` で渡します)。

## 簡易版 (チャットの AI だけで使う)

CLI を入れずに、チャットの AI に同じ基準で診断させる版です。短い文章の推敲向けの簡易版で、CLI と同じ結果になるとは限りません。

- **スキル** (`lite/skill/iwakan-lite/`): Claude Code や Codex など、SKILL.md 形式のスキルに対応したツール向けです。フォルダごとスキルの置き場所にコピーします (Claude Code なら `~/.claude/skills/` かプロジェクトの `.claude/skills/`)。AI 自身が `criteria.md` の基準で判定し、`verify_quotes.py` で引用が本文にあるかを確かめます。本文は会話の外へ送りません。iwakan CLI で診断してほしいと頼んだときだけ、AI が本文の送り先 (判定役) を示して選ばせ、選んだ送り先を `--model` で指定して CLI を使います。
- **貼り付け用のプロンプト** (`lite/prompt.md`): ChatGPT の GPTs やプロジェクトの指示、claude.ai のプロジェクトの指示などに、中身をそのまま貼ります。

CLI と比べて、次の点が弱くなります。

- 引用が本文にあるかを機械で確かめられないことがあり (貼り付け版)、言い換えた引用や本文にない指摘が混ざることがあります。
- 長文を分けずに読むので、後半の見落としが増えます。
- その会話の AI が書いた文章を同じ AI が判定すると、自分の癖に甘くなりがちです。
- 複数モデルの多数決やキャッシュがないので、同じ文章でも結果がぶれます。

長文、大量の文章の一括診断、CI、安定した結果が要る用途には CLI を使ってください。

## 書き方ルールを作る (iwakan rules)

AIが書いた文をまとめて `iwakan check` にかけ、その結果を集計して、CLAUDE.md などのシステムプロンプトに貼れる書き方ルールを作ります。LLM は呼びません。

```bash
iwakan check outputs.jsonl --out report.jsonl
iwakan rules report.jsonl --min-count 3 --top 8 > writing-rules.md
```

- 入力: check の結果 (`--json` の .json、`--out` の .jsonl)。複数ファイルやディレクトリも渡せます。エラー行は飛ばして件数だけ表示します。
- 分類ごとに、ルールの文1行と、実際の指摘から作った例 (引用 → 修正例) を件数の多い順に出します。ルールの文は分類表の `rule` から作ります。
- 例は、修正例のある指摘のうち、よく出た言い回しを優先して選びます (空白と全角・半角の違いは同じ言い回しとして数えます)。片方がもう片方を含む引用 (「ことができます」と「確認することができます」など) は、ほかに例がないときだけ使います。

出力の例:

```markdown
## 日本語の書き方

- **技術用語は、その分野の標準の用語を使う。日常語に言い換えない。** (L1 技術用語の平易化しすぎ、42件)
  - 「出し直しました」→ 「再デプロイしました」
  - 「重なっていた」→ 「重複していた」
```

| オプション | 役割 |
| --- | --- |
| `--min-count 3` | 件数がこれより少ない分類はルールにしない |
| `--top 8` | 件数の多い順に、この数の分類だけ出す |
| `--examples 3` | 分類ごとの例の数 |
| `--min-confidence 0.6` / `--min-severity 2` | 確信度や重さが低い指摘は数えない |
| `--format json` | 件数、重さと確信度の平均、よく出た言い回しも含めて JSON で出す |
| `--title` / `--out` | Markdown の見出し、出力先のファイル |

## Python API

```python
import iwakan

r = iwakan.check("あなたの帰りが遅かったため、私は少し心配していました。", context="恋人どうしの会話。ため口")
for f in r.findings:
    print(f.start, f.end, f.category, f.severity, f.reason, f.suggestion)
print(r.to_json(indent=2))

results = iwakan.check_many(texts, contexts=scenes, concurrency=8)
c = iwakan.compare(text_a, text_b, context="エンジニア向けの開発報告")
print(c.density_winner, c.density_a, c.density_b, c.winner)

judge = iwakan.Judge(model="<モデル名>", base_url="http://localhost:8000/v1")
r = judge.check(text)
```

## APIを使わずにジャッジ役を立てる (リプレイ)

`--model replay:<フォルダ>` を使うと、人や別のエージェントがジャッジ役をできます。手順は [docs/replay.md](docs/replay.md) にあります。

## 出力

`start` / `end` は Unicode コードポイント単位の半開区間で、`text[start:end] == quote` です。位置はジャッジに数えさせず、引用から文字列一致で求めます。本文に見つからない引用は捨てて `dropped_findings` に数えます。
`density_per_1k` は「重さで重み付けした指摘数 ÷ 文字数 × 1000」です。

## 分類表を変える

分類表 (`src/iwakan/resources/taxonomy.yaml`) を複製して `--taxonomy` で渡せば、項目の追加・無効化 (`enabled: false`) ができます。各分類の説明は [docs/taxonomy.md](docs/taxonomy.md) にあります。

## 仕組み

温度0と構造化出力で結果を安定させ、長文は段落の境界で分けて並列に送り、同じ文の結果はキャッシュします。詳しくは [docs/architecture.md](docs/architecture.md) にあります。

## 開発

```bash
pip install -e ".[dev]"
pytest
```

簡易版の判定基準 (`lite/`) は、CLI の既定のプロンプトと分類表から `python scripts/build_lite.py` で作ります。プロンプトか分類表を変えたら実行してください (テストが食い違いを検出します)。

## ライセンス

Apache-2.0
