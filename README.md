# iwakan (仮称)

AIが書いた日本語を渡すと、不自然な箇所を文字位置で特定し、分類（14項目）・理由・修正例を返す CLI 兼 Python ライブラリです。
総合点ではなく「どこが・なぜ不自然か」を具体的に返します。

> 状態: v0.1 開発中

## クイックスタート

```bash
pip install -e .
export GEMINI_API_KEY=...  # 標準の判定役 (Gemini)。ANTHROPIC_API_KEY / OPENAI_API_KEY でも動作します

# テキストやファイルを診断
iwakan check "指摘を直して、dev に出し直しました。"
iwakan check reply.txt --context "恋人どうしの会話。話し手は気が強く、ため口"
cat reply.txt | iwakan check - --json

# JSONL を並列で一括診断
iwakan check outputs.jsonl --field text --context-field scene --out report.jsonl --concurrency 8

# 2つの文章を比較
iwakan compare a.txt b.txt --context "エンジニア向けの開発報告"

# 実行前の費用を見積もる
iwakan estimate outputs.jsonl --price-in 3 --price-out 15

# 診断結果からシステムプロンプト用の書き方ルールを生成
iwakan rules report.jsonl results/ --min-count 3 > writing-rules.md

# 分類一覧を表示
iwakan taxonomy

# キャッシュの件数を見る・古いものを消す
iwakan cache info
iwakan cache prune --older-than 30d
```

APIキーなしで処理の流れだけ確認したい場合は `--model mock` を使います（固定フレーズを拾うモックで、診断能力はありません）。

### 主なオプション (iwakan check)

| オプション | 役割 |
| --- | --- |
| `--model` / `--base-url` | 判定役の指定。`gemini:<モデル>`、`anthropic:<モデル>`、`openai:<モデル>`、`agy:<モデル>`、`replay:<フォルダ>`。ローカルモデルは `--base-url http://localhost:11434/v1 --model <モデル>` |
| `--api-key-env` | `--base-url` 指定時に使うAPIキーの環境変数名（既定: `IWAKAN_API_KEY`） |
| `--judges a,b,c` | 複数ジャッジの多数決。過半数が指摘した箇所のみ採用（`--min-votes` で閾値を変更可）。`agy:`・`gemini:`・`anthropic:` と明示した指定には `--base-url` を適用しないため、ローカルモデルと混在可能 |
| `--only` / `--skip` / `--use` | 分類の絞り込み（例: `--only L1,R1`、`--skip D4`、`--use tech`）。同梱分類表の用途は chat / fiction / tech |
| `--taxonomy` | カスタム分類表 YAML のパス（項目の追加や `enabled: false` による無効化が可能） |
| `--context` | 場面や人物設定。R1 と C1 は context があるときのみ判定 |
| `--fail-on 2` | CI 用。重さ2以上の指摘があれば終了コード 1、JSONL に判定失敗行があれば終了コード 2 |
| `--text` | 引数をファイルパスではなくテキストそのものとして扱う |
| `--prompt-version` / `--max-chars` | プロンプトのバージョン（既定: 0.3.0。0.4.0 は例を減らした試験版）と長文分割の上限字数（既定: 2000） |
| `--triage-model` | 2段階判定（既定はオフ）。先に軽いモデルで判定し、指摘がなかった部分は本命のモデルに送りません。見落としが増えることがあります（`--triage-audit 0.05` で一部を本命にも送って確かめられます） |
| `--max-cost 1.00` | 見積もりが上限 (USD) を超える場合は実行を中止（`--price-in` / `--price-out` と併用） |
| `--source-model` | 診断対象テキストの生成元モデル。判定役と同系列なら警告を表示 |
| `--no-cache` | キャッシュ（`~/.cache/iwakan/`）を使わずに実行 |

## 判定役 (モデルと接続先)

`--model` を省略すると、既定の判定役 `gemini-4-neon-medium`（思考レベル medium）を使います。思考レベルはモデル名末尾の `-minimal` / `-low` / `-medium` / `-high` / `-xhigh` で指定できます（公式ドキュメントで確認できる値は low / medium / high）。

対応している接続先は以下のとおりです。省略時は設定済みの環境から自動選択されます（`agy` コマンドが利用可能な場合は Gemini API より優先されます）。

- **Gemini API（標準）**: `GEMINI_API_KEY` または `GOOGLE_API_KEY`。思考レベルは `thinkingConfig.thinkingLevel` として送信されます。同じ指示と例で5回以上呼び出すときは、その部分を明示的なコンテキストキャッシュに保存します（`IWAKAN_GEMINI_CONTEXT_CACHE=0` で無効）。
- **Anthropic API**: `ANTHROPIC_API_KEY`。プロンプトキャッシュに対応しています。
- **OpenAI API / OpenAI 互換サーバー**: OpenAI 本体と `OPENAI_BASE_URL` の接続先は `OPENAI_API_KEY`、`--base-url` で指定した互換サーバーは `IWAKAN_API_KEY` を使います。思考レベルは `reasoning_effort` として送信されます。
- **Antigravity CLI (agy)**: 手元に `agy` があれば APIキーなしで `--model agy:gemini-4-neon-medium` のように利用できます（実行パスは `IWAKAN_AGY_COMMAND` で変更可）。

> Anthropic や OpenAI は標準の判定役と指摘傾向が異なるため、比較用として扱ってください。

プロンプトの版ごとの変更と既知の誤検出は [CHANGELOG.md](CHANGELOG.md) にあります。

## 費用の目安

既定では本文を2,000字ごとに分割して判定します。呼び出し1回ごとに指示・分類表・例（約4,000トークン）が入力に乗るため、`--max-chars` を大きくすると呼び出し回数が減りコストが下がります（見落としが増えるかは確かめていません）。

Gemini API（OpenAI 互換エンドポイント、`--max-chars 7000`、キャッシュなし、2026-12-04 実測）での1文書あたりの目安です。括弧内は API 呼び出し回数です。

| 文書長 | gemini-3.8-flash | gemini-4-neon |
| --- | ---: | ---: |
| 1,043字 | $0.0077 (1回) | $0.1402 (2回) |
| 5,060字 | $0.0065 (1回) | $0.0797 (1回) |
| 20,085字 | $0.0205 (4回) | $0.4020 (6回) |

gemini-4-neon の回数には、出力の上限で応答が空になって送り直した分を含みます。測定条件・計算式・単価は [docs/cost.md](docs/cost.md) にあります。

実行前の概算は `iwakan estimate` で確認できます（単価は USD / 100万トークンで指定）。

```bash
iwakan estimate outputs.jsonl --price-in 3 --price-out 15
```

## 書き方ルールを作る (iwakan rules)

`iwakan check` の結果（.json / .jsonl、ディレクトリ指定可）を集計し、CLAUDE.md やシステムプロンプトにそのまま貼れる書き方ルールを出力します。LLM は呼び出しません。

```bash
iwakan check outputs.jsonl --out report.jsonl
iwakan rules report.jsonl --min-count 3 --top 8 > writing-rules.md
```

出力例:

```markdown
## 「悪い文体で」書き直させて、詰め込みすぎた文を見つける (iwakan unfold)

`iwakan unfold` は、`check` とは別のやり方で指摘を作ります。

`check` は、判定役に「この文章のどこが不自然か」を判断させます。けれども、判定役が Claude のときは、Claude が「自然」「良い」と感じる書き方が、Claude 自身の書き方に寄っています。そのため、Claude が書いた文章の癖、とくに説明を削って詰め込みすぎる癖は、Claude が読んでも見つけにくいことが分かりました。

そこで `unfold` では、判定役に良し悪しを判断させません。判定役にさせるのは、次の 2 つだけです。

1. 文章を「あなたが悪いと思う文体で書き直してください」と頼んで、書き直させる。Claude にこう頼むと、普段は削っている説明（言葉の意味、誰が何をしたか、数字の意味、理由、途中の段取りなど）が書き足されます。
2. 元の文章の 1 文ずつについて、書き直しのどの部分になったかを対応づけさせる。

そのうえで、文ごとに「広がり」を計算します。広がりは、書き直しで対応する部分の字数を、元の文の字数で割ったものです。たとえば 20 字の文が書き直しで 60 字になっていれば、広がりは 3 倍です。広がりが大きい文ほど、説明を削って詰め込んでいた可能性が高い文として、書き直しを直し方の例に添えて返します。

```sh
iwakan unfold report.md --model anthropic:claude-opus-5-5
iwakan unfold reports.jsonl --model anthropic:claude-opus-5-5 --out unfold.jsonl   # まとめて
```

- `--min-ratio` 広がりがこの倍率以上の文だけを指摘します（既定は 2.0 倍）。
- `--min-chars` これより短い文は指摘しません（既定は 10 字）。見出し、表の行、太字だけの行は指摘しません。
- `--json` 書き直しの全文も含めて JSON で出します。

判定役には、手元の Claude Code の `claude` コマンドも使えます（`--model claude-cli:opus`）。API キーはいりません。

### Claude Code の返事を、毎回自動で調べる

Claude Code の Stop フック（Claude が返事を書き終えたときに動くフック）に `iwakan hook stop` を登録すると、Claude の返事が終わるたびに、その返事を `iwakan unfold` にかけます。詰め込みすぎた文が見つかると、Claude がその指摘をそのままあなたに見せます。

```json
{"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "iwakan hook stop", "timeout": 900}]}]}}
```

- 判定役は、手元の `claude` コマンド（Opus）です。変えるときは `IWAKAN_HOOK_MODEL` に書きます。
- 300 字より短い返事は調べません（`IWAKAN_HOOK_MIN_CHARS`）。
- `IWAKAN_HOOK_REQUIRE_JAPANESE=1` にすると、Claude の返事が日本語で書かれていなかったとき（50 字以上で、日本語の字が半分に満たないとき）、日本語で書き直してもらいます。日本語でない返事は、どちらにしても unfold では調べません。
- `IWAKAN_HOOK_MODE=fix` にすると、指摘を見せるかわりに、Claude に返事全体を書き直してもらいます。
- `IWAKAN_HOOK_LOG` にファイルの場所を書くと、毎回の結果を 1 行ずつ書き足していきます。1 行には、日時、判定役のモデル、書き直しを頼んだときの言葉、元の返事、書き直し、全部の文についての「元の文と書き直しの組」（指摘にならなかった文も含みます）、指摘が入ります。
- `IWAKAN_HOOK_LOG_COMMIT=1` にすると、書き足すたびに、その記録のファイルだけを git に保存して push します。クラウドのように作業場所が消える環境でも、記録が残ります。ほかの変更は巻き込みません。
- 1 回調べるのに、判定役を 2 回呼ぶので、20 秒ほどかかります。

向いているのは、作業報告や説明文のように、読む人に説明が足りないことが問題になる文章です。小説や百科事典ふうの文章で試したときは、書き直しが同じ意味の言葉を重ねて長くするだけになりやすく、指摘として使えるものは一部でした。

## 日本語の書き方

- **技術用語は、その分野の標準の用語を使う。日常語に言い換えない。** (L1 技術用語の平易化しすぎ、42件)
  - 「出し直しました」→ 「再デプロイしました」
  - 「重なっていた」→ 「重複していた」
```

修正例がある指摘から頻出の言い回しを優先抽出します（空白・全角半角の違いは正規化して集計し、ほかの例を含む引用・ほかの例に含まれる引用は優先度を下げます）。

| オプション | 役割 |
| --- | --- |
| `--min-count 3` | 指定件数未満の分類を除外 |
| `--top 8` | 件数の多い順に上位 N 分類のみ出力 |
| `--examples 3` | 分類ごとの例示数 |
| `--min-confidence 0.6` / `--min-severity 2` | 確信度・重さの下限フィルタ |
| `--format json` | 件数・重さ/確信度の平均・頻出表現を JSON 出力 |
| `--title` / `--out` | Markdown の見出し文字列 / 出力先ファイル |

## 簡易版 (チャット AI だけで使う)

CLI を入れずに、チャットの AI に同じ判定基準を使わせる簡易版を同梱しています。短文の推敲向けです。

- **スキル** (`lite/skill/iwakan-lite/`): Claude Code や Codex など SKILL.md 対応ツール向け。`~/.claude/skills/` や `.claude/skills/` にコピーして使います。`verify_quotes.py` で引用が本文に存在するかをローカル検証します。
- **貼り付け用プロンプト** (`lite/prompt.md`): ChatGPT の GPTs / プロジェクトや claude.ai のプロジェクト指示に貼り付けて使います。

長文の分割診断・一括バッチ・多数決・キャッシュ・CI 連携が必要な場合は CLI を使ってください（同じ会話の AI に自作テキストを判定させると評価が甘くなる点にも注意が必要です）。

## Python API

```python
import iwakan

# 単文診断
r = iwakan.check(
    "あなたの帰りが遅かったため、私は少し心配していました。",
    context="恋人どうしの会話。ため口",
)
for f in r.findings:
    print(f.start, f.end, f.category, f.severity, f.reason, f.suggestion)
print(r.to_json(indent=2))

# バッチ診断
results = iwakan.check_many(texts, contexts=scenes, concurrency=8)

# 比較
c = iwakan.compare(text_a, text_b, context="エンジニア向けの開発報告")
print(c.density_winner, c.density_a, c.density_b, c.winner)

# カスタムジャッジ
judge = iwakan.Judge(model="<モデル名>", base_url="http://localhost:8000/v1")
r = judge.check(text)
```

## API を使わずに判定する (リプレイ)

`--model replay:<フォルダ>` を使うと、人や別エージェントを判定役として差し込めます。

1. 初回実行で `<フォルダ>/<キー>.prompt.json` を書き出して停止します。
2. スキーマに沿った回答 JSON を `<キー>.response.json` として配置します。
3. 同じコマンドを再実行すると結果を読み込みます（長文分割がある場合は 2〜3 を繰り返します）。

外部 CLI コマンドで回答を自動化したい場合は `scripts/replay_with_command.py <フォルダ> --cmd "<コマンド>"` を使えます。詳しくは [docs/replay.md](docs/replay.md) にあります。

## 出力仕様と設計のポイント

- **正確な文字位置**: `start` / `end` は Unicode コードポイント単位の半開区間（`text[start:end] == quote`）です。LLM に位置を数えさせず、原文の引用をライブラリ側で照合して位置を求めます（照合不能な指摘は除外し `dropped_findings` に計上。参考に渡した直前の段落を引用した指摘は `prev_paragraph_quotes` に別に計上）。
- **トークン使用量**: `meta.usage` に呼び出し回数（うちキャッシュから返した回数）と、入力・キャッシュ済み入力・出力（思考を含む）・思考のトークン数を記録します。キャッシュから返した呼び出しのトークンは数えません。
- **密度スコア**: `density_per_1k` は「重さで重み付けした指摘数 ÷ 文字数 × 1000」です。
- **安定した推論とリトライ**: 構造化出力（JSON スキーマ）と温度 0（思考レベル指定時は思考レベルで制御）を使用します。レート制限 (429) 時の待機再試行（同じ接続先への並列の呼び出しも一緒に待ちます）、出力上限到達時の上限引き上げ再試行、バッチ実行時の行単位エラー隔離に対応しています。
- **分割並列とキャッシュ**: 長文は段落境界（文末の閉じかっこ内側を避けて）均等に分割し、直前の段落を文脈として添えて `--concurrency`（既定 4）並列で処理します。キャッシュは入力・設定・モデル等のハッシュで管理し、同一文の同時リクエストも重複排除します。JSONL は context のある行とない行をまとめて送り（プロンプトキャッシュが効きやすくなります）、出力は入力の順に書き出します。
- **バイアスを抑えた比較**: `compare` は A/B 単独診断の密度 (`density_winner`) を主指標としつつ、A→B・B→A の両順序で比較して一致した場合のみ `winner` を決定します。

内部の仕組みの詳細は [docs/architecture.md](docs/architecture.md) にあります。

## 開発

```bash
pip install -e ".[dev]"
pytest
```

- 分類表は `src/iwakan/resources/taxonomy.yaml`、プロンプトは `src/iwakan/resources/prompts/<バージョン>/` にあります。
- プロンプトまたは分類表を変更した際は、簡易版の同期のため以下を実行してください（不一致があるとテストが失敗します）。

```bash
python scripts/build_lite.py
```

## ライセンス

Apache-2.0
