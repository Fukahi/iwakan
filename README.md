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

`--model` を省くと、Gemini の gemini-4-neon を思考レベル medium で使います (表記は `gemini-4-neon-medium`)。思考レベルを上げたいときは `--model gemini-4-neon-high` のように末尾で指定します。

使える接続先は次のとおりです。`--model` で選ぶか、省いたときは上から順に見つかったものを使います。

1. **Gemini API** (標準): `GEMINI_API_KEY` (または `GOOGLE_API_KEY`) を設定します。モデル名の末尾の思考レベル (`-minimal` / `-low` / `-medium` / `-high` / `-xhigh`) を `thinkingConfig.thinkingLevel` として送り、temperature と seed は送りません。Gemini API の公式ドキュメントで確認できる思考レベルは low / medium / high です。
2. **Anthropic API**: `ANTHROPIC_API_KEY`。
3. **OpenAI API、または OpenAI 互換のサーバー**: `OPENAI_API_KEY`、またはローカルモデルなら `--base-url http://localhost:11434/v1 --model <モデル>`。キーが要る互換サービスでは `IWAKAN_API_KEY` に入れます (`OPENAI_API_KEY` は OpenAI 本体と `OPENAI_BASE_URL` の接続先にだけ送ります)。モデル名の末尾に思考レベルを付けると (`gemini-4-neon-medium` など)、`reasoning_effort` として送り、Gemini 直結と同じく temperature と seed は送りません (Gemini の OpenAI 互換エンドポイントの公式ドキュメントで確認できる値は low / medium / high)。名前から思考モデルと分かるもの (gemini-2.5 以降、o 系、gpt-5) は、出力の上限を最初から 32,768トークンにして送ります。
4. **Antigravity CLI (agy)** (任意): 手元に Antigravity CLI の `agy` コマンドがあれば、APIキーなしで `--model agy:gemini-4-neon-medium` として使えます。省略時は、Antigravity CLI があれば Gemini API より先に使います。場所は `IWAKAN_AGY_COMMAND` で変えられます。

Anthropic や OpenAI の結果は標準の判定役とは傾向が違うことがあるので、比較用として扱ってください。

プロンプトは 0.3.0 が既定です。その場面の書き手が実際に使う表現か、書き言葉として定着した表現かをすべての語句で確かめ、無理に文学的にした言い回しや普段見かけない比喩を L3 として指摘させます。方言・話し言葉・キャラクターの口癖は、場面に合っていれば指摘しません。前のプロンプトは `--prompt-version 0.2.0` で使えます。

既知の誤検出: プロンプト 0.2.0 では、関西弁の命令形「考え。」を口調の崩れ (C1) として指摘した例があります。0.3.0 で方言を指摘しない指示と例を足しましたが、実際のモデルではまだ確かめていません。C1 の指摘は確かめてから使ってください。

## 費用の目安 (Gemini API)

本文は既定で2,000字ごとに分けて判定します。呼び出し1回ごとに指示と分類表と例 (約4,000トークン、`iwakan estimate` の概算) が乗るため、費用はおおむね2,000字ごとに増えます。長い文書は `--max-chars` を大きくすると呼び出しが減って安くなりますが、見落としが増えるかは確かめていません。

Gemini API で1文書を診断したときの費用を実測しました (2026-12-04)。括弧の中はモデルを呼んだ回数です。

| 文書 | gemini-3.8-flash | gemini-4-neon |
| --- | ---: | ---: |
| 1,043字 | $0.0077 (1回) | $0.1402 (2回) |
| 5,060字 | $0.0065 (1回) | $0.0797 (1回) |
| 20,085字 | $0.0205 (4回) | $0.4020 (6回) |

測定の条件:

- 経路は Gemini API の OpenAI 互換エンドポイントです。キーは `IWAKAN_API_KEY` で渡しました。当時はこの経路で思考レベルを送っていなかったので、モデル側の既定の思考レベルで動いた値です。
- `--max-chars 7000`、context なし、プロンプト 0.3.0、キャッシュなしで測りました。
- 既定の `--max-chars 2000` では、測定した版で 1,043字が1回、5,060字が4回、20,085字が12回の呼び出しになります。
- gemini-4-neon の回数には、思考で出力の上限 (当時の OpenAI 互換経路の 4,096トークン) を使い切って応答が空になり、再試行した分を含みます (1,043字で1回、20,085字で2回)。今の版では、思考モデルには最初から 32,768トークンの上限を送ります。それ以外のモデルでも、出力の上限に達して応答が空や途中で切れたときは、上限を4倍 (最大 32,768トークン) にして送り直し、上げた上限を次の呼び出しでも使います。

```
export IWAKAN_API_KEY=<Gemini API のキー>
iwakan check a.txt --base-url https://generativelanguage.googleapis.com/v1beta/openai/ --model gemini-3.8-flash --max-chars 7000
```

費用の計算:

- 費用 = 入力トークン × 入力単価 + 課金対象の出力トークン × 出力単価。キャッシュされた入力は、キャッシュ入力の単価で計算しました。
- 課金対象の出力トークンは `total_tokens − prompt_tokens` で、思考トークンを含みます。応答の `completion_tokens` は思考トークンを含まないので、そのまま使うと費用が少なく出ます。
- 単価は100万トークンあたりの USD で、Standard の有料枠の値です。
  - gemini-3.8-flash: 入力 $0.75、出力 $3.75、キャッシュ入力 $0.075 ([料金ページ](https://ai.google.dev/gemini-api/docs/pricing)、2026-12-04 参照)。2027-01-01 から入力 $1.50、出力 $7.50 に上がります。
  - gemini-4-neon: 入力 $3.00、出力 $15.00、キャッシュ入力 $0.15。料金ページに載っていなかったため、Google の発表の単価を使いました。

OpenAI 互換の設定をしなくても、`GEMINI_API_KEY` だけで Gemini API を使えます。この経路では思考レベルをモデル名の末尾で指定でき、既定の判定役 (`gemini-4-neon-medium`) もこの経路で動きます。この経路の費用はまだ測っていません。

```
export GEMINI_API_KEY=<Gemini API のキー>
iwakan check a.txt --model gemini:gemini-3.8-flash
iwakan check a.txt --model gemini:gemini-4-neon-medium
```

実行前の概算は `iwakan estimate` で出せます (単価は `--price-in` / `--price-out` で渡します)。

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

簡易版の判定基準は、CLI の既定のプロンプトと分類表から `python scripts/build_lite.py` で作ります。プロンプトか分類表を変えたら実行してください (テストが食い違いを検出します)。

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

`--model replay:<フォルダ>` は、人や別のエージェントがジャッジ役をするための接続先です。

1. 1回目の実行で、ジャッジに送る内容が `<フォルダ>/<キー>.prompt.json` に書き出されて止まります。
2. 各プロンプトへの回答 (スキーマどおりの JSON) を `<キー>.response.json` に置きます。
3. 同じコマンドを再実行すると、回答を読み込んで結果を出します。長い文は分割されるので、2〜3を繰り返します。

CLI で動くモデルに回答させるには `scripts/replay_with_command.py <フォルダ> --cmd "<コマンド>"` を使います (プロンプトを標準入力で渡し、標準出力の JSON を保存します)。

## 出力

`start` / `end` は Unicode コードポイント単位の半開区間で、`text[start:end] == quote` です。
ジャッジには位置を数えさせず、原文を引用させて、位置はライブラリ側で文字列一致によって求めます
(一致しなければ空白と全角・半角を正規化して探し直し、それでも見つからなければ捨てて `dropped_findings` に数えます)。
`density_per_1k` は「重さで重み付けした指摘数 ÷ 文字数 × 1000」です。

## 仕組み

- 温度0。seed を指定できる API では固定します。Gemini の思考レベルを指定したときは、temperature と seed を送らず思考レベルで制御します。
- 構造化出力 (JSON スキーマ) を使います。OpenAI 互換は `json_schema`、Anthropic はツールの強制、Gemini は `responseSchema`。受け付けないサーバーと Antigravity CLI では、スキーマをプロンプトに1回だけ載せ、JSON として読めなければ1回だけ再試行します。Anthropic では指示・分類表と例にプロンプトキャッシュの印を付け、出力の上限で切れたときは上限を上げて送り直します。Gemini API (直結) は出力の上限を送らないのでモデルの最大まで使え、それでも切れたときは分かるエラーにします。
- 429 (呼び出しの制限) では、サーバーが示す待ち時間 (`Retry-After`、または Gemini の `retryDelay`) に従って再試行します (最大60秒)。
- 通信の失敗や壊れた応答は、その文だけのエラーになります (バッチ全体は止まりません)。
- 長い文は段落の境界で約2,000字ごとに (`--max-chars` で変更可)、分割数がなるべく少なく、長さがなるべく均等になるように分け、直前の段落を文脈として添えます。文末の閉じかっこ (「……。」) の内側では切りません。分けた部分は並列に送ります。1つのジャッジがプロバイダへ同時に送る数は、バッチの行と分けた部分を合わせて `--concurrency` (既定 4) までです。
- キャッシュのキーは「送ったメッセージとスキーマ・本文・context・分類表・プロンプトのバージョン・モデル・パラメータ」のハッシュです。同じ文を並列で同時に診断しても、送るのは1回です。
- 比較は A・B を単独で診断した密度が主な結果です (`density_winner`)。あわせて A→B、B→A の2通りの順で尋ね、答えが一致したときだけ勝ちとします (`winner`)。4回の呼び出しは並列です。長さの比が1.5を超えたとき、密度と並べた答えが食い違ったときは警告します。
- 分類表は `src/iwakan/resources/taxonomy.yaml`、プロンプトは `src/iwakan/resources/prompts/<バージョン>/` にあります。分類表を複製して `--taxonomy` で渡せば、項目の追加・無効化 (`enabled: false`) ができます。

## 開発

```bash
pip install -e ".[dev]"
pytest
```

## ライセンス

Apache-2.0
