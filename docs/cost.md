# 費用の実測と計算

README の「費用の目安」の表の、測定条件と計算のしかたです。

## 測定の条件

- 2026-12-04 に、Gemini API の OpenAI 互換エンドポイントで測りました。キーは `IWAKAN_API_KEY` で渡しました。
- 思考レベルは指定していません (モデル側の既定の思考レベル)。
- `--max-chars 7000`、context なし、プロンプト 0.3.0、キャッシュなし。
- 既定の `--max-chars 2000` では、測定した版で 1,043字が1回、5,060字が4回、20,085字が12回の呼び出しになります。
- gemini-4-neon の回数には、思考で出力の上限 (4,096トークン) を使い切って応答が空になり、送り直した分を含みます (1,043字で1回、20,085字で2回)。今の版の出力の上限の扱いは [architecture.md](architecture.md#出力の上限) にあります。

```
export IWAKAN_API_KEY=<Gemini API のキー>
iwakan check a.txt --base-url https://generativelanguage.googleapis.com/v1beta/openai/ --model gemini-3.8-flash --max-chars 7000
```

`GEMINI_API_KEY` だけで使える Gemini API (直結) の経路の費用は、まだ測っていません。既定の判定役 (`gemini-4-neon-medium`) はこの経路で動きます。

```
export GEMINI_API_KEY=<Gemini API のキー>
iwakan check a.txt --model gemini:gemini-3.8-flash
iwakan check a.txt --model gemini:gemini-4-neon-medium
```

## 費用の計算

- 費用 = 入力トークン × 入力単価 + 課金対象の出力トークン × 出力単価。キャッシュされた入力は、キャッシュ入力の単価で計算しました。
- 課金対象の出力トークンは `total_tokens − prompt_tokens` で、思考トークンを含みます。応答の `completion_tokens` は思考トークンを含まないので、そのまま使うと費用が少なく出ます。
- 呼び出し1回ごとの固定部分 (指示と分類表と例) は約4,000トークンです (`iwakan estimate` の概算)。
- 結果の `meta.usage` に、実際の入力・キャッシュ済み入力・出力 (思考を含む)・思考のトークン数が入ります。OpenAI 互換の経路で `completion_tokens` が思考を含まない接続先では、`total_tokens − prompt_tokens` を出力として数えます。

## 単価

100万トークンあたりの USD で、Standard の有料枠の値です。

- gemini-3.8-flash: 入力 $0.75、出力 $3.75、キャッシュ入力 $0.075 ([料金ページ](https://ai.google.dev/gemini-api/docs/pricing)、2026-12-04 参照)。2027-01-01 から入力 $1.50、出力 $7.50 に上がります。
- gemini-4-neon: 入力 $3.00、出力 $15.00、キャッシュ入力 $0.15。料金ページに載っていなかったため、Google の発表の単価を使いました。
