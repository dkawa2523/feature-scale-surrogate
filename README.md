# 形状サロゲート再開 ｜ Codex 作業用リポジトリ

既知の表面反応・粒子輸送則から将来の3D加工形状を予測し、どの情報を捨てると局所欠陥を見逃すかを検証する。前回の無次元モデルと、最小の比較実験を同梱した。生産用ソルバーや実機データは含まない。

## 最初の5分

1. ZIPなら展開した `wafer-shape` をVS Codeで開く。Git履歴が必要な場合は、代わりに同じ初期版の `wafer-shape.bundle` を `git clone -b main wafer-shape.bundle wafer-shape` で展開する。両方の操作は不要。bundleからのクローンのoriginはローカルファイルを指す。
2. このREADMEと `AGENTS.md` が見える階層で以下を実行する。ZIPを利用しGit管理を始める場合は、他のリポジトリの外で初期コミットを作ってから作業する（`git init -b main`、`git add .`、`git commit -m "Import research baseline"`）。
3. VS CodeのCodexで `CODEX.md` の「開始」の枠だけを送る。現在の作業は `STATUS.md` で管理する。

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r reference/requirements.txt
python check.py
python accept_local.py
```

Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0、Linux CPUで実行。GPU、学習データ、外部サービスの設定は不要。全再現は Bash を使用する。インストール後の実験にはネットワーク接続不要。

## どのコマンドを使うか

|コマンド|何を確認するか|何を意味しないか|
|---|---|---|
|`python check.py`|旧版の保存値と双対性検査に加え、湾曲溝の基底を取り直して非線形の正負摂動を再計算。PASSは局所誤差超過の再現|新しい予測器の合格|
|`python accept_local.py`|重みの異なる陽性・陰性対照、湾曲溝、L字面で `local_guard.py` の全出力行を監査|非線形形状の保証、詳細復帰の実装|
|`python check.py full`|旧版を空の `runs/replay-*/` にコピーして全再計算。17 CSVを照合し、旧版の組込み検査と反例の再計算も実行|実機での有効性や高速化|

全再現は数分以上、ピーク時には数GBのメモリを見込む。毎回の小変更には不要。CSVは列順と行順を含め比較し、時間・速度比・損益分岐を除外。数値比較の許容差は相対1e−5、絶対1e−8。基底の符号や縮退、BLAS差で不一致が出た場合は差の内容を確認する。保存結果を再計算結果で置き換えない。

## 読む順番

|ファイル|役割|
|---|---|
|`AGENTS.md`|変えない研究目的、範囲、科学的制約、レビュー手順|
|`STATUS.md`|現在地と次の一件。再開時はここを更新する|
|`CODEX.md`|VS Code向けプロンプト、現在の合否条件、将来の作業順|
|`local_guard.py`|未平滑の各点の線形残差ゲインを随伴で検査する小規模基準実装|
|`check.py` と `accept_local.py`|比較と監査。予測モジュールからインポートしない|
|`reference/README.md`|旧版のコード・保存結果の対応。実行には上記の隔離したコマンドを使う|
|`reference/StateLimit_Plan.md`|本格評価の原案。物理単位の閾値は未確定。未見条件の分離はCODEX.mdの方針を使う|

## 判定の根拠

選択した規格直交基底を Z、重み付き接線作用を M とする。出力行 i の残差ゲインは、随伴の出力 Mᵀeᵢ から Z の張る空間を引き、その長さを対応する出力重みの平方根で割った値。旧版の `model.Wo` はすでに平方根。入力の規格化ノルムを掛けると各点の線形最悪誤差になる。今は全行を16列ずつ調べるため、実用規模で安いとは限らない。

前回の `StateLimit_Code.zip` の Research 以下を `reference/` として保存。原本のSHA-256は `f3da31f6621ae3a63d35f5c9a5239dc486d65a3a52959ec22709d95aa9c7325d`。前回の `StateLimit_Plan.md` と同梱版の一致を確認済み。
