# 微細加工形状での情報量の数値実験

Python 3.12.16 / NumPy 2.3.5 / SciPy 1.17.0 / Linux x86_64 / Xeon Platinum 8573C。出力済みの CSV、NPZ と検証コードを同梱する。無次元の模擬過程。商用・実機・フルMCの測定データを含まない。全スクリプトはこのディレクトリで起動する。

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python verify.py
python demo.py
```

すべてを再生成するときは別のコピーで bash run.sh を実行。所要はCPUで数分以上。出力を上書きする。全行列の比較実験はメモリに数GBの余裕が必要。時間列やスペクトル閾値付近の丸めには環境差があり得る。配布の CSV は実行時の値。速度測定はマイクロベンチマークで本番性能の保証ではない。

## 最初に試すこと

demo.py は同梱した hook.npz を使い初期改質を変えて推定、独立に同じ非線形モデルの応答を解き比較する。snapshot.npz の positions は時刻0,1/3,2/3,1の順で、triangles は0始まり頂点ID。normal_displacement は初期を除いた3時点。単位は無次元。フルSVDによる32次元版である。

次のコードで非構造メッシュに対し自動取得を実行できる。auto は正解形状のラベルも全感度行列も要求しない。1本の基準軌道を伝播し、各ステップの密な面間作用素を保存する。準備費用はゼロではない。

```python
import numpy as np
from extras import skew
from coupled import Process
from auto import auto
p = skew(14)
o = Process(p, D=8, A=8)
a, Z, log = auto(o, eps=0.03)
delta = np.zeros_like(o.Wi)
delta[:, :o.D] = .01
F = a.forward(Z)
code = Z.T @ (delta * o.Wi).ravel()
h = ((a.y + F @ code) / o.Wo).reshape(3, p.n)
xyz = p.x[None] + h[:, :, None] * p.dir[None]
print(log, xyz.shape)
```

自前の三角形面は mesh.Mesh(vertices, faces) に渡せる。面の向きは気相に向け、退行はその反対。非縮退、有効な面積、外界へ開いた系、固定可視グラフ、小変形を仮定。未処理の非多様体、自己交差、極小ギャップは利用しない。可視判定は全交点を総当たりする小規模向け。例題の規則面では初期の見通しを解析的に設定。shade は交換境界で遮られた方向も外部入射を供給し、生成物を回収する。形状変化で遮蔽を更新する試験は shade のみ。誤差上限は固定グラフの接線モデルに対してのみ。表面離散化を変えた場合は取得をやり直す。

## 出力と計算の対応

|実行ファイル|out 内の結果|注意点|
|---|---|---|
|mesh.py / coupled.py|共通の非線形計算、逆伝播|面重みは初期固定。D深さ、Aエネルギー、各点入力順は初期改質D、被覆1、入射加算A|
|diffusion.py|diffusion, diffusion_spectrum|U溝と閉じた歪みトーラス。後者の基準は最細格子|
|limits.py|depth, plates|深さ積分と対面間の拡散飛行の解析対照|
|directions.py|directions|一様シフト分布、角度離散の偽の高周波、位置角度相関。shared_angle_lower は直交するシフト位相の数で、厳密再現時の共通角度基底への下限|
|sweep.py|sweep, spectrum|r1,r2,r3,r4 は閾値 .01,.02,.03,.04。異なる系列で共通の条件は再利用。seconds は初回測定|
|test_cases.py|nonlinear, checks, validation, channels, recipes と4個の基底NPZ|2振幅、乱数種1409。laplace1 は物理感度で決めた共通変数方向と低周波の直積。joint_upper は保守的な上限。base_worst が条件を満たせばさらに詰まる|
|extras.py|extras, skew_mesh.npz|L字非構造面。all_steps は時刻数、深さ、エネルギーを同時細分|
|transfer.py|transfer|同じ物理形状内でP1補間後に重み付き直交化。細格子の復号器は再評価。異形状間の移植は未検証|
|auto.py|auto|作用積で次元選択後、監査時のみ全行列を構成。calls は順・逆のベクトル換算数。乱数失敗率は1取得あたりの値|
|metric.py|metric|面積RMSと全点最大の線形ランク範囲。width は読み出しの平滑長|
|memory.py|restart|既知の外部源、正確な現形状がある場合の追加の履歴次元。再帰的状態の証明ではない|
|verify.py|標準出力|数値差分、双対性、交点、非負、保存された結果を検査|

条件の意味や判断手順は同梱の StateLimit_Plan.md を参照。再計算で新しい形状精度を試す場合は無次元の入力幅を先に設定し、縮約だけに割り当てた絶対形状誤差をその幅で割った値を eps に渡す。急な材料切替、可視性の変更、工程範囲外では詳細計算を優先する。

