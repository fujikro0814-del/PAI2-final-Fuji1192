# 使用したソフトウェア・モデルとライセンス

| 名称 | 用途 | 出所 | ライセンス |
|---|---|---|---|
| LeRobot 0.6.1 | 方策の読み込み・推論・RTC（依存として導入。本リポジトリには含めていない）。`src/recovla/policy/rtc_guided.py` は RTCProcessor を継承し、`denoise_step` を写して、ヤコビアンの選択・次元ごとの重みの形・詰め物の次元のマスクを足した（改変した箇所はファイルの説明に記載） | https://github.com/huggingface/lerobot | Apache-2.0 |
| LIBERO（hf-libero 0.1.4） | シミュレーションの課題・初期状態・環境（依存として導入。素材は lerobot/libero-assets） | https://github.com/Lifelong-Robot-Learning/LIBERO | MIT |
| robosuite 1.4.0、bddl 1.0.1 | LIBERO の土台と課題の記述（依存として導入。`libero/apply_patches.py` が手元の設定を変える） | ARISE-Initiative/robosuite、StanfordVL/bddl | MIT |
| MuJoCo 3.2.3 | 物理シミュレーションと描画（依存として導入） | https://github.com/google-deepmind/mujoco | Apache-2.0 |
| π0.5 の重み（lerobot/pi05_libero_finetuned_v044、版 7152f13） | 方策（追加の学習なし。重みは含めていない） | Hugging Face | モデルカードの記載は gemma（Gemma の利用規約） |
| PaliGemma（google/paligemma-3b-pt-224） | π0.5 のトークナイザと設定（含めていない） | Hugging Face | Gemma の利用規約（モデルカードで確認のこと） |
| SmolVLA の重み（lerobot/smolvla_libero、版 31d453f） | 方策（LIBERO では追加の学習なし。別の操作課題では学習の初期値。重みは含めていない） | Hugging Face | Apache-2.0 |
| SmolVLM2-500M-Video-Instruct | SmolVLA の視覚と言語の部分 | Hugging Face（HuggingFaceTB） | Apache-2.0 |
| Franka Emika Panda の MJCF（`assets/mjcf/panda/`、元の LICENSE・README を同梱） | 別の操作課題のロボットのモデル。変更点：手首と操作用のカメラを足した、keyframe（home）を外した、グリッパの作動器の名前を actuator8 から gripper に変えた（いずれも `panda.xml` のコメントに記載） | MuJoCo Menagerie（https://github.com/google-deepmind/mujoco_menagerie） | Apache-2.0 |
| libfranka 0.9.2 | 実機側の制御（関節の速度・加速度・躍度の制限の式を合わせた） | https://github.com/frankaemika/libfranka | Apache-2.0 |
| VOICEVOX（ずんだもん） | 動画の読み上げ | https://voicevox.hiroshiba.jp/ | VOICEVOX と各音声ライブラリの利用規約（クレジット「VOICEVOX:ずんだもん」を動画に表示） |
| PyTorch、torchvision、transformers、safetensors、huggingface-hub、accelerate、NumPy、SciPy、statsmodels、matplotlib、Pillow、PyAV、PyYAML ほか | 数値計算・統計・図・動画（依存として導入） | 各プロジェクト | 各プロジェクトのライセンス（版は、LIBERO の環境は `libero/requirements_lock.txt`、別の操作課題の環境は `env/requirements-lock.txt`） |
| 游ゴシック・BIZ UD ゴシック | 図と動画の字体（Windows に同梱のものを使用。フォントファイルは含めていない） | Windows | Windows のライセンス |

RTC の原論文（Black ら, 2025）の実装は考え方の参照だけで、コードは写していない。
自作部分：`src/`・`libero/`（上の第三者のコードを除く）・`scripts/`・`tests/`・`configs/`・`assets/mjcf/` の場面（`scene_3cube.xml`・`scene_g0.xml`・`robot_only.xml`）・`env/`・`pyproject.toml`・`figures/`・`video/`・`docs/`・`results/`。`src/recovla/` の一部（記録・データ・学習の起動・制御器などの土台）と `scene_g0.xml` は、以前に自作した遠隔操作と記録のツールを基にしている。
