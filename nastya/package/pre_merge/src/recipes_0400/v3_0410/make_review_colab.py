import hashlib
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[2]
build = root / 'ln/colab/build'
build.mkdir(parents=True, exist_ok=True)
archive = build / 'fusion_review.tar.gz'
with tarfile.open(archive, 'w:gz', compresslevel=2) as tar:
    modules = [
        'ln',
        'recipes_0400/common',
        'recipes_0400/r1_unified_fusion',
        'recipes_0400/v2_0406',
        'recipes_0400/v2_0406/tests',
        'recipes_0400/v4_0410',
        'recipes_0400/v4_0410/tests',
        'recipes_0400/r6_ensemble_submit',
    ]
    for folder in modules:
        for path in sorted((root / folder).glob('*.py')):
            tar.add(path, arcname=str(path.relative_to(root)))
    for name in [
        'recipes_0400/__init__.py',
        'recipes_0400/v3_0410/__init__.py',
        'recipes_0400/v3_0410/tdft_v3.py',
        'recipes_0400/common/colab_bootstrap.sh',
        'recipes_0400/v2_0406/colab_v2.sh',
    ]:
        tar.add(root / name, arcname=name)
    tar.add(root / 'top3/train_dom.parquet', arcname='train_dom.parquet')
    tar.add(root / 'data/sample_submission.parquet', arcname='sample_submission.parquet')

digest = hashlib.sha256(archive.read_bytes()).hexdigest()
guide = """# Fusion и Apex с нуля
Положите fusion_review.tar.gz рядом с s10_store.tar в MyDrive/avito_s10_v2/.
Нужны competition/{train,val,test}/item_embeddings и impressions для восстановления истории.
Выберите High RAM и A100/H100. Один запуск обучает один профиль. Для повторного запуска выберите
те же профиль и seed. После разрыва соединения обучение продолжится с последней проверки качества.
В папке run_review_* сохраняются метрики, веса, предсказания и submission.parquet.

Начните с joint_v2 на seed 84 и apex_v4 на seed 91. Для каждой архитектуры сравните control, no_injection и corrected. Профиль gated добавляет поправку на порядок показа.
На apex_v4 профиль gain обучает полные ленты с весом клика 1/IDCG, без добавления негативов и удаления кандидатов.
У всех профилей исправлены целевые метки вспомогательных задач.
"""
code = """from google.colab import drive
drive.mount("${COLAB_ROOT:-.}/drive")
import hashlib, os, subprocess, tempfile
from pathlib import Path
profile = "corrected" # @param ["control", "corrected", "gated", "no_injection", "gain"]
seed = 84 # @param {type:"integer"}
arch = "joint_v2" # @param ["xdec_v2", "joint_v2", "apex_v4"]
base = Path("${DRIVE_ROOT:-drive}/avito_s10_v2")
archive = base / "fusion_review.tar.gz"
if hashlib.sha256(archive.read_bytes()).hexdigest() != "DIGEST":
    raise ValueError("Версия архива отличается от версии ноутбука")
if not (base/"s10_store.tar").exists():
    raise FileNotFoundError(base/"s10_store.tar")
for split in ("train", "val", "test"):
    if not (base / "competition" / split / "item_embeddings/data.memmap").is_file():
        raise FileNotFoundError(split)
kit = Path(tempfile.mkdtemp(dir="/content"))
subprocess.run(["tar", "-xzf", str(archive), "-C", str(kit)], check=True)
tag = f"review5_{arch}_{profile}_s{seed}"
options = {
    "control": "",
    "gain": "--gain-loss --cand-drop 0 --future-x2-vt-w 0.30",
    "no_injection": "--future-x2-vt-w 0.30",
    "corrected": "--future-x2-vt-w 0.30 --berkson-inj-prob 0.40",
    "gated": "--future-x2-vt-w 0.30 --berkson-inj-prob 0.40 --pal-pos-bias --pal-prod-gate",
}
if profile == "gain" and arch != "apex_v4":
    raise ValueError("Профиль gain доступен для apex_v4")
env = dict(os.environ, DRIVE_DIR=str(base), V2_ARM=f"{tag}:{arch}:{seed}:384",
           V2_EXTRA_ARGS=("" if arch == "apex_v4" else "--mmap-train ") + options[profile])
subprocess.run(["bash", "recipes_0400/v2_0406/colab_v2.sh"], env=env, check=True, cwd=kit)
folder = base / ("run_" + tag)
subprocess.run(["${COLAB_ROOT:-.}/v2work/venv/bin/python", "-I", "recipes_0400/common/submit_scores.py",
                "sample_submission.parquet", str(folder / "out" / (tag + "_test.parquet")),
                str(folder / "submission.parquet")], check=True, cwd=kit)
""".replace('DIGEST', digest)
compile(code, 'colab', 'exec')
notebook = {
    'nbformat': 4,
    'nbformat_minor': 4,
    'metadata': {'accelerator': 'GPU', 'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}},
    'cells': [
        {'cell_type': 'markdown', 'metadata': {}, 'source': guide.splitlines(True)},
        {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': code.splitlines(True)},
    ],
}
(build / 'fusion_review.ipynb').write_text(json.dumps(notebook, ensure_ascii=False, indent=2))
print(archive, digest)
