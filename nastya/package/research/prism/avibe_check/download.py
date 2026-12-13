import os, sys, time

os.environ['HF_HOME'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hf')
from huggingface_hub import snapshot_download

pat = ['*.safetensors', '*.json', 'tokenizer*', '*.model', '*.txt', '*.tiktoken']
for repo, rev in ((os.environ.get('AVIBE_MODEL_ID', ''), '101f2ec423'), ('Qwen/Qwen3-8B-Base', None)):
    t0 = time.time()
    for attempt in range(3):
        try:
            p = snapshot_download(repo, revision=rev, allow_patterns=pat, max_workers=8)
            print(repo, '->', p, f'{time.time() - t0:.0f}s', flush=True)
            break
        except Exception as e:
            print(repo, 'attempt', attempt, type(e).__name__, str(e)[:200], flush=True)
            time.sleep(20)
print('DOWNLOAD DONE', flush=True)
