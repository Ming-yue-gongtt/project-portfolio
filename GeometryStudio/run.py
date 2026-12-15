from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parent
if not getattr(sys, 'frozen', False):
    extra = ROOT / 'runtime-deps'
    if extra.is_dir():
        sys.path.insert(0, str(extra))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('QT_API', 'pyside6')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')

if __name__ == '__main__':
    from geometry_studio.app import main
    raise SystemExit(main())
