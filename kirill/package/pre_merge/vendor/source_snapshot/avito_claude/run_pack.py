"""Run a training script with another packed-data directory: python run_pack.py PACK_DIR script.py [args...]"""

import runpy
import sys

import train_nn_v9

train_nn_v9.PACK = sys.argv[1]
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
