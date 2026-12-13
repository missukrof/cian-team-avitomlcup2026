# 19.11: run Kirill pack.py (read-only) into own dir work/fresh5_1118/packed (val,test) for src/anchor5.py
import sys

sys.path.insert(0, "work/avito_claude")
import pack

pack.OUT = "work/fresh5_1118/packed"
if __name__ == "__main__":
    pack.main(["val", "test"], 8)
