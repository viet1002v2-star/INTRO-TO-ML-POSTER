# Data

Place the coursework file here as `data/urbandata.csv` (456 rows, 12 columns). It is not
committed: it was supplied for the module and is not ours to redistribute.

Expected MD5: `db30389c32a334bfc053168c83f1cb1b`

Every script splits it the same way (stratified 80/20, seed 42). Only `src/final.py` touches the
20 % test partition, once, after model selection.
