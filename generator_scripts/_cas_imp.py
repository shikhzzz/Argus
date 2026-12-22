import os, zipfile
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
W = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
os.makedirs(W, exist_ok=True); os.chdir(W)