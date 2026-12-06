# CS 422 Assignment 5

## Setup and run

From the repository folder, use Python 3.11 to create the virtual environment, install the dependencies, and run the AllGather benchmarks.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install torch matplotlib
.venv/bin/python main.py
```

After setup, rerun with `.venv/bin/python main.py`. The script launches the local benchmark processes and saves both plots to `plots/`.