# thesis_master

Simulation scripts and Jupyter notebooks used in my master's thesis.

## Main files

| File | Purpose |
|---|---|
| `NVsolver_gpu_speed_prime.py` | Main solver used for most simulations. |
| `NVsolver_gpu_speedre_new_prime.py` | Used to repeat the last run. |
| Jupyter notebooks (`.ipynb`) | Used to analyse simulation results and produce figures. |

## Requirements

The main solver requires:

- Python 3
- NumPy
- CuPy
- h5py
- An NVIDIA GPU with a CUDA environment compatible with the installed CuPy version

JupyterLab or Jupyter Notebook is required to open the analysis notebooks.

## Running a simulation

Open a terminal in the directory containing the simulation script and activate
your Python environment.

Before running, edit the settings directly in the script. Check the flow
parameters, domain dimensions, grid resolution, time step, number of steps,
saving frequency, and output path.

For most simulations, run:

```bash
python NVsolver_gpu_speed_prime.py
```

Simulation results are saved in an HDF5 file at the location specified by
`h5_path`. Use a separate output path for each simulation case.

On an HPC cluster, run the solver within a GPU job using the cluster's job
scheduler. On the GWDG cluster, this means requesting GPU resources through
Slurm before executing the command above.

## Repeating the last run

Use:

```bash
python NVsolver_gpu_speedre_new_prime.py
```

Review the settings in this script before running it to ensure they correspond
to the intended simulation.

## Analysing the results

Start JupyterLab:

```bash
jupyter lab
```

Open the notebook relevant to the simulation case, update its data paths to
point to the saved simulation results, and run the cells in order.

The notebooks are used for analysing the results and generating the figures
presented in the thesis.
