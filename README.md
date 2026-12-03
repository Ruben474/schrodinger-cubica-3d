# Cubic Schrödinger equation in three dimensions

Code and numerical results accompanying *Spectral Labels and Physics-Informed Training for the Three-Dimensional Cubic Schrödinger Equation under Fixed Time Budgets*.

Authors: Rubén Darío Ortiz Ortiz, Ana Magnolia Marín Ramírez, and Aida Liliana Barbosa López, Universidad de Cartagena. The work was funded by Universidad de Cartagena under Acta de Compromiso No. 036A-2026.

- `cuadernos/` contains the notebooks for the spectral reference, benchmark comparisons, and temporal validation. The saved Colab outputs include two executions of the temporal validation for case B.
- `datos/` contains archived per-run numerical results and the coarse-interpolation diagnostic. The temporal-validation CSVs report relative errors as fractions.
- `validacion_temporal.py` reruns the local CPU comparison for case B. With NumPy and PyTorch installed, run `python validacion_temporal.py --salida Nueva_Validacion.csv` from the repository root. Training uses elapsed-time budgets, so the number of updates and errors may vary by machine.
- `generar_tablas.py` reads the archived data and regenerates the original tables and paired error plot using Matplotlib. Run `python generar_tablas.py` from the repository root. It uses `manuscrito_base.md` as its input template.
