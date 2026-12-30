# Linear Euler Equations (LEE) Solver

## Prerequisites

Before using the solver, make sure you have the following installed:

- [Git](https://git-scm.com/)
- [Python 3](https://www.python.org/)
- [uv](https://docs.astral.sh/uv/#installation)

## Setup and Installation

1. **Clone the repository into a project folder:**

*macOS / Linux (Bash):*
```bash
   git clone <https://github.com/kspc0/ctfd-lee-solver.git> <project-folder>
   cd <project-folder>

```

*Windows (PowerShell):*

```powershell
git clone <github-url> <project-folder>
cd <project-folder>

```

2. **Install dependencies with `uv`:**
```bash
uv sync

```


*(Works the same in both Bash and PowerShell)*
3. **Create the `log` folder and `logfile.log`:**
*macOS / Linux (Bash):*
```bash
mkdir -p log
touch log/logfile.log

```


*Windows (PowerShell):*
```powershell
New-Item -ItemType Directory -Force -Path log
New-Item -ItemType File -Force -Path log\logfile.log

```



## Using the LEE Solver

Run the main script from the `src` directory:

*macOS / Linux (Bash):*

```bash
cd ./src
python3 main.py

```

*Windows (PowerShell):*

```powershell
cd .\src
python main.py

```

## Results

Output files (GIF and images) are saved in `./dat/out/`.


