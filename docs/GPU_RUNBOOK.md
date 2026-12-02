# GPU runbook: the training desktop

The laptop (Intel i5-1235U, 8 GB RAM, no GPU) runs simulation, tests and small trainings. The desktop
(Intel i7-10700K, NVIDIA RTX 3060 Ti 8 GB, Windows) runs anything that needs a GPU or takes more than
about 20 minutes on the laptop. This file says how to set it up, how to move work between the two
machines, and lists every desktop job with its exact commands.

## 1. One-time setup on the desktop

1. **NVIDIA driver.** Install the current Game Ready or Studio driver from nvidia.com. Then in
   PowerShell:
   ```powershell
   nvidia-smi
   ```
   It must list "NVIDIA GeForce RTX 3060 Ti" and a "CUDA Version" of 12.6 or higher. (That is the
   newest CUDA the driver supports; PyTorch brings its own CUDA runtime, no CUDA Toolkit install is
   needed.)
2. **Git and Python 3.13.**
   ```powershell
   winget install --id Git.Git -e
   winget install --id Python.Python.3.13 -e
   ```
   Close and reopen PowerShell, then check: `git --version`, `py -3.13 --version`.
3. **Repository and environment.**
   ```powershell
   cd $HOME
   git clone https://github.com/morakah-hub/TIWIZI-Robotics.git robotics-lab
   cd robotics-lab
   py -3.13 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```
   The last line installs PyTorch built for CUDA 12.8 (about 2.5 GB). If `nvidia-smi` showed a CUDA
   version below 12.8, use `cu126` instead, or pick the command on pytorch.org ("Get Started",
   Windows, Pip, Python, CUDA).
4. **Check that the GPU is used.**
   ```powershell
   .\.venv\Scripts\python.exe tools\check_gpu.py
   .\.venv\Scripts\python.exe -m pytest tests -q        # optional, ~4-8 min
   ```
   `check_gpu.py` must print `CUDA available: True` and a GPU speed-up well above 1x for the MLP.
   While a training runs, `nvidia-smi -l 2` in a second window should show the python process and
   GPU utilization above 0%.

## 2. Moving work between the machines

GitHub is the sync point for code; data and checkpoints are git-ignored and move separately.

| what | how |
|---|---|
| code, configs, docs | laptop: commit and `git push`; desktop: `git pull` |
| small result files (summaries, plots, < 5 MB) | commit them under `docs/` or copy them back |
| checkpoints, datasets (git-ignored) | SSH copy (below), or a USB drive |

**Option A: drive the desktop from the laptop over SSH (recommended).** Both machines on the same
router. On the desktop, once, in an administrator PowerShell:

```powershell
Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
Start-Service sshd
Set-Service -Name sshd -StartupType Automatic
ipconfig        # note the IPv4 address, e.g. 192.168.1.42
```

On the laptop:

```powershell
ssh <desktop-user>@192.168.1.42 "cd robotics-lab; git pull; .\.venv\Scripts\python.exe tools\check_gpu.py"
scp <desktop-user>@192.168.1.42:robotics-lab/checkpoints/<run>/model.pt checkpoints\<run>\
```

`<desktop-user>` is the Windows account name on the desktop (`whoami` there). Password login works;
for key login, put the laptop's `~\.ssh\id_ed25519.pub` into the desktop's
`C:\ProgramData\ssh\administrators_authorized_keys` (admin accounts) or `~\.ssh\authorized_keys`.

**Option B: USB drive.** Copy `checkpoints\<run>\` and `results\<run>\` folders by hand. Both are
git-ignored on purpose.

**Option C: no internet on the desktop.** Use the phone's USB tethering (phone hotspot settings,
"USB tethering"; Windows picks it up as a network adapter) and follow section 1. Fully offline: on the
laptop, `pip download -r requirements.txt torch --index-url ... -d wheels --platform win_amd64
--python-version 3.13 --only-binary=:all:`, copy `wheels\` and a repository copy to the drive, and
install on the desktop with `pip install --no-index --find-links wheels -r requirements.txt torch`.

## 3. Desktop jobs

Each entry: what to run, which files are needed, the commands, the expected time, and what to bring
back. Entries are added as jobs come up.

### Job v0.9-A: GPU timing of the learned-model planner (MPPI)

- **Why:** on the laptop CPU one MPPI iteration with the 5 x (4 x 512) ensemble takes ~100 ms, five
  times the 20 ms control period. The question is whether a GPU brings it under 20 ms.
- **Files needed:** the repository (`git pull`) and the trained checkpoint
  `checkpoints\<run>\model.pt` (git-ignored; copy it with `scp` or a USB drive).
- **Commands (desktop):**
  ```powershell
  cd $HOME\robotics-lab; git pull
  .\.venv\Scripts\python.exe tools\check_gpu.py
  .\.venv\Scripts\python.exe -m world_model.compare --model checkpoints\<run>\model.pt --controllers learned_mppi --seeds 5 --device cuda --output results\v0.9\compare_gpu.json
  ```
- **Expected time:** ~10 min.
- **Bring back:** `results\v0.9\compare_gpu.json` and the `check_gpu.py` output.

### Job v0.9-B: larger dataset and multi-step training sweep

- **Why:** the laptop (8 GB RAM) can collect with one worker only; the desktop (16 GB, 8 cores) can
  collect ~5x more data in the same time and train the horizon sweep.
- **Commands (desktop):**
  ```powershell
  .\.venv\Scripts\python.exe -m world_model.collect --workers 10 --explore 1500 --pick-place 600 --output datasets\wm_v2.npz
  foreach ($h in 0, 10, 25) { .\.venv\Scripts\python.exe -m world_model.train --data datasets\wm_v2.npz --device cuda --multistep $h --name wm_v2_h$h }
  foreach ($h in 0, 10, 25) { .\.venv\Scripts\python.exe -m world_model.evaluate --model checkpoints\wm_v2_h$h\model.pt --device cuda }
  ```
- **Expected time:** collection ~30-40 min, training ~10-30 min per model on the RTX 3060 Ti.
- **Bring back:** `results\v0.9\wm_v2_*` (eval.json, horizon.png) and `checkpoints\wm_v2_*\model.pt`.
