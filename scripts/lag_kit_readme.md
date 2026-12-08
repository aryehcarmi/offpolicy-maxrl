# Run the lag-window study from your computer

Unzip this kit in a local directory on the computer that will submit the jobs. You need Python 3 and an internet connection. The kit includes AWS CLI 2.43.1 for macOS and Linux (Intel and ARM), the source publication ZIP, the frozen cloud worker releases and the experiment manifests. Windows PowerShell uses the default Ubuntu WSL2 distribution.

## Start now

Put the matching private invitation JSON beside `run.py` if you have one. From the extracted directory, run this as soon as you receive the kit. The latest time to start is **Monday, December 7, 2026 at noon Eastern**. Each participant can start independently.

    python3 run.py start

From Windows PowerShell run `.\run.cmd start`. Choose your own AWS account in the browser when prompted. The sampling kit also opens Modal sign-in if needed. For AWS IAM Identity Center add `--sso`. For console sign-in from another device add `--remote`. You can use existing named profiles with `--profile` and `--modal-profile`. Reuse those options on subsequent commands.

The matching invitation lets the coordinator approve your signed-in identity automatically. You can also specify its path with `--invitation`. With a ZIP alone, the launcher prints a short pairing code. Send that code through the existing team chat for approval and leave the command running. You can use `python3 run.py login` separately if you only need to sign in.

Supply `--region` if your approved G-family quota is outside us-east-1. At the prompts enter each account's current uncommitted eligible credit. For an unattended invocation pass `--aws-credit AMOUNT` and, for the sampling kit, `--modal-credit AMOUNT`. The launcher verifies account capacity and starts a background process that checks every ten minutes. Eligible work can begin as soon as capacity, credit and verified inputs are available. Keep the computer awake and connected for launches and transfers. After a reboot, rerun start. If AWS reports an expired login, run login again with the same profile, then start. Completed jobs and saved checkpoints survive a restart.

    python3 run.py status

The sampling kit operates m3 (Modal) and a2 (AWS). The orchestration kit operates a3 (AWS). Cross-account inputs arrive through the private study exchange. Count-96, historical response banks, and branch checkpoints are downloaded as their verified producers finish. Allow working disk space for model and response-bank copies. Endpoint evaluations remain sealed to the dispatcher until the global queue is terminal.

## Verify, test, and publish

    python3 run.py verify
    python3 run.py setup
    python3 run.py test

Verify uses local ZIP contents. Setup also initializes a pinned Python environment and validates the cloud release hashes. Test exercises the integrated experiment code using the frozen dependency lock and pinned Modal SDK. Tests use local compute. The contents manifest fingerprints each file distributed in the ZIP.

To publish the source package for this kit using your own GitHub access and configured Git author, run

    python3 run.py publish

This checks out the published engine commit in a temporary clone, extracts the source-only ZIP from `source/`, and pushes the package branch. Only the files in that publication ZIP enter the branch.

After terminal collection the orchestration kit can retrieve the combined verified report and evidence.

    python3 run.py results
    python3 run.py analyze

The report and reproducible inputs are under `workspace/final/`. Analyze rebuilds the report under `workspace/reproduced/`. Each supervised machine writes `workspace/controller/portable-summary.json`. For the hourly standard-speed agent check, read that file and inspect logs only for an operational exception. Stop the scheduled check when all assigned lanes have finished returning terminal artifacts.
