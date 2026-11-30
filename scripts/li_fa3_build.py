"""Importable CPU image-build function; no GPU check is run during compilation."""


def compile_fa3():
    import os
    import subprocess

    env = {**os.environ, 'PY': '/opt/li/.venv-tim/bin/python',
           'FA3_PATH': '/opt/li/.fa3', 'MAX_JOBS': '8', 'NVCC_THREADS': '2',
           'CC': '/usr/bin/gcc', 'CXX': '/usr/bin/g++', 'CUDAHOSTCXX': '/usr/bin/g++'}
    subprocess.run(['/usr/bin/g++', '--version'], check=True)
    subprocess.run(['bash', 'envs/fa3/build_fa3.sh'], cwd='/opt/li', env=env, check=True)
