#!/usr/bin/env python3
"""Builds Flow (Vulkan and CPU backends) and the headless benchmark, without packman or premake.

    python3 flow/bench/build.py --slang <slang release folder> [--out <folder>] [--jobs N]

The slang folder is an unpacked release from https://github.com/shader-slang/slang/releases
(tested with v2025.24): it holds include/slang.h and lib/libslang.so. Linux only; needs clang++ or g++.
Prints the benchmark's path. Objects are rebuilt when a source or header changed.
"""
import argparse
import concurrent.futures
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

FLOW = Path(__file__).resolve().parents[1]
ARCH = 'aarch64' if platform.machine().lower() in ('arm64', 'aarch64') else 'x86_64'


def digest(paths, extra=''):
    h = hashlib.sha256(extra.encode())
    for p in sorted(paths):
        h.update(str(p).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def files(*folders, suffixes=('.h', '.hlsl', '.hlsli', '.nfproj', '.cpp')):
    return [p for f in folders for p in (FLOW / f).rglob('*') if p.is_file() and p.suffix in suffixes]


def shaders(out, slang, cxx):
    """Compiles Flow's HLSL to SPIR-V headers with Flow's own shader tools."""
    generated = out / 'generated'
    stamp = out / 'generated.stamp'
    key = digest([p for p in files('include', 'shared', 'source/nvflow', 'source/nvflowext',
                                   'source/nvflowshadercompiler', 'source/nvflowshadertool')
                  if p.suffix != '.cpp' or 'nvflowshader' in str(p) or 'shared' in str(p)], str(slang))
    if stamp.exists() and stamp.read_text() == key:
        return generated
    print('Compiling Flow shaders', file=sys.stderr, flush=True)
    shutil.rmtree(generated, ignore_errors=True)
    tree = out / 'tree'
    shutil.rmtree(tree, ignore_errors=True)
    tools = tree / '_build' / f'linux-{ARCH}' / 'release'
    tools.mkdir(parents=True)
    for name in ('include', 'source', 'shared'):
        (tree / name).symlink_to(FLOW / name)
    common = [cxx, '-O2', '-std=c++17', '-w', f'-I{FLOW}/shared', f'-I{FLOW}/include/nvflow',
              f'-I{FLOW}/include/nvflow/shaders', *map(str, sorted((FLOW / 'shared').glob('*.cpp')))]
    subprocess.run([*common, f'-I{slang}/include',
                    *map(str, sorted((FLOW / 'source/nvflowshadercompiler').glob('*.cpp'))),
                    f'-L{slang}/lib', '-lslang', f'-Wl,-rpath,{slang}/lib', '-o', str(tools / 'nvflowshadercompiler')],
                   check=True)
    tool = out / 'nvflowshadertool'
    subprocess.run([*common, *map(str, sorted((FLOW / 'source/nvflowshadertool').glob('*.cpp'))), '-o', str(tool)],
                   check=True)
    cwd = tree / '_compiler/gmake/nvflow'
    cwd.mkdir(parents=True)
    for project in ('source/nvflow/NvFlow.nfproj', 'source/nvflowext/NvFlowExt.nfproj'):
        r = subprocess.run([str(tool), str(generated), f'../../../{project}'], cwd=cwd, capture_output=True, text=True)
        log = r.stdout + r.stderr
        if r.returncode or 'error' in log.lower():
            raise SystemExit(log + f'\nShader generation failed for {project}')
    stamp.write_text(key)
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--slang', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=FLOW / '_build/bench')
    parser.add_argument('--jobs', type=int, default=os.cpu_count())
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cxx = os.environ.get('CXX') or shutil.which('clang++') or shutil.which('g++')
    if not cxx:
        raise SystemExit('No C++ compiler')
    generated = shaders(out, args.slang.resolve(), cxx)
    flags = [cxx, '-O2', '-g1', '-std=c++17', '-msse4.1' if ARCH == 'x86_64' else '-O2', '-w', f'-I{generated}',
             f'-I{generated}/nvflow', f'-I{generated}/nvflowext', f'-I{FLOW}/include/nvflow',
             f'-I{FLOW}/include/nvflowext', f'-I{FLOW}/shared', f'-I{FLOW}/include/nvflow/shaders',
             f'-I{FLOW}/include/nvflowext/shaders', f'-I{FLOW}/include/nvflow/nanovdb', f'-I{FLOW}/external/vulkan']
    sources = [*(FLOW / 'shared').glob('*.cpp'), *(FLOW / 'source/nvflow').glob('*.cpp'),
               *(FLOW / 'source/nvflowext').glob('*.cpp'), *(FLOW / 'source/nvflowext/vulkan').glob('*.cpp'),
               *(FLOW / 'source/nvflowext/cpu').glob('*.cpp'), *(FLOW / 'source/nvflowext/opt').glob('*.cpp'),
               *(FLOW / 'bench').glob('*.cpp')]
    headers = digest(files('include', 'shared', 'source', suffixes=('.h',)), (out / 'generated.stamp').read_text())
    objects = out / 'obj'
    objects.mkdir(exist_ok=True)

    def compile_one(source):
        obj = objects / (str(source.relative_to(FLOW)).replace('/', '_') + '.o')
        key = digest([source], headers + ' '.join(flags))
        stamp = obj.with_suffix('.key')
        if not (obj.exists() and stamp.exists() and stamp.read_text() == key):
            r = subprocess.run([*flags, '-c', str(source), '-o', str(obj)], capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f'{source}:\n{r.stderr}')
            stamp.write_text(key)
        return str(obj)

    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        built = list(pool.map(compile_one, sorted(sources)))
    binary = out / 'nvflowbench'
    subprocess.run([cxx, *built, '-lpthread', '-ldl', '-o', str(binary)], check=True)
    print(binary)


if __name__ == '__main__':
    main()
