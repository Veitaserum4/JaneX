#!/usr/bin/env python3
"""Packs Flow's generated Vulkan shader headers into vulkan-shaders.tar.xz, for builds that cannot run
nvflowshadercompiler (a cross build, or a machine without slang's libraries).

  python3 pack.py <folder with the generated nvflow/ and nvflowext/ headers>   writes the archive
  python3 pack.py --check                                                      fails when it is out of date

The archive names the sources it was made from: `sources.sha256` holds a digest of every file that the
shader tools read, with line endings left out of it.
"""
import argparse
import hashlib
import io
import lzma
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
FLOW = HERE.parent
ARCHIVE = HERE / 'vulkan-shaders.tar.xz'
DIGEST = HERE / 'sources.sha256'
FOLDERS = ('include', 'shared', 'source/nvflow', 'source/nvflowext', 'source/nvflowshadercompiler', 'source/nvflowshadertool')


def digest():
    """The shaders and what they include, and the project lists that name their variants."""
    result = hashlib.sha256()
    files = []
    for folder in FOLDERS:
        files += [p for p in (FLOW / folder).rglob('*') if p.is_file() and p.suffix in ('.hlsl', '.hlsli', '.nfproj')]
        files += [p for p in (FLOW / folder).rglob('shaders/*.h') if p.is_file()]
    for path in sorted(set(files), key=lambda p: p.relative_to(FLOW).as_posix()):
        result.update(path.relative_to(FLOW).as_posix().encode() + b'\0')
        result.update(path.read_bytes().replace(b'\r\n', b'\n') + b'\0')
    return result.hexdigest()


def pack(generated):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode='w', format=tarfile.USTAR_FORMAT) as tar:
        for path in sorted(generated.rglob('*.h')):
            info = tarfile.TarInfo(path.relative_to(generated).as_posix())
            content = path.read_bytes()
            info.size, info.mode = len(content), 0o644
            tar.addfile(info, io.BytesIO(content))
    ARCHIVE.write_bytes(lzma.compress(data.getvalue(), preset=9 | lzma.PRESET_EXTREME))
    DIGEST.write_text(digest() + '\n', newline='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('generated', type=Path, nargs='?')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        if DIGEST.read_text().strip() != digest():
            sys.exit('vulkan-shaders.tar.xz is older than the shaders: generate them and run pack.py')
    elif args.generated:
        pack(args.generated)
    else:
        parser.error('name the folder with the generated headers, or --check')


if __name__ == '__main__':
    main()
