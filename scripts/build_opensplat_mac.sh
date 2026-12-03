#!/bin/bash
# Rebuild the existing MPS checkout with the same native libraries as the baseline.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
source_dir=.upstream/opensplat
revision=2b90bb46088b9a7e3ca298e5ea64193f9b48c1a4
if [[ $(git -C "$source_dir" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected OpenSplat revision $revision in $source_dir" >&2
    exit 1
fi
for name in eval-only mps-backward eval-no-grad; do
    patch="$root/patches/opensplat-$name.patch"
    if git -C "$source_dir" apply --reverse --check "$patch" 2>/dev/null; then
        continue
    fi
    git -C "$source_dir" apply --check "$patch"
    git -C "$source_dir" apply "$patch"
done

xcrun -sdk macosx metal --version >/dev/null
torch_prefix=$(.venv/bin/python -c 'import torch.utils; print(torch.utils.cmake_prefix_path)')
opencv=$(cd "$(brew --prefix opencv)" && pwd -P)
cmake -S "$source_dir" -B "$source_dir/build" -DCMAKE_BUILD_TYPE=Release \
    -DGPU_RUNTIME=MPS -DCMAKE_PREFIX_PATH="$torch_prefix" \
    -DOpenCV_DIR="$opencv/lib/cmake/opencv5"
cmake --build "$source_dir/build" --target opensplat --parallel 4
