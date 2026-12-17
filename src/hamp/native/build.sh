#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
commit=$(tr -d '[:space:]' < upstream_commit.txt)
build=build-ompl
if [[ -e "$build" || -e libarm.so ]]; then
    echo "Use a fresh extraction to rebuild the adapter." >&2
    exit 1
fi
mkdir "$build"
git init -q "$build/source"
git -C "$build/source" fetch --depth 1 https://github.com/ompl/ompl.git "$commit"
git -C "$build/source" checkout -q --detach FETCH_HEAD
test "$(git -C "$build/source" rev-parse HEAD)" = "$commit"
git -C "$build/source" apply < ompl_task_adapter.diff
cmake -S "$build/source" -B "$build/bin" -DCMAKE_BUILD_TYPE=Release \
    -DOMPL_REGISTRATION=OFF -DOMPL_BUILD_DEMOS=OFF -DOMPL_BUILD_TESTS=OFF \
    -DOMPL_BUILD_PYBINDINGS=OFF -DOMPL_BUILD_PYTESTS=OFF
cmake --build "$build/bin" --target ompl --parallel "${JOBS:-2}"
libdir="$build/bin/src/ompl"
test -f "$libdir/libompl.so"
g++ -std=c++14 -O3 -shared -fPIC arm_adapter.cpp -I "$build/source/src" \
    -I "$build/bin/src" -I /usr/include/eigen3 -L "$libdir" -lompl \
    -Wl,-rpath,'$ORIGIN/build-ompl/bin/src/ompl' -o libarm.so
