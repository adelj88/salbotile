#!/usr/bin/env bash
# Build the persistent salbotile_runner binary linked against libtensilelite-client-common.a.
# Usage: ./build.sh <tensilelite_build_dir> [output_bin]
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <tensilelite_build_dir> [output_bin]" >&2
    exit 1
fi

TL_BUILD="$(realpath "$1")"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_BIN="${2:-$SCRIPT_DIR/salbotile_runner}"
TMP_RUNNER_OBJ="${OUT_BIN}.runner.tmp.o"
TMP_MAIN_OBJ="${OUT_BIN}.main.tmp.o"
trap 'rm -f "$TMP_RUNNER_OBJ" "$TMP_MAIN_OBJ"' EXIT

CLIENT_DIR="$TL_BUILD/tensilelite/client"
FLAGS_MAKE="$CLIENT_DIR/CMakeFiles/tensilelite-client.dir/flags.make"
LINK_TXT="$CLIENT_DIR/CMakeFiles/tensilelite-client.dir/link.txt"
DEPEND_MAKE="$CLIENT_DIR/CMakeFiles/tensilelite-client.dir/build.make"

if [ ! -f "$FLAGS_MAKE" ] || [ ! -f "$LINK_TXT" ]; then
    echo "Error: expected $FLAGS_MAKE and $LINK_TXT (build tensilelite-client first)." >&2
    exit 1
fi

python3 - "$FLAGS_MAKE" "$LINK_TXT" "$DEPEND_MAKE" "$CLIENT_DIR" "$SCRIPT_DIR/salbotile_runner.cpp" "$TMP_RUNNER_OBJ" "$TMP_MAIN_OBJ" "$OUT_BIN" << 'PY'
import os, re, shlex, subprocess, sys
flags_make, link_txt, build_make, client_dir, src_cpp, runner_obj, main_obj, out_bin = sys.argv[1:]

defines = includes = flags = ""
for line in open(flags_make):
    if line.startswith("CXX_DEFINES ="):
        defines = line.split("=", 1)[1].strip()
    elif line.startswith("CXX_INCLUDES ="):
        includes = line.split("=", 1)[1].strip()
    elif line.startswith("CXX_FLAGS ="):
        flags = line.split("=", 1)[1].strip()

# Locate TensileLite's client/main.cpp from CMake's build.make so we reuse parse_args/GetHardware/GetStream
# with zero code duplication (renaming its main() via -Dmain=tensile_client_orig_main).
main_cpp = None
if os.path.isfile(build_make):
    m = re.search(r"(\S+/tensilelite/client/main\.cpp)", open(build_make).read())
    if m and os.path.isfile(m.group(1)):
        main_cpp = m.group(1)
if not main_cpp:
    raise FileNotFoundError(f"Could not locate tensilelite/client/main.cpp from {build_make}")

tokens = shlex.split(open(link_txt).read())
cxx = tokens[0]
link_args = []
skip_next = False
for tok in tokens[1:]:
    if skip_next:
        skip_next = False
        continue
    if tok == "-o":
        skip_next = True
        continue
    if tok.startswith("--dependency-file=") or tok.startswith("-Wl,--dependency-file="):
        if link_args and link_args[-1] == "-Xlinker":
            link_args.pop()
        continue
    if tok.endswith("main.cpp.o"):
        continue
    if not tok.startswith("-") and (tok.startswith(("../", "./")) or tok.endswith((".a", ".so"))):
        if not os.path.isabs(tok):
            tok = os.path.normpath(os.path.join(client_dir, tok))
    link_args.append(tok)

base_compile = [cxx, *shlex.split(flags), *shlex.split(defines), *shlex.split(includes)]
print("Compiling TensileLite client helpers (main.cpp) ...")
subprocess.run(
    [*base_compile, "-Dmain=tensile_client_orig_main", "-c", main_cpp, "-o", main_obj],
    check=True,
)
print("Compiling salbotile_runner.cpp ...")
subprocess.run([*base_compile, "-c", src_cpp, "-o", runner_obj], check=True)
print("Linking", out_bin, "...")
subprocess.run([cxx, runner_obj, main_obj, "-o", out_bin, *link_args], check=True)
PY

ls -lh "$OUT_BIN"
