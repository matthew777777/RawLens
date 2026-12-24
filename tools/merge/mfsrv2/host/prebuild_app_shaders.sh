#!/usr/bin/env bash
# sl_body and pk_conv carry 2320 and 2604 weights as specialization constants; the NDK's glslc stops at id 2047, glslangValidator does not. Compiles
# them for the app library and records which source they came from (app.cmake refuses a stale copy).
set -euo pipefail
cd "$(dirname "$0")/.."
t="$(mktemp -d)"; trap 'rm -rf "$t"' EXIT
for n in sl_body pk_conv; do
glslangValidator -V --target-env vulkan1.1 -o "$t/a.spv" shaders/nodes/$n.comp >/dev/null
python3 - "$t/a.spv" shaders/nodes/$n.comp src/main/cpp/app/$n.inc <<'P'
import hashlib, os, struct, sys
b = open(sys.argv[1], "rb").read(); w = struct.unpack("<%dI" % (len(b) // 4), b)
with open(sys.argv[3], "w") as f:
    f.write("// %s sha256 %s (host/prebuild_app_shaders.sh)\n" % (os.path.basename(sys.argv[2]), hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest()))
    f.writelines(",".join("0x%x" % x for x in w[i:i + 16]) + ",\n" for i in range(0, len(w), 16))
P
echo "written: src/main/cpp/app/$n.inc"
done
