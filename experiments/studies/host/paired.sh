#!/usr/bin/env bash
# Matched host timings on a single resident Ozaki II program, with the
# selector enabled vs. the exact same plan reused. Run after host/build.sh.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../workloads/device.sh" "$1" 14080
. scripts/provenance.sh
sha256sum -c --status ../host.sha256
cmp host.hpp "$here/host.hpp"
python3 -B - <<'PY'
from pathlib import Path
from textwrap import indent

source = Path("host2.cpp").read_text()
start = source.index("    host_measure::measure(r.md,A,B,r,r.o64,r.auto_b,")
stop = source.index("    const bool acc_ok = print_report(r);", start)
body = source[start:stop].replace("r.o64,r.auto_b,", "r.o64,choose,")
assert body.count("r.o64,choose,") == 1
driver = r'''    if (!r.auto_b || r.b != 65 || !r.two_pass) return 2;
    const bool reuse_first = std::getenv("PAIR_REUSE_FIRST") != nullptr;
    for (bool choose : {!reuse_first, reuse_first}) {
        std::printf("VARIANT,policy=%s\n", choose ? "each" : "reuse");
''' + indent(body, "    ") + "    }\n"
Path("paired.cpp").write_text(source[:start] + driver + source[stop:])
PY
podman run --rm -v "$PWD:/home/user/tt" -v "$PROV_METAL_SRC:/tt-metal:ro" \
    -w /home/user/tt/src "$PROV_IMAGE" python3 -c '
import shlex, subprocess
name="build/ozaki2_bfp8"
cmd=shlex.split(open(name+".cmd").read().splitlines()[1])
cmd[cmd.index("ozaki2/ozaki2_main.cpp")]="../paired.cpp"
cmd=[s.replace(name,"../paired") for s in cmd]
subprocess.run(cmd,check=True)'
sha256sum paired paired.cpp host2.cpp host.hpp host2_whole.hpp > ../paired.sha256
for i in 1 2 3 4; do
    log="../log/paired-$i.log"
    if [[ -s $log ]]; then
        [[ $(grep -c '^OUTPUT,round=2,' "$log") == 2 ]] || exit 1
        continue
    fi
    order=
    if [[ $i == 2 || $i == 3 ]]; then order=PAIR_REUSE_FIRST=1; fi
    temp_mC=$(python3 -B "$temperature_script") || exit 2
    echo "$(date -Is) pair $i"
    echo "start=$(date -Is) temp_mC=$temp_mC" > "$log"
    cmd="env OZ_NOVERIFY=1 OZ_TIME_WHOLE=1 OZ_TIMING=cold OZ_PHI=4 OZ2_FP64=1 $order ./paired 14080 14080 14080 24 1 1"
    echo "$cmd" >> "$log"
    ./scripts/run.sh "$cmd" >>"$log" 2>&1
    grep -q '^WHOLE-CHECK,identical=1,filled=1,sentinel=1,post_timing=1,counts=1' "$log"
    [[ $(grep -c '^OUTPUT,round=2,' "$log") == 2 ]]
    grep -E '^(VARIANT|HOSTRUN),' "$log"
done
verify_build
sha256sum -c --status ../host.sha256 ../paired.sha256
echo "$(date -Is) done"
