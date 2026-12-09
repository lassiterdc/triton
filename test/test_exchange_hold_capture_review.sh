#!/usr/bin/env bash
# Run from the checkout root, on a Rivanna compute node.
set -euo pipefail
export OMP_NUM_THREADS=1
build=build_c8_coupled_cpu
cache=$build/CMakeCache.txt
grep -qx 'TRITON_ENABLE_SWMM:BOOL=ON' "$cache"
grep -Eq '^BUILD_TESTS:[^=]+=ON$' "$cache"
ctest --test-dir build_c8_coupled_cpu -R EXCHANGE-HOLD-CAPTURE --no-tests=error --output-on-failure

# Use the suite's clean-start fixture, but exercise the refusals independently
# on two ranks. All ranks must stop, including the rank without a coupled node.
case_root=$(realpath "$build/test/exchange_hold_capture_run")
bin=$(realpath "$build/triton.exe")
root=$(mktemp -d "$build/review.XXXXXXXX")
trap 'rm -rf "$root"' EXIT
root=$(realpath "$root")
fail=0
refuse() {
    local key=$1 value=$2 dir="$root/$1-$2" rc=0 cfg=case.cfg ranks=2
    mkdir -p "$dir/build"
    cp -r "$case_root/fixture/." "$dir/"
    ln -s "$bin" "$dir/build/triton.exe"
    if [[ $key == checkpoint_id ]]; then
        cp -r "$case_root/off1/out" "$dir/out"
        cfg=out/cfg/config_1.cfg
        ranks=1
    else
        cp "$case_root/off1/case.cfg" "$dir/case.cfg"
    fi
    printf '\nswmm_diag_steps=1\n%s=%s\n' "$key" "$value" >> "$dir/$cfg"
    (cd "$dir"; timeout 60 mpirun --oversubscribe -np "$ranks" ./build/triton.exe "$cfg" > run.log 2>&1) || rc=$?
    if [[ $rc == 0 || $rc == 124 ]] || ! grep -aF "exchange_hold.bin" "$dir/run.log" | grep -qF "$key" || grep -aq 'Simulation ends' "$dir/run.log" || [[ -e "$dir/out/swmm/exchange_hold.bin" ]]; then
        cat "$dir/run.log"
        echo "FAIL: $ranks-rank startup refusal for $key=$value (status $rc)" >&2
        fail=1
        return 0
    fi
    echo "PASS: $ranks-rank startup refusal for $key=$value (status $rc)"
}
refuse swmm_coupling_interval 2
refuse swmm_coupling_lag 1
refuse checkpoint_id 1
# C8 requires the capture-specific error for any departure from the defaults.
refuse swmm_coupling_interval 0
refuse swmm_coupling_lag 2

# With the capture switched off the original range checks still apply.
generic_refuse() {
    local key=$1 value=$2 expected=$3 dir="$root/off-$1-$2" rc=0
    mkdir -p "$dir/build"
    cp -r "$case_root/fixture/." "$dir/"
    ln -s "$bin" "$dir/build/triton.exe"
    cp "$case_root/off1/case.cfg" "$dir/case.cfg"
    printf '\nswmm_diag_steps=0\n%s=%s\n' "$key" "$value" >> "$dir/case.cfg"
    (cd "$dir"; timeout 60 mpirun --oversubscribe -np 2 ./build/triton.exe case.cfg > run.log 2>&1) || rc=$?
    if [[ $rc == 0 || $rc == 124 ]] || ! grep -aqF "$expected" "$dir/run.log" || grep -aqE 'exchange_hold\.bin|Simulation ends' "$dir/run.log" || [[ -e "$dir/out/swmm/exchange_hold.bin" ]]; then
        cat "$dir/run.log"
        echo "FAIL: capture-off generic refusal for $key=$value (status $rc)" >&2
        fail=1
        return 0
    fi
    echo "PASS: capture-off generic refusal for $key=$value (status $rc)"
}
generic_refuse swmm_coupling_interval 0 'swmm_coupling_interval must be an integer >= 1'
generic_refuse swmm_coupling_lag 2 'swmm_coupling_lag must be 0 or 1'
exit "$fail"
