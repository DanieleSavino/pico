#!/bin/bash
# Libraries with load type "path": NCCL builds and forks registered by the user.
# Sourced by scripts/utils.sh. Nothing here runs for the other load types.
#
# Variables come from the TUI export (tui/export_builder.py), for library <i>:
#   LIB_<i>_PATH, LIB_<i>_PREFIX             fork directory, and its include/ + lib/
#   LIB_<i>_BUILD_MODE, _BUILD_JOBS, _BUILD_BEFORE_RUN, _SNAPSHOT
#   LIB_<i>_BUILD_ARGS                       names; values in LIB_<i>_BUILD_ARG_<name>
#   LIB_<i>_VARS                             names; values in LIB_<i>_VAR_<name>
#   LIB_<i>_<COLL>_ALG_<k>_SELECTOR, _PROTOCOLS
#   LIB_<i>_<COLL>_ALG_<k>_VARS              names; values in ..._ALG_<k>_VAR_<name>

is_custom_lib() {
    [[ "$(_get_var "LIB_${1}_LOAD_TYPE")" == "path" ]]
}
export -f is_custom_lib

# Directory the benchmark is compiled against and runs with.
custom_lib_home() {
    if [[ "$(_get_var "LIB_${1}_SNAPSHOT")" == "yes" ]]; then
        printf '%s' "$PICO_BUILD_DIR/forks/lib_${1}"
    else
        _get_var "LIB_${1}_PREFIX"
    fi
}
export -f custom_lib_home

# Export a variable and remember what it was, including "not set at all".
_custom_lib_set() {
    local i="$1" name="$2" value="$3"
    if [[ -n "${!name+set}" ]]; then
        export "LIB_${i}_SAVED_${name}=${!name}"
    fi
    export "LIB_${i}_TOUCHED=$(_get_var "LIB_${i}_TOUCHED") $name"
    export "$name=$value"
}
export -f _custom_lib_set

activate_custom_lib() {
    local i="$1" home name
    load_modules "$(_get_var "LIB_${i}_MODULES")" || return 1

    home="$(custom_lib_home "$i")"
    [[ -n "$home" ]] || { error "LIB_${i}: no path for the custom library"; return 1; }
    _custom_lib_set "$i" NCCL_HOME "$home"
    _custom_lib_set "$i" LD_LIBRARY_PATH "$home/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    for name in $(_get_var "LIB_${i}_VARS"); do
        _custom_lib_set "$i" "$name" "$(_get_var "LIB_${i}_VAR_${name}")"
    done
    export PICO_CUSTOM_LIB="$i"
    return 0
}
export -f activate_custom_lib

restore_custom_lib() {
    local i="$1" name saved
    for name in $(_get_var "LIB_${i}_TOUCHED"); do
        saved="LIB_${i}_SAVED_${name}"
        if [[ -n "${!saved+set}" ]]; then
            export "$name=${!saved}"
            unset "$saved"
        else
            unset "$name"
        fi
    done
    unset "LIB_${i}_TOUCHED" PICO_CUSTOM_LIB
    unload_modules "$(_get_var "LIB_${i}_MODULES")"
    return 0
}
export -f restore_custom_lib

_custom_lib_is_built() {
    [[ -f "$1/include/nccl.h" && -f "$1/lib/libnccl.so" ]]
}
export -f _custom_lib_is_built

# Version and commit embedded in libnccl.so, e.g. 2.30.4+gabc1234.dirty. Same
# format as NcclInfo.label in tui/custom_libs.py; no Python here, because the
# system one can be too old when no virtual environment is active.
custom_lib_label() {
    local library="$1/lib/libnccl.so" version commit
    version="$(grep -aoE 'NCCL version [0-9]+\.[0-9]+\.[0-9]+' "$library" | head -n 1)"
    version="${version##* }"
    [[ -n "$version" ]] || return 1
    commit="$(grep -aoE 'NCCL git version [[:graph:]]+ [[:graph:]]+' "$library" | head -n 1)"
    commit="$(tr -cs 'A-Za-z0-9\n' '.' <<< "${commit##* }")"
    commit="${commit#.}"; commit="${commit%.}"
    [[ -n "$commit" && "$commit" != "unknown" ]] && version+="+g$commit"
    printf '%s' "$version"
}
export -f custom_lib_label

# Build a fork in PICO's own directory; the fork's build/ is left alone.
build_custom_lib() {
    local i="$1" name path prefix args=()
    path="$(_get_var "LIB_${i}_PATH")"
    prefix="$(_get_var "LIB_${i}_PREFIX")"
    if [[ "$(_get_var "LIB_${i}_BUILD_MODE")" != "build" ]]; then
        error "LIB_${i}: build mode is 'existing', PICO does not build in $prefix"
        return 1
    fi
    for name in $(_get_var "LIB_${i}_BUILD_ARGS"); do
        args+=("$name=$(_get_var "LIB_${i}_BUILD_ARG_${name}")")
    done

    mkdir -p "$prefix" || return 1
    inform "Building NCCL from $path in $prefix"
    (
        flock 9 || exit 1   # two submissions must not build in the same directory
        make -C "$path" src.build BUILDDIR="$prefix" \
            -j "$(_get_var "LIB_${i}_BUILD_JOBS")" "${args[@]}"
    ) 9>"$prefix/.pico_lock" || { error "Building NCCL from $path failed"; return 1; }
    _custom_lib_is_built "$prefix" || { error "No libnccl.so in $prefix after the build"; return 1; }
    success "NCCL built in $prefix"
}
export -f build_custom_lib

# Before compiling PICO: build if needed, take a private copy, note what is used.
prepare_custom_lib() {
    local i="$1" prefix home label
    prefix="$(_get_var "LIB_${i}_PREFIX")"
    home="$(custom_lib_home "$i")"

    if [[ "$DRY_RUN" == "yes" ]]; then
        inform "Would use NCCL from $prefix"
        return 0
    fi

    if [[ "$(_get_var "LIB_${i}_BUILD_MODE")" == "build" ]] &&
        { [[ "$(_get_var "LIB_${i}_BUILD_BEFORE_RUN")" == "yes" ]] || ! _custom_lib_is_built "$prefix"; }; then
        build_custom_lib "$i" || return 1
    fi
    _custom_lib_is_built "$prefix" || { error "No built NCCL in $prefix"; return 1; }

    # A rebuild of the fork must not change the library of jobs already queued.
    if [[ "$home" != "$prefix" ]]; then
        mkdir -p "$home/lib" &&
            cp -a "$prefix/include" "$home/" &&
            cp -a "$prefix"/lib/libnccl.so* "$home/lib/" ||
            { error "Cannot copy NCCL from $prefix to $home"; return 1; }
    fi

    # The library may have been rebuilt since the test was exported.
    label="$(custom_lib_label "$home")" ||
        { error "Cannot identify the NCCL in $home"; return 1; }
    export "LIB_${i}_MPI_LIB_VERSION=$label"
    export MPI_LIB_VERSION="$label"

    mkdir -p "$PICO_BUILD_DIR/forks" || return 1
    {
        echo "name: $(_get_var "LIB_${i}_NAME")"
        echo "version: $label"
        echo "path: $(_get_var "LIB_${i}_PATH")"
        echo "prefix: $prefix"
        echo "used from: $home"
        echo "sha256: $(sha256sum "$home/lib/libnccl.so" | cut -d' ' -f1)"
        echo "modules: $(_get_var "LIB_${i}_MODULES")"
        local name
        for name in $(_get_var "LIB_${i}_BUILD_ARGS"); do
            echo "build argument (as registered): $name=$(_get_var "LIB_${i}_BUILD_ARG_${name}")"
        done
        for name in $(_get_var "LIB_${i}_VARS"); do
            echo "variable: $name=$(_get_var "LIB_${i}_VAR_${name}")"
        done
    } > "$PICO_BUILD_DIR/forks/lib_${i}_source.txt"
    success "Custom NCCL: $label from $home"
}
export -f prepare_custom_lib

# Next to the results: which library was used, and the settings of each algorithm.
record_custom_lib() {
    local i="$1" source="$PICO_BUILD_DIR/forks/lib_${1}_source.txt"
    [[ -d "$OUTPUT_DIR" && -f "$source" ]] || return 0
    cp "$source" "$OUTPUT_DIR/lib_${i}_source.txt"
}
export -f record_custom_lib

# One algorithm with exactly the protocols and variables chosen for it. Each run
# has its own subshell, so that nothing is left behind for the next one.
run_custom_nccl_bench() {
    local size="$1" algo="$2" type="$3" index="$4"
    local prefix="LIB_${PICO_CUSTOM_LIB}_${COLLECTIVE_TYPE}_ALG_${index}"
    local selector proto
    selector="$(_get_var "${prefix}_SELECTOR")"
    [[ -n "$selector" ]] || { error "No selector exported for $algo ($prefix)"; return 1; }

    for proto in $(_get_var "${prefix}_PROTOCOLS"); do
        (
            name="$algo"
            unset NCCL_ALGO NCCL_PROTO
            [[ "$selector" != "default" && "$selector" != "pico" ]] && export NCCL_ALGO="$selector"
            if [[ "$proto" != "DEFAULT" ]]; then
                export NCCL_PROTO="$proto"
                name+="_${proto,,}"
            fi
            for variable in $(_get_var "${prefix}_VARS"); do
                export "$variable=$(_get_var "${prefix}_VAR_${variable}")"
            done
            run_bench "$size" "$name" "$type"
        ) || return 1
    done
    return 0
}
export -f run_custom_nccl_bench
