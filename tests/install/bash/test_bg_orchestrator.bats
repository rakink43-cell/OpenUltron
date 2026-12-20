#!/usr/bin/env bats

setup() {
    TEST_TMPDIR=$(mktemp -d)
    export OPENJARVIS_HOME="$TEST_TMPDIR/.openjarvis"
    mkdir -p "$OPENJARVIS_HOME/.state/models"
    mkdir -p "$OPENJARVIS_HOME/.scripts"
    # Provide mock scripts that all return success and write the expected state files.
    cat > "$OPENJARVIS_HOME/.scripts/install-rust.sh" <<EOF
#!/usr/bin/env bash
exit 0
EOF
    cat > "$OPENJARVIS_HOME/.scripts/build-extension.sh" <<EOF
#!/usr/bin/env bash
touch "\$OPENJARVIS_HOME/.state/extension-built"
exit 0
EOF
    chmod +x "$OPENJARVIS_HOME/.scripts/"*.sh
    export SCRIPT="$BATS_TEST_DIRNAME/../../../scripts/install/bg-orchestrator.sh"
}

teardown() {
    [[ -n "${TEST_TMPDIR:-}" ]] && rm -rf "$TEST_TMPDIR"
}

@test "writes pid file" {
    run bash "$SCRIPT"
    [ "$status" -eq 0 ]
    # bg-orchestrator's pid file is removed by the trap on exit.
    # We verify the file existed at SOME point by checking for the log mention.
    [ -f "$OPENJARVIS_HOME/.state/bg-orchestrator.log" ]
    grep -q "pid=" "$OPENJARVIS_HOME/.state/bg-orchestrator.log"
}

@test "invokes build-extension after install-rust succeeds" {
    run bash "$SCRIPT"
    [ "$status" -eq 0 ]
    [ -f "$OPENJARVIS_HOME/.state/extension-built" ]
}

@test "removes pid file when done (via trap)" {
    run bash "$SCRIPT"
    [ "$status" -eq 0 ]
    [ ! -f "$OPENJARVIS_HOME/.state/bg.pid" ]
}
