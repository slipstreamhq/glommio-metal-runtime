#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SMOKE_DIR="$ROOT_DIR/qemu-runtime-smoke"
TARGET="x86_64-unknown-uefi"
EFI_BIN="$SMOKE_DIR/target/$TARGET/debug/glommio-metal-runtime-smoke.efi"

if ! command -v qemu-system-x86_64 >/dev/null 2>&1; then
    echo "error: qemu-system-x86_64 not found in PATH" >&2
    exit 1
fi

OVMF_BIOS=""
for candidate in \
    /usr/share/edk2/x64/OVMF.4m.fd \
    /usr/share/edk2-ovmf/x64/OVMF.4m.fd \
    /usr/share/OVMF/OVMF.fd \
    /usr/share/ovmf/OVMF.fd; do
    if [[ -f "$candidate" ]]; then
        OVMF_BIOS="$candidate"
        break
    fi
done

OVMF_CODE=""
OVMF_VARS=""
if [[ -z "$OVMF_BIOS" ]]; then
    for candidate in \
        /usr/share/OVMF/OVMF_CODE_4M.fd \
        /usr/share/OVMF/OVMF_CODE.fd \
        /usr/share/edk2/x64/OVMF_CODE.4m.fd \
        /usr/share/edk2/x64/OVMF_CODE.fd; do
        if [[ -f "$candidate" ]]; then
            OVMF_CODE="$candidate"
            break
        fi
    done
    for candidate in \
        /usr/share/OVMF/OVMF_VARS_4M.fd \
        /usr/share/OVMF/OVMF_VARS.fd \
        /usr/share/edk2/x64/OVMF_VARS.4m.fd \
        /usr/share/edk2/x64/OVMF_VARS.fd; do
        if [[ -f "$candidate" ]]; then
            OVMF_VARS="$candidate"
            break
        fi
    done
    if [[ -z "$OVMF_CODE" || -z "$OVMF_VARS" ]]; then
        echo "error: OVMF firmware not found" >&2
        exit 1
    fi
fi

echo "==> Building glommio-metal-runtime-smoke for $TARGET"
(cd "$SMOKE_DIR" && cargo build --target "$TARGET")

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

ESP_DIR="$WORK_DIR/esp"
mkdir -p "$ESP_DIR/EFI/BOOT"
cp "$EFI_BIN" "$ESP_DIR/EFI/BOOT/BOOTX64.EFI"

QEMU_FW_ARGS=()
if [[ -n "$OVMF_BIOS" ]]; then
    QEMU_FW_ARGS+=(-bios "$OVMF_BIOS")
else
    VARS_COPY="$WORK_DIR/OVMF_VARS.fd"
    cp "$OVMF_VARS" "$VARS_COPY"
    QEMU_FW_ARGS+=(
        -drive "if=pflash,format=raw,unit=0,readonly=on,file=$OVMF_CODE"
        -drive "if=pflash,format=raw,unit=1,file=$VARS_COPY"
    )
fi

QEMU_ACCEL_ARGS=()
if [[ -r /dev/kvm && -w /dev/kvm ]]; then
    QEMU_ACCEL_ARGS+=(-enable-kvm -cpu host)
else
    QEMU_ACCEL_ARGS+=(-cpu max)
fi

LOG_FILE="$WORK_DIR/serial.log"
echo "==> Booting in QEMU (q35, 4 vCPUs, 256 MiB RAM, OVMF)"
set +e
timeout 30s qemu-system-x86_64 \
    -machine q35 \
    "${QEMU_ACCEL_ARGS[@]}" \
    -smp 4 \
    -m 256M \
    -nodefaults \
    -nographic \
    -vga none \
    -serial stdio \
    -no-reboot \
    -device isa-debug-exit,iobase=0xf4,iosize=0x04 \
    "${QEMU_FW_ARGS[@]}" \
    -drive "id=esp,format=raw,if=none,file=fat:rw:$ESP_DIR" \
    -device virtio-blk-pci,drive=esp,bootindex=1 \
    </dev/null 2>&1 | tee "$LOG_FILE"
QEMU_RC=${PIPESTATUS[0]}
set -e

if [[ "$QEMU_RC" -ne 33 ]]; then
    echo "error: QEMU exited with code $QEMU_RC (expected 33 for isa-debug-exit 0x10)" >&2
    exit 1
fi

if ! grep -q "GLOMMIO_METAL_RUNTIME_SMOKE_PASS" "$LOG_FILE"; then
    echo "error: expected GLOMMIO_METAL_RUNTIME_SMOKE_PASS in serial log" >&2
    exit 1
fi

echo "==> QEMU UEFI bare-metal runtime smoke test PASSED!"
