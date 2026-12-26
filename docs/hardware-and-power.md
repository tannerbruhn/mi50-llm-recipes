# MI50 32 GB Hardware, Cooling, and `200 W / -50 mV` Power Setup

The AMD Radeon Instinct MI50 32 GB (`1002:66a1`, Vega 20 / `gfx906`) is a passively cooled datacenter PCIe card with 32 GB of HBM2 (`1 TB/s` peak bandwidth). Getting full, sustained performance in a workstation or homelab box takes three things: BIOS/kernel PCIe flags, proper static-pressure airflow, and a power/voltage profile matched to your cooler.

---

## 1. BIOS & Linux Kernel Parameters

1. **BIOS:** Enable **Above 4G Decoding** (and Resizable BAR if available). Without Above 4G Decoding, a 32 GB BAR will fail to initialize on many consumer/workstation motherboards.
2. **GRUB kernel cmdline:** Add `pci=realloc` and enable `amdgpu` PowerPlay overdrive features:

```text
pci=realloc amdgpu.ppfeaturemask=0xfff7ffff
```

Apply in `/etc/default/grub` (`GRUB_CMDLINE_LINUX_DEFAULT`), run `sudo update-grub`, and reboot.

Verify the card is enumerated (`1002:66a1`) and `power1_cap` is writable:

```bash
lspci -nn | grep -i 66a1
cat /sys/class/drm/card*/device/hwmon/hwmon*/power1_cap
```

---

## 2. Cooling (Passive Card Warning)

The MI50 ships **without a fan** and expects high-static-pressure server chassis airflow straight through its fin stack.

- **Use a tightly sealed shroud + high-static-pressure fan** (radial blower or server-grade axial fan such as a Noctua industrialPPC / server fan). Loose shrouds leak air around the heatsink face and can easily cost `10–15 °C` of junction temperature at the same power draw.
- **Check airflow direction:** Push air from the rear power-connector end toward the PCIe bracket exhaust (never pull against a leaky shroud).
- **Monitor all three sensors:** `edge`, `junction` (hotspot), and `mem` (HBM2). Keep sustained junction `< 95 °C` (hard throttle starts near `105 °C`) and HBM2 `< 90 °C`.
- **Thermal curve:** Drive the fan from GPU **junction** temperature, with a fail-safe to `100%` PWM if the daemon stops.

---

## 3. Why `200 W / -50 mV` Is the Sweet Spot

- **At `150 W` cap:** Heavy dense models like `Qwen3.8-27B` throttle `SCLK` down to `~1,280 MHz` (`-26%` below `1,725 MHz`), making VALU weight unpacking clock-bound and costing `14–30%` decode speed.
- **At `225 W` stock voltage:** Unlocks full clocks (`40.7–41.9 t/s` on `27B`, `162 t/s` on `30B-A3B`), but pushes junction into the upper `90s–102 °C` on prolonged sweeps.
- **At `200 W` + `-50 mV` RAM-only AVFS undervolt:** Shifts the Vega 20 AVFS curve down by `50 mV` without flashing VBIOS. The card holds near-peak `SCLK` inside a `200 W` power envelope — matching `225 W` stock throughput (`41.2 t/s` on `27B W3P2-g64`, `100.9 t/s` on `Qwen4-35B-A3B`) while running cooler and quieter.

---

## 4. Installing the RAM-Only `gpu-power` Service

> **Safety note:** The `pp_table` write is **RAM-only** (never flashes VBIOS) and resets to stock on every reboot. Still, verify your exact stock `pp_table` first — `setup/gpu-power` asserts both the `1730`-byte Vega 20 table length and the expected stock AVFS offset (`-0.1628` at `0x4ce`) before patching, so it will refuse to write if your VBIOS differs.

### Step 1: Back up your card's stock `pp_table` (before any edits)

```bash
DEV=$(for d in /sys/bus/pci/devices/*; do
  [ "$(cat "$d/vendor" 2>/dev/null)" = 0x1002 ] && [ "$(cat "$d/device" 2>/dev/null)" = 0x66a1 ] && echo "$d" && break
done)
sudo cp "$DEV/pp_table" /etc/mi50_pp_table_stock.bin
ls -la /etc/mi50_pp_table_stock.bin   # expect 1730 bytes
```

### Step 2: Install the script, config, and systemd unit

```bash
sudo install -m 0755 setup/gpu-power /usr/local/sbin/gpu-power
sudo install -m 0644 setup/gpu-power.default /etc/default/gpu-power
sudo install -m 0644 setup/gpu-power.service /etc/systemd/system/gpu-power.service
sudo systemctl daemon-reload
sudo systemctl enable --now gpu-power.service
```

### Step 3: Tune conservatively for your silicon

Start with `UNDERVOLT_MV=0` or `UNDERVOLT_MV=25` in `/etc/default/gpu-power`, run a full `bench.sh` pass, and step up to `50` mV only if stable (no GPU hangs / ECC errors in `dmesg`). Note that `setup/gpu-power` intentionally applies the `pp_table` write **first** and `power1_cap` **second**, because writing `pp_table` resets `power1_cap` back to the VBIOS default (`225 W`).
