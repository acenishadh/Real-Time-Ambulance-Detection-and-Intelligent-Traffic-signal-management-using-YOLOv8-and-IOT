# 4-Lane Traffic Signal + Ambulance Priority (Arduino Uno)

## 1) LCD 16x2 I2C connections

- `LCD VCC` -> `5V` (Uno)
- `LCD GND` -> `GND` (Uno)
- `LCD SDA` -> `A4` (Uno SDA)
- `LCD SCL` -> `A5` (Uno SCL)

## 2) Traffic LED lane wiring

Use a current-limiting resistor (220-330 ohm) in series with each LED input line if your module does not already include resistors.

- **Lane 1**
  - `L1 Red` -> `D2`
  - `L1 Yellow` -> `D3`
  - `L1 Green` -> `D4`
- **Lane 2**
  - `L2 Red` -> `D5`
  - `L2 Yellow` -> `D6`
  - `L2 Green` -> `D7`
- **Lane 3**
  - `L3 Red` -> `D8`
  - `L3 Yellow` -> `D9`
  - `L3 Green` -> `D10`
- **Lane 4**
  - `L4 Red` -> `D11`
  - `L4 Yellow` -> `D12`
  - `L4 Green` -> `D13`

### LED/common ground

- Connect all lane module grounds to Uno `GND`.
- This sketch assumes LED pins are **active HIGH** (HIGH turns LED ON).
- If your traffic module is active LOW, invert output logic in code.

## 3) Ambulance detection inputs (4 lanes)

The sketch uses `INPUT_PULLUP`, so input is considered detected when pin goes `LOW`.

- `Lane 1 detector output` -> `A0`
- `Lane 2 detector output` -> `A1`
- `Lane 3 detector output` -> `A2`
- `Lane 4 detector output` -> `A3`
- Detector ground -> Uno `GND`

If you are testing with push-buttons:

- One side of button -> `A0/A1/A2/A3` (as needed)
- Other side of button -> `GND`
- No external resistor needed (`INPUT_PULLUP` already enabled)

## 4) Expected behavior

1. Normal cycle runs Lane1 -> Lane2 -> Lane3 -> Lane4.
2. If ambulance detected in any lane:
   - current green lane changes to yellow for 3 seconds,
   - detected lane becomes green immediately after yellow.
3. When ambulance clears:
   - rollback timer runs on ambulance lane,
   - then yellow transition runs,
   - controller returns to normal lane sequence.

## 5) Optional serial commands

You can also trigger from Serial Monitor (9600 baud):

- `AMBULANCE_LANE_1`
- `AMBULANCE_LANE_2`
- `AMBULANCE_LANE_3`
- `AMBULANCE_LANE_4`
- `AMBULANCE_CLEAR`
