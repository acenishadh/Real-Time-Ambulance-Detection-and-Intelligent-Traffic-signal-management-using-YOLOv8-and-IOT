/*
 * 4-Lane Traffic Signal Controller with Ambulance Priority
 *
 * Hardware:
 * - Arduino Uno
 * - 4 x traffic LED heads (R, Y, G per lane)
 * - 4 x ambulance detect inputs (active LOW)
 * - 16x2 I2C LCD
 *
 * Behavior:
 * 1) Normal mode: Lane1 -> Lane2 -> Lane3 -> Lane4 (Green + Yellow)
 * 2) Ambulance detected in any lane:
 *    - Current green lane turns yellow for 3s
 *    - Detected lane turns green immediately after yellow
 * 3) Ambulance clear:
 *    - Keep ambulance lane green for rollback timer
 *    - Then yellow for 3s and return to normal sequence
 *
 * Optional serial commands:
 * - AMBULANCE_LANE_1 ... AMBULANCE_LANE_4
 * - AMBULANCE_CLEAR
 */

#include <LiquidCrystal_I2C.h>

const byte LANE_COUNT = 4;

// Lane outputs: [Lane1..Lane4]
const byte RED_PINS[LANE_COUNT] = {2, 5, 8, 11};
const byte YELLOW_PINS[LANE_COUNT] = {3, 6, 9, 12};
const byte GREEN_PINS[LANE_COUNT] = {4, 7, 10, 13};

// Ambulance detection inputs (active LOW using INPUT_PULLUP)
const byte AMB_INPUT_PINS[LANE_COUNT] = {A0, A1, A2, A3};

// LCD I2C address (0x27 is common, some modules use 0x3F)
LiquidCrystal_I2C lcd(0x27, 16, 2);

// Timings (seconds)
const int GREEN_DURATION = 10;
const int YELLOW_DURATION = 3;
const int ROLLBACK_DURATION = 5;

enum ControllerMode {
  NORMAL_GREEN,
  NORMAL_YELLOW,
  PREEMPT_YELLOW,
  AMB_GREEN,
  ROLLBACK_GREEN,
  ROLLBACK_YELLOW
};

ControllerMode mode = NORMAL_GREEN;
byte activeLane = 0;          // 0..3
byte ambulanceLane = 0;       // 0..3, valid when ambulance mode is active
unsigned long modeStartMs = 0;

// Optional serial override lane (-1 means none)
int serialAmbulanceLane = -1;

void setup() {
  Serial.begin(9600);
  Serial.setTimeout(50);

  for (byte i = 0; i < LANE_COUNT; i++) {
    pinMode(RED_PINS[i], OUTPUT);
    pinMode(YELLOW_PINS[i], OUTPUT);
    pinMode(GREEN_PINS[i], OUTPUT);
    pinMode(AMB_INPUT_PINS[i], INPUT_PULLUP);
  }

  lcd.init();
  lcd.backlight();
  lcd.setCursor(0, 0);
  lcd.print("Traffic System");
  lcd.setCursor(0, 1);
  lcd.print("Starting...    ");
  delay(1000);

  startNormalGreen(0);
  Serial.println("4-lane traffic controller ready.");
}

void loop() {
  handleSerialCommands();
  int requestedLane = getRequestedAmbulanceLane();  // -1 if none

  switch (mode) {
    case NORMAL_GREEN:
      runNormalGreen(requestedLane);
      break;
    case NORMAL_YELLOW:
      runNormalYellow(requestedLane);
      break;
    case PREEMPT_YELLOW:
      runPreemptYellow(requestedLane);
      break;
    case AMB_GREEN:
      runAmbulanceGreen(requestedLane);
      break;
    case ROLLBACK_GREEN:
      runRollbackGreen(requestedLane);
      break;
    case ROLLBACK_YELLOW:
      runRollbackYellow(requestedLane);
      break;
  }

  delay(50);
}

void handleSerialCommands() {
  if (Serial.available() <= 0) {
    return;
  }

  String command = Serial.readStringUntil('\n');
  command.trim();

  if (command == "AMBULANCE_LANE_1") serialAmbulanceLane = 0;
  else if (command == "AMBULANCE_LANE_2") serialAmbulanceLane = 1;
  else if (command == "AMBULANCE_LANE_3") serialAmbulanceLane = 2;
  else if (command == "AMBULANCE_LANE_4") serialAmbulanceLane = 3;
  else if (command == "AMBULANCE_CLEAR") serialAmbulanceLane = -1;
}

int getRequestedAmbulanceLane() {
  if (serialAmbulanceLane >= 0 && serialAmbulanceLane < LANE_COUNT) {
    return serialAmbulanceLane;
  }

  for (byte i = 0; i < LANE_COUNT; i++) {
    if (digitalRead(AMB_INPUT_PINS[i]) == LOW) {
      return i;
    }
  }
  return -1;
}

void runNormalGreen(int requestedLane) {
  int remaining = secondsRemaining(GREEN_DURATION);
  showStatus("NORMAL GREEN", activeLane, remaining);

  if (requestedLane >= 0) {
    ambulanceLane = (byte)requestedLane;
    if (ambulanceLane == activeLane) {
      startAmbulanceGreen();
    } else {
      startPreemptYellow(ambulanceLane);
    }
    return;
  }

  if (remaining <= 0) {
    startNormalYellow();
  }
}

void runNormalYellow(int requestedLane) {
  int remaining = secondsRemaining(YELLOW_DURATION);
  showStatus("NORMAL YELLOW", activeLane, remaining);

  if (requestedLane >= 0) {
    ambulanceLane = (byte)requestedLane;
  }

  if (remaining <= 0) {
    if (requestedLane >= 0) {
      startAmbulanceGreen();
    } else {
      startNormalGreen((activeLane + 1) % LANE_COUNT);
    }
  }
}

void runPreemptYellow(int requestedLane) {
  int remaining = secondsRemaining(YELLOW_DURATION);
  showStatus("PREEMPT YELLOW", activeLane, remaining);

  // If a different ambulance lane appears during yellow, switch target.
  if (requestedLane >= 0) {
    ambulanceLane = (byte)requestedLane;
  }

  if (remaining <= 0) {
    startAmbulanceGreen();
  }
}

void runAmbulanceGreen(int requestedLane) {
  showStatus("AMB LANE GREEN", activeLane, -1);

  if (requestedLane < 0) {
    startRollbackGreen();
    return;
  }

  if ((byte)requestedLane != activeLane) {
    startPreemptYellow((byte)requestedLane);
  }
}

void runRollbackGreen(int requestedLane) {
  int remaining = secondsRemaining(ROLLBACK_DURATION);
  showStatus("ROLLBACK TIMER", activeLane, remaining);

  if (requestedLane >= 0) {
    startPreemptYellow((byte)requestedLane);
    return;
  }

  if (remaining <= 0) {
    startRollbackYellow();
  }
}

void runRollbackYellow(int requestedLane) {
  int remaining = secondsRemaining(YELLOW_DURATION);
  showStatus("RETURN YELLOW", activeLane, remaining);

  if (requestedLane >= 0) {
    startPreemptYellow((byte)requestedLane);
    return;
  }

  if (remaining <= 0) {
    startNormalGreen((activeLane + 1) % LANE_COUNT);
  }
}

void startNormalGreen(byte lane) {
  activeLane = lane;
  mode = NORMAL_GREEN;
  modeStartMs = millis();
  setLaneGreen(activeLane);
}

void startNormalYellow() {
  mode = NORMAL_YELLOW;
  modeStartMs = millis();
  setLaneYellow(activeLane);
}

void startPreemptYellow(byte targetLane) {
  ambulanceLane = targetLane;
  mode = PREEMPT_YELLOW;
  modeStartMs = millis();
  setLaneYellow(activeLane);
}

void startAmbulanceGreen() {
  activeLane = ambulanceLane;
  mode = AMB_GREEN;
  modeStartMs = millis();
  setLaneGreen(activeLane);
}

void startRollbackGreen() {
  mode = ROLLBACK_GREEN;
  modeStartMs = millis();
  setLaneGreen(activeLane);
}

void startRollbackYellow() {
  mode = ROLLBACK_YELLOW;
  modeStartMs = millis();
  setLaneYellow(activeLane);
}

void setAllRed() {
  for (byte i = 0; i < LANE_COUNT; i++) {
    digitalWrite(RED_PINS[i], HIGH);
    digitalWrite(YELLOW_PINS[i], LOW);
    digitalWrite(GREEN_PINS[i], LOW);
  }
}

void setLaneGreen(byte lane) {
  setAllRed();
  digitalWrite(RED_PINS[lane], LOW);
  digitalWrite(GREEN_PINS[lane], HIGH);
}

void setLaneYellow(byte lane) {
  setAllRed();
  digitalWrite(RED_PINS[lane], LOW);
  digitalWrite(YELLOW_PINS[lane], HIGH);
}

int secondsRemaining(int durationSec) {
  unsigned long elapsedSec = (millis() - modeStartMs) / 1000UL;
  int remaining = durationSec - (int)elapsedSec;
  return remaining;
}

void printFixed16(const char* text) {
  char line[17];
  snprintf(line, sizeof(line), "%-16s", text);
  lcd.print(line);
}

void showStatus(const char* modeName, byte lane, int remaining) {
  char line1[17];
  char line2[17];

  snprintf(line1, sizeof(line1), "L%d %s", lane + 1, modeName);
  lcd.setCursor(0, 0);
  printFixed16(line1);

  if (remaining >= 0) {
    snprintf(line2, sizeof(line2), "Time left: %2ds", remaining);
  } else {
    snprintf(line2, sizeof(line2), "Waiting clear...");
  }
  lcd.setCursor(0, 1);
  printFixed16(line2);
}

