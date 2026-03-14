/*
  ESP32_ScannerController.ino
  ------------------------------------------------------------
  DIY laser-line scanner controller (ESP32 DevKit v1 + A4988)

  PC serial protocol (115200, line-based, '\n' terminated):
    PING
    HELLO
    SET_MICROSTEP <1|2|4|8|16>
    SET_DIR <0|1>
    STEP <n_steps> <pulse_us> <settle_ms>
    ORIENT 0
    LASER <1|2> <0|1>
    LASERS <mask> <0|1>   // bit0=laser1 bit1=laser2
    BUZZ <ms>
    LED <0|1>
    ENABLE_MOTOR <0|1>    // EN active LOW
    SLEEP_MOTOR <0|1>     // SLP active LOW
    RESET_DRIVER
    STATUS
    ABORT

  Responses/events:
    OK <msg>
    ERR <code> <msg>
    STATUS key=val ...
    DONE STEP <n_steps>
    DONE LASER <id> <state>
    DONE BUZZ
    ABORTED

  Safety defaults:
    - Lasers OFF on boot
    - Motor disabled on boot
    - Lasers OFF + motor disabled on ABORT
*/

// ===== A4988 =====
const int PIN_STEP = 22;
const int PIN_DIR  = 33;
const int PIN_EN   = 25;  // active LOW
const int PIN_SLP  = 23;  // active LOW
const int PIN_RST  = 32;  // active LOW
const int PIN_MS1  = 18;
const int PIN_MS2  = 19;
const int PIN_MS3  = 21;

// ===== Loads =====
const int PIN_BUZZER = 27;
const int PIN_LASER1 = 14;
const int PIN_LASER2 = 12;
const int PIN_LED    = 13;

String rxLine;
bool busyStepping = false;
volatile bool abortRequested = false;
int currentMicrostep = 16;
bool motorEnabled = false;
bool motorSleeping = false;
bool laser1On = false;
bool laser2On = false;
String lastError = "";

static inline void laser1(bool on) {
  laser1On = on;
  digitalWrite(PIN_LASER1, on ? HIGH : LOW);
}

static inline void laser2(bool on) {
  laser2On = on;
  digitalWrite(PIN_LASER2, on ? HIGH : LOW);
}

static inline void allLasersOff() {
  laser1(false);
  laser2(false);
}

void setMotorEnabled(bool enabled) {
  motorEnabled = enabled;
  digitalWrite(PIN_EN, enabled ? LOW : HIGH);  // active LOW
}

void setMotorSleep(bool sleepOn) {
  motorSleeping = sleepOn;
  digitalWrite(PIN_SLP, sleepOn ? LOW : HIGH); // active LOW
}

void resetDriverPulse() {
  digitalWrite(PIN_RST, LOW); // active LOW reset pulse
  delay(20);
  digitalWrite(PIN_RST, HIGH);
}

void beepSimple(int ms) {
  digitalWrite(PIN_BUZZER, HIGH);
  delay(ms);
  digitalWrite(PIN_BUZZER, LOW);
}

void beepAbortPattern() {
  beepSimple(60);
  delay(70);
  beepSimple(60);
}

void replyOK(const String &msg) {
  Serial.print("OK ");
  Serial.println(msg);
}

void replyERR(const String &code, const String &msg) {
  lastError = code + ":" + msg;
  Serial.print("ERR ");
  Serial.print(code);
  Serial.print(" ");
  Serial.println(msg);
}

void replyStatus() {
  Serial.print("STATUS ");
  Serial.print("microstep=");
  Serial.print(currentMicrostep);
  Serial.print(" enabled=");
  Serial.print(motorEnabled ? 1 : 0);
  Serial.print(" sleeping=");
  Serial.print(motorSleeping ? 1 : 0);
  Serial.print(" busy=");
  Serial.print(busyStepping ? 1 : 0);
  Serial.print(" laser1=");
  Serial.print(laser1On ? 1 : 0);
  Serial.print(" laser2=");
  Serial.print(laser2On ? 1 : 0);
  Serial.print(" last_error=");
  Serial.println(lastError);
}

bool setMicrostepMode(int mode) {
  // A4988 microstep table:
  // 1:  LOW LOW LOW
  // 2:  HIGH LOW LOW
  // 4:  LOW HIGH LOW
  // 8:  HIGH HIGH LOW
  // 16: HIGH HIGH HIGH
  switch (mode) {
    case 1:
      digitalWrite(PIN_MS1, LOW);  digitalWrite(PIN_MS2, LOW);  digitalWrite(PIN_MS3, LOW);
      break;
    case 2:
      digitalWrite(PIN_MS1, HIGH); digitalWrite(PIN_MS2, LOW);  digitalWrite(PIN_MS3, LOW);
      break;
    case 4:
      digitalWrite(PIN_MS1, LOW);  digitalWrite(PIN_MS2, HIGH); digitalWrite(PIN_MS3, LOW);
      break;
    case 8:
      digitalWrite(PIN_MS1, HIGH); digitalWrite(PIN_MS2, HIGH); digitalWrite(PIN_MS3, LOW);
      break;
    case 16:
      digitalWrite(PIN_MS1, HIGH); digitalWrite(PIN_MS2, HIGH); digitalWrite(PIN_MS3, HIGH);
      break;
    default:
      return false;
  }
  currentMicrostep = mode;
  return true;
}

void doAbort() {
  abortRequested = true;
  busyStepping = false;
  allLasersOff();
  setMotorEnabled(false);
  beepAbortPattern();
  Serial.println("ABORTED");
}

bool parseBool01(const String &token, bool &outValue) {
  if (token == "0") { outValue = false; return true; }
  if (token == "1") { outValue = true;  return true; }
  return false;
}

void handleStep(long nSteps, int pulseUs, int settleMs) {
  if (busyStepping) {
    replyERR("BUSY", "stepper already stepping");
    return;
  }
  if (nSteps < 0 || pulseUs < 1 || settleMs < 0) {
    replyERR("BAD_ARGS", "invalid STEP arguments");
    return;
  }

  abortRequested = false;
  busyStepping = true;
  for (long i = 0; i < nSteps; i++) {
    if (abortRequested) {
      busyStepping = false;
      Serial.println("ABORTED");
      return;
    }
    digitalWrite(PIN_STEP, HIGH);
    delayMicroseconds(pulseUs);
    digitalWrite(PIN_STEP, LOW);
    delayMicroseconds(pulseUs);
    if ((i % 64) == 0) {
      yield(); // keep system responsive
      if (Serial.available() > 0) {
        // allow immediate ABORT while stepping
        String line = Serial.readStringUntil('\n');
        line.trim();
        line.toUpperCase();
        if (line == "ABORT") {
          doAbort();
          busyStepping = false;
          return;
        }
      }
    }
  }

  if (settleMs > 0) {
    delay(settleMs);
  }
  busyStepping = false;
  Serial.print("DONE STEP ");
  Serial.println(nSteps);
}

void setup() {
  pinMode(PIN_STEP, OUTPUT);
  pinMode(PIN_DIR, OUTPUT);
  pinMode(PIN_EN, OUTPUT);
  pinMode(PIN_SLP, OUTPUT);
  pinMode(PIN_RST, OUTPUT);
  pinMode(PIN_MS1, OUTPUT);
  pinMode(PIN_MS2, OUTPUT);
  pinMode(PIN_MS3, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_LASER1, OUTPUT);
  pinMode(PIN_LASER2, OUTPUT);
  pinMode(PIN_LED, OUTPUT);

  digitalWrite(PIN_STEP, LOW);
  digitalWrite(PIN_DIR, LOW);
  digitalWrite(PIN_EN, HIGH);  // disabled
  digitalWrite(PIN_SLP, HIGH); // awake (active LOW sleep)
  digitalWrite(PIN_RST, HIGH); // not resetting
  setMicrostepMode(16);
  allLasersOff();
  digitalWrite(PIN_LED, LOW);
  digitalWrite(PIN_BUZZER, LOW);

  Serial.begin(115200);
  delay(150);
  beepSimple(40);
  Serial.println("OK boot ready");
}

void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') {
      continue;
    }
    if (c == '\n') {
      String line = rxLine;
      rxLine = "";
      line.trim();
      if (line.length() == 0) {
        continue;
      }

      line.toUpperCase();
      int firstSpace = line.indexOf(' ');
      String cmd = (firstSpace < 0) ? line : line.substring(0, firstSpace);
      String args = (firstSpace < 0) ? "" : line.substring(firstSpace + 1);

      if (cmd == "PING") {
        replyOK("pong");
      } else if (cmd == "HELLO") {
        replyOK("esp32_scanner_controller");
      } else if (cmd == "SET_MICROSTEP") {
        int mode = args.toInt();
        if (!setMicrostepMode(mode)) {
          replyERR("BAD_ARGS", "microstep must be 1/2/4/8/16");
        } else {
          replyOK("microstep set");
        }
      } else if (cmd == "SET_DIR") {
        int dirVal = args.toInt();
        digitalWrite(PIN_DIR, (dirVal != 0) ? HIGH : LOW);
        replyOK("dir set");
      } else if (cmd == "STEP") {
        int a = args.indexOf(' ');
        int b = (a >= 0) ? args.indexOf(' ', a + 1) : -1;
        if (a < 0 || b < 0) {
          replyERR("BAD_ARGS", "STEP requires: n_steps pulse_us settle_ms");
        } else {
          long nSteps = args.substring(0, a).toInt();
          int pulseUs = args.substring(a + 1, b).toInt();
          int settleMs = args.substring(b + 1).toInt();
          handleStep(nSteps, pulseUs, settleMs);
        }
      } else if (cmd == "HOME" || cmd == "ORIENT") {
        replyOK("orientation zero set");
      } else if (cmd == "LASER") {
        int a = args.indexOf(' ');
        if (a < 0) {
          replyERR("BAD_ARGS", "LASER requires: id state");
        } else {
          int id = args.substring(0, a).toInt();
          String stateToken = args.substring(a + 1);
          bool state;
          if (!parseBool01(stateToken, state)) {
            replyERR("BAD_ARGS", "LASER state must be 0|1");
          } else if (id == 1) {
            laser1(state);
            Serial.print("DONE LASER 1 ");
            Serial.println(state ? 1 : 0);
          } else if (id == 2) {
            laser2(state);
            Serial.print("DONE LASER 2 ");
            Serial.println(state ? 1 : 0);
          } else {
            replyERR("BAD_ARGS", "LASER id must be 1|2");
          }
        }
      } else if (cmd == "LASERS") {
        int a = args.indexOf(' ');
        if (a < 0) {
          replyERR("BAD_ARGS", "LASERS requires: mask state");
        } else {
          int mask = args.substring(0, a).toInt();
          String stateToken = args.substring(a + 1);
          bool state;
          if (!parseBool01(stateToken, state)) {
            replyERR("BAD_ARGS", "LASERS state must be 0|1");
          } else {
            if (mask & 0x01) laser1(state);
            if (mask & 0x02) laser2(state);
            replyOK("lasers updated");
          }
        }
      } else if (cmd == "BUZZ") {
        int ms = args.toInt();
        if (ms <= 0) ms = 40;
        beepSimple(ms);
        Serial.println("DONE BUZZ");
      } else if (cmd == "LED") {
        bool state;
        if (!parseBool01(args, state)) {
          replyERR("BAD_ARGS", "LED state must be 0|1");
        } else {
          digitalWrite(PIN_LED, state ? HIGH : LOW);
          replyOK("led set");
        }
      } else if (cmd == "ENABLE_MOTOR") {
        bool state;
        if (!parseBool01(args, state)) {
          replyERR("BAD_ARGS", "ENABLE_MOTOR state must be 0|1");
        } else {
          setMotorEnabled(state);
          replyOK("motor enable updated");
        }
      } else if (cmd == "SLEEP_MOTOR") {
        bool state;
        if (!parseBool01(args, state)) {
          replyERR("BAD_ARGS", "SLEEP_MOTOR state must be 0|1");
        } else {
          setMotorSleep(state);
          replyOK("motor sleep updated");
        }
      } else if (cmd == "RESET_DRIVER") {
        resetDriverPulse();
        replyOK("driver reset");
      } else if (cmd == "STATUS") {
        replyStatus();
      } else if (cmd == "ABORT") {
        doAbort();
      } else {
        replyERR("UNKNOWN_CMD", "unsupported command");
      }
    } else {
      rxLine += c;
      if (rxLine.length() > 120) {
        rxLine = "";
        replyERR("RX_OVERFLOW", "line too long");
      }
    }
  }
}
