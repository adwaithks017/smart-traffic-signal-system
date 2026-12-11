// Module 2: ESP32 traffic signal firmware (Wokwi simulation / real ESP32 DevKit v1).
// Parses Contract B frames:  <PHASE:NORTH_GREEN,REM:18,EMG:0,ACC:0>\n
// Mirrors contracts/schemas.py: strict format, REM 0..999, EMG/ACC are 0 or 1.
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_ADDR 0x3C
#define PIN_SDA 21
#define PIN_SCL 22

static const unsigned long BAUD = 115200;
static const unsigned long FAILSAFE_MS = 5000;
static const unsigned long DISPLAY_MS = 100;
static const size_t MAX_LINE = 80;
static const int MAX_REM = 999;

enum Lane { LANE_N = 0, LANE_S, LANE_E, LANE_W, LANE_COUNT };
enum Light { L_RED = 0, L_YELLOW, L_GREEN };

// Pin map [lane][red, yellow, green]
static const uint8_t PINS[LANE_COUNT][3] = {
  {13, 12, 14},  // North
  {27, 26, 25},  // South
  {33, 32, 15},  // East
  {4, 16, 17},   // West
};

struct PhaseDef {
  const char *name;     // wire name
  const char *label;    // OLED header
  int8_t lane;          // -1 = all red
  Light light;
};

static const PhaseDef PHASES[] = {
  {"NORTH_GREEN",  "NORTH GREEN",  LANE_N, L_GREEN},
  {"NORTH_YELLOW", "NORTH YELLOW", LANE_N, L_YELLOW},
  {"SOUTH_GREEN",  "SOUTH GREEN",  LANE_S, L_GREEN},
  {"SOUTH_YELLOW", "SOUTH YELLOW", LANE_S, L_YELLOW},
  {"EAST_GREEN",   "EAST GREEN",   LANE_E, L_GREEN},
  {"EAST_YELLOW",  "EAST YELLOW",  LANE_E, L_YELLOW},
  {"WEST_GREEN",   "WEST GREEN",   LANE_W, L_GREEN},
  {"WEST_YELLOW",  "WEST YELLOW",  LANE_W, L_YELLOW},
  {"ALL_RED",      "ALL RED",      -1,     L_RED},
};
static const size_t PHASE_COUNT = sizeof(PHASES) / sizeof(PHASES[0]);
static const PhaseDef &ALL_RED_PHASE = PHASES[PHASE_COUNT - 1];

Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);
bool displayOk = false;

const PhaseDef *curPhase = &ALL_RED_PHASE;
int curRem = 0;
bool curEmg = false;
bool curAcc = false;
bool failsafe = true;

unsigned long lastFrameMs = 0;
bool everReceived = false;
unsigned long lastDrawMs = 0;
bool dirty = true;

char lineBuf[MAX_LINE + 1];
size_t lineLen = 0;
bool overflow = false;

void applyLeds(const PhaseDef &p) {
  for (int lane = 0; lane < LANE_COUNT; lane++) {
    for (int c = 0; c < 3; c++) {
      bool on;
      if (p.lane == lane) {
        on = (c == (int)p.light);
      } else {
        on = (c == L_RED);
      }
      digitalWrite(PINS[lane][c], on ? HIGH : LOW);
    }
  }
}

// Strict Contract B parser. Returns true only for a fully valid frame.
bool parseFrame(const char *s, const PhaseDef **phaseOut, int *remOut, bool *emgOut, bool *accOut) {
  size_t n = strlen(s);
  if (n < 2 || s[0] != '<' || s[n - 1] != '>') return false;

  char body[MAX_LINE + 1];
  memcpy(body, s + 1, n - 2);
  body[n - 2] = '\0';

  const char *p = body;
  if (strncmp(p, "PHASE:", 6) != 0) return false;
  p += 6;
  const char *comma = strchr(p, ',');
  if (!comma) return false;
  size_t nameLen = (size_t)(comma - p);
  const PhaseDef *found = nullptr;
  for (size_t i = 0; i < PHASE_COUNT; i++) {
    if (strlen(PHASES[i].name) == nameLen && strncmp(PHASES[i].name, p, nameLen) == 0) {
      found = &PHASES[i];
      break;
    }
  }
  if (!found) return false;

  p = comma + 1;
  if (strncmp(p, "REM:", 4) != 0) return false;
  p += 4;
  int digits = 0;
  long rem = 0;
  while (*p >= '0' && *p <= '9') {
    rem = rem * 10 + (*p - '0');
    if (++digits > 4) return false;
    p++;
  }
  if (digits == 0 || rem > MAX_REM) return false;

  if (strncmp(p, ",EMG:", 5) != 0) return false;
  p += 5;
  if (*p != '0' && *p != '1') return false;
  bool emg = (*p == '1');
  p++;

  if (strncmp(p, ",ACC:", 5) != 0) return false;
  p += 5;
  if (*p != '0' && *p != '1') return false;
  bool acc = (*p == '1');
  p++;

  if (*p != '\0') return false;

  *phaseOut = found;
  *remOut = (int)rem;
  *emgOut = emg;
  *accOut = acc;
  return true;
}

void handleLine(const char *s) {
  const PhaseDef *ph;
  int rem;
  bool emg, acc;
  if (!parseFrame(s, &ph, &rem, &emg, &acc)) {
    return;  // malformed: ignore, do not refresh the failsafe timer
  }
  curPhase = ph;
  curRem = rem;
  curEmg = emg;
  curAcc = acc;
  lastFrameMs = millis();
  everReceived = true;
  failsafe = false;
  applyLeds(*curPhase);
  dirty = true;
}

// Non-blocking: consumes whatever bytes are available right now.
void pollSerial() {
  int budget = 256;
  while (budget-- > 0 && Serial.available() > 0) {
    int ch = Serial.read();
    if (ch < 0) break;
    char c = (char)ch;
    if (c == '\n') {
      if (!overflow && lineLen > 0) {
        lineBuf[lineLen] = '\0';
        if (lineBuf[lineLen - 1] == '\r') lineBuf[lineLen - 1] = '\0';
        handleLine(lineBuf);
      }
      lineLen = 0;
      overflow = false;
    } else if (!overflow) {
      if (lineLen < MAX_LINE) {
        lineBuf[lineLen++] = c;
      } else {
        overflow = true;
        lineLen = 0;
      }
    }
  }
}

void enterFailsafe() {
  failsafe = true;
  curPhase = &ALL_RED_PHASE;
  curRem = 0;
  curEmg = false;
  curAcc = false;
  applyLeds(*curPhase);
  dirty = true;
}

void drawCentered(const char *text, int y, int size) {
  int16_t x1, y1;
  uint16_t w, h;
  display.setTextSize(size);
  display.getTextBounds(text, 0, y, &x1, &y1, &w, &h);
  display.setCursor((SCREEN_WIDTH - (int)w) / 2, y);
  display.print(text);
}

void render() {
  if (!displayOk) return;
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);

  drawCentered(curPhase->label, 2, 1);
  display.drawFastHLine(0, 12, SCREEN_WIDTH, SSD1306_WHITE);

  char num[8];
  snprintf(num, sizeof(num), "%d", curRem);
  drawCentered(num, 17, 4);

  const char *banner;
  if (failsafe) banner = "FAILSAFE NO LINK";
  else if (curEmg) banner = "!! EMERGENCY PREEMPT !!";
  else if (curAcc) banner = "ACCIDENT REROUTE";
  else banner = "ADAPTIVE MODE";

  display.fillRect(0, 54, SCREEN_WIDTH, 10, SSD1306_WHITE);
  display.setTextColor(SSD1306_BLACK);
  drawCentered(banner, 55, 1);
  display.setTextColor(SSD1306_WHITE);
  display.display();
}

void setup() {
  Serial.begin(BAUD);
  for (int lane = 0; lane < LANE_COUNT; lane++) {
    for (int c = 0; c < 3; c++) {
      pinMode(PINS[lane][c], OUTPUT);
    }
  }
  applyLeds(ALL_RED_PHASE);

  Wire.begin(PIN_SDA, PIN_SCL);
  displayOk = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
  if (!displayOk) {
    Serial.println("OLED init failed; continuing with LEDs only");
  }
  lastFrameMs = millis();
  render();
}

void loop() {
  pollSerial();

  unsigned long now = millis();
  if (!failsafe && (now - lastFrameMs) > FAILSAFE_MS) {
    enterFailsafe();
  }
  if (!everReceived && !failsafe) {
    enterFailsafe();
  }

  if (dirty && (now - lastDrawMs) >= DISPLAY_MS) {
    lastDrawMs = now;
    dirty = false;
    render();
  }
}
