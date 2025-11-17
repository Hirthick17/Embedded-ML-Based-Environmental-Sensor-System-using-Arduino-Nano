#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include "mlp_weights.h"

LiquidCrystal_I2C lcd(0x27, 16, 2);

// Analog pins for 3 sensors

const int PIN_X1 = A0;
const int PIN_X2 = A1;
const int PIN_X3 = A2;

// Digital pin for buzzer
const int BUZZER_PIN = 8;

// Input normalization parameters
float in_min = 0.0f;
float in_max = 1023.0f;
float map_to_min = 0.0f;
float map_to_max = 1.0f;

unsigned long lastMillis = 0;
const unsigned long INTERVAL = 2000; // 2s per update

// Threshold for fan off
const float THRESHOLD = 0.4f; // adjust based on your MLP output

float sigmoid_approx(float x) {
  float denom = 1.0f + abs(x);
  return 0.5f * (1.0f + (x / denom));
}

void setup() {
  Serial.begin(9600);
  lcd.init();
  lcd.backlight();
  lcd.clear();
  lcd.print("MLP Node Ready");
  delay(1200);
  lcd.clear();
  
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW); // buzzer off initially
}

void forward_pass_and_display(float x[3]) {
  // Hidden layer (ReLU)
  float h[N_HIDDEN];
  for (int i = 0; i < N_HIDDEN; ++i) {
    float s = b1[i];
    for (int j = 0; j < N_INPUT; ++j) {
      s += W1[j][i] * x[j];
    }
    h[i] = (s > 0.0f) ? s : 0.0f; // ReLU
  }

  // Output
  float z = b2;
  for (int i = 0; i < N_HIDDEN; ++i) z += W2[i] * h[i];
  float y = sigmoid_approx(z);

  // Serial print for debugging
  Serial.println("----- MLP Node -----");
  Serial.print("Inputs: ");
  for (int i = 0; i < N_INPUT; i++) { Serial.print(x[i], 4); Serial.print(" "); }
  Serial.println();
  for (int i = 0; i < N_HIDDEN; i++) { Serial.print("h"); Serial.print(i+1); Serial.print(": "); Serial.println(h[i],6); }
  Serial.print("z: "); Serial.println(z,6);
  Serial.print("y: "); Serial.println(y,6);

  // LCD and buzzer logic
  lcd.clear();
  if (y > THRESHOLD) {
    lcd.setCursor(0,0);
    lcd.print("Fan OFF");
    digitalWrite(BUZZER_PIN, HIGH); // turn buzzer on
  } else {
    lcd.setCursor(0,0);
    lcd.print("z:"); lcd.print(z,3);
    lcd.setCursor(0,1);
    lcd.print("y:"); lcd.print(y,3);
    digitalWrite(BUZZER_PIN, LOW); // turn buzzer off
  }
}

void loop() {
  if (millis() - lastMillis < INTERVAL) return;
  lastMillis = millis();

  // Read analog sensors and normalize
  float raw0 = analogRead(PIN_X1);
  float raw1 = analogRead(PIN_X2);
  float raw2 = analogRead(PIN_X3);

  float x[3];
  x[0] = (raw0 - in_min) / (in_max - in_min) * (map_to_max - map_to_min) + map_to_min;
  x[1] = (raw1 - in_min) / (in_max - in_min) * (map_to_max - map_to_min) + map_to_min;
  x[2] = (raw2 - in_min) / (in_max - in_min) * (map_to_max - map_to_min) + map_to_min;

  forward_pass_and_display(x);
}
