// ESP32 Arduino core 3.x, PubSubClient 2.8, ArduinoJson 7.x.
// Copy config.example.h to config.h locally; do not commit credentials.
#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <time.h>
#include "config.h"

WiFiClient transport;
PubSubClient mqtt(transport);
String state = "UNKNOWN";
unsigned long lastHeartbeat=0, lastReconnect=0, lastWifi=0, commandDeadline=0;
String commandTopic=String("helmet/devices/")+DEVICE_ID+"/command";
String ackTopic=String("helmet/devices/")+DEVICE_ID+"/ack";
String heartbeatTopic=String("helmet/devices/")+DEVICE_ID+"/heartbeat";

void applyState(const String &next) {
  state=next;
  digitalWrite(GREEN_PIN,state=="SAFE"?HIGH:LOW);
  digitalWrite(RED_PIN,state=="VIOLATION"?HIGH:LOW);
  digitalWrite(BUZZER_PIN,state=="VIOLATION"?HIGH:LOW);
}

void callback(char *topic, byte *payload, unsigned int length) {
  JsonDocument doc;
  if (deserializeJson(doc,payload,length)) return;
  if (String(topic)!=commandTopic) return;
  const double now=static_cast<double>(time(nullptr));
  const double expires=doc["expires_at"] | 0.0;
  const double issued=doc["issued_at"] | 0.0;
  const String correlation=doc["correlation_id"] | "";
  const String next=doc["state"] | "UNKNOWN";
  // Require synchronized wall clock. Reject retained/stale/future or excessive lifetime commands.
  if (now<1700000000 || expires<=now || issued>now+2 || expires-issued>10 || correlation.length()==0) return;
  if(next!="SAFE" && next!="VIOLATION" && next!="UNKNOWN") return;
  applyState(next);
  commandDeadline=millis()+static_cast<unsigned long>((expires-now)*1000);
  JsonDocument ack;
  ack["correlation_id"]=correlation;
  ack["device_id"]=DEVICE_ID;
  ack["executed"]=true;
  ack["state"]=state;
  String output; serializeJson(ack,output);
  mqtt.publish(ackTopic.c_str(),output.c_str(),false);
}

void setup() {
  pinMode(GREEN_PIN,OUTPUT); pinMode(RED_PIN,OUTPUT); pinMode(BUZZER_PIN,OUTPUT);
  applyState("UNKNOWN");
  WiFi.mode(WIFI_STA); WiFi.begin(WIFI_SSID,WIFI_PASSWORD);
  configTime(0,0,"pool.ntp.org","time.google.com");
  mqtt.setServer(MQTT_HOST,MQTT_PORT); mqtt.setCallback(callback);
  mqtt.setBufferSize(2048); mqtt.setSocketTimeout(2); mqtt.setKeepAlive(15);
}

void loop() {
  unsigned long now=millis();
  if(WiFi.status()!=WL_CONNECTED) {
    applyState("UNKNOWN");
    if(now-lastWifi>10000) { lastWifi=now; WiFi.reconnect(); }
  } else if(!mqtt.connected()) {
    applyState("UNKNOWN");
    if(now-lastReconnect>3000) {
      lastReconnect=now;
      String client=String("shsms-")+DEVICE_ID;
      if(mqtt.connect(client.c_str(),MQTT_USER,MQTT_PASSWORD,heartbeatTopic.c_str(),1,false,"{\"state\":\"OFFLINE\"}")) mqtt.subscribe(commandTopic.c_str(),1);
    }
  } else {
    mqtt.loop();
    if(commandDeadline && static_cast<long>(now-commandDeadline)>=0) {commandDeadline=0;applyState("UNKNOWN");}
    if(now-lastHeartbeat>5000) {
      lastHeartbeat=now;
      JsonDocument doc; doc["device_id"]=DEVICE_ID;doc["state"]=state;doc["uptime_ms"]=now;
      String out;serializeJson(doc,out);mqtt.publish(heartbeatTopic.c_str(),out.c_str(),false);
    }
  }
  if(state=="UNKNOWN") {digitalWrite(RED_PIN,(now/500)%2);digitalWrite(GREEN_PIN,LOW);}
  delay(5);
}
