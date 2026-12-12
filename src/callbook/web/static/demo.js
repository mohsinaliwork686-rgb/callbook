// The browser demo: microphone in, receptionist out, and what happens shown as it happens.
//
// Over one WebSocket to the callbook server:
//   out  binary: 20 ms frames of 16 kHz 16-bit PCM from the microphone (live mode only)
//        {"type": "mark", "name"}: playback reached a mark the server sent
//        {"type": "hangup"}
//   in   binary: reply audio, 16 kHz 16-bit PCM, played in order
//        {"type": "mark"}: send it back when the audio before it has played
//        {"type": "stop"}: the caller talked over the reply; drop queued audio, send marks back
//        call / agent / caller / turn / tool / barge_in / handover / error / ended
"use strict";

const RATE = 16000;
const token = new URLSearchParams(location.search).get("token") || "";
const tokenQuery = token ? "?token=" + encodeURIComponent(token) : "";
const $ = (id) => document.getElementById(id);

let ws = null;
let ctx = null;
let mic = null;
let capture = null;
let nextTime = 0;
let sources = new Set();
let marks = [];
let markTimer = null;
let replies = new Map();
let interim = null;

$("calls-link").href = "/calls" + tokenQuery;
$("start").addEventListener("click", start);
$("hangup").addEventListener("click", hangUp);

function status(text) {
  $("status").textContent = text;
}

async function start() {
  reset();
  $("start").disabled = true;
  $("hangup").disabled = false;
  // Made on the click, so the browser lets it play sound.
  ctx = new AudioContext();
  await ctx.resume();
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${scheme}://${location.host}/ws/browser${tokenQuery}`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => status("Connected. Waiting for the receptionist…");
  ws.onmessage = (m) => (typeof m.data === "string" ? onEvent(JSON.parse(m.data)) : play(m.data));
  ws.onerror = () => status("Can't reach the callbook server. Is `callbook serve` running?");
  ws.onclose = () => finish();
  markTimer = setInterval(tick, 20);
}

function hangUp() {
  send({ type: "hangup" });
  if (ws) ws.close();
}

function finish() {
  if (markTimer) clearInterval(markTimer);
  markTimer = null;
  if (mic) mic.getTracks().forEach((t) => t.stop());
  mic = null;
  if (capture) capture.disconnect();
  capture = null;
  $("start").disabled = false;
  $("hangup").disabled = true;
  $("speaking").classList.remove("on");
}

function send(event) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(event));
}

async function startMicrophone() {
  mic = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  await ctx.audioWorklet.addModule("/static/capture-worklet.js");
  capture = new AudioWorkletNode(ctx, "capture-16k");
  capture.port.onmessage = (e) => {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(e.data);
  };
  // Connected to the output through a silent gain, so the browser keeps it running.
  const mute = ctx.createGain();
  mute.gain.value = 0;
  ctx.createMediaStreamSource(mic).connect(capture);
  capture.connect(mute).connect(ctx.destination);
}

// ------------------------------------------------------------------ playing the reply

function play(buffer) {
  const samples = buffer.byteLength >> 1;
  if (!samples) return;
  const view = new DataView(buffer);
  const audio = ctx.createBuffer(1, samples, RATE);
  const channel = audio.getChannelData(0);
  for (let i = 0; i < samples; i++) channel[i] = view.getInt16(i * 2, true) / 32768;
  const source = ctx.createBufferSource();
  source.buffer = audio;
  source.connect(ctx.destination);
  const at = Math.max(nextTime, ctx.currentTime + 0.03);
  source.start(at);
  nextTime = at + audio.duration;
  sources.add(source);
  source.onended = () => sources.delete(source);
}

function stopPlayback() {
  sources.forEach((s) => s.stop());
  sources.clear();
  nextTime = 0;
  // As Twilio does on "clear": every mark still waiting comes back now.
  marks.forEach((m) => send({ type: "mark", name: m.name }));
  marks = [];
}

function tick() {
  if (!ctx) return;
  while (marks.length && ctx.currentTime >= marks[0].at) {
    send({ type: "mark", name: marks.shift().name });
  }
  $("speaking").classList.toggle("on", ctx.currentTime < nextTime);
}

// ------------------------------------------------------------------ what happens

function onEvent(e) {
  switch (e.type) {
    case "call":
      $("mode").hidden = false;
      $("mode").textContent = e.mode === "fake" ? "scripted demo, fake voice" : "live";
      if (e.mode === "live") {
        status("Live. Speak after the receptionist.");
        startMicrophone().catch((err) => status("Microphone: " + err.message));
      } else {
        status("Playing the scripted demo call. The fake voice is silent.");
      }
      break;
    case "mark":
      marks.push({ name: e.name, at: Math.max(nextTime, ctx.currentTime) });
      break;
    case "stop":
      stopPlayback();
      break;
    case "agent":
      // A reply that broke up: what was heard of it, then the line saying so.
      agentSaid(e.reply, e.text, e.broke_up ? e.heard || "" : null);
      break;
    case "caller":
      callerSaying(e.text);
      break;
    case "turn":
      callerSaid(e.text);
      break;
    case "barge_in":
      cutLastReply();
      break;
    case "tool":
      toolRan(e);
      break;
    case "handover":
      $("handover").hidden = false;
      $("handover-text").textContent =
        `Putting the caller through to ${e.to} on ${e.phone} (${e.reason}): ${e.summary}`;
      break;
    case "error":
      status("Error: " + e.message);
      break;
    case "ended":
      status(`Call ended (${e.by}). Outcome: ${e.outcome}.`);
      break;
  }
}

function line(kind, who) {
  const li = document.createElement("li");
  li.className = kind;
  const label = document.createElement("span");
  label.className = "who";
  label.textContent = who;
  const text = document.createElement("span");
  li.append(label, text);
  $("transcript").append(li);
  li.scrollIntoView({ block: "nearest" });
  return { li, text };
}

function agentSaid(reply, text, heard = null) {
  let entry = replies.get(reply);
  if (!entry) {
    entry = line("agent", "receptionist");
    replies.set(reply, entry);
  }
  if (heard === null) entry.text.textContent += text;
  else entry.text.textContent = [heard, text].filter(Boolean).join(" ");
}

function callerSaying(text) {
  if (!text) return;
  if (!interim) interim = line("caller interim", "caller");
  interim.text.textContent = text;
}

function callerSaid(text) {
  const entry = interim || line("caller", "caller");
  entry.li.className = "caller";
  entry.text.textContent = text;
  interim = null;
}

function cutLastReply() {
  const last = Array.from(replies.values()).pop();
  if (last) last.li.classList.add("cut");
}

const BOOKING_TOOLS = { book_appointment: "Booked", move_appointment: "Moved", cancel_appointment: "Cancelled" };

function toolRan(e) {
  const li = document.createElement("li");
  const name = document.createElement("code");
  name.textContent = e.name;
  li.append(name, " " + JSON.stringify(e.arguments) + " → ");
  const verdict = document.createElement("span");
  verdict.textContent = e.ok ? "ok" : "refused: " + e.result.error;
  if (!e.ok) verdict.className = "refused";
  li.append(verdict);
  $("tools").append(li);
  if (e.ok && BOOKING_TOOLS[e.name]) showBooking(BOOKING_TOOLS[e.name], e.result);
  if (e.ok && e.name === "take_message") {
    $("message").hidden = false;
    $("message-text").textContent = `Call back ${e.result.call_back_on}: ${e.arguments.message}`;
  }
}

function showBooking(title, b) {
  $("booking").hidden = false;
  $("booking-title").textContent = title;
  const details = $("booking-details");
  details.replaceChildren();
  const rows = [
    ["Reference", b.reference],
    ["Service", b.service],
    ["When", `${b.day} at ${b.time} (until ${b.ends})`],
    ["Price", b.price],
    ["Name", b.name],
    ["Phone", b.phone],
  ];
  for (const [label, value] of rows) {
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.textContent = value;
    details.append(dt, dd);
  }
}

function reset() {
  $("transcript").replaceChildren();
  $("tools").replaceChildren();
  ["booking", "handover", "message"].forEach((id) => ($(id).hidden = true));
  replies = new Map();
  interim = null;
  marks = [];
  nextTime = 0;
}
