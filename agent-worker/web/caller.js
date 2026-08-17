// caller.js - the browser half of the room-native architecture.
//
// This file is deliberately small. It joins the LiveKit room as the caller,
// publishes the microphone, and plays whatever the agent publishes back. There
// is no VAD, no endpointing, no STT call, and no agent HTTP request here -
// all of that moved into agent_worker.py, which is the entire point.
//
// Compare with ../../livekit/web/talk.js, which does its own calibration,
// speech detection, turn commitment, and POSTs completed audio to a server.

// Vendored rather than pulled from ../livekit/node_modules: the same path then
// resolves in local dev and inside the deployed image, and the Fly build needs
// no npm step.
import { Room, RoomEvent, Track } from "/web/vendor/livekit-client.esm.mjs";

const startButton = document.querySelector("#start");
const muteButton = document.querySelector("#mute");
const endButton = document.querySelector("#end");
const connPill = document.querySelector("#conn-pill");
const roomPill = document.querySelector("#room-pill");
const participantsEl = document.querySelector("#participants");
const transcriptEl = document.querySelector("#transcript");
const sourcesEl = document.querySelector("#sources");
const eventsEl = document.querySelector("#events");
const micLevel = document.querySelector("#mic-level");
const micMeta = document.querySelector("#mic-meta");
const hint = document.querySelector("#hint");
const resultsPanel = document.querySelector("#results-panel");
const results = document.querySelector("#results");
const resultsCity = document.querySelector("#results-city");
const mapWrap = document.querySelector("#map-wrap");
const map = document.querySelector("#map");
const weatherPanel = document.querySelector("#weather-panel");
const weatherEl = document.querySelector("#weather");
const weatherPlace = document.querySelector("#weather-place");

let room = null;
let micTrack = null;
let levelRaf = 0;
let audioContext = null;
// Transcriptions stream in as revisable segments; keep one node per segment id
// so interim text updates in place instead of appending duplicates.
const segmentNodes = new Map();

// Everything rendered below arrives from outside the page: transcripts from STT,
// participant names from the room, property and forecast fields from SerpAPI and
// Open-Meteo. Interpolating any of it into innerHTML makes a hotel name like
// `<img onerror=...>` executable, so nodes are built and filled as text.
function span(className, text) {
  const el = document.createElement("span");
  el.className = className;
  el.textContent = text;
  return el;
}

// Photos are attacker-controllable URLs from the search backend; javascript: and
// data: sources have no business in an <img src>.
function safeImageUrl(raw) {
  try {
    const url = new URL(raw, window.location.href);
    return (url.protocol === "https:" || url.protocol === "http:") ? url.href : null;
  } catch {
    return null;
  }
}

function logEvent(text) {
  const li = document.createElement("li");
  li.textContent = `${new Date().toLocaleTimeString()}  ${text}`;
  eventsEl.prepend(li);
  while (eventsEl.children.length > 40) eventsEl.lastChild.remove();
}

function setConnection(state, label) {
  connPill.dataset.state = state;
  connPill.textContent = label;
}

function renderParticipants() {
  participantsEl.replaceChildren();
  if (!room) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = "Not connected";
    participantsEl.append(empty);
    return;
  }
  const all = [room.localParticipant, ...room.remoteParticipants.values()];
  for (const p of all) {
    const li = document.createElement("li");
    const isLocal = p === room.localParticipant;
    li.append(
      span("who", p.name || p.identity),
      span("tag", isLocal ? "you" : "agent"),
      span("tracks", `${p.trackPublications.size} track(s)`),
    );
    if (p.isSpeaking) li.classList.add("speaking");
    participantsEl.append(li);
  }
}

function upsertTranscript(id, role, text, isFinal) {
  const empty = transcriptEl.querySelector(".empty");
  if (empty) empty.remove();
  let node = segmentNodes.get(id);
  if (!node) {
    node = document.createElement("p");
    node.className = `line ${role}`;
    transcriptEl.append(node);
    segmentNodes.set(id, node);
  }
  node.classList.toggle("interim", !isFinal);
  node.replaceChildren(
    span("who", role === "agent" ? "Concierge AI" : "You"),
    document.createTextNode(text ?? ""),
  );
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

function renderSources(sources) {
  const empty = sourcesEl.querySelector(".empty");
  if (empty) empty.remove();
  sourcesEl.replaceChildren();
  for (const source of sources) {
    const li = document.createElement("li");
    li.textContent = source;
    sourcesEl.append(li);
  }
}

// The agent speaks three options; the screen can carry more, plus the things
// speech cannot convey at all - a photograph and a location.
function renderProperties(data) {
  const list = data.properties ?? [];
  // A "searching" message carries no properties. Clear immediately so the last
  // city's photos do not sit on screen while this search runs.
  if (data.searching) {
    const searching = document.createElement("p");
    searching.className = "empty";
    searching.textContent = "Searching…";
    results.replaceChildren(searching);
    resultsCity.textContent = data.city ? `in ${data.city}` : "";
    mapWrap.hidden = true;
    resultsPanel.hidden = false;
    return;
  }
  if (!list.length) return;
  resultsCity.textContent = data.city ? `in ${data.city}` : "";
  results.replaceChildren();
  for (const p of list) {
    const card = document.createElement("article");
    card.className = "hotel";
    const photo = p.photo ? safeImageUrl(p.photo) : null;
    if (photo) {
      const img = document.createElement("img");
      img.className = "shot";
      img.src = photo;
      img.alt = "";
      img.loading = "lazy";
      card.append(img);
    }
    const body = document.createElement("div");
    body.className = "hotel-body";
    const price = span("price", `$${p.price}`);
    const per = document.createElement("small");
    per.textContent = "/night";
    price.append(per);
    const meta = document.createElement("div");
    meta.className = "hotel-meta";
    if (p.rating) meta.append(span("rating", p.rating));
    if (p.area) meta.append(span("area", p.area));
    body.append(span("hotel-name", p.name), price, meta);
    card.append(body);
    results.append(card);
  }
  resultsPanel.hidden = false;

  // OpenStreetMap's embed needs no API key. A bounding box around the pins keeps
  // every offered property in frame.
  const pins = list.filter(
    (p) => typeof p.latitude === "number" && typeof p.longitude === "number",
  );
  if (pins.length) {
    const lats = pins.map((p) => p.latitude);
    const lons = pins.map((p) => p.longitude);
    const pad = 0.02;
    const bbox = [
      Math.min(...lons) - pad, Math.min(...lats) - pad,
      Math.max(...lons) + pad, Math.max(...lats) + pad,
    ].join("%2C");
    map.src = `https://www.openstreetmap.org/export/embed.html?bbox=${bbox}` +
              `&layer=mapnik&marker=${pins[0].latitude}%2C${pins[0].longitude}`;
    mapWrap.hidden = false;
  }
}

function renderWeather(data) {
  const days = data.days ?? [];
  if (!days.length) return;
  weatherPlace.textContent = data.location ? `for ${data.location}` : "";
  weatherEl.replaceChildren();
  for (const d of days) {
    const cell = document.createElement("div");
    cell.className = "day";
    cell.append(
      span("date", d.date),
      span("cond", d.condition ?? ""),
      span("temps", `${Math.round(d.high)}° / ${Math.round(d.low)}°`),
    );
    if (typeof d.precipitation === "number") {
      cell.append(span("rain", `${Math.round(d.precipitation)}% rain`));
    }
    weatherEl.append(cell);
  }
  weatherPanel.hidden = false;
}

// Local mic meter, purely cosmetic. Turn detection belongs to the worker now -
// this only shows the caller that audio is actually leaving the browser.
function startLevelMeter(mediaStreamTrack) {
  audioContext = new AudioContext();
  const source = audioContext.createMediaStreamSource(new MediaStream([mediaStreamTrack]));
  const analyser = audioContext.createAnalyser();
  analyser.fftSize = 512;
  source.connect(analyser);
  const buffer = new Uint8Array(analyser.frequencyBinCount);
  const tick = () => {
    analyser.getByteTimeDomainData(buffer);
    let peak = 0;
    for (const sample of buffer) peak = Math.max(peak, Math.abs(sample - 128));
    micLevel.style.width = `${Math.min(100, (peak / 128) * 260)}%`;
    levelRaf = requestAnimationFrame(tick);
  };
  tick();
}

async function startCall() {
  startButton.disabled = true;
  setConnection("connecting", "Connecting");
  let config;
  try {
    config = await (await fetch("/token")).json();
  } catch (err) {
    setConnection("error", "Token failed");
    hint.textContent = "Could not reach /token - is token_server.py running?";
    startButton.disabled = false;
    return;
  }
  roomPill.textContent = config.room;

  room = new Room({ adaptiveStream: true, dynacast: true });

  room
    .on(RoomEvent.Connected, () => {
      setConnection("live", "Connected");
      logEvent(`joined ${config.room}`);
      renderParticipants();
    })
    .on(RoomEvent.Disconnected, (reason) => {
      setConnection("idle", "Disconnected");
      logEvent(`disconnected${reason ? ` (${reason})` : ""}`);
      renderParticipants();
    })
    .on(RoomEvent.ParticipantConnected, (p) => {
      logEvent(`${p.name || p.identity} joined`);
      hint.textContent = "Agent is in the room. Speak naturally.";
      renderParticipants();
    })
    .on(RoomEvent.ParticipantDisconnected, (p) => {
      logEvent(`${p.name || p.identity} left`);
      renderParticipants();
    })
    .on(RoomEvent.ActiveSpeakersChanged, renderParticipants)
    // The worker's TTS arrives as a normal audio track; attaching it is all the
    // playback logic this app needs. Barge-in is handled server-side, so there
    // is nothing here to cancel.
    .on(RoomEvent.TrackSubscribed, (track, _pub, participant) => {
      if (track.kind === Track.Kind.Audio) {
        const el = track.attach();
        el.autoplay = true;
        document.body.append(el);
        logEvent(`playing audio from ${participant.name || participant.identity}`);
      }
      renderParticipants();
    })
    .on(RoomEvent.TranscriptionReceived, (segments, participant) => {
      const isAgent = participant && participant !== room.localParticipant;
      for (const seg of segments) {
        upsertTranscript(seg.id, isAgent ? "agent" : "you", seg.text, seg.final);
      }
    })
    .on(RoomEvent.DataReceived, (payload, _participant, _kind, topic) => {
      try {
        const data = JSON.parse(new TextDecoder().decode(payload));
        if (topic === "concierge.sources") {
          if (Array.isArray(data.sources) && data.sources.length) {
            renderSources(data.sources);
            logEvent(`grounding: ${data.sources.join(", ")}`);
          }
        } else if (topic === "concierge.properties") {
          renderProperties(data);
          logEvent(`${data.properties?.length ?? 0} hotels in ${data.city}`);
        } else if (topic === "concierge.weather") {
          renderWeather(data);
          logEvent(`forecast for ${data.location}`);
        }
      } catch {
        /* a malformed UI message must never break the call */
      }
    });

  try {
    await room.connect(config.url, config.token);
    await room.localParticipant.setMicrophoneEnabled(true);
    micTrack = room.localParticipant.getTrackPublication(Track.Source.Microphone)?.track;
    if (micTrack?.mediaStreamTrack) {
      startLevelMeter(micTrack.mediaStreamTrack);
      micMeta.textContent = "Microphone publishing to the room";
    }
    muteButton.disabled = false;
    endButton.disabled = false;
    hint.textContent = "Waiting for the agent to join the room...";
  } catch (err) {
    setConnection("error", "Connect failed");
    hint.textContent = `Connect failed: ${err?.message ?? err}`;
    startButton.disabled = false;
  }
}

async function toggleMute() {
  if (!room) return;
  const enabled = room.localParticipant.isMicrophoneEnabled;
  await room.localParticipant.setMicrophoneEnabled(!enabled);
  muteButton.textContent = enabled ? "Unmute" : "Mute";
  micMeta.textContent = enabled ? "Microphone muted" : "Microphone publishing to the room";
  logEvent(enabled ? "microphone muted" : "microphone unmuted");
}

async function endCall() {
  if (levelRaf) cancelAnimationFrame(levelRaf);
  if (audioContext) await audioContext.close().catch(() => {});
  audioContext = null;
  micLevel.style.width = "0%";
  micMeta.textContent = "Microphone idle";
  if (room) await room.disconnect();
  room = null;
  segmentNodes.clear();
  startButton.disabled = false;
  muteButton.disabled = true;
  endButton.disabled = true;
  muteButton.textContent = "Mute";
}

startButton.addEventListener("click", startCall);
muteButton.addEventListener("click", toggleMute);
endButton.addEventListener("click", endCall);
