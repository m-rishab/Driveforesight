export function clock(seconds) {
  const value = Math.floor(Math.max(0, seconds));
  return [Math.floor(value / 60), value % 60]
    .map((part) => String(part).padStart(2, "0"))
    .join(":");
}

export function wsAddress(id, input = false) {
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${location.host}/ws/v1/sessions/${encodeURIComponent(id)}${input ? "/input" : ""}`;
}
