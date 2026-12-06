import test from "node:test";
import assert from "node:assert/strict";
import { clock, wsAddress } from "./format.mjs";

test("formats the shared source clock", () => {
  assert.equal(clock(61.99), "01:01");
  assert.equal(clock(-1), "00:00");
});
test("matches secure websocket origin and encodes session keys", () => {
  globalThis.location = { protocol: "https:", host: "example.test" };
  assert.equal(
    wsAddress("a/b", true),
    "wss://example.test/ws/v1/sessions/a%2Fb/input",
  );
});
